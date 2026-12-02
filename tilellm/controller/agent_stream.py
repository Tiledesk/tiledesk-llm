"""Streaming of the tool agent (/api/ask, /api/thinking with MCP servers or registry tools).

Same SSE protocol as the plain streaming (`metadata started` → `chunk` … → `metadata completed`):
- every text token of the model is sent as soon as it is generated, also the text written before a
  tool call (the answer feeds a voice/TTS: it must flow);
- with `stream_tool_events`, a `metadata` event per tool call and per tool result, for audit and
  tracing: tool name, argument NAMES, outcome, duration, output size — never argument values or
  outputs (they may hold keys or personal data). The final `completed` event carries `tools_log`
  with the tool outputs, exactly like the non-streaming answer does;
- the final `completed` event carries the same answer as the non-streaming call: the caller's
  `finalize` runs on the agent's final state, exactly as it does after `ainvoke`;
- links follow the rules of the plain answer (F5): a link to a host returned by a tool is kept,
  any other external link or image is neutralized while it streams.
"""
import json
import logging
import time
import uuid
from datetime import datetime
from typing import Awaitable, Callable

from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

import tilellm.analytics as analytics
from tilellm.controller.controller_utils import _create_event
from tilellm.shared.untrusted_content import StreamLinkFilter, url_hosts

logger = logging.getLogger(__name__)

STREAM_MODES = ["messages", "updates", "values"]
GENERIC_ERROR = "Errore durante la generazione della risposta."


def _as_text(value) -> str:
    """Text of a model token: some providers stream a list of content blocks instead of a string."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in value
                       if isinstance(b, str) or (isinstance(b, dict) and b.get("type") in (None, "text")))
    return ""


def _content_len(message) -> int:
    content = message.content
    return len(content) if isinstance(content, str) else len(json.dumps(content, default=str))


def with_stream_usage(chat_model):
    """OpenAI-compatible clients with a custom base_url (vLLM, OpenRouter, self-hosted) send no token
    usage while streaming unless stream_usage is on: prompt_token_info and the analytics would be 0.
    Set on the cached client itself (it only adds usage to streamed answers): a copy would lose the
    in-place repairs of _VllmChatOpenAI (extra_body dropped after a 400). An explicit False is kept.
    ponytail: a backend that rejects stream_options would fail only when streaming."""
    if getattr(chat_model, "stream_usage", False) is None:
        try:
            chat_model.stream_usage = True
        except Exception:  # a model that does not allow it: leave it as it is
            pass
    return chat_model


def stream_agent_response(agent, agent_input, question,
                          finalize: Callable[[dict, int], Awaitable]) -> StreamingResponse:
    """StreamingResponse over the agent run. `finalize(state, latency_ms)` returns the SimpleAnswer
    the non-streaming path would return for the same final state."""
    return StreamingResponse(_events(agent, agent_input, question, finalize),
                             media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def _events(agent, agent_input, question, finalize):
    message_id = str(uuid.uuid4())
    start = datetime.now()
    t0 = time.monotonic()
    tool_events = bool(getattr(question, "stream_tool_events", False))
    show_thinking = getattr(getattr(question, "thinking", None), "show_thinking_stream", True)
    link_filter = StreamLinkFilter(link_hosts=set())
    # reasoning gets its own filter: the plain agent answer never returns it, so it must not open a way
    # around F5 (a link copied from a tool output into the reasoning)
    reasoning_filter = StreamLinkFilter(link_hosts=link_filter.link_hosts)
    from tilellm.controller.controller import get_reasoning_content
    tool_started: dict = {}
    streamed = ""
    state = None

    def chunk(content: str) -> str:
        return _create_event("chunk", {"content": content, "message_id": message_id})

    def release() -> list:
        """Text held back by the link filters, sent before any non-text event."""
        nonlocal streamed
        out = []
        reasoning = reasoning_filter.flush()
        if reasoning:
            out.append(_create_event("chunk", {"reasoning_content": reasoning, "message_id": message_id}))
        pending = link_filter.flush()
        if pending:
            streamed += pending
            out.append(chunk(pending))
        return out

    def model_call_failed(error_type: str) -> None:
        model_name = question.model if isinstance(question.model, str) else getattr(question.model, "name", "")
        et, pl = analytics.events.model_call(model=model_name, provider=question.llm, operation="ask",
                                             latency_ms=int((time.monotonic() - t0) * 1000), success=False,
                                             error_type=error_type, request_id=question.request_id)
        analytics.publish_nowait(et, question.id_project, pl)

    ended = False
    try:
        yield _create_event("metadata", {"message_id": message_id, "status": "started",
                                         "timestamp": start.isoformat()})
        async for mode, data in agent.astream(agent_input, stream_mode=STREAM_MODES):
            if mode == "values":
                state = data
            elif mode == "messages":
                token, meta = data
                if meta.get("langgraph_node") != "model" or not isinstance(token, AIMessageChunk):
                    continue
                _, text, reasoning = get_reasoning_content(token, question.llm)
                text, reasoning = _as_text(text), _as_text(reasoning)
                if reasoning and show_thinking:
                    safe_reasoning = reasoning_filter.feed(reasoning)
                    if safe_reasoning:
                        yield _create_event("chunk", {"reasoning_content": safe_reasoning,
                                                      "message_id": message_id})
                if text:
                    safe = link_filter.feed(text)
                    if safe:
                        streamed += safe
                        yield chunk(safe)
            else:  # updates: one entry per node that ran
                for node, update in data.items():
                    # tool calls only from the model node, results only from the tools node: the cleaning
                    # middleware returns the whole history at every turn (earlier calls would repeat)
                    if node not in ("model", "tools") or not isinstance(update, dict):
                        continue
                    for msg in update.get("messages", []):
                        if node == "model" and isinstance(msg, AIMessage) and msg.tool_calls:
                            for call in msg.tool_calls:
                                if tool_events:
                                    tool_started[call.get("id")] = time.monotonic()
                                    for event in release():
                                        yield event
                                    yield _create_event("metadata", {
                                        "message_id": message_id, "status": "tool_call",
                                        "tool": call.get("name"), "tool_call_id": call.get("id"),
                                        "arg_names": sorted((call.get("args") or {}).keys())})
                        elif node == "tools" and isinstance(msg, ToolMessage):
                            # str() as the plain answer does: real MCP tools return a list of blocks
                            link_filter.link_hosts.update(url_hosts(str(msg.content)))
                            if tool_events:
                                started = tool_started.pop(msg.tool_call_id, None)
                                for event in release():
                                    yield event
                                yield _create_event("metadata", {
                                    "message_id": message_id, "status": "tool_result",
                                    "tool": msg.name, "tool_call_id": msg.tool_call_id,
                                    "ok": getattr(msg, "status", "success") != "error",
                                    "ms": int((time.monotonic() - started) * 1000) if started else None,
                                    "output_len": _content_len(msg)})
        for event in release():
            yield event
        answer = await finalize(state or {"messages": []}, int((time.monotonic() - t0) * 1000))
        ended = True
        end = datetime.now()
        yield _create_event("metadata", {
            "message_id": message_id, "status": "completed", "timestamp": end.isoformat(),
            "duration": (end - start).total_seconds(), "full_response": streamed,
            "model_used": answer.model_dump()})
    except Exception as e:  # the client gets a generic message; the cause stays in the log
        ended = True
        from tilellm.shared.mcp_client import describe_exception
        logger.error("Streaming dell'agente interrotto: %s", describe_exception(e))
        model_call_failed(type(e).__name__)
        yield _create_event("metadata", {"message_id": message_id, "status": "error", "message": GENERIC_ERROR})
    finally:
        if not ended:  # the client went away (disconnect/cancel): not caught above, recorded here
            logger.info("Streaming dell'agente interrotto dal client")
            model_call_failed("cancelled")
