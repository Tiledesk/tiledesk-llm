"""Streaming of the tool agent (/api/ask, /api/thinking with MCP servers or registry tools).

Same SSE protocol as the plain streaming (`metadata started` → `chunk` … → `metadata completed`):
- every text token of the model is sent as soon as it is generated, also the text written before a
  tool call (the answer feeds a voice/TTS: it must flow);
- with `stream_tool_events`, a `metadata` event per tool call and per tool result, for audit and
  tracing: tool name, argument NAMES, outcome, duration, output size — never argument values or
  outputs (they may hold keys or personal data). The final `completed` event carries `tools_log`
  with the tool outputs, exactly like the non-streaming answer does;
- the final `completed` event carries the same answer as the non-streaming call: the caller's
  `finalize` runs on the agent's final state, exactly as it does after `ainvoke`.
On 0.x the answer has no link filtering (the non-streaming answer has none either).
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

logger = logging.getLogger(__name__)

STREAM_MODES = ["messages", "updates", "values"]
GENERIC_ERROR = "Errore durante la generazione della risposta."


def _content_len(message) -> int:
    content = message.content
    return len(content) if isinstance(content, str) else len(json.dumps(content, default=str))


def _as_text(value) -> str:
    """Text of a model token: some providers stream a list of content blocks instead of a string."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in value
                       if isinstance(b, str) or (isinstance(b, dict) and b.get("type") in (None, "text")))
    return ""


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
    tool_started: dict = {}
    from tilellm.controller.controller import get_reasoning_content
    streamed = ""
    state = None

    def chunk(content: str) -> str:
        return _create_event("chunk", {"content": content, "message_id": message_id})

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
                    yield _create_event("chunk", {"reasoning_content": reasoning, "message_id": message_id})
                if text:
                    streamed += text
                    yield chunk(text)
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
                                    yield _create_event("metadata", {
                                        "message_id": message_id, "status": "tool_call",
                                        "tool": call.get("name"), "tool_call_id": call.get("id"),
                                        "arg_names": sorted((call.get("args") or {}).keys())})
                        elif node == "tools" and isinstance(msg, ToolMessage):
                            if tool_events:
                                started = tool_started.pop(msg.tool_call_id, None)
                                yield _create_event("metadata", {
                                    "message_id": message_id, "status": "tool_result",
                                    "tool": msg.name, "tool_call_id": msg.tool_call_id,
                                    "ok": getattr(msg, "status", "success") != "error",
                                    "ms": int((time.monotonic() - started) * 1000) if started else None,
                                    "output_len": _content_len(msg)})
        answer = await finalize(state or {"messages": []}, int((time.monotonic() - t0) * 1000))
        ended = True
        end = datetime.now()
        yield _create_event("metadata", {
            "message_id": message_id, "status": "completed", "timestamp": end.isoformat(),
            "duration": (end - start).total_seconds(), "full_response": streamed,
            "model_used": answer.model_dump()})
    except Exception as e:  # the client gets a generic message; the cause stays in the log
        ended = True
        from tilellm.shared.mcp_tool_calls import describe_exception
        logger.error("Streaming dell'agente interrotto: %s", describe_exception(e))
        model_call_failed(type(e).__name__)
        yield _create_event("metadata", {"message_id": message_id, "status": "error", "message": GENERIC_ERROR})
    finally:
        if not ended:  # the client went away (disconnect/cancel): not caught above, recorded here
            logger.info("Streaming dell'agente interrotto dal client")
            model_call_failed("cancelled")
