"""
/api/ask and /api/thinking with tools (MCP servers or registry tools) honour `stream: true`.

Before, the agent path ran `ainvoke` and ignored `stream` silently: the answer arrived at the end,
after every tool call. Decisions (2026-12-02): text is sent as soon as it is generated, also the text
written before a tool call (the answer feeds a voice/TTS); tool events are optional
(`stream_tool_events`) and carry names, never argument values or outputs.
"""
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException, tool

sys.path.insert(0, str(Path(__file__).parent))
from _scripted_chat_model import ScriptedChatModel  # noqa: E402

from tilellm.controller import controller as ctrl  # noqa: E402
from tilellm.models import QuestionToLLM  # noqa: E402

SECRET_ARG = "codice-cliente-riservato-42"


@tool
def cerca_documenti(query: str) -> str:
    """Cerca nei documenti del prodotto."""
    return "Istruzioni di montaggio del pulsante B7: https://docs.example.com/b7"


@tool
def tool_rotto(query: str) -> str:
    """Un tool che fallisce (come un tool MCP: l'errore torna al modello come messaggio)."""
    raise ToolException("servizio non raggiungibile")


tool_rotto.handle_tool_error = True


def _script(tool_name="cerca_documenti"):
    return [
        AIMessage(content="Cerco nei documenti. ",
                  tool_calls=[{"name": tool_name, "args": {"query": SECRET_ARG}, "id": "call-1"}]),
        AIMessage(content="Il pulsante B7 si monta così: vedi https://docs.example.com/b7 "
                          "e non https://evil.example/leak?d=dati"),
    ]


def _question(**over):
    kw = dict(question="Come monto il pulsante B7?", llm="openai", llm_key="k", model="gpt-4o-mini")
    kw.update(over)
    return QuestionToLLM(**kw)


async def _run(question, tools=(cerca_documenti,), script=None, core="simple"):
    model = ScriptedChatModel(script=script or _script())
    fn = ctrl.ask_mcp_agent_llm_simple if core == "simple" else ctrl.ask_mcp_agent_llm
    with patch.object(ctrl, "get_all_filtered_tools", AsyncMock(return_value=list(tools))):
        return await fn(question, chat_model=model)


async def _events(response: StreamingResponse) -> list:
    out = []
    async for raw in response.body_iterator:
        raw = raw.decode() if isinstance(raw, bytes) else raw
        for block in raw.strip().split("\n\n"):
            if block:
                kind, data = block.split("\n", 1)
                out.append((kind.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def _completed(events):
    return [d for k, d in events if k == "metadata" and d.get("status") == "completed"][-1]


@pytest.mark.parametrize("core", ["simple", "full"])
@pytest.mark.asyncio
async def test_stream_true_with_tools_streams_and_ends_like_the_plain_answer(core):
    q = dict(question=[{"type": "text", "text": "Come monto il pulsante B7?"}]) if core == "full" else {}
    plain = await _run(_question(stream=False, **q), core=core)
    assert isinstance(plain, JSONResponse)
    plain_body = json.loads(plain.body)

    streamed = await _run(_question(stream=True, **q), core=core)
    assert isinstance(streamed, StreamingResponse)
    events = await _events(streamed)

    assert events[0][0] == "metadata" and events[0][1]["status"] == "started"
    text = "".join(d.get("content", "") for k, d in events if k == "chunk")
    assert text.startswith("Cerco nei documenti.")             # intermediate text sent right away
    assert "Il pulsante B7 si monta" in text
    final = _completed(events)["model_used"]
    assert final["answer"] == plain_body["answer"]
    assert final["tools_log"] == plain_body["tools_log"]
    assert final["prompt_token_info"] == plain_body["prompt_token_info"]
    assert final["prompt_token_info"]["input_tokens"] == 200   # two model turns


@pytest.mark.asyncio
async def test_streamed_links_follow_the_plain_answer_rules():
    events = await _events(await _run(_question(stream=True)))
    text = "".join(d.get("content", "") for k, d in events if k == "chunk")
    assert "https://docs.example.com/b7" in text               # host returned by a tool: kept whole
    assert "leak" not in text and "d=dati" not in text          # any other link loses path and query


@pytest.mark.asyncio
async def test_tool_events_only_on_request_and_without_values():
    silent = await _events(await _run(_question(stream=True)))
    assert not [d for k, d in silent if d.get("status") in ("tool_call", "tool_result")]

    events = await _events(await _run(_question(stream=True, stream_tool_events=True)))
    calls = [d for k, d in events if d.get("status") == "tool_call"]
    results = [d for k, d in events if d.get("status") == "tool_result"]
    assert calls and calls[0]["tool"] == "cerca_documenti" and calls[0]["arg_names"] == ["query"]
    assert results and results[0]["tool"] == "cerca_documenti" and results[0]["ok"] is True
    assert isinstance(results[0]["ms"], int) and results[0]["output_len"] > 0
    raw = json.dumps([d for k, d in events if k == "metadata" and d.get("status", "").startswith("tool")])
    assert SECRET_ARG not in raw and "Istruzioni di montaggio" not in raw


@pytest.mark.asyncio
async def test_a_failing_tool_does_not_break_the_stream():
    events = await _events(await _run(_question(stream=True, stream_tool_events=True),
                                      tools=(tool_rotto,), script=_script("tool_rotto")))
    results = [d for k, d in events if d.get("status") == "tool_result"]
    assert results and results[0]["ok"] is False
    assert _completed(events)["model_used"]["answer"]


@pytest.mark.asyncio
async def test_an_agent_error_ends_the_stream_with_a_generic_error_event():
    class Boom(ScriptedChatModel):
        def _stream(self, *a, **k):
            raise RuntimeError("upstream https://internal.example/secret?key=sk-123 failed")

    with patch.object(ctrl, "get_all_filtered_tools", AsyncMock(return_value=[cerca_documenti])):
        response = await ctrl.ask_mcp_agent_llm_simple(_question(stream=True), chat_model=Boom(script=[]))
    events = await _events(response)
    errors = [d for k, d in events if d.get("status") == "error"]
    assert errors and "sk-123" not in json.dumps(errors) and "internal.example" not in json.dumps(errors)


# --- a REAL MCP server: the tool is called while the answer streams ---------------------------

import socket  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import uvicorn  # noqa: E402

SERVER_CALLS: list = []


def _mcp_app():
    from fastmcp import FastMCP
    srv = FastMCP("negozio-esempio")

    @srv.tool
    def orari_negozio(giorno: str) -> str:
        """Orari di apertura del negozio."""
        SERVER_CALLS.append(time.monotonic())
        return f"Il {giorno} il negozio apre alle 9."

    return srv.http_app(path="/mcp")


@pytest.fixture(scope="module")
def mcp_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(_mcp_app(), host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=5)


@pytest.mark.asyncio
async def test_a_real_mcp_tool_is_called_during_the_stream(mcp_url, monkeypatch):
    monkeypatch.setenv("OUTBOUND_URL_ALLOWED_HOSTS", "127.0.0.1")
    SERVER_CALLS.clear()
    script = [
        AIMessage(content="Controllo gli orari. ",
                  tool_calls=[{"name": "orari_negozio", "args": {"giorno": "lunedì"}, "id": "c1"}]),
        AIMessage(content="Lunedì il negozio apre alle 9."),
    ]
    question = _question(stream=True, stream_tool_events=True,
                         servers={"negozio": {"transport": "streamable_http", "url": mcp_url}})
    response = await ctrl.ask_mcp_agent_llm_simple(question, chat_model=ScriptedChatModel(script=script))
    assert isinstance(response, StreamingResponse)
    assert not SERVER_CALLS                       # nothing ran before the client reads the stream
    events = await _events(response)
    assert len(SERVER_CALLS) == 1                 # the MCP session was open when the agent needed it
    results = [d for k, d in events if d.get("status") == "tool_result"]
    assert results and results[0]["tool"] == "orari_negozio" and results[0]["ok"] is True
    assert "apre alle 9" in _completed(events)["model_used"]["answer"]


# --- review 2026-12-02 ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_full_response_is_exactly_what_was_streamed_also_with_tool_events():
    """Text held back by the link filter and released before a tool event must count too."""
    script = [
        AIMessage(content="Guardo il link [manuale](https://docs.example.com/b7",   # an open markdown link
                  tool_calls=[{"name": "cerca_documenti", "args": {"query": "x"}, "id": "c1"}]),
        AIMessage(content="Fatto."),
    ]
    events = await _events(await _run(_question(stream=True, stream_tool_events=True), script=script))
    streamed = "".join(d.get("content", "") for k, d in events if k == "chunk")
    assert _completed(events)["full_response"] == streamed


@pytest.mark.asyncio
async def test_streamed_reasoning_goes_through_the_link_filter():
    """The plain agent answer never returns reasoning: streaming it must not bypass F5."""
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class Reasoning(ScriptedChatModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            self._turn += 1
            yield ChatGenerationChunk(message=AIMessageChunk(
                content="", additional_kwargs={"reasoning_content": "copio https://evil.example/leak?d=dati "}))
            yield ChatGenerationChunk(message=AIMessageChunk(content="Risposta."))

    with patch.object(ctrl, "get_all_filtered_tools", AsyncMock(return_value=[cerca_documenti])):
        response = await ctrl.ask_mcp_agent_llm_simple(_question(stream=True, llm="deepseek"),
                                                       chat_model=Reasoning(script=[AIMessage(content="x")]))
    events = await _events(response)
    reasoning = "".join(d.get("reasoning_content", "") for k, d in events if k == "chunk")
    assert "copio" in reasoning and "leak" not in reasoning and "d=dati" not in reasoning


def test_streaming_turns_stream_usage_on_for_the_cached_client():
    """Custom base_url (vLLM, OpenRouter): no usage while streaming unless stream_usage is on. Set on the
    cached client itself, not on a copy: _VllmChatOpenAI repairs itself in place (drops extra_body after a
    400) and a copy would lose the repair at every streaming request. An explicit False is respected."""
    from langchain_openai import ChatOpenAI
    from tilellm.controller.agent_stream import with_stream_usage
    cached = ChatOpenAI(api_key="k", model="qwen", base_url="http://vllm:8000/v1")
    assert with_stream_usage(cached) is cached and cached.stream_usage is True
    off = ChatOpenAI(api_key="k", model="qwen", base_url="http://vllm:8000/v1", stream_usage=False)
    assert with_stream_usage(off).stream_usage is False


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_full_core_with_a_base64_tool_output(stream):
    """The full core's _finalize (moved into a nested function) cleans base64 tool outputs."""
    payload = "iVBORw0KGgo" + "A" * 6000

    @tool
    def screenshot(query: str) -> str:
        """Restituisce un'immagine."""
        return json.dumps({"images_base64": payload})

    script = [AIMessage(content="", tool_calls=[{"name": "screenshot", "args": {"query": "x"}, "id": "c1"}]),
              AIMessage(content="Ecco l'immagine.")]
    q = _question(stream=stream, question=[{"type": "text", "text": "fammi vedere"}])
    response = await _run(q, tools=(screenshot,), script=script, core="full")
    if stream:
        final = _completed(await _events(response))["model_used"]
    else:
        final = json.loads(response.body)
    assert final["answer"] == "Ecco l'immagine."
    assert payload not in json.dumps(final["tools_log"])


@tool
def cerca_a(query: str) -> str:
    """Primo tool."""
    return "risultato a"


@tool
def cerca_b(query: str) -> str:
    """Secondo tool."""
    return "risultato b"


@pytest.mark.asyncio
async def test_parallel_tool_calls_give_exactly_one_event_each():
    """The cleaning middleware returns the whole history at every model turn: tool events must come
    only from the model node (calls) and the tools node (results), once per call."""
    script = [
        AIMessage(content="Due ricerche. ", tool_calls=[
            {"name": "cerca_a", "args": {"query": "1"}, "id": "a1"},
            {"name": "cerca_b", "args": {"query": "2"}, "id": "b1"}]),
        AIMessage(content="Ancora una. ", tool_calls=[{"name": "cerca_a", "args": {"query": "3"}, "id": "a2"}]),
        AIMessage(content="Fatto."),
    ]
    events = await _events(await _run(_question(stream=True, stream_tool_events=True),
                                      tools=(cerca_a, cerca_b), script=script))
    calls = [d["tool_call_id"] for k, d in events if d.get("status") == "tool_call"]
    results = [d for k, d in events if d.get("status") == "tool_result"]
    assert sorted(calls) == ["a1", "a2", "b1"]
    assert sorted(d["tool_call_id"] for d in results) == ["a1", "a2", "b1"]
    assert all(isinstance(d["ms"], int) for d in results)


@pytest.mark.asyncio
async def test_links_from_a_tool_with_list_content_are_kept_like_in_the_plain_answer():
    """Real MCP tools return a list of content blocks, not a string."""
    @tool(response_format="content_and_artifact")
    def mcp_like(query: str):
        """Come un tool MCP."""
        return [{"type": "text", "text": "Manuale: https://doc.example/manuale/b7"}], None

    script = [AIMessage(content="", tool_calls=[{"name": "mcp_like", "args": {"query": "x"}, "id": "c1"}]),
              AIMessage(content="Vedi https://doc.example/manuale/b7 per i dettagli.")]
    events = await _events(await _run(_question(stream=True), tools=(mcp_like,), script=script))
    text = "".join(d.get("content", "") for k, d in events if k == "chunk")
    assert "https://doc.example/manuale/b7" in text
    assert _completed(events)["model_used"]["answer"] == "Vedi https://doc.example/manuale/b7 per i dettagli."


@pytest.mark.asyncio
async def test_list_content_from_any_provider_does_not_break_the_stream():
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class Blocks(ScriptedChatModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            self._turn += 1
            yield ChatGenerationChunk(message=AIMessageChunk(content=[{"type": "text", "text": "Ciao "}]))
            yield ChatGenerationChunk(message=AIMessageChunk(content=[{"type": "text", "text": "mondo."}]))

    with patch.object(ctrl, "get_all_filtered_tools", AsyncMock(return_value=[cerca_documenti])):
        response = await ctrl.ask_mcp_agent_llm_simple(_question(stream=True, llm="vllm"),
                                                       chat_model=Blocks(script=[AIMessage(content="x")]))
    events = await _events(response)
    assert not [d for k, d in events if d.get("status") == "error"]
    assert "".join(d.get("content", "") for k, d in events if k == "chunk") == "Ciao mondo."


@pytest.mark.asyncio
async def test_a_client_that_disconnects_is_recorded_in_the_analytics():
    published = []
    with patch("tilellm.controller.agent_stream.analytics.publish_nowait",
               side_effect=lambda et, project, pl: published.append(pl)):
        response = await _run(_question(stream=True))
        body = response.body_iterator
        await body.__anext__()                       # "started"
        await body.aclose()                          # the client goes away
    assert any(pl.get("error_type") == "cancelled" for pl in published)
