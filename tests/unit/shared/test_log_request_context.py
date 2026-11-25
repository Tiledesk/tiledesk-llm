"""
Every log line of a request carries its ids (project, conversation, agent).

In production parallel requests interleave and the analytics ids, last fields of the logged
request model, were cut by the truncating formatter: a 400 could not be tied to its
conversation. The formatters read the ids from a context variable set at the start of the
request, so lines from any logger (httpx, uvicorn) get them too.
"""
import asyncio
import contextvars
import io
import json
import logging
from pathlib import Path

import pytest

from tilellm.shared.logging_utils import set_request_context, start_request_log

LOG_CONF = Path(__file__).resolve().parents[3] / "log_conf.json"


def _formatters():
    conf = json.loads(LOG_CONF.read_text())
    out = {}
    for name, spec in conf["formatters"].items():
        spec = dict(spec)
        factory = spec.pop("()", None)
        if factory:
            module, cls = factory.rsplit(".", 1)
            out[name] = getattr(__import__(module, fromlist=[cls]), cls)(fmt=spec.pop("format"), **spec)
        else:
            out[name] = logging.Formatter(spec["format"])
    return out


def _capture(logger_name, formatter):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)
    log = logging.getLogger(logger_name)
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    return log, handler, stream


@pytest.mark.parametrize("formatter_name", ["simple", "truncated_formatter"])
@pytest.mark.parametrize("logger_name", ["tilellm.test", "httpx"])
def test_every_line_carries_the_request_ids(formatter_name, logger_name):
    formatter = _formatters()[formatter_name]

    def run():
        set_request_context("proj1", "conv1", "bot1")
        log, handler, stream = _capture(logger_name, formatter)
        try:
            log.info("HTTP Request: POST https://api.example/v1/responses 200")
        finally:
            log.removeHandler(handler)
        return stream.getvalue()

    line = contextvars.copy_context().run(run)
    assert "[p=proj1 c=conv1 a=bot1] HTTP Request" in line


@pytest.mark.parametrize("formatter_name", ["simple", "truncated_formatter"])
def test_line_outside_a_request_has_a_placeholder(formatter_name):
    formatter = _formatters()[formatter_name]

    def run():
        log, handler, stream = _capture("uvicorn.error", formatter)
        try:
            log.info("Application startup complete.")
        finally:
            log.removeHandler(handler)
        return stream.getvalue()

    line = contextvars.Context().run(run)
    assert "[-] Application startup complete." in line


def test_parallel_requests_keep_their_own_ids():
    formatter = _formatters()["truncated_formatter"]
    log, handler, stream = _capture("tilellm.test.parallel", formatter)

    async def request(conv):
        set_request_context("proj", conv, "bot")
        await asyncio.sleep(0)  # let the other request run in between
        log.info("answer for %s", conv)

    async def main():
        await asyncio.gather(asyncio.create_task(request("A")), asyncio.create_task(request("B")))

    try:
        contextvars.Context().run(asyncio.run, main())
    finally:
        log.removeHandler(handler)
    lines = stream.getvalue().splitlines()
    assert any("[p=proj c=A a=bot] answer for A" in l for l in lines)
    assert any("[p=proj c=B a=bot] answer for B" in l for l in lines)


def test_start_line_sets_the_ids_and_says_where_the_conversation_is():
    class Model:
        name = "gpt-4o"

    class Request:
        id_project, request_id, agent_id = "proj", "conv", "bot"
        namespace, tags, model = "ns1", ["approvato"], Model()
        chat_history_dict = {"0": object(), "1": object()}

    formatter = _formatters()["truncated_formatter"]

    def run():
        log, handler, stream = _capture("tilellm.shared.logging_utils", formatter)
        try:
            start_request_log("/api/qa", Request())
        finally:
            log.removeHandler(handler)
        return stream.getvalue()

    line = contextvars.copy_context().run(run)
    assert "[p=proj c=conv a=bot] start /api/qa turn=2 namespace=ns1 model=gpt-4o tags=['approvato']" in line


def test_worker_start_line_has_the_ids_in_the_message():
    """The TaskIQ worker logs with its own format, without %(ctx)s."""
    class Item:
        id_project, request_id, namespace = "proj", "conv", "ns1"

    def run():
        log, handler, stream = _capture("tilellm.shared.logging_utils", logging.Formatter("%(message)s"))
        try:
            start_request_log("task scrape", Item(), ids_in_message=True)
        finally:
            log.removeHandler(handler)
        return stream.getvalue()

    assert "start task scrape ids=[p=proj c=conv a=-] turn=0 namespace=ns1" in contextvars.copy_context().run(run)


@pytest.mark.parametrize("logger_name", ["httpx", "httpx2"])
def test_outgoing_request_lines_drop_the_url_query(logger_name):
    """httpx logs each request at INFO with the full URL: a webhook ?token= or an MCP URL
    with a key in the query must not reach the log. The logger has the filter in log_conf.json."""
    import httpx
    from tilellm.shared.logging_utils import RedactUrlQueryFilter

    conf = json.loads(LOG_CONF.read_text())
    assert conf["loggers"][logger_name]["level"] == "INFO"
    assert "redact_url_query" in conf["loggers"][logger_name]["filters"]

    log, handler, stream = _capture(f"{logger_name}.redact-test", logging.Formatter("%(message)s"))
    log.addFilter(RedactUrlQueryFilter())
    try:
        log.info('HTTP Request: %s %s "%s %d %s"', "POST",
                 httpx.URL("https://user:pw@hooks.example:8443/cb/run?token=SECRET&x=1"), "HTTP/1.1", 200, "OK")
    finally:
        log.removeHandler(handler)
    line = stream.getvalue()
    assert "SECRET" not in line and "pw" not in line
    assert 'POST https://hooks.example:8443/…/…?… "HTTP/1.1 200 OK"' in line


@pytest.mark.parametrize("url, logged", [
    ("https://api.openai.com/v1/responses", "https://api.openai.com/…/responses"),
    ("https://h.example/t/PATHTOKEN-123/mcp?token=Q", "https://h.example/…/mcp?…"),
    ("https://h.example/hook/a8f3k29dk3m4n5b6v7c8", "https://h.example/…/…"),
    ("https://h.example", "https://h.example"),
    ("https://", "<url>"),
])
def test_redacted_url(url, logged):
    from tilellm.shared.logging_utils import _redacted_url
    assert _redacted_url(url) == logged


# --- security review 2026-11-25 ------------------------------------------------------

def test_ids_from_the_payload_cannot_forge_or_flood_log_lines():
    """id_project/request_id/agent_id/namespace come from the request: a newline would forge a
    line attributed to another tenant, a huge value would be repeated on every line."""
    class Request:
        id_project = "p1\n2026-11-25 - x - INFO - [p=victim c=1 a=1] forged"
        request_id, agent_id = "c" * 10_000, "a\r\x1b[31m"
        namespace, model, tags = "ns\nFAKE", "gpt\nFAKE", None

    formatter = _formatters()["simple"]

    def run():
        log, handler, stream = _capture("tilellm.shared.logging_utils", formatter)
        try:
            start_request_log("/api/qa", Request())
        finally:
            log.removeHandler(handler)
        return stream.getvalue()

    out = contextvars.copy_context().run(run)
    assert out.count("\n") == 1, out  # one line, nothing forged
    assert "\r" not in out and "\x1b" not in out
    assert "c" * 65 not in out  # ids are cut


@pytest.mark.parametrize("url", [
    "https://hooks.slack.com/services/T000/B000/abcdefghijklmnopqrstuvwx",
    "https://discord.com/api/webhooks/123/AbCdEfGhIjKlMnOp-qrstuvwxyz",
    "https://h.example/hooks/s3cr3t",
    "https://h.example/a/tok_ABCDEFGHIJKLMNOPQRSTU",
])
def test_unknown_last_segments_are_hidden(url):
    from tilellm.shared.logging_utils import _redacted_url
    assert _redacted_url(url).endswith("/…/…")


@pytest.mark.parametrize("url, logged", [
    ("http://tei:80/embed", "http://tei:80/embed"),
    ("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=K",
     "https://generativelanguage.googleapis.com/…/gemini-2.5-flash:generateContent?…"),
    ("http://qdrant:6333/collections/kb/points/query", "http://qdrant:6333/…/query"),
])
def test_known_endpoint_names_stay_visible(url, logged):
    from tilellm.shared.logging_utils import _redacted_url
    assert _redacted_url(url) == logged


def test_access_log_hides_the_jwt_in_the_path():
    """tilellm's own routes take a JWT in the path (/api/namespace/{ns}/{token}): signed, not
    encrypted, its payload holds the vector store credentials. uvicorn.access logs the path."""
    conf = json.loads(LOG_CONF.read_text())
    for name in ("uvicorn.access", "gunicorn.access"):
        assert "redact_jwt" in conf["loggers"][name]["filters"], name

    from tilellm.shared.logging_utils import RedactJwtFilter
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJhcGlrZXkiOiJTRUNSRVQifQ.c2lnbmF0dXJl"
    log, handler, stream = _capture("uvicorn.access.redact-test", logging.Formatter("%(message)s"))
    log.addFilter(RedactJwtFilter())
    try:
        log.info('%s - "%s %s HTTP/%s" %d', "10.0.0.1:5000", "DELETE", f"/api/namespace/ns1/{jwt}", "1.1", 200)
    finally:
        log.removeHandler(handler)
    line = stream.getvalue()
    assert "eyJ" not in line and 'DELETE /api/namespace/ns1/… HTTP/1.1" 200' in line


def test_taskiq_worker_redacts_httpx_urls():
    """The worker does not load log_conf.json: importing the broker must attach the filter.
    Fresh interpreter: other tests may have configured logging in this process already."""
    import subprocess
    import sys
    code = (
        "import logging, tilellm.modules.task_executor.broker\n"
        "from tilellm.shared.logging_utils import RedactUrlQueryFilter\n"
        "for n in ('httpx', 'httpx2'):\n"
        "    assert any(isinstance(f, RedactUrlQueryFilter) for f in logging.getLogger(n).filters), n\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=LOG_CONF.parent, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
