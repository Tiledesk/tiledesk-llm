import contextvars
import copy
import logging
import re
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)

# Ids of the request being served, written on every log line by the formatters below, so the
# lines of parallel requests can be told apart: p=project, c=conversation, a=agent (bot).
# ponytail: asyncio tasks and asyncio.to_thread copy it; run_in_executor and TaskIQ workers
# don't, so code that hops there logs "-" unless it sets the context again.
_request_ctx = contextvars.ContextVar("tilellm_request_ctx", default="-")


def _safe(value, limit: int) -> str:
    """A value from the request payload, made safe for one log line: control characters
    (newline, CR, ESC) would forge lines attributed to another tenant; cut to `limit`."""
    return "".join(c if c.isprintable() else "?" for c in str(value))[:limit]


def set_request_context(id_project=None, request_id=None, agent_id=None) -> None:
    ids = (_safe(v, 64) if v else "-" for v in (id_project, request_id, agent_id))
    _request_ctx.set("p={} c={} a={}".format(*ids))


def start_request_log(endpoint: str, request, ids_in_message: bool = False) -> None:
    """First line of a request: sets the log context from the request's analytics ids
    (id_project, request_id, agent_id) and logs where the conversation is.
    ids_in_message: for processes whose log format has no %(ctx)s (the TaskIQ worker)."""
    set_request_context(getattr(request, "id_project", None), getattr(request, "request_id", None),
                        getattr(request, "agent_id", None))
    model = getattr(request, "model", None)
    fields = {
        "ids": f"[{_request_ctx.get()}]" if ids_in_message else None,
        "turn": len(getattr(request, "chat_history_dict", None) or {}),
        "namespace": getattr(request, "namespace", None),
        "model": getattr(model, "name", model),
        "tags": getattr(request, "tags", None),
    }
    logger.info("start %s %s", endpoint,
                " ".join(f"{k}={_safe(v, 200)}" for k, v in fields.items() if v not in (None, [])))


# Last path segments shown in the outgoing-call log: endpoint names of the APIs tilellm calls.
# Any other last segment may be a secret (Slack/Discord webhooks end with one) and is hidden.
_ENDPOINT_NAMES = {
    "responses", "completions", "chat", "messages", "embeddings", "embed", "embed_sparse", "rerank",
    "generate", "generatecontent", "streamgeneratecontent", "predict", "mcp", "sse", "query", "search",
    "upsert", "fetch", "delete", "points", "health", "info", "tokenize", "models",
}


def _redacted_url(arg):
    """scheme://host[:port]/…/<last path segment>, query as "?…". The last segment is shown only
    when it is a known endpoint name (/responses, /embed, /mcp, …:generateContent): tokens sit in
    the query, in user:pw@, in the middle of the path (/t/<token>/mcp) or at its end (webhooks)."""
    text = str(arg)
    if not text.startswith(("http://", "https://")):
        return arg
    try:
        parts = urlsplit(text)
        host = parts.hostname + (f":{parts.port}" if parts.port else "")
    except (TypeError, ValueError):  # no host or a bad port: never break the log line
        return "<url>"
    segments = [s for s in parts.path.split("/") if s]
    path = ""
    if segments:
        last = segments[-1]
        if last.rsplit(":", 1)[-1].lower() not in _ENDPOINT_NAMES:
            last = "…"
        path = ("/…/" if len(segments) > 1 else "/") + last
    return urlunsplit((parts.scheme, host, path, "…" if parts.query else "", ""))


class RedactUrlQueryFilter(logging.Filter):
    """httpx logs every outgoing request with its full URL, which may hold secrets (a webhook
    ?token=, an MCP server URL with a token in the path). See _redacted_url."""

    def filter(self, record):
        if isinstance(record.args, tuple):
            record.args = tuple(_redacted_url(a) for a in record.args)
        return True


def redact_http_library_loggers() -> None:
    """For processes that do not load log_conf.json (the TaskIQ worker)."""
    for name in ("httpx", "httpx2"):
        lib_logger = logging.getLogger(name)
        if not any(isinstance(f, RedactUrlQueryFilter) for f in lib_logger.filters):
            lib_logger.addFilter(RedactUrlQueryFilter())


# A JWT (header.payload.signature, the first two base64url JSON starting with "eyJ").
_JWT = re.compile(r"eyJ[\w-]*\.[\w-]*\.?[\w-]*")


class RedactJwtFilter(logging.Filter):
    """uvicorn/gunicorn access log: tilellm's own routes take a JWT in the path
    (/api/namespace/{ns}/{token}); it is signed, not encrypted, and its payload holds the vector
    store credentials. ponytail: a log filter; the real fix is the token out of the path (an API change)."""

    def filter(self, record):
        if isinstance(record.args, tuple):
            record.args = tuple(_JWT.sub("…", a) if isinstance(a, str) else a for a in record.args)
        return True


class ContextFormatter(logging.Formatter):
    """Adds %(ctx)s (the request ids) to any record, whichever logger made it (httpx, uvicorn...)."""

    def format(self, record):
        record.ctx = _request_ctx.get()
        return super().format(record)


class TruncateFilter(logging.Filter):
    def __init__(self, max_length=2000):
        super().__init__()
        self.max_length = max_length

    def filter(self, record):
        # Invece di modificare il record originale,
        # creiamo una versione troncata del messaggio solo se serve
        msg = str(record.msg)
        if len(msg) > self.max_length:
            # Trucco: salviamo il messaggio originale
            original_msg = record.msg
            # Modifichiamo il record
            record.msg = msg[:self.max_length] + "... [TRUNCATED]"

            # Nota: poiché Python processa gli handler in sequenza,
            # questo potrebbe ancora influenzare altri handler se non stiamo attenti.
            # La soluzione definitiva è usare un Formatter personalizzato o
            # resettare il messaggio dopo l'emissione, ma c'è un modo più semplice...
        return True


class TruncatingFormatter(ContextFormatter):
    def __init__(self, fmt=None, datefmt=None, style='%', max_length=2000):
        super().__init__(fmt, datefmt, style)
        self.max_length = max_length

    def format(self, record):
        # Facciamo una copia leggera del record per non rovinare l'originale
        record_copy = copy.copy(record)
        msg = str(record_copy.msg)
        if len(msg) > self.max_length:
            record_copy.msg = msg[:self.max_length] + "... [TRUNCATED]"
        return super().format(record_copy)