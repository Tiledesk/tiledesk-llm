"""Converter "remote": il PDF va al servizio esterno PDF -> markdown (MD_SERVICE_URL) e torna per pagina.

Contratto:
- page_bodies nell'ordine delle pagine, nessuna immagine/tabella separata;
- l'indirizzo e la chiave vengono SOLO dall'ambiente: un URL nelle converter_options è rifiutato;
- ogni risposta non valida (non-2xx, pagine mancanti o vuote) fa fallire il job, mai un documento vuoto.
"""

import httpx
import pytest

from tilellm.modules.pdf_ocr.services import remote_md_converter as mod
from tilellm.modules.pdf_ocr.services.converter_registry import ConverterResult, get_converter


@pytest.fixture
def pdf_file(tmp_path):
    p = tmp_path / "doc.pdf"
    p.write_bytes(b"%PDF-1.7 finto")
    return str(p)


@pytest.fixture
def service(monkeypatch):
    """Servizio finto: registra la richiesta e risponde con `reply` (status, json)."""
    state = {"reply": (200, {"engine": "paddle_vl", "engine_version": "v", "num_pages": 2, "seconds": 1.0,
                             "pages": [{"page_no": 1, "markdown": "# Uno"}, {"page_no": 2, "markdown": "Due"}]})}

    def handler(request: httpx.Request) -> httpx.Response:
        state["request"] = request
        status, body = state["reply"]
        return httpx.Response(status, json=body)

    monkeypatch.setenv("MD_SERVICE_URL", "http://md-service:8090")
    monkeypatch.setenv("MD_SERVICE_API_KEY", "chiave-servizio")
    monkeypatch.setattr(mod, "_transport", httpx.MockTransport(handler))
    return state


@pytest.mark.asyncio
async def test_returns_page_bodies_in_order(service, pdf_file):
    result = await mod.RemoteMdConverter()(pdf_file, "doc1", options={"engine": "paddle_vl"})
    assert isinstance(result, ConverterResult)
    assert result.page_bodies == [(1, "# Uno"), (2, "Due")]
    assert result.num_pages == 2 and result.images == [] and result.tables == []
    req = service["request"]
    assert str(req.url) == "http://md-service:8090/v1/convert"
    assert req.headers["authorization"] == "Bearer chiave-servizio"
    assert b"%PDF-1.7 finto" in req.content and b"paddle_vl" in req.content


@pytest.mark.asyncio
async def test_engine_defaults_to_paddle_vl(service, pdf_file):
    await mod.RemoteMdConverter()(pdf_file, "doc1", options=None)
    assert b'name="engine"\r\n\r\npaddle_vl' in service["request"].content


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["endpoint_url", "url", "md_service_url", "api_key"])
async def test_endpoint_or_key_from_request_is_rejected(service, pdf_file, key):
    """L'indirizzo del servizio è infrastruttura: una richiesta utente non può puntarlo altrove."""
    with pytest.raises(ValueError):
        await mod.RemoteMdConverter()(pdf_file, "doc1", options={"engine": "docling", key: "http://altro"})
    assert "request" not in service


@pytest.mark.asyncio
async def test_missing_service_url_fails_fast(service, pdf_file, monkeypatch):
    monkeypatch.delenv("MD_SERVICE_URL")
    with pytest.raises(ValueError, match="MD_SERVICE_URL"):
        await mod.RemoteMdConverter()(pdf_file, "doc1", options={})


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    (502, {"detail": "conversione fallita"}),
    (200, {"num_pages": 2, "pages": [{"page_no": 1, "markdown": "# Uno"}]}),   # pagina mancante
    (200, {"num_pages": 0, "pages": []}),                                       # documento vuoto
    (200, {"inatteso": True}),                                                  # corpo malformato
    (200, {"num_pages": 2, "pages": [{"page_no": 1, "markdown": ""},           # tutte vuote
                                     {"page_no": 2, "markdown": None}]}),
    (200, {"num_pages": 2, "pages": [{"page_no": 1, "markdown": "a"},          # numerazione rotta
                                     {"page_no": 1, "markdown": "b"}]}),
    (200, {"num_pages": 2, "pages": [{"page_no": 0, "markdown": "a"},          # numerata da 0
                                     {"page_no": 1, "markdown": "b"}]}),
])
async def test_invalid_answer_fails_the_job(service, pdf_file, reply):
    service["reply"] = reply
    with pytest.raises(RuntimeError):
        await mod.RemoteMdConverter()(pdf_file, "doc1", options={})


def test_registered_as_remote():
    assert isinstance(get_converter("remote"), mod.RemoteMdConverter)
