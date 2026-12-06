"""Converter "remote" — il PDF va al servizio esterno PDF -> markdown (tiledesk-md-service).

Il servizio converte con il motore scelto (``engine``: ``paddle_vl``, ``docling``) e restituisce il
markdown per pagina, che diventa ``page_bodies``. Tabelle e immagini sono già nel markdown: nessun
oggetto separato.

Indirizzo e chiave sono infrastruttura e vengono solo dall'ambiente (``MD_SERVICE_URL``,
``MD_SERVICE_API_KEY``, ``MD_SERVICE_TIMEOUT``): una richiesta utente non può puntare il converter
altrove, quindi qualsiasi chiave di ``converter_options`` diversa da ``engine`` è rifiutata.
Una risposta non valida fa fallire il job: mai un documento indicizzato vuoto.
"""

import logging
import os
from typing import Any, Dict, Optional

import httpx

from tilellm.modules.pdf_ocr.services.converter_registry import ConverterResult, register_converter

logger = logging.getLogger(__name__)

DEFAULT_ENGINE = "paddle_vl"
_ALLOWED_OPTIONS = {"engine", "skip_ocr"}   # skip_ocr lo aggiunge sempre la pipeline: qui è ignorato
_transport: Optional[httpx.AsyncBaseTransport] = None   # seam di test


class RemoteMdConverter:
    async def __call__(self, file_path: str, doc_id: str, attempt: int = 1,
                       options: Optional[Dict[str, Any]] = None) -> ConverterResult:
        opts = options or {}
        unknown = sorted(set(opts) - _ALLOWED_OPTIONS)
        if unknown:
            raise ValueError(f"converter 'remote': opzioni non ammesse {unknown} (solo 'engine'; "
                             "indirizzo e chiave del servizio vengono dall'ambiente)")
        base_url = os.environ.get("MD_SERVICE_URL", "").rstrip("/")
        if not base_url:
            raise ValueError("converter 'remote': MD_SERVICE_URL non configurato")
        engine = opts.get("engine") or DEFAULT_ENGINE
        headers = {}
        if os.environ.get("MD_SERVICE_API_KEY"):
            headers["Authorization"] = f"Bearer {os.environ['MD_SERVICE_API_KEY']}"

        with open(file_path, "rb") as f:
            data = f.read()
        # Un client per documento: niente client in cache legati a un event loop.
        async with httpx.AsyncClient(timeout=float(os.environ.get("MD_SERVICE_TIMEOUT", "3600")),
                                     transport=_transport) as client:
            resp = await client.post(f"{base_url}/v1/convert", headers=headers, data={"engine": engine},
                                     files={"file": (os.path.basename(file_path), data, "application/pdf")})
        if resp.status_code != 200:
            raise RuntimeError(f"md-service ({engine}) HTTP {resp.status_code} per {doc_id}")
        try:
            body = resp.json()
            pages = [(int(p["page_no"]), p["markdown"] or "") for p in body["pages"]]
            num_pages = int(body["num_pages"])
        except (ValueError, KeyError, TypeError) as e:
            raise RuntimeError(f"md-service ({engine}): risposta malformata per {doc_id}") from e
        if num_pages == 0 or [n for n, _ in pages] != list(range(1, num_pages + 1)):
            raise RuntimeError(f"md-service ({engine}): pagine {[n for n, _ in pages]} su {num_pages} per {doc_id}")
        if not any(md.strip() for _, md in pages):
            raise RuntimeError(f"md-service ({engine}): tutte le pagine vuote per {doc_id}")

        logger.info(f"[remote] {doc_id}: {num_pages} pagine da md-service ({engine}, "
                    f"{body.get('engine_version')}, {body.get('seconds')}s)")
        return ConverterResult(page_bodies=pages, num_pages=num_pages, extraction_quality="full")


register_converter("remote", RemoteMdConverter())
