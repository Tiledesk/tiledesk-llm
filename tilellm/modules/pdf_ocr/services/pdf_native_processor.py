"""
Fast PDF processor for native-digital documents using pdfplumber (MIT).

Extracts text blocks and tables without OCR.  Significantly faster than
Docling for PDFs with selectable text (no 2-4 GB model load, no GPU needed).

Output format matches ProductionDocumentProcessor._process_pdf_docling so
all downstream _index_* functions in logic.py work unchanged:

    {
        "text_elements": [{"id", "text", "page", "bbox", "type"}, ...],
        "tables":        [{"id", "data" (DataFrame), "page", "bbox",
                           "caption", "surrounding_text",
                           "parquet_path", "md_path"}, ...],
        "images":        [],   # not extracted — no PIL data, no captioning
        "formulas":      [],
        "metadata":      {"doc_id": str, "num_pages": int},
    }

Images are intentionally empty: native-digital images embedded in PDFs
are vector/raster art that cannot be captioned without a multimodal model
call on extracted pixel data.  If image indexing is needed, use
strategy='quality' (Docling pipeline).
"""

import asyncio
import logging
from typing import Any, Dict, List, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


async def process_pdf_native(file_path: str, doc_id: str) -> Dict[str, Any]:
    """
    Async entry point — runs the blocking extraction in a thread.
    """
    return await asyncio.to_thread(_extract_native, file_path, doc_id)


def _blocks(lines: List[Dict]) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    """Righe consecutive vicine -> un blocco (paragrafo), come i blocchi testo di PyMuPDF.

    ponytail: nuovo blocco quando lo spazio verticale supera metà altezza riga; colonne affiancate
    restano blocchi separati solo se le righe non si sovrappongono in orizzontale.
    """
    blocks: List[Tuple[List[str], List[float]]] = []
    for ln in lines:
        text = (ln.get("text") or "").strip()
        if not text:
            continue
        box = [ln["x0"], ln["top"], ln["x1"], ln["bottom"]]
        if blocks:
            parts, b = blocks[-1]
            height = max(box[3] - box[1], 1.0)
            overlaps = box[0] < b[2] and box[2] > b[0]
            if overlaps and 0 <= box[1] - b[3] <= height * 0.5:
                parts.append(text)
                b[:] = [min(b[0], box[0]), b[1], max(b[2], box[2]), box[3]]
                continue
        blocks.append(([text], box))
    return [(" ".join(parts), tuple(b)) for parts, b in blocks]


def _extract_native(file_path: str, doc_id: str) -> Dict[str, Any]:
    import pdfplumber

    text_elements: List[Dict] = []
    tables: List[Dict] = []

    with pdfplumber.open(file_path) as pdf:
        num_pages = len(pdf.pages)
        for page_no, page in enumerate(pdf.pages):
            # ---- Text blocks ---------------------------------------------------
            try:
                # use_text_flow: righe nell'ordine del content stream, così due colonne alla stessa
                # altezza non diventano una riga sola (pdfplumber unisce per coordinata y).
                lines = page.extract_text_lines(return_chars=False, use_text_flow=True)
            except Exception as exc:
                logger.warning("[pdf_native] text extraction failed on page %d: %s", page_no, exc)
                lines = []
            for block_idx, (text, bbox) in enumerate(_blocks(lines)):
                text_elements.append({
                    "id": f"{doc_id}_text_{page_no}_{block_idx}",
                    "text": text,
                    "page": page_no,
                    "bbox": bbox,
                    "type": "text",
                })

            # ---- Tables (stesso algoritmo da cui deriva find_tables di PyMuPDF) ---
            try:
                for tbl_idx, tbl in enumerate(page.find_tables()):
                    data = tbl.extract()
                    if not data:
                        continue
                    # First row → header; remaining → body
                    header = [
                        str(c) if c else f"col_{i}"
                        for i, c in enumerate(data[0])
                    ]
                    rows = data[1:] if len(data) > 1 else []
                    df = pd.DataFrame(rows, columns=header)
                    tables.append({
                        "id": f"{doc_id}_table_{page_no}_{tbl_idx}",
                        "data": df,
                        "page": page_no,
                        "bbox": tuple(tbl.bbox) if tbl.bbox else None,
                        "caption": None,
                        "surrounding_text": "",
                        "parquet_path": "",
                        "md_path": "",
                    })
            except Exception as exc:
                logger.warning(
                    "[pdf_native] table extraction failed on page %d: %s", page_no, exc
                )
            page.flush_cache()   # libera gli oggetti della pagina: RAM costante sui PDF lunghi

    logger.info(
        "[pdf_native] doc_id=%s: %d pages, %d text blocks, %d tables",
        doc_id, num_pages, len(text_elements), len(tables),
    )

    return {
        "text_elements": text_elements,
        "tables": tables,
        "images": [],
        "formulas": [],
        "metadata": {
            "doc_id": doc_id,
            "num_pages": num_pages,
        },
    }
