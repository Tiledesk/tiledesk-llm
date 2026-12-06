"""Backend PDF a licenza permissiva (pypdfium2, pypdf, pdfplumber) al posto di PyMuPDF (AGPL).

Test di caratterizzazione su PDF veri generati con reportlab: classificazione, profilo, split,
estrazione nativa di testo e tabelle, testo per /api/convert, rasterizzazione per LightOnOCR.
Più una guardia: nessun modulo di tilellm deve importare PyMuPDF.
"""

import io
import re
from pathlib import Path

import pytest
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

import tilellm


def _pdf(path: Path, pages) -> str:
    """pages: lista di funzioni (canvas) -> una pagina ciascuna."""
    c = canvas.Canvas(str(path), pagesize=A4)
    for draw in pages:
        draw(c)
        c.showPage()
    c.save()
    return str(path)


def _text_page(text: str, lines: int = 3):
    def draw(c):
        for i in range(lines):
            c.drawString(60, 780 - 16 * i, f"{text} riga {i + 1}: cemento osseo radiopaco lotto 7")
    return draw


def _scan_page(c):
    img = Image.new("RGB", (800, 1100), "white")
    for y in range(100, 1000, 40):           # "inchiostro" raster, nessun testo selezionabile
        for x in range(80, 700):
            img.putpixel((x, y), (0, 0, 0))
    c.drawImage(ImageReader(img), 0, 0, width=A4[0], height=A4[1])


def _table_page(c):
    c.drawString(60, 800, "Tabella prodotti")
    x0, y0, cw, rh = 60, 760, 150, 24
    rows = [["Codice", "Descrizione", "Prezzo"], ["AB-101", "Cemento 40 g", "120,50"],
            ["AB-102", "Cemento 80 g", "210,00"]]
    for r, row in enumerate(rows):
        for col, val in enumerate(row):
            c.drawString(x0 + col * cw + 6, y0 - r * rh - 16, val)
    for r in range(len(rows) + 1):
        c.line(x0, y0 - r * rh, x0 + 3 * cw, y0 - r * rh)
    for col in range(4):
        c.line(x0 + col * cw, y0, x0 + col * cw, y0 - len(rows) * rh)


@pytest.fixture
def mixed_pdf(tmp_path):
    return _pdf(tmp_path / "mixed.pdf", [_text_page("Pagina uno", 5), _scan_page, _text_page("Pagina tre", 5)])


@pytest.fixture
def table_pdf(tmp_path):
    return _pdf(tmp_path / "table.pdf", [_table_page])


def test_classifier_detects_scanned_page(mixed_pdf):
    from tilellm.modules.pdf_ocr.services.pdf_classifier import classify_pdf

    r = classify_pdf(mixed_pdf)
    assert r["doc_type"] == "mixed" and r["total_pages"] == 3
    assert [p["is_native"] for p in r["pages"]] == [True, False, True]
    assert r["pages"][0]["char_count"] > 100 and r["pages"][1]["char_count"] == 0
    assert r["scan_ratio"] == pytest.approx(1 / 3)


def test_profiler_counts_pages_and_words(mixed_pdf):
    from tilellm.modules.pdf_ocr.services.pdf_profiler import profile_pdf

    p = profile_pdf(mixed_pdf)
    assert p.error == "" and p.num_pages == 3
    assert p.max_words_per_page == 5 * 9        # 9 parole per riga, 5 righe


def test_segmenter_keeps_page_order(tmp_path):
    from pypdf import PdfReader

    from tilellm.modules.pdf_ocr.services.pdf_segmenter import cleanup_segments, split_pdf

    src = _pdf(tmp_path / "five.pdf", [_text_page(f"Pagina {i}") for i in range(1, 6)])
    segs = split_pdf(src, pages_per_segment=2)
    try:
        assert [(s.start_page, s.end_page) for s in segs] == [(0, 1), (2, 3), (4, 4)]
        first_lines = [p.extract_text().splitlines()[0] for s in segs for p in PdfReader(s.path).pages]
        assert [line.split(" riga")[0] for line in first_lines] == [f"Pagina {i}" for i in range(1, 6)]
    finally:
        cleanup_segments(segs)


@pytest.mark.asyncio
async def test_native_processor_extracts_text_and_table(table_pdf):
    from tilellm.modules.pdf_ocr.services.pdf_native_processor import process_pdf_native

    out = await process_pdf_native(table_pdf, "doc1")
    assert out["metadata"] == {"doc_id": "doc1", "num_pages": 1}
    texts = " ".join(e["text"] for e in out["text_elements"])
    assert "Tabella prodotti" in texts
    assert all(e["page"] == 0 and len(e["bbox"]) == 4 and e["type"] == "text" for e in out["text_elements"])
    assert len(out["tables"]) == 1
    t = out["tables"][0]
    assert t["id"] == "doc1_table_0_0" and t["page"] == 0 and len(t["bbox"]) == 4
    assert list(t["data"].columns) == ["Codice", "Descrizione", "Prezzo"]
    assert t["data"].values.tolist() == [["AB-101", "Cemento 40 g", "120,50"], ["AB-102", "Cemento 80 g", "210,00"]]
    # bbox in coordinate dall'alto (come prima): la tabella sta sotto il titolo
    title = next(e for e in out["text_elements"] if "Tabella prodotti" in e["text"])
    assert t["bbox"][1] > title["bbox"][1]


def test_conversion_text_extraction(mixed_pdf):
    from tilellm.modules.conversion.services.conversion_service import _process_pdf_to_text_core

    text = _process_pdf_to_text_core("mixed.pdf", Path(mixed_pdf).read_bytes())
    assert "Pagina uno riga 1" in text and "Pagina tre riga 5" in text
    assert "\r" not in text


def test_lighton_rasterizes_every_page_to_png(mixed_pdf):
    from tilellm.modules.pdf_ocr.services.lighton_converter import LightOnOCRConverter

    pngs = LightOnOCRConverter._rasterize_pages(mixed_pdf, dpi=72)
    assert len(pngs) == 3
    sizes = [Image.open(io.BytesIO(b)).size for b in pngs]
    assert all(b.startswith(b"\x89PNG") for b in pngs)
    assert sizes[0] == (595, 842) or sizes[0] == (596, 842)   # A4 a 72 dpi


def test_no_module_imports_pymupdf():
    """PyMuPDF e MinerU sono AGPL-3.0, tilellm è MIT: non devono tornare tra gli import."""
    pattern = re.compile(r"^\s*(import|from)\s+(pymupdf|fitz|pymupdf4llm|mineru)\b", re.M)
    offenders = [str(p) for p in Path(tilellm.__file__).parent.rglob("*.py") if pattern.search(p.read_text())]
    assert offenders == []


_RACE = r'''
import sys, threading
from reportlab.pdfgen import canvas
from tilellm.shared.pdf_text import page_texts
from tilellm.modules.pdf_ocr.services.lighton_converter import LightOnOCRConverter
p = sys.argv[1]
c = canvas.Canvas(p)
for i in range(40):
    for y in range(40):
        c.drawString(30, 800 - y * 18, f"riga {y} pagina {i} testo di prova " * 2)
    c.showPage()
c.save()
ref = page_texts(p)
bad = []
def work(k):
    for _ in range(10):
        if k % 2:
            LightOnOCRConverter._rasterize_pages(p, dpi=30)
        elif page_texts(p) != ref:
            bad.append(k)
threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
[t.start() for t in threads]; [t.join() for t in threads]
print("mismatch", len(bad)); sys.exit(1 if bad else 0)
'''


def test_pdfium_is_safe_under_concurrent_threads(tmp_path):
    """PDFium non è thread-safe e pypdfium2 rilascia il GIL: senza lock crash o testo sbagliato."""
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-c", _RACE, str(tmp_path / "race.pdf")], capture_output=True,
                       text=True, timeout=300, cwd=str(Path(tilellm.__file__).parent.parent))
    assert r.returncode == 0, (r.returncode, r.stdout[-300:], r.stderr[-500:])


@pytest.mark.asyncio
async def test_native_processor_keeps_columns_apart(tmp_path):
    """Due colonne alla stessa altezza: i blocchi non devono mescolarle (era così con PyMuPDF)."""
    from tilellm.modules.pdf_ocr.services.pdf_native_processor import process_pdf_native

    def two_columns(c):
        for i in range(6):
            c.drawString(60, 780 - 14 * i, f"SINISTRA riga {i} testo")
        for i in range(6):
            c.drawString(320, 780 - 14 * i, f"DESTRA riga {i} testo")

    out = await process_pdf_native(_pdf(tmp_path / "cols.pdf", [two_columns]), "doc1")
    texts = [e["text"] for e in out["text_elements"]]
    assert not any("SINISTRA" in t and "DESTRA" in t for t in texts), texts
    left = next(t for t in texts if "SINISTRA riga 0" in t)
    assert "SINISTRA riga 5" in left
