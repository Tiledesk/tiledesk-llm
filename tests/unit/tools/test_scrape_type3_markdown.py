"""scrape_type 3: rendered HTML → markdown with trafilatura (no GPL html2text)."""
import pathlib

from langchain_core.documents import Document

from tilellm.tools.document_tools import TrafilaturaMarkdownTransformer

_ARTICLE = """<html><head><title>T</title></head><body>
<nav><a href="/">Home</a> <a href="/x">Servizi</a></nav>
<article><h1>Bando di gara per forniture</h1>
<p>La stazione appaltante indice una procedura aperta per la fornitura di dispositivi medici
destinati ai presidi ospedalieri del territorio, con aggiudicazione secondo il criterio
dell'offerta economicamente più vantaggiosa.</p>
<p>Le offerte devono pervenire entro il termine indicato nel disciplinare di gara, pena l'esclusione
dalla procedura, corredate della documentazione amministrativa richiesta.</p></article></body></html>"""


def test_article_becomes_markdown_and_keeps_metadata():
    [doc] = TrafilaturaMarkdownTransformer().transform_documents(
        [Document(page_content=_ARTICLE, metadata={"source": "https://example.org/bando"})])
    assert "# Bando di gara per forniture" in doc.page_content
    assert "procedura aperta" in doc.page_content
    assert "<p>" not in doc.page_content
    assert doc.metadata == {"source": "https://example.org/bando"}


def test_page_without_main_content_falls_back_to_all_text():
    # trafilatura.extract returns None here: only scripts and a footer
    html = ("<html><head><script>var tracker = 1</script></head>"
            "<body><footer><p>Lunedì 9-13</p></footer></body></html>")
    [doc] = TrafilaturaMarkdownTransformer().transform_documents([Document(page_content=html, metadata={})])
    assert "Lunedì 9-13" in doc.page_content
    assert "tracker" not in doc.page_content


def test_html2text_is_no_longer_used():
    src = pathlib.Path(__file__).resolve().parents[3] / "tilellm"
    assert [str(p) for p in src.rglob("*.py") if "Html2Text" in p.read_text(encoding="utf-8")] == []
