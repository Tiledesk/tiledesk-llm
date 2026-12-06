import io
import os
import re
import time

import logging

from typing import List, Optional, Sequence, Any
from urllib.parse import urlparse

import lxml.html
import requests
from bs4 import BeautifulSoup, Comment

from langchain_community.document_loaders import (
    UnstructuredURLLoader,
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader
)

from langchain_community.document_transformers import BeautifulSoupTransformer
from langchain_community.document_transformers.beautiful_soup_transformer import get_navigable_strings
from langchain_core.documents import Document
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
from tilellm.shared.outbound_url import guard_page, outbound_requests_get, validate_outbound_url
from tilellm.shared.untrusted_content import strip_invisible_documents
from tilellm.tools.unreachable_hosts import (
    UnreachableHostError,
    check_host_reachable,
    clear_unreachable,
    is_unreachable_host_error,
    record_unreachable,
)

logger = logging.getLogger(__name__)


def _normalize_date_str(val: str) -> str:
    """Convert DD/MM/YYYY to ISO YYYY-MM-DD; return unchanged for other formats."""
    if isinstance(val, str) and re.match(r'^\d{2}/\d{2}/\d{4}$', val):
        d, m, y = val.split('/')
        return f"{y}-{m}-{d}"
    return val


def _apply_additional_metadata(base: dict, additional) -> dict:
    """Merge additional_metadata dict into base, normalizing the 'date' key if present.

    Shared by every ingestion path that accepts ItemSingle.additional_metadata
    (pdf_ocr, ingestion v2 canonical) — one normalization rule, not one per caller.
    None values are dropped, not stored: Pinecone rejects a literal null in
    metadata ("Metadata value must be a string, number, boolean or list of
    strings, got 'null'") and None here only ever means "not extracted".
    """
    if not additional:
        return base
    for k, v in additional.items():
        if v is None:
            continue
        if k == 'date' and isinstance(v, str):
            v = _normalize_date_str(v)
        base[k] = v
    return base


def require_remote_url(source: str) -> str:
    """`source`/`file_content` arrive in the request: anything that is not an
    http(s) URL would be opened from the container filesystem by the loaders
    (or by the browser, for `file://`) and its content indexed."""
    return validate_outbound_url(source)


def chunk_source(item_type, item_source, metadata: dict):
    """`source` cited by a chunk: a crawled page keeps its own URL; any other
    type is cited by the request source (file loaders put a temp path there)."""
    if item_type == "crawl" and metadata.get("source"):
        return metadata["source"]
    return item_source


def _extract_file_name(source: str) -> str:
    """Extract a clean file name from a URL or local path.

    Handles presigned MinIO/S3 URLs, plain HTTP URLs, and local file paths.
    Returns the basename of the path component, without query strings.
    Falls back to the full source string if parsing fails.
    """
    if not source:
        return ""
    try:
        parsed = urlparse(source)
        if parsed.scheme in ("http", "https", "s3", "minio"):
            # Strip query string and fragment, take basename of path
            name = os.path.basename(parsed.path.rstrip("/"))
            return name if name else source
        # Local path or unknown scheme
        return os.path.basename(source) or source
    except Exception:
        return source


def _extract_html_title(html: str) -> str:
    """Return the text of the first <title> tag in raw HTML, stripped of whitespace.

    Returns an empty string when the tag is absent, empty, or parsing fails.
    BeautifulSoup is already available in this module.
    """
    try:
        soup = BeautifulSoup(html, "html.parser")
        tag = soup.find("title")
        if tag:
            return tag.get_text(separator=" ", strip=True)
    except Exception:
        pass
    return ""


def _extract_html_tables(html: str, source_url: str) -> List[Document]:
    """Extract ``<table>`` elements from raw HTML and convert to markdown Documents.

    Each table becomes a separate Document with:

    * ``page_content`` — markdown representation of the table
    * ``metadata.element_type`` = ``"table"``
    * ``metadata.col_names`` — comma-separated column headers
    * ``metadata.source`` — the originating URL
    * ``metadata.table_index`` — 0-based position within the page

    Tables with no data rows are skipped.
    Returns an empty list when pandas is not available or no valid tables are found.
    """
    try:
        import pandas as pd
    except ImportError:
        logger.debug("pandas not available — skipping HTML table extraction")
        return []

    soup = BeautifulSoup(html, "html.parser")
    table_tags = soup.find_all("table")
    if not table_tags:
        return []

    table_docs: List[Document] = []
    for table_idx, table_tag in enumerate(table_tags):
        table_html = str(table_tag)
        try:
            # StringIO: pandas >= 3 treats a literal string as a file path
            # (FileNotFoundError, silently swallowed here → no tables at all).
            dfs = pd.read_html(io.StringIO(table_html))
        except Exception as e:
            logger.warning("HTML table %d of %s not parsed: %s", table_idx, source_url, e)
            continue
        if not dfs:
            continue
        df = dfs[0]
        if len(df) < 1:
            continue
        # Sanitize auto-generated "Unnamed: N" column labels
        df.columns = [
            str(c).split("Unnamed:")[0].strip() or f"col_{i}"
            for i, c in enumerate(df.columns)
        ]
        col_names = ", ".join(str(c) for c in df.columns if c)
        try:
            md = df.to_markdown(index=False)
            if not md:
                raise ValueError("to_markdown returned None")
        except Exception:
            # tabulate not installed or conversion failed — build pipe-delimited markdown manually
            cols = list(df.columns)
            header = "| " + " | ".join(str(c) for c in cols) + " |"
            sep = "|" + "|".join([" --- "] * len(cols)) + "|"
            rows = [
                "| " + " | ".join(str(df.iloc[r, c]) for c in range(len(cols))) + " |"
                for r in range(len(df))
            ]
            md = "\n".join([header, sep] + rows)

        if not md or len(md.strip()) < 10:
            continue

        meta = {
            "source": source_url,
            "element_type": "table",
            "type": "url",
            "col_names": col_names,
            "table_index": table_idx,
        }
        table_docs.append(Document(page_content=md.strip(), metadata=meta))

    if table_docs:
        logger.info("Extracted %d HTML table(s) from %s", len(table_docs), source_url)
    return table_docs


async def _handle_trafilatura_scrape(url: str, headers: Optional[dict] = None) -> list[Document]:
    """Extract main content from a URL using Trafilatura.

    Trafilatura strips navigation, ads, JS artifacts and returns clean text.
    If custom headers are provided (e.g. Authorization: Bearer token), the HTTP
    request is made via httpx so the headers are forwarded; otherwise the built-in
    trafilatura.fetch_url() is used.
    Returns an empty list when content is too short or extraction fails.
    HTML tables are extracted separately and appended as additional Documents with
    ``element_type=table`` and ``col_names`` metadata.
    """
    import asyncio
    try:
        import trafilatura
    except ImportError:
        raise ImportError(
            "trafilatura is not installed. Add it to your dependencies: pip install trafilatura"
        )

    loop = asyncio.get_event_loop()

    if headers:
        try:
            resp = await loop.run_in_executor(
                None,
                lambda: outbound_requests_get(url, headers=headers, timeout=(10, 30), allow_redirects=True)
            )
            clear_unreachable(url)  # the host answered, whatever the status
            resp.raise_for_status()
            downloaded = resp.text
        except Exception as http_err:
            if is_unreachable_host_error(http_err):
                raise  # recorded once, by get_content_by_url
            logger.warning(f"requests fetch failed for {url}: {http_err}")
            return []
    else:
        downloaded = await loop.run_in_executor(None, trafilatura.fetch_url, url)

    if not downloaded:
        return []
    return _trafilatura_documents(downloaded, url)


_CONSENT = re.compile(
    r"cookie|consent|gdpr|\bcmp\b|iubenda|onetrust|cookiebot|cookieyes|didomi|usercentrics|klaro|tarteaucitron"
    r"|\bcc(_|--?)",  # cookieconsent libraries: vanilla (cc--main, cc_div) and Osano (cc-window)
    re.I,
)


def _strip_consent(html: str) -> str:
    """Remove cookie-consent banners (same on every page of a site): their text or
    their cookie table would otherwise be indexed as the page.

    ponytail: matched on id/class names; a banner with neutral names stays.
    """
    try:
        tree = lxml.html.fromstring(html)
    except (ValueError, lxml.etree.ParserError):
        return html
    page_text = len(tree.text_content())
    removed = False
    for el in tree.xpath("//*[@id or @class]"):
        if el.tag in ("html", "body", "main", "article") or el.getparent() is None:
            continue
        if not _CONSENT.search(f"{el.get('id', '')} {el.get('class', '')}"):
            continue
        if len(el.text_content()) * 2 > page_text:
            continue  # a wrapper of the page (e.g. class="cookie-consent-open"), not a banner
        el.drop_tree()
        removed = True
    return lxml.html.tostring(tree, encoding="unicode") if removed else html


class TrafilaturaMarkdownTransformer:
    """scrape_type 3: rendered HTML → markdown of the main content (trafilatura).

    Pages where trafilatura finds no main content fall back to all the page text.
    """

    def transform_documents(self, documents: List[Document], **_: Any) -> List[Document]:
        import trafilatura

        out = []
        for doc in documents:
            text = trafilatura.extract(
                doc.page_content, output_format="markdown", favor_recall=True,
                include_tables=True, include_links=False, include_images=False,
            ) or trafilatura.html2txt(doc.page_content, clean=False)
            out.append(Document(page_content=text, metadata=doc.metadata))
        return out


def _trafilatura_documents(downloaded: str, url: str) -> list[Document]:
    """Main text (+ tables, + page title as file_name) of an HTML page already
    downloaded; empty list when the main text is too short."""
    import trafilatura

    downloaded = _strip_consent(downloaded)

    extract_kwargs = dict(
        include_tables=True,
        include_images=False,
        include_links=False,
        output_format="txt",
    )
    text = trafilatura.extract(downloaded, favor_precision=True, **extract_kwargs)
    # favor_precision drops tiny main content on chrome-heavy pages (e.g. PA
    # portals where only the cookie banner survives): retry without it and
    # keep the longer extraction.
    if not text or len(text.strip()) < 500:
        fallback = trafilatura.extract(downloaded, **extract_kwargs)
        if fallback and len(fallback.strip()) > len((text or "").strip()):
            text = fallback
    if not text or len(text.strip()) < 100:
        return []

    docs: List[Document] = [Document(page_content=text.strip(), metadata={"source": url})]
    docs.extend(_extract_html_tables(downloaded, url))
    title = _extract_html_title(downloaded)
    if title:
        for doc in docs:
            doc.metadata["file_name"] = title
    return docs


async def get_content_by_url(url: str, scrape_type: int,  **kwargs) -> list[Document]:
    """Fetch `url` (see _get_content_by_url_impl); fails fast on a host that does not
    answer at the connection level, and remembers/clears it (unreachable_hosts)."""
    require_remote_url(url)
    check_host_reachable(url)
    docs = await _get_content_by_url_impl(url, scrape_type, **kwargs)
    clear_unreachable(url)
    return docs


async def _get_content_by_url_impl(url: str, scrape_type: int,  **kwargs) -> list[Document]:
    """
    Get content by url! parse html page and extract content.
    If scrape_type=0 Unstructured analyze the page and extract some useful information about page, like UL, Title etc.
    If scrape_type=1, extract all the content.
    If scape_type=2 is used playwright and BS4 in order to select the html element to extract.
    If scape_type=3 is used AsyncChromiumLoader and the html is transforme@inject_llm_chat_asyncd in text
    If scape_type=4 is used AsyncChromiumLoader and BS4 in order to select the html element to extract
    If scape_type=5 is used playwright and BS4 in order to select the html element to extract and class.
    :param url: str representing url
    :param scrape_type: 0|1|2!3!4
    :return: list[Document]
    """
    urls = [url]
    params_type_4 = kwargs.get("parameters_scrape_type_4")
    browser_headers: Optional[dict] = kwargs.get("browser_headers")
    
    # Default browser headers if not provided
    if not browser_headers:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    # At this point browser_headers is guaranteed to be a dict
    assert isinstance(browser_headers, dict)
    
    # Validate parameters for scrape_type 4
    if scrape_type == 4 and params_type_4 is None:
        raise ValueError("parameters_scrape_type_4 is required for scrape_type=4")
    
    # Validate parameters for scrape_type 2, 5
    if scrape_type in [2, 5] and params_type_4 is None:
        raise ValueError("parameters_scrape_type_4 is required for scrape_type=2 or 5")

    # Check if the URL is a markdown file
    if url.lower().endswith('.md'):
        logger.info(f"Detected .md file, using handle_unstructured_loader for: {url}")
        return await handle_unstructured_loader(
            urls,
            mode="single",
            browser_headers=browser_headers
        )

    try:
        if scrape_type == 0:
            # Try Trafilatura first: fast, no browser, strips JS/ads/nav automatically.
            try:
                docs = await _handle_trafilatura_scrape(url, headers=browser_headers)
                if docs:
                    return clean_documents_metadata(docs)
                logger.warning(
                    f"Trafilatura returned empty content for {url}, "
                    "falling back to UnstructuredURLLoader"
                )
            except ImportError:
                logger.warning("trafilatura not available, falling back to UnstructuredURLLoader")
            except Exception as traf_err:
                if is_unreachable_host_error(traf_err):
                    raise  # dead host: UnstructuredURLLoader would only time out again
                logger.warning(
                    f"Trafilatura failed for {url}: {traf_err}, "
                    "falling back to UnstructuredURLLoader"
                )
            return await handle_unstructured_loader(
                urls,
                mode="elements",
                strategy="fast",
                browser_headers=browser_headers,
            )

        elif scrape_type == 1:
            # Try Trafilatura first for cleaner extraction.
            try:
                docs = await _handle_trafilatura_scrape(url, headers=browser_headers)
                if docs:
                    return clean_documents_metadata(docs)
                logger.warning(
                    f"Trafilatura returned empty content for {url}, "
                    "falling back to UnstructuredURLLoader"
                )
            except ImportError:
                logger.warning("trafilatura not available, falling back to UnstructuredURLLoader")
            except Exception as traf_err:
                if is_unreachable_host_error(traf_err):
                    raise  # dead host: UnstructuredURLLoader would only time out again
                logger.warning(
                    f"Trafilatura failed for {url}: {traf_err}, "
                    "falling back to UnstructuredURLLoader"
                )
            return await handle_unstructured_loader(
                urls,
                mode="single",
                browser_headers=browser_headers,
            )
        elif scrape_type == 2:
            return await handle_playwright_scrape(url, params_type_4, browser_headers = browser_headers)
        elif scrape_type == 5:
            return await handle_playwright_scrape_complex(url, params_type_4, browser_headers = browser_headers)
        elif scrape_type == 3:
            return await handle_chromium_loader(
                urls,
                transformer=TrafilaturaMarkdownTransformer(),
                params=params_type_4,
                browser_headers=browser_headers
            )
        elif scrape_type == 4:
            # params_type_4 is guaranteed to be not None due to earlier validation
            if params_type_4 is None:
                raise ValueError("parameters_scrape_type_4 is required for scrape_type=4")
            assert params_type_4 is not None
            return await handle_chromium_loader(
                urls,
                transformer=BeautifulSoupTransformer(),
                params=params_type_4,
                transform_kwargs={
                    "tags_to_extract": params_type_4.tags_to_extract,
                    "unwanted_tags": params_type_4.unwanted_tags,
                    "unwanted_classnames": params_type_4.unwanted_classnames,
                    "remove_lines": params_type_4.remove_lines,
                    "remove_comments": params_type_4.remove_comments
                }
            )
        else:
            raise ValueError(f"Unsupported scrape_type: {scrape_type}")
    except Exception as ex:
        logger.error(f"Error in the main method get_content_by_url ({scrape_type}): {str(ex)}")
        # If the error is related to a CAPTCHA, Do not proceed with fallback
        if "CAPTCHA" in str(ex) or "blocked" in str(ex) or "too short" in str(ex):
            raise
        if isinstance(ex, UnreachableHostError):
            raise
        if is_unreachable_host_error(ex):
            record_unreachable(url, ex)
            logger.warning(f"unreachable host {urlparse(url).netloc}, skipping fallbacks for {url}")
            raise
        return await robust_fallback(url, params_type_4, browser_headers=browser_headers)


async def handle_unstructured_loader(urls: list, mode: str, strategy: Optional[str] = None, browser_headers: Optional[dict] = None) -> list[Document]:
    """Manages loading with UnstructuredURLLoader"""
    #print(urls)
    if browser_headers is None or browser_headers is dict:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    loader_args = {
        "urls": urls,
        "continue_on_failure": False,
        "headers": browser_headers
    }

    if strategy:
        loader_args["strategy"] = strategy
        loader_args["mode"] = mode
    else:
        loader_args["mode"] = mode
    logger.info(f"loader args for UnstructuredLoader {loader_args}")
    loader = UnstructuredURLLoader(**loader_args)
    try:
        docs = await loader.aload()
        return clean_documents_metadata(docs)
    finally:
        if hasattr(loader, 'aclose'):
            await loader.aclose()
        elif hasattr(loader, 'close'):
            loader.close()

async def handle_playwright_scrape(url: str, params: object, browser_headers: Optional[dict] = None) -> list[Document]:
    """Handles scraping with Playwright"""
    if browser_headers is None:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    docs = await scrape_page(url, params, browser_headers = browser_headers)
    return clean_documents_metadata(docs)

async def handle_playwright_scrape_complex(url: str, params: object, browser_headers: Optional[dict] = None) -> list[Document]:
    """Handles scraping with Playwright"""
    if browser_headers is None:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    docs = await scrape_page_complex(url, params, browser_headers = browser_headers)
    return clean_documents_metadata(docs)


async def handle_chromium_loader(
        urls: list,
        transformer: Optional[Any] = None,
        params: Optional[object] = None,
        transform_kwargs: Optional[dict] = None,
        browser_headers: Optional[dict] = None
) -> list[Document]:
    """Handles scraping with Playwright and optional transformation (replace AsyncChromiumLoader)"""
    if browser_headers is None:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    
    docs = []
    raw_htmls: List[tuple[str, str]] = []  # (html, url) collected before transformation
    for url in urls:
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox"
                ]
            )
            try:
                page = await browser.new_page(
                    extra_http_headers=browser_headers, service_workers="block",
                    java_script_enabled=True
                )
                await guard_page(page)
                await page.goto(url=url, wait_until="load", timeout=60000)
                html = await page.content()
                raw_htmls.append((html, url))
                metadata = {"source": url}
                doc = Document(page_content=html, metadata=metadata)
                docs.append(doc)
            finally:
                await browser.close()

    # Controllo del contenuto minimo
    if not docs or any(len(doc.page_content.strip()) < 20 for doc in docs):
        raise ValueError("Insufficient or empty content")

    if transformer and transform_kwargs:
        docs = transformer.transform_documents(docs, **transform_kwargs)
    elif transformer:
        docs = transformer.transform_documents(docs)

    # Extract structured tables from raw HTML before it was transformed to plain text.
    # This covers scrape_type 3 (TrafilaturaMarkdownTransformer) and scrape_type 4 (BS4Transformer)
    # which would otherwise lose table row/column alignment.
    url_title_map: dict[str, str] = {}
    for html, url in raw_htmls:
        docs.extend(_extract_html_tables(html, url))
        title = _extract_html_title(html)
        if title:
            url_title_map[url] = title

    for doc in docs:
        title = url_title_map.get(doc.metadata.get("source", ""), "")
        if title:
            doc.metadata["file_name"] = title

    return clean_documents_metadata(docs)


async def scrape_page_fallback_selectors(url, browser_headers: Optional[dict] = None):
    """Fallback with more permissive selectors"""
    if browser_headers is None:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True,
                                          args=[
                                              "--disable-blink-features=AutomationControlled",
                                              "--no-sandbox"
                                          ])
        try:
            page = await browser.new_page(extra_http_headers=browser_headers, service_workers="block",
                                          java_script_enabled=True)
            await guard_page(page)

            await page.goto(url=url, wait_until="networkidle", timeout=60000)
            time.sleep(2)  # Tempo ridotto per fallback

            results = await page.content()
        finally:
            await browser.close()

        # Selettori di fallback più permissivi
        fallback_selectors = get_fallback_selectors()

        transformed_content = custom_html_transform(
            results,
            selectors_to_extract=fallback_selectors,
            unwanted_tags=["script", "style", "nav", "header", "footer", "aside"],
            unwanted_classnames=["advertisement", "ads", "sidebar", "popup"],
            remove_lines=True,
            remove_comments=True
        )

        metadata = {"source": url, "scraping_method": "playwright_fallback"}
        doc = Document(page_content=transformed_content, metadata=metadata)
        table_docs = _extract_html_tables(results, url)
        all_docs = [doc] + table_docs
        title = _extract_html_title(results)
        if title:
            for d in all_docs:
                d.metadata["file_name"] = title
        return all_docs

def get_fallback_selectors():
    """Restituisce selettori di fallback più permissivi"""
    return [
        # Contenuto principale
        "main", "article", "[role='main']",
        # Div con classi comuni per contenuto
        "div.content", "div.main", "div.post", "div.article",
        "div.entry-content", "div.post-content", "div.article-content",
        # Sezioni generiche
        "section",
        # Paragrafi e testi
        "p", "h1", "h2", "h3", "h4", "h5", "h6",
        # Lista e elementi di testo
        "ul", "ol", "li", "blockquote",
        # Fallback finale - quasi tutto tranne elementi indesiderati
        "div:not(.sidebar):not(.advertisement):not(.ads):not(.popup)"
    ]

async def robust_fallback(url: str, params: Optional[object] = None, browser_headers: Optional[dict] = None) -> list[Document]:
    """Multi-level Fallback Mechanism"""
    logger.warning(f"Fallback activation for URL: {url}")
    if browser_headers is None:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    assert browser_headers is not None

    try:
        # First fallback: alternative sync method
        logger.info("Fallback attempt 1: async scrape")
        return clean_documents_metadata(await scrape_page_fallback_selectors(url, browser_headers=browser_headers))
    except Exception as e:
        logger.error(f"Fallback 1 fail: {str(e)}")

    try:
        # Second fallback: Playwright
        logger.info("Fallback attempt 2: Playwright")
        return await handle_playwright_scrape(url, params, browser_headers=browser_headers)
    except Exception as e:
        logger.error(f"Fallback 2 fail: {str(e)}")

    try:
        # Third fallback: Playwright (in place of AsyncChromiumLoader)
        logger.info("Fallback attempt 3: reinforced Playwright")
        return await handle_chromium_loader(
            urls=[url],
            transformer=None,
            params=None,
            transform_kwargs=None,
            browser_headers=browser_headers
        )
    except Exception as e:
        logger.error(f"Fallback 3 failed: {str(e)}")

    # Final Fallback: arise exception
    error_msg = f"All fallbacks failed for URL: {url}. Unable to retrieve content."
    logger.error(error_msg)
    raise ValueError(error_msg)


def clean_documents_metadata(docs: Sequence[Document]) -> list[Document]:
    """Clean metadata for all documents"""
    for doc in docs:
        doc.metadata = clean_metadata(doc.metadata)
    return list(docs)

async def scrape_page(url, params_type_4, browser_headers: Optional[dict] = None, time_sleep=2):
    logger.info("Starting scraping...")
    if browser_headers is None:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True,
                                            args=[
                                                "--disable-blink-features=AutomationControlled",
                                                "--no-sandbox"
                                            ]
                                            )
        try:
            page = await browser.new_page(extra_http_headers=browser_headers, service_workers="block",
                                          java_script_enabled=True)
            await guard_page(page)

            try:
                # 1. Initial navigation. 'load' is a good starting point.
                logger.debug("Navigating to page and waiting for 'load' state...")
                await page.goto(url=url, wait_until="load", timeout=60000)

                # 2. DYNAMIC WAIT LOOP (replaces (time.sleep)
                logger.debug("Waiting for DOM to stabilize...")
                previous_html_size = 0
                # Perform the check-up to 5 times (e.g.,5 × 2 seconds = 10 seconds max)
                # to avoid infinite loops on pages that constantly change (e.g., with a timer).
                for _ in range(5):
                    await page.wait_for_timeout(2000)  # Attendi 2 secondi tra un controllo e l'altro

                    current_html_size = len(await page.content())

                    # If the size hasn't changed, the page is stable.
                    if current_html_size == previous_html_size:
                        logger.debug("DOM is stable. Proceeding.")
                        break

                    # Otherwise, update the size and keep checking.
                    previous_html_size = current_html_size
                    logger.debug(f"DOM is still changing... current size: {current_html_size}")
                else:  # This `else` fires only if the `for` loop ends without a `break`
                    logger.warning("DOM did not stabilize after several checks. Proceeding anyway.")

            except PlaywrightTimeoutError:
                logger.warning(f"Timeout reached while loading {url}. Proceeding with captured content.")

            #time.sleep(params_type_4.time_sleep)

            results = await page.content()

            metadata = {"source": url}
            doc = Document(page_content=results, metadata=metadata)

            docs = [doc]

            bs_transformer = BeautifulSoupTransformer()

            text_docs = bs_transformer.transform_documents(
                docs,
                tags_to_extract=params_type_4.tags_to_extract,
                unwanted_tags=params_type_4.unwanted_tags,
                unwanted_classnames=params_type_4.unwanted_classnames,
                remove_lines=params_type_4.remove_lines,
                remove_comments=params_type_4.remove_comments
            )
            table_docs = _extract_html_tables(results, url)
            all_docs = list(text_docs) + table_docs
            title = _extract_html_title(results)
            if title:
                for d in all_docs:
                    d.metadata["file_name"] = title
            return all_docs
        finally:
            await browser.close()





async def scrape_page_complex(url, params_type_4, browser_headers: Optional[dict] = None, time_sleep=2):
    logger.info("Starting scraping...")
    if browser_headers is None:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    import asyncio
    from playwright.async_api import async_playwright
    from playwright_stealth import Stealth, ALL_EVASIONS_DISABLED_KWARGS
    try:
        # **1. Configure Stealth with all evasions enabled**
        stealth = Stealth(
            # Disable problematic evasions if necessary.
            **{**ALL_EVASIONS_DISABLED_KWARGS, "navigator_languages": True}
        )

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-web-security",
                    "--disable-features=IsolateOrigins,site-per-process",
                    "--disable-setuid-sandbox",
                    "--disable-accelerated-2d-canvas",
                    "--disable-gpu",
                    "--disable-software-rasterizer",
                    "--disable-extensions",
                    "--disable-default-apps",
                    "--disable-background-timer-throttling",
                    "--disable-backgrounding-occluded-windows",
                    "--disable-renderer-backgrounding",
                ]
            )
            try:
                # 2 **Context with human‑realistic parameters.**
                context = await browser.new_context(
                    extra_http_headers=browser_headers, service_workers="block",
                    viewport={"width": 1920, "height": 1080},
                    user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
                    locale="it-IT",
                    timezone_id="Europe/Rome",
                    permissions=["geolocation"],  # Simulate real permissions
                )

                # **3. Apply STEALTH to the Contest**
                await stealth.apply_stealth_async(context)

                page = await context.new_page()
                await guard_page(page)

                # **4. Intercept and log the redirect**
                async def check_redirect(route, request):
                    if "captcha-delivery.com" in request.url or "geo.captcha-delivery.com" in request.url:
                        logger.error(f"❌ CAPTCHA DETECTED! Request: {request.url}")
                        # ** Choose a strategy:**
                        await route.abort()  # Block the request
                        # Otherwise continue in order to analyze the response:
                        # await route.continue_()
                    else:
                        # fallback, not continue_: let guard_page's handler check the URL too
                        await route.fallback()

                await page.route("**/*", check_redirect)

                # **5. Log each navigation for debug**
                def log_navigation(frame):
                    logger.info(f"🌐 Navigated to: {frame.url}")
                    if "captcha-delivery.com" in frame.url:
                        logger.error("🚫 redirect to CAPTCHA!")

                page.on("framenavigated", log_navigation)

                # **6. Navigate to the page using a timeout and a waiting strategy.**
                try:
                    await page.goto(
                        url=url,
                        wait_until="domcontentloaded",  # Faster than "networkidle"
                        timeout=30000
                    )
                except Exception as e:
                    #logger.error(f"Navigation error: {e}")
                    raise ValueError(f"Navigation failed for URL: {url}. Error: {e}")

                # **7. Wait for specific elements on the target site.**
                try:
                    # **Replace ** with a real selector from the target page.
                    # Es: await page.wait_for_selector("main, article, .content", timeout=10000)
                    await page.wait_for_selector("body", timeout=5000)  # Fallback generico
                except Exception as e:
                    logger.warning(f"⚠️ Target elements not found: {e}")

                # **8. CORRECT: async Sleep**
                await asyncio.sleep(params_type_4.time_sleep)

                # **9. URL and Content FINAL CHECK**
                current_url = page.url
                if "captcha-delivery.com" in current_url:
                    logger.error("🚫 CAPTCHA page detected, scraping canceled.")
                    raise ValueError("Page blocked by CAPTCHA. Unable to proceed with scraping.")

                # **10. Retrieve the content and close.**
                results = await page.content()
                logger.error(f"Content {results}")
                # **11. Process and validate the content.**
                transformed_content = custom_html_transform(
                    results,
                    selectors_to_extract=params_type_4.tags_to_extract,
                    unwanted_tags=getattr(params_type_4, 'unwanted_tags', []),
                    unwanted_classnames=getattr(params_type_4, 'unwanted_classnames', []),
                    remove_lines=getattr(params_type_4, 'remove_lines', True),
                    remove_comments=getattr(params_type_4, 'remove_comments', True)
                )

                # **12. Double check: is the content valid?**
                if "captcha-delivery.com" in transformed_content or len(transformed_content.strip()) < 50:
                    error_msg = "Content blocked by CAPTCHA or too short (less than 20 characters). Unable to proceed with scraping."
                    logger.error(f"❌ {error_msg}")
                    raise ValueError(error_msg)

                metadata = {"source": url}
                doc = Document(page_content=transformed_content, metadata=metadata)
                print(doc)
                table_docs = _extract_html_tables(results, url)
                all_docs = [doc] + table_docs
                title = _extract_html_title(results)
                if title:
                    for d in all_docs:
                        d.metadata["file_name"] = title
                return all_docs
            finally:
                await browser.close()

    except Exception as e:
        logger.error(f"Playwright scrape failed: {str(e)}")
        raise

async def scrape_page_complex_a(url, params_type_4, browser_headers: Optional[dict] = None, time_sleep=2):
    logger.info("Starting scraping...")
    if browser_headers is None:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True,
                                              args=[
                                                  "--disable-blink-features=AutomationControlled",
                                                  "--no-sandbox",
                                                  "--disable-dev-shm-usage",
                                                  "--disable-web-security",
                                                  "--disable-features=IsolateOrigins,site-per-process",
                                                  "--disable-setuid-sandbox",
                                                  "--disable-accelerated-2d-canvas",
                                                  "--disable-gpu",
                                              ]
                                              )
            page = await browser.new_page(extra_http_headers=browser_headers, service_workers="block",
                                          java_script_enabled=True)
            await guard_page(page)

            page.on("request", handle_request)
            await page.goto(url=url)
            await page.wait_for_load_state()

            time.sleep(params_type_4.time_sleep)

            results = await page.content()
            await browser.close()

            # Processamento personalizzato con BeautifulSoup
            transformed_content = custom_html_transform(
                results,
                selectors_to_extract=params_type_4.tags_to_extract,
                unwanted_tags=getattr(params_type_4, 'unwanted_tags', []),
                unwanted_classnames=getattr(params_type_4, 'unwanted_classnames', []),
                remove_lines=getattr(params_type_4, 'remove_lines', True),
                remove_comments=getattr(params_type_4, 'remove_comments', True)
            )

            metadata = {"source": url}
            doc = Document(page_content=transformed_content, metadata=metadata)
            return [doc]

    except Exception as e:
        logger.error(f"Playwright scrape failed: {str(e)}")
        raise


def custom_html_transform(html_content, selectors_to_extract=None, unwanted_tags=None,
                          unwanted_classnames=None, remove_lines=True, remove_comments=True):
    """
    Transform HTML content using custom CSS selectors

    Args:
        html_content (str): HTML content
        selectors_to_extract (list): list of CSS selectors (es. ["div.class", "p#id", "section"])
        unwanted_tags (list): Tag to remove
        unwanted_classnames (list): Class to remove
        remove_lines (bool): remove blank line
        remove_comments (bool): remove HTML comments
    """
    import re
    if not selectors_to_extract:
        selectors_to_extract = ["*"]  # Seleziona tutto se non specificato

    soup = BeautifulSoup(html_content, 'html.parser')

    # Rimuovi commenti HTML se richiesto
    if remove_comments:
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()

    # Rimuovi tag indesiderati
    if unwanted_tags:
        for tag in unwanted_tags:
            for element in soup.find_all(tag):
                #element.extract()
                element.decompose()

    # Rimuovi elementi con classi indesiderate
    if unwanted_classnames:
        for class_name in unwanted_classnames:
            for element in soup.find_all(class_=class_name):
                element.decompose()

    # Estrai elementi basandosi sui selettori CSS
    # extracted_elements = []

    text_parts: List[str] = []

    # Raccogli tutti gli elementi che corrispondono ai selettori
    elements_to_process = []

    for selector in selectors_to_extract:
        try:
            # Usa select() per selettori CSS (supporta sia tag semplici che complessi)
            elements = soup.select(selector)
            elements_to_process.extend(elements)
        except Exception as e:
            # Se il selettore CSS fallisce, prova come tag semplice (fallback)
            try:
                logger.error(f"Playwright scrape failed: {str(e)}")
                elements = soup.find_all(selector)
                elements_to_process.extend(elements)
            except Exception:
                # Se anche questo fallisce, continua con il prossimo selettore
                logger.error(f"Playwright scrape failed: {str(e)}")
                continue

    # Rimuovi duplicati mantenendo l'ordine di apparizione nel DOM
    seen = set()
    unique_elements = []
    for element in elements_to_process:
        # Usa id dell'oggetto per identificare univocamente l'elemento
        element_id = id(element)
        if element_id not in seen:
            seen.add(element_id)
            unique_elements.append(element)

    # Ordina gli elementi in base alla loro posizione nel DOM
    # per mantenere l'ordine naturale del documento
    def get_element_position(element):
        """Calcola la posizione di un elemento nel DOM"""
        position = 0
        for sibling in element.parent.children if element.parent else []:
            if sibling == element:
                break
            position += 1
        return position

    # Ordina per posizione nel DOM se hanno lo stesso genitore
    # altrimenti mantieni l'ordine di scoperta
    unique_elements.sort(key=lambda x: (
        str(x.parent) if x.parent else "",
        get_element_position(x)
    ))

    # Estrai il testo da tutti gli elementi
    for element in unique_elements:
        # Extract all navigable strings recursively from this element.
        text_parts += get_navigable_strings(
            element, remove_comments=remove_comments
        )

        # To avoid duplicate text, remove all descendants from the soup.
        element.decompose()

    result = " ".join(text_parts)

    # Rimuovi linee vuote se richiesto
    if remove_lines:
        result = re.sub(r'\n\s*\n', '\n', result)
        result = result.strip()

    return result

from tilellm.tools.structured_loaders import StructuredDocxLoader, ExcelLoader, CSVLoader

def load_document(url: str, type_source: str):
    require_remote_url(url)
    return _load_file(url, type_source, url)


def _load_file(path: str, type_source: str, source_url: str):
    """Documents of a file (local path or URL) of a supported type; file_name from source_url."""
    url = path
    if type_source == 'pdf':
        logger.info(f'Loading {url}')
        logger.warning(
            "PyPDFLoader is being used for PDF processing. "
            "For complex PDFs (tables, images, formulas) use the /api/pdf/scrape endpoint with Docling."
        )
        loader = PyPDFLoader(url)
    elif type_source == 'docx':
        logger.info(f'Loading structured docx {url}')
        loader = StructuredDocxLoader(url)
    elif type_source == 'xlsx' or type_source == 'xls':
        logger.info(f'Loading excel {url}')
        loader = ExcelLoader(url)
    elif type_source == 'csv':
        logger.info(f'Loading csv {url}')
        loader = CSVLoader(url)
    elif type_source == 'txt':
        logger.info(f'Loading {url}')
        loader = TextLoader(url)
    elif type_source == 'md':
        logger.info(f'Loading {url}')
        loader = UnstructuredMarkdownLoader(url,
                                            mode="elements",
                                            strategy="hi_res",  # fast O "hi_res" se hai tabelle complesse
                                            chunking_strategy="by_title",  # Raggruppa per gerarchia di titoli
                                            max_characters=1500,
                                            combine_text_under_n_chars=500,  # Evita i chunk minuscoli
                                            multipage_sections=True
                                            )

    else:
        logger.info('Document format is not supported!')
        return None

    data = loader.load()

    # Normalize metadata: ensure file_name and page are always present.
    file_name = _extract_file_name(source_url)
    for doc in data:
        doc.metadata["file_name"] = file_name
        if "page" in doc.metadata:
            # PyPDFLoader returns 0-indexed pages; convert to 1-indexed.
            doc.metadata["page"] = int(doc.metadata["page"]) + 1
        else:
            # Docx2txtLoader / TextLoader / UnstructuredMarkdownLoader / ExcelLoader / CSVLoader:
            # no page tracking — default to 1.
            if "page" not in doc.metadata:
                doc.metadata["page"] = 1

    # Build heading_path for markdown documents.
    # UnstructuredMarkdownLoader mode="elements" marks headings with category='Title'.
    if type_source == 'md':
        heading_stack = []  # list of (depth, text)
        for doc in data:
            cat = doc.metadata.get("category", "")
            if cat == "Title":
                depth = doc.metadata.get("category_depth", 1)
                if not isinstance(depth, int):
                    depth = 1
                title_text = doc.page_content.strip()
                heading_stack = [(l, t) for l, t in heading_stack if l < depth]
                heading_stack.append((depth, title_text))
            doc.metadata["heading_path"] = " > ".join(t for _, t in heading_stack)
    else:
        for doc in data:
            doc.metadata.setdefault("heading_path", "")

    return data



def load_from_wikipedia(query, lang='en', load_max_docs=2):
    from langchain_community.document_loaders import WikipediaLoader
    loader = WikipediaLoader(query=query, lang=lang, load_max_docs=load_max_docs)
    data = loader.load()
    return data





def is_valid_value(value):
    if isinstance(value, (str, int, float, bool)):
        return True
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        return True
    return False


def clean_metadata(dictionary):
    return {k: v for k, v in dictionary.items() if is_valid_value(v)}


async def fetch_documents(type_source, source, scrape_type, parameters_scrape_type_4, browser_headers,
                          chunk_regex=None, crawl_options=None):
    if type_source == 'crawl':
        from tilellm.tools import web_crawler
        documents = await web_crawler.crawl_site(source, browser_headers=browser_headers,
                                                 **(crawl_options or {}))
    elif type_source in ['url', 'txt', 'md']:
        documents = await get_content_by_url(source,
                                        scrape_type,
                                        parameters_scrape_type_4=parameters_scrape_type_4,
                                        browser_headers=browser_headers)
    elif type_source == 'regex_custom':
        documents = await handle_regex_custom_chunk(source, chunk_regex, browser_headers)
    else:
        documents = load_document(source, type_source)
    
    # Verifica che i documenti siano validi
    if not documents:
        raise ValueError(f"No documents retrieved from the source: {source} (source type: {type_source})")
    
    # Verifica che ci sia almeno un documento con contenuto non vuoto
    has_content = False
    for doc in documents:
        if doc and doc.page_content and doc.page_content.strip():
            has_content = True
            break
    
    if not has_content:
        raise ValueError(f"Documents retrieved but source content is empty: {source} (source type: {type_source})")
    
    return strip_invisible_documents(documents)


async def handle_regex_custom_chunk(url: str, chunk_regex: str, browser_headers: Optional[dict] = None) -> list[Document]:
    """
    Fetch a text file from URL and split it using a custom regex pattern.
    
    The regex must have at least one capturing group for the page/section identifier
    and one for the content. Example pattern for page markers:
    r"={10,}\\s*INIZIO: pagina_(\\d+)\\.md\\s*={10,}(.*?)\\s*={10,}\\s*FINE: pagina_\\1\\.md\\s*={10,}"
    
    Args:
        url: URL of the text file to fetch
        chunk_regex: Regex pattern with groups for (identifier, content)
        browser_headers: Optional headers for the request
        
    Returns:
        List of Document objects with page_content and metadata including page_number
    """
    if not chunk_regex:
        raise ValueError("chunk_regex is required for regex_custom type")
    
    if browser_headers is None:
        browser_headers = {
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
    
    logger.info(f"Fetching regex_custom content from: {url}")
    
    try:
        response = outbound_requests_get(url, headers=browser_headers, timeout=(10, 60))
        response.raise_for_status()
        content = response.text
        
        logger.info(f"Downloaded {len(content)} characters from {url}")
        
    except Exception as e:
        logger.error(f"Error fetching URL {url}: {e}")
        raise ValueError(f"Failed to fetch content from URL: {url}. Error: {e}")
    
    pattern = re.compile(chunk_regex, re.DOTALL)
    matches = pattern.findall(content)
    
    file_name = _extract_file_name(url)

    if not matches:
        logger.warning(f"No matches found for regex pattern in content from {url}")
        doc = Document(
            page_content=content,
            metadata={
                'source': url,
                'file_name': file_name,
                'type': 'regex_custom',
                'page_number': None
            }
        )
        return [doc]

    documents = []
    for match in matches:
        if isinstance(match, tuple) and len(match) >= 2:
            # 2-group regex: (identifier, content) — include identifier in content for RAG context
            page_identifier = match[0]
            # an empty page must be skipped: check the captured body, not the
            # identifier-prefixed text (which is never empty)
            page_content = (match[0] + "\n" + match[1]).strip() if match[1].strip() else ""
        elif isinstance(match, str):
            # 1-group regex: the full match is the chunk content
            page_identifier = len(documents) + 1
            page_content = match.strip()
        else:
            page_identifier = len(documents) + 1
            page_content = match[0].strip() if match else ""
        
        if not page_content:
            continue
            
        try:
            page_number = int(page_identifier)
        except (ValueError, TypeError):
            page_number = page_identifier
        
        doc = Document(
            page_content=page_content,
            metadata={
                'source': url,
                'file_name': file_name,
                'type': 'regex_custom',
                'page_number': page_number
            }
        )
        documents.append(doc)
    
    logger.info(f"Created {len(documents)} chunks from regex_custom content")
    
    if not documents:
        doc = Document(
            page_content=content,
            metadata={
                'source': url,
                'file_name': file_name,
                'type': 'regex_custom',
                'page_number': None
            }
        )
        documents = [doc]
    
    return clean_documents_metadata(documents)


def calc_embedding_cost(texts, embedding):
    """
    Calculate the embedding cost with OpenAI embedding
    :param texts:
    :param embedding:
    :return:
    """
    import tiktoken
    enc = tiktoken.encoding_for_model('text-embedding-ada-002')
    total_tokens = sum([len(enc.encode(page.page_content)) for page in texts])
    logger.info(f'Total numer of Token: {total_tokens}')
    cost = 0
    try:
        if embedding == "text-embedding-3-large":
            cost = total_tokens / 1e6 * 0.13
        elif embedding == "text-embedding-3-small":
            cost = total_tokens / 1e6 * 0.02
        else:
            embedding = "text-embedding-ada-002"
            cost = total_tokens / 1e6 * 0.10

    except IndexError:
        embedding = "text-embedding-ada-002"
        cost = total_tokens / 1e6 * 0.10

    logger.info(f'Embedding cost $: {cost:.6f}')
    return total_tokens, cost


async def handle_request(request):
    """Callback function to handle network requests asynchronously."""
    if request.is_navigation_request() and request.resource_type == "document":
        logger.info(f": {request.url}")
        logger.info("Sent Headers. ")
        headers = await request.all_headers()
        for name, value in headers.items():
            logger.info(f"  {name}: {value}")
