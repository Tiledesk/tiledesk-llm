# Tiledesk LLM - API Documentation

Complete REST API documentation for Tiledesk LLM server.

**Base URL**: `http|https://<host>:<port>`

**Versioning**: every `/api/<path>` endpoint is also served at `/api/v1/<path>` (same handler,
same request and response contract; e.g. `/api/v1/ask` = `/api/ask`). The unversioned paths keep
answering. Endpoints already versioned stay as they are (`/api/v1/systemone`, `/api/v2/*`). The
MCP protocol version is not part of the URL: it is negotiated per server (`protocol` in the MCP
server configuration).

**Interactive Docs**:
- Swagger UI: `http|https://<host>:<port>`
- ReDoc: `http|https://<host>:<port>`

---

## Table of Contents

- [Unified Ingestion API](#unified-ingestion-api)
- [Scraping & Indexing APIs](#scraping--indexing-apis)
- [Question & Answer APIs](#question--answer-apis)
- [Namespace Management APIs](#namespace-management-apis)
- [Conversion APIs](#conversion-apis)
- [Tag Filtering](#tag-filtering)
- [System One API](#system-one-api)
- [Tools Registry APIs](#tools-registry-apis)
- [Knowledge Graph APIs (Neo4j)](#knowledge-graph-apis)
- [Knowledge Graph APIs (FalkorDB)](#knowledge-graph-apis-falkordb)
- [Temporal Digest APIs](#temporal-digest-apis)
- [Authentication](#authentication)
- [Data Models](#data-models)

---

## Unified Ingestion API

### POST `/api/ingestion`

Single entry point for all document ingestion. Automatically routes to the appropriate pipeline based on document type and configuration. The old endpoints (`/api/scrape/single`, `/api/pdf/scrape`) remain active for backward compatibility.

**Type auto-detection**

When `type` is omitted or set to `"auto"`, the system resolves the document type automatically using a 6-level priority chain (no network calls, no LLM):

1. **Magic bytes** — reads the first bytes of `file_content` (base64): `%PDF` → `pdf`; OLE2 header → `xls`; ZIP header (DOCX/XLSX ambiguous) → falls through to extension.
2. **Extension from `file_name`** — e.g. `report.docx` → `docx`.
3. **Extension from `source` URL** — e.g. `https://example.com/data.xlsx` → `xlsx` (query string/fragment stripped).
4. **URL heuristic** — `http(s)` source with no known file extension (`.html`, `.htm`, empty path) → `url`.
5. **Direct text** — no source/file, but `content` field is populated → `text`.
6. **No signal** — leaves type unresolved; repository direct-text branch handles it.

**Routing logic (after type resolution):**

| Condition | Pipeline |
|-----------|----------|
| `type = "pdf"` AND `use_ocr = true` | Advanced OCR pipeline (Docling) |
| `type = "docx"` AND `use_ocr = true` | DOCX image-aware pipeline |
| `hybrid = true` | Hybrid ingestion (`add_item_hybrid`) |
| default | Standard ingestion (`add_item`) |

**Request Body** (`ItemSingle`):
```json
{
  "id": "doc-001",
  "source": "https://example.com/document.pdf",
  "type": "auto",
  "namespace": "my-docs",
  "gptkey": "sk-...",
  "embedding": "text-embedding-ada-002",
  "engine": {
    "name": "pinecone",
    "type": "serverless",
    "apikey": "your-pinecone-key",
    "index_name": "tilellm",
    "vector_size": 1536
  },
  "use_ocr": false,
  "hybrid": false,
  "situated_context": {
    "enable": true,
    "provider": "openai",
    "model": "gpt-4o-mini",
    "api_key": "sk-..."
  },
  "tags": ["finance", "2024"],
  "chunk_size": 1000,
  "chunk_overlap": 400
}
```

**OCR-specific fields** (only when `use_ocr = true`, passed through to the Docling pipeline):

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `use_ocr` | bool | `false` | Route to Docling OCR pipeline |
| `situated_context` | object | `null` | Configuration for Contextual Retrieval (situated context). Prepends LLM-generated context to each chunk. |
| `situated_context.enable` | bool | `false` | Whether to enable situated context. |
| `situated_context.provider` | string | `openai` | LLM provider (`openai`\|`anthropic`\|`google`\|`groq`\|`vllm`\|`ollama`). |
| `situated_context.model` | string | `gpt-4o-mini` | LLM model for context generation. |
| `situated_context.api_key` | string | `null` | API key for the provider. |
| `pdf_options` | object | `null` | PDF-pipeline options, passed to the Docling request. Keys are validated against `PDFScrapingRequest`: an unknown key is **rejected** (400), never silently ignored. Common keys: `use_docling`, `extract_md_simple`, `export_md`, `converter`, `converter_options`, `skip_ocr`, `include_tables`, `include_images`, `llm`, `model`, `file_name`. |
| `pdf_options.converter_options` | object | `null` | Per-request converter config. For `converter: "docling"`: `ocr_engine` (`auto`\|`rapidocr`\|`tesseract`), `ocr_lang` (e.g. `["ita"]`), `force_full_page_ocr` (bool). An unknown `ocr_engine` fails before conversion. |
| `pdf_options.converter: "remote"` | string | — | Sends the PDF to the external PDF → markdown service (`MD_SERVICE_URL`, `MD_SERVICE_API_KEY`) and indexes its per-page markdown. `converter_options` accepts **only** `engine` (`paddle_vl`, default, or `docling`); any other key — e.g. an endpoint or key — is rejected, since the service address comes from the environment. A failed or incomplete conversion fails the job: nothing is indexed. |

**Choosing the OCR engine for a scan.** Docling's default OCR (`auto` → RapidOCR, raster
areas only) can glue words on some scans — a real declaration was indexed as "sonoprivi
dilattice/ftalati" and never retrieved. Re-ingest that file with Tesseract (installed with
the language data, `tesseract --list-langs`). Same `id` → the document's chunks are replaced,
the rest of the namespace is untouched. The conversion runs in the TaskIQ worker: restart it
after upgrading.

```bash
curl -X POST http://localhost:8000/api/ingestion \
  -H "Content-Type: application/json" \
  -d '{
    "id": "71e736da856830eb",
    "namespace": "OPERATORE_A",
    "type": "auto",
    "source": "http://localhost:5200/files/gara-2026/OPERATORE_A/Decl_latex-ftalati_free.pdf",
    "engine": { "name": "qdrant", "type": "serverless", "host": "localhost", "port": 6333,
                "index_name": "gare-2026", "vector_size": 1024 },
    "embedding": { "provider": "tei", "name": "intfloat/multilingual-e5-large-instruct",
                   "url": "http://localhost:7580/", "api_key": "..." },
    "hybrid": true,
    "sparse_encoder": "splade",
    "gptkey": "sk-ant-...",
    "use_ocr": true,
    "pdf_options": {
      "llm": "anthropic",
      "model": { "provider": "anthropic", "name": "claude-haiku-4-5-20251001", "api_key": "sk-ant-..." },
      "use_docling": true,
      "extract_md_simple": true,
      "converter": "docling",
      "converter_options": { "ocr_engine": "tesseract", "ocr_lang": ["ita"], "force_full_page_ocr": true },
      "include_tables": false,
      "include_images": false,
      "file_name": "Decl_latex-ftalati_free.pdf"
    },
    "additional_metadata": { "operatore_economico": "OPERATORE_A", "source_file_name": "Decl_latex-ftalati_free.pdf" }
  }'
```

The response is queued (`job_id`); the chunks appear once the worker has processed the job.

**Supported document types** (via `type` field):

| `type` | Source | Loader / Path | Notes |
|--------|--------|---------------|-------|
| `auto` | any | Auto-detected (see above) | Omit `type` or pass `"auto"` |
| `url` | `source` URL | Trafilatura → Playwright fallback | 6 scraping strategies (`scrape_type` 0–5) |
| `pdf` | `source` URL | PyPDFLoader (basic) / Docling (`use_ocr=true`) | Use `use_ocr=true` for tables, images, formulas |
| `docx` | `source` URL | `StructuredDocxLoader` / image pipeline (`use_ocr=true`) | Preserves heading hierarchy and tables |
| `xlsx` / `xls` | `source` URL | `ExcelLoader` | Sheet-by-sheet, vertical chunking >100 rows |
| `csv` | `source` URL | `CSVLoader` | Vertical chunking >100 rows |
| `txt` | `source` URL | `TextLoader` | Plain text fetched from URL |
| `md` | `source` URL | `UnstructuredMarkdownLoader` | Headings partially parsed |
| `text` | `content` field | `process_auto_detected_text` | **Direct inline content** — no source URL needed. Sub-format (plain / Markdown / tabular) detected at chunk time. |
| `regex_custom` | `source` URL | Playwright + user regex | Custom split pattern via `chunk_regex` |
| `crawl` | `source` = start page | Trafilatura per page → Playwright for JS pages | Follows same-host links: see **Crawling a site** below |

**Crawling a site** (`type: "crawl"`, also on `/api/scrape/single`, `/api/scrape/enqueue`, `/api/v2/*`):

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `max_depth` | int (0–10) | `3` | Link levels followed from the start page (`0` = start page only) |
| `max_pages` | int (1–500) | `50` | Maximum number of pages fetched |
| `ignore_robots` | bool | `false` | `true` skips the site's `robots.txt` (wildcards `*`/`$` honoured) |
| `crawl_file_types` | list | `["pdf", "docx"]` | Linked files of these types are indexed too (`pdf`, `docx`, `xlsx`, `xls`, `csv`, `txt`, `md`), recognised by `Content-Type` (a PDF served as `.aspx` counts); each file is one page of `max_pages`. `[]` = HTML pages only |

- Only links on the **same host** as `source` are followed (no other subdomains, no external
  sites); a page whose redirects end on another host is dropped. Images, archives and file
  types not in `crawl_file_types` are skipped; accepted files are read with the same loaders as
  `type: "pdf"`/`"docx"`/… (no OCR) and capped at 10 MB.
- Cookie-consent banners are removed before extraction (also for `type: "url"`).
- Every page and redirect goes through the outbound URL guard (`OUTBOUND_*` settings).
- The crawler identifies itself as `TiledeskBot/1.0 (+https://tiledesk.com)` (some CDNs reject clients
  that claim to be a browser); a `user-agent` set in `browser_headers` takes precedence.
- Pages whose static HTML has no text, the same text as another page (JS app shell) or no
  links while more levels are needed are rendered with Playwright; identical text is indexed once.
- All pages are stored under the request `id`: each chunk's `source` is its page URL and
  `file_name` the page title. Re-crawling with the same `id` replaces the whole site; deleting
  the `id` removes it.
- 50 pages take minutes: use `/api/scrape/enqueue` (TaskIQ) for crawls. `/api/scrape/single`
  and `/api/ingestion` stay synchronous.

```bash
curl -X POST http://localhost:8000/api/scrape/enqueue \
  -H "Content-Type: application/json" \
  -d '{
    "id": "sito-comune",
    "type": "crawl",
    "source": "https://www.example.org/",
    "max_depth": 2,
    "max_pages": 30,
    "namespace": "kb-comune",
    "gptkey": "sk-...",
    "embedding": "text-embedding-3-small",
    "engine": { "name": "qdrant", "type": "serverless", "host": "localhost", "port": 6333,
                "index_name": "kb", "vector_size": 1536 }
  }'
```

**Response**: same as `/api/scrape/single`
```json
{ "message": "Item doc-001 created successfully" }
```

**Status Codes**:
- `200`: Processed synchronously
- `300`: Queued (if `webhook` is provided)
- `400`: Validation error (e.g., `use_ocr=true` but missing `source`)

### POST `/api/crawl/discover`
Lists the pages and files a `type: "crawl"` ingestion with the same options would index,
**without indexing them** (no vector store, no text returned). Same walk as the crawl: same-host
links, `robots.txt`, redirects, outbound URL guard, Playwright for JS pages, duplicate text skipped.

- Files with an accepted extension (`.pdf`, `.docx`, …) are listed from the link, **not downloaded**;
  other links are fetched to read their `Content-Type` (a PDF served as `.aspx` is still found).
- A mostly failed walk is not an error: failures are counted in `skipped.failed`.
- Synchronous, with `max_pages` and `max_seconds` (default 5 minutes, robots.txt included) as
  limits. The walk stops at `max_seconds` and returns the partial list with `truncated: true`.
  The page in flight at the limit still finishes: up to ~30 s for its static fetch, or up to
  ~2 minutes when its browser render started just before the limit (load 60 s + settle 1.5 s +
  up to 2 x 30 s reloads); once the limit has passed no render starts. Wait `max_seconds` + 2
  minutes or more for the answer.

**Request** (unknown fields are rejected):

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `source` | string | required | Start page |
| `max_depth` | int (0–10) | `3` | As for `type: "crawl"` |
| `max_pages` | int (1–500) | `50` | Pages and files listed or fetched |
| `ignore_robots` | bool | `false` | As for `type: "crawl"` |
| `crawl_file_types` | list | `["pdf", "docx"]` | As for `type: "crawl"`; `[]` = HTML pages only |
| `browser_headers` | object | `null` | Request headers, sent only to the start origin |
| `max_seconds` | int (30–1800) | `300` | Time limit of the walk; partial list and `truncated: true` when reached |

```bash
curl -X POST http://localhost:8000/api/crawl/discover \
  -H "Content-Type: application/json" \
  -d '{"source": "https://www.example.org/", "max_depth": 2, "max_pages": 30}'
```

**Response**:
```json
{
  "pages": [
    { "url": "https://www.example.org/", "title": "Home", "kind": "page", "file_type": null, "depth": 0 },
    { "url": "https://www.example.org/servizi", "title": "Servizi", "kind": "page", "file_type": null, "depth": 1 },
    { "url": "https://www.example.org/doc/guida.pdf", "title": "guida.pdf", "kind": "file", "file_type": "pdf", "depth": 1 }
  ],
  "truncated": true,
  "fetched": 30,
  "skipped": { "robots": 2, "redirect": 1, "other_host": 0, "duplicate": 3, "no_text": 0, "not_html": 4, "failed": 1 }
}
```

- `title`: the page `<title>`, the file name for files.
- `truncated`: `max_pages` or the time limit left links unvisited.
- `fetched`: URLs processed (counts against `max_pages`; listed files included).

**Status Codes**: `200`; `400` start URL refused by the outbound URL guard; `422` invalid request.

---

### POST `/api/v2/ingestion`

Same request body as `/api/ingestion` (`ItemSingle`); `/api/ingestion` stays the production
path. Routing: `pdf`/`docx` with `use_ocr=true` → the same Docling pipeline as
`/api/ingestion`; `regex_custom` → legacy pipeline; everything else → **canonical path**
(same converters as `/api/export/md`, written synchronously with baseline provenance metadata
on every chunk: `id`, `doc_id`, `chunk_index` — document-wide, used to fetch a chunk's
neighbours —, `file_name`, `page`, `heading_path`, plus `additional_metadata`).

On the canonical path a PDF is converted by Docling, with OCR decided per document by a
classifier unless `pdf_options.skip_ocr` is given; `pdf_options.converter_options` (OCR engine
choice, see above) is honoured here too. Chunking is per page with a character splitter
(`chunk_size`/`chunk_overlap`), not the Markdown-heading chunker of `extract_md_simple`.

```bash
curl -X POST http://localhost:8000/api/v2/ingestion \
  -H "Content-Type: application/json" \
  -d '{
    "id": "71e736da856830eb",
    "namespace": "OPERATORE_A",
    "type": "pdf",
    "source": "http://localhost:5200/files/gara-2026/OPERATORE_A/Decl_latex-ftalati_free.pdf",
    "engine": { "name": "qdrant", "type": "serverless", "host": "localhost", "port": 6333,
                "index_name": "gare-2026", "vector_size": 1024 },
    "embedding": { "provider": "tei", "name": "intfloat/multilingual-e5-large-instruct",
                   "url": "http://localhost:7580/", "api_key": "..." },
    "hybrid": true,
    "sparse_encoder": "splade",
    "use_ocr": false,
    "pdf_options": {
      "skip_ocr": false,
      "converter_options": { "ocr_engine": "tesseract", "ocr_lang": ["ita"], "force_full_page_ocr": true }
    },
    "additional_metadata": { "operatore_economico": "OPERATORE_A" }
  }'
```

**Response** (synchronous):
```json
{ "id": "71e736da856830eb", "namespace": "OPERATORE_A", "chunks_indexed": 1, "chunk_ids": ["..."] }
```

---

## Scraping & Indexing APIs

### POST `/api/scrape/single`
Indexes a single document.

**Request Body** (`ItemSingle`):
```json
{
  "id": "string",
  "source": "string",
  "content": "string",
  "namespace": "string",
  "tags": ["string"] (optional),
  "webhook": "string (optional)",
  "hybrid": false,
  "semantic_chunk": false,
  "chunk_size": 1000,
  "chunk_overlap": 400,
  "embedding": "text-embedding-ada-002",
  "engine": {
    "name": "pinecone",
    "type": "pod!serverless",
    "apikey": "string",
    "vector_size": 1536,
    "index_name": "yourindexname"
  }
}
```

**Response**:
```json
{
  "message": "Item {id} created successfully"
}
```

**Status Codes**:
- `200`: Success
- `300`: Queued
- `400`: Error
---

### POST `/api/scrape/hybrid`
Indexes using hybrid search (vector + keyword).

**Request Body**: Same as `/api/scrape/single` with `"hybrid": true`

**Response**: Same as `/api/scrape/single`

**Hybrid Parameters**:
- `hybrid_batch_size`: Batch size for hybrid indexing (default: 10). For **local** sparse encoders (`splade`, `bge-m3`) this is treated as a hard cap on items per batch; the effective batch size is additionally bounded by a token-aware budget (`batch_size * max_seq_len ≤ token_budget_per_batch`, default 2048). See README → [Local Inference Performance](../README.md#local-inference-performance-crossencoder--sparse-encoders) for the full list of tunables. TEI sparse encoder and TEI reranker are unaffected — they use the fixed value.
- `doc_batch_size`: Batch size for generate embeddings (default: 100)
- `sparse_encoder`: Encoder type - `"auto"`, `"splade"`, `"bge-m3"` or `"bm25"` (default: `"auto"`)
- `"auto"` (default): on Qdrant the collection decides — `"bm25"` for a new or empty collection and for
  a BM25 collection, `"splade"` for a collection already indexed without BM25 (the previous default), so
  existing collections keep working unchanged. On Pinecone, Milvus and Redis `"auto"` is `"splade"`.
- `"bm25"` (Qdrant only): BM25 term weights computed on CPU, with the IDF computed by the collection.
  The first BM25 write on an empty collection enables it; a collection already indexed with another
  encoder rejects `"bm25"`, and a BM25 collection rejects the other encoders (ingestion and queries).
  The same encoder must be used for ingestion and queries. Stemming language: `BM25_LANGUAGE`.
  On Pinecone and Milvus `"bm25"` falls back to `"bge-m3"`.

**Note on local GPU inference**: When `sparse_encoder` is `"splade"` or `"bge-m3"` and no TEI endpoint is configured (`TEI_SPARSE_ENCODER_URL` unset), the encoder is loaded and run locally. Local encoders automatically apply fp16 (Splade), warmup on load, a process-wide GPU lock shared with the reranker, token-budget batching, and CUDA OOM recovery with budget halving. These behaviors are not per-request — they are class-level defaults in `tilellm/tools/sparse_encoders.py`.

---

### POST `/api/scrape/status`
Checks indexing operation status.

**Request Body** (`ScrapeStatusReq`):
```json
{
  "id": "string",
  "namespace": "string",
  "engine": { /* Engine object */ }
}
```

**Response** (`ScrapeStatusResponse`):
```json
{
  "status_message": "Indexing finish",
  "status_code": 3,
  "queue_order": -1
}
```

**Status Codes**:
- `0`: Document added to queue
- `2`: Indexing started
- `3`: Indexing finished
- `4`: Error

---

## Question & Answer APIs

### RAG answers and third-party content (`/api/qa`, `/api/v2/qa`)

Retrieved chunks are treated as untrusted data:
- invisible characters and text imitating the prompt structure (`</context>`, `######`,
  `SYSTEM:` lines, chat-template tokens) are neutralized before the chunks enter the prompt;
- a fixed security clause is appended to the system prompt, after a custom `system_context` too;
- in the answer (also when streaming and in `chat_history_dict`), markdown images and links to
  hosts not listed in `ANSWER_ALLOWED_LINK_HOSTS` lose their URL: an image becomes its alt
  text, a link becomes `text (host)`, a bare URL is reduced to `scheme://host`.

### Agent answers and tool results (`/api/ask`, `/api/thinking` with tools)

Tool results (MCP servers, registry tools) are treated the same way: they are sanitized
before every model call, and a security clause is appended to the agent's system prompt, after a
custom `system_context` too. In the final `answer`, markdown images lose their URL unless the
host is in `ANSWER_ALLOWED_LINK_HOSTS`; links are kept when their host appears in a tool result
or in the allowlist, otherwise they are reduced as above.

### POST `/api/v2/qa`

Agentic Q&A on a namespace: same body as `/api/qa` (`QuestionAnswer`) plus three optional
switches for the graph nodes.

| Field | Default | Effect |
|---|---|---|
| `use_guard` | `true` | Input guard (LLM call): refuses unsafe or off-topic questions |
| `use_intent_router` | `true` | Routing node (LLM call) before retrieval; `false` sends the question straight to RAG (one LLM call less) |
| `use_hallucination_grader` | `true` | Checks the answer is grounded in the retrieved context |

```json
{
  "question": "How many vacation days do employees get?",
  "namespace": "my-kb",
  "engine": {"name": "qdrant"},
  "gptkey": "sk-...",
  "use_intent_router": false
}
```

### POST `/api/qa`
Query with conversation history on knowledge base.

**Request Body** (`QuestionAnswer`):
```json
{
  "question": "string",
  "namespace": "string",
  "tags": ["string"] (optional),
  "gptkey": "string",
  "llm": "openai",
  "model": "gpt-4o",
  "temperature": 0.0,
  "top_k": 5,
  "max_tokens": 512,
  "embedding": "text-embedding-ada-002",
  "search_type": "similarity",
  "chunks_only": false,
  "citations": false,
  "use_hyde": false,
  "use_raptor": false,
  "use_cache": false,
  "chat_history_dict": {},
  "engine": { /* Engine object */ }
}
```

**Response** (`RetrievalResult` or `RetrievalChunksResult`):
```json
{
  "answer": "string",
  "success": true,
  "namespace": "string",
  "sources": ["source1", "source2"],
  "citations": [
    {
      "source_id": 1,
      "source_name": "https://example.com/doc",
      "source_file_name": "Home – Acme Corp"
    }
  ],
  "prompt_token_size": 1280,
  "prompt_token_info": { "input_tokens": 1200, "output_tokens": 80, "total_tokens": 1280 },
  "duration": 2.5
}
```

`prompt_token_info` splits the tokens of the LLM calls of the request (as in `/api/ask`);
`prompt_token_size` is their total, kept for existing callers.

**Parameters**:
- `search_type`: `"similarity"` | `"hybrid"` | `"mmr"`
- `chunks_only`: If true, returns only chunks without generating answer
- `citations`: If true, includes source citations (requires `max_tokens >= 1024`)
- `use_hyde`: If true, generates a hypothetical document before retrieval to improve embedding quality
- `use_raptor`: If true, uses RAPTOR hierarchical tree retrieval instead of standard RAG
- `use_cache`: If true, enables semantic cache (L1 exact match + L2 cosine similarity). Default: `false`. On hit, returns cached response without calling the vector store or LLM. Cache is automatically invalidated when documents are added or the namespace is deleted.
- `tags`: Optional tag filter. Can be a list of strings (`["python", "api"]`) or a boolean expression (`"(python|javascript)&!legacy"`). See [Tag Filtering](#tag-filtering) for details.
- `reranking`: Enable reranking (bool or object, see README → Reranker). When using a **local** cross-encoder (no `provider` field), the model is loaded on GPU with fp16, warmup, process-wide GPU lock, token-budget batching, and CUDA OOM recovery. These optimizations are automatic and do not require any request-level configuration. Tunables (`token_budget_per_batch`, `max_pairs_per_batch`, `max_oom_retries`, `_use_fp16`, `_warmup_on_load`) are class-level defaults in `tilellm/tools/reranker.py::TileReranker` — see README → [Local Inference Performance](../README.md#local-inference-performance-crossencoder--sparse-encoders).

---

### POST `/api/ask`
Direct LLM query with optional MCP servers and tools support.

**Request Body** (`QuestionToLLM`):
```json
{
  "question": "string",
  "llm_key": "string",
  "llm": "openai",
  "model": "gpt-4o",
  "temperature": 0.0,
  "max_tokens": 128,
  "system_context": "You are a helpful AI bot...",
  "servers": {
    "server-name": {
      "transport": "sse",
      "url": "https://example.com/mcp"
    }
  },
  "tools": ["tool1", "tool2"],
  "chat_history_dict": {}
}
```

**Response** (`SimpleAnswer`):
```json
{
  "answer": "string",
  "tools_log": [
    {
      "tool": "tool_name",
      "input": {},
      "output": "result"
    }
  ],
  "chat_history_dict": {},
  "prompt_token_info": {
    "input_tokens": 100,
    "output_tokens": 50,
    "total_tokens": 150
  }
}
```

**MCP Server Configuration**:
- `transport`: `"sse"` | `"streamable_http"` (required `url`, optional `headers`)
- `"stdio"` is rejected with 422: the config comes from the request, and stdio would spawn `command args` as a process inside the service container
- `headers`: optional HTTP headers sent on every request (e.g. API keys, user identity)
- `enabled_tools`: list of tool names to expose, or `["all"]` (default)
- `protocol`: MCP protocol version, negotiated **per server** — `"auto"` (default: tries the
  2026-07-28 stateless protocol via `server/discover`, falls back to the `initialize` handshake of
  older servers), `"legacy"` (always the handshake, up to 2025-11-25), `"2026-07-28"` (pin the
  new protocol; use only for servers known to support it). One request may mix servers of
  different versions. `"sse"` still works but is deprecated by the MCP specification
  (a warning is logged): prefer `"streamable_http"`.
- Tool names are exposed to the model exactly as each server declares them; a server elicitation
  request (asking the user for input) is declined.
- `parameters.tool_arguments`: optional fixed arguments set on every tool call of that server
  (each configured top-level key replaces the model's value entirely, no deep merge). Only the
  top-level keys a tool declares in its input schema are applied, and those keys are removed from
  the schema shown to the model, so the model never has to fill them. Tools that don't declare a
  key never receive it. Example (a commerce server that requires an agent profile on every call):
  `"parameters": {"tool_arguments": {"meta": {"ucp-agent": {"profile": "https://shop-esempio.example/profiles/agent.json"}}}}`
  A value that is not an object is ignored (logged as an error, the server's tools stay available).
- A failing MCP tool call (HTTP 4xx/5xx, timeout, connection error) does not abort the agent: the
  model receives an error tool result `MCP tool <name> failed: <cause>` and can continue or answer
  accordingly. When the server replies with a JSON-RPC error body (also on an HTTP 4xx/5xx), the
  cause is the server's own error message; otherwise it is the error type (max 500 characters,
  URLs removed).
- Every MCP request (initialize, tool listing, tool call) times out after `MCP_REQUEST_TIMEOUT`
  seconds (env, default 120). A server that fails while listing tools is skipped; a tool call that
  times out reaches the model as an error tool result.

**Routing Logic**:
1. No MCP servers → Simple LLM call
2. With MCP servers:
   - Simple string input → `ask_mcp_agent_llm_simple`
   - Complex/multimodal input → `ask_mcp_agent_llm`

**Streaming with tools** (`stream: true` with `servers` or `tools`, also on `/api/thinking`): same SSE
events as without tools — `metadata` (`status: "started"`), then `chunk` events, then `metadata`
(`status: "completed"`, `model_used` = the same object the non-streaming call returns: `answer`,
`tools_log`, `prompt_token_info`).
- Every text token is sent as soon as it is generated, also the text the model writes before calling a
  tool, so a voice (TTS) or a chat can show progress. `full_response` is everything streamed; `answer`
  is the final answer, as without streaming.
- `stream_tool_events` (boolean, default `false`): also send a `metadata` event before each tool call
  (`status: "tool_call"`, `tool`, `tool_call_id`, `arg_names`) and after it (`status: "tool_result"`,
  `tool`, `tool_call_id`, `ok`, `ms`, `output_len`). For audit and tracing; argument values and tool
  outputs are never sent.
- Links follow the same rules as the non-streaming answer (links to a host a tool returned are kept;
  other links and images are neutralized while they stream).
- An error during the run ends the stream with `metadata` `status: "error"` and a generic `message`
  (HTTP 200). Errors before the run starts (loading the MCP tools, summarizing the history) still return
  the JSON error response, as without streaming.

---

### POST `/api/thinking`
LLM query with advanced reasoning for complex problems. Supports GPT-5, Claude 4/4.5, Gemini 2.5/3.0, and DeepSeek.

**Request Body**: Same as `/api/ask` with `thinking` configuration object (`ReasoningConfig`):

**Common Parameters**:
- `show_thinking_stream` (boolean, default: `true`): Show thinking content in stream. If `false`, thinking is included only in final response.

**Provider-Specific Parameters**:

**OpenAI GPT-5**:
```json
{
  "question": "Your question",
  "llm": "openai",
  "model": "gpt-5-nano",
  "llm_key": "sk-...",
  "stream": true,
  "thinking": {
    "show_thinking_stream": true,
    "reasoning_effort": "high",
    "reasoning_summary": "auto"
  }
}
```
- `reasoning_effort`: `"low"` | `"medium"` | `"high"`
- `reasoning_summary`: `"auto"` | `"always"` | `"never"`

**Anthropic Claude** (4.6 and later):
```json
{
  "question": "Your question",
  "llm": "anthropic",
  "model": "claude-sonnet-5-5",
  "llm_key": "sk-ant-...",
  "max_tokens": 8000,
  "stream": true,
  "thinking": {
    "show_thinking_stream": true,
    "type": "adaptive",
    "reasoning_effort": "medium"
  }
}
```
- `type`: `"adaptive"` (Claude 4.6 and later: the model decides when and how much to think) | `"enabled"` |
  `"disabled"`.
- `"enabled"` + `budget_tokens` (0-100000) is kept only on models that still accept a budget (Claude 4.6 and
  earlier); on Claude 5.x, Opus 4.7 and Opus 4.8 it is converted to `"adaptive"` (before, these models
  answered with an error). Models before 4.6 have no adaptive thinking: `"adaptive"`, or `"enabled"` without a
  budget, becomes `"enabled"` with the minimum budget, 1024 tokens (`max_tokens` must be larger).
- `reasoning_effort`: `"low"` | `"medium"` | `"high"` | `"xhigh"` | `"max"` sets the thinking depth on Claude
  4.6 and later (other values, and older models, ignore it).
- With thinking on, `temperature` and `top_p` are not sent (Claude accepts thinking only with the default
  sampling).
- On Claude 4.7 and later the reasoning is returned as a readable summary (the API otherwise omits it).
- Limit: Claude Opus 5.5, Sonnet 5.5 and Fable reject `"disabled"`; lower `reasoning_effort` instead.
- With adaptive thinking, keep `max_tokens` large enough for reasoning plus answer (the default, 128, can
  leave the answer empty).

**Google Gemini 2.5 Pro**:
```json
{
  "question": "Your question",
  "llm": "google",
  "model": "gemini-2.5-pro",
  "llm_key": "...",
  "stream": true,
  "thinking": {
    "show_thinking_stream": true,
    "thinkingBudget": -1
  }
}
```
- `thinkingBudget`: `-1` (dynamic), `0` (disabled), or positive number ≤ 32000

**Google Gemini 3.0 Pro**:
```json
{
  "question": "Your question",
  "llm": "google",
  "model": "gemini-3.0-pro",
  "llm_key": "...",
  "stream": true,
  "thinking": {
    "show_thinking_stream": true,
    "thinkingLevel": "high"
  }
}
```
- `thinkingLevel`: `"low"` | `"medium"` | `"high"`

**DeepSeek Reasoner**:
```json
{
  "question": "Your question",
  "llm": "deepseek",
  "model": "deepseek-reasoner",
  "llm_key": "...",
  "stream": true,
  "thinking": {
    "show_thinking_stream": true
  }
}
```
No specific parameters needed - reasoning is automatic.

**Response** (`ReasoningAnswer`):
```json
{
  "answer": "The final answer",
  "reasoning_content": "Complete reasoning process",
  "chat_history_dict": {...},
  "prompt_token_info": {
    "input_tokens": 100,
    "output_tokens": 500,
    "total_tokens": 600
  }
}
```

**Streaming Response** (SSE):
- `event: metadata` - Start/end metadata
- `event: chunk` - Content chunks with `reasoning_content` or `content`
- `event: done` - Final complete response

---
### Analytics ids and request logs (all question endpoints)

Every question endpoint accepts three optional fields from Tiledesk: `id_project` (project),
`request_id` (conversation) and `agent_id` (bot). Endpoints: `/api/qa`, `/api/v2/query`, `/api/v2/qa`, `/api/ask`,
`/api/thinking`, `/api/lgraph/qa`, `/api/lgraph/hybrid`, `/api/raptor/qa`, the temporal digest `/qa`,
and the Falkor `/qa`, `/advancedqa`, `/agenticqa`, `/hybrid`, `/multimodal-search`. The ingestion
endpoints (`/api/ingestion`, `/api/v2/ingestion`, `/api/scrape/*`) accept `id_project` and `request_id`.

They are used for analytics events and appear on every log line of the request, outgoing HTTP calls
included, so the lines of one conversation can be found with a single search:

```
2026-11-18 16:40:16,815 - tilellm.controller.controller_utils - ERROR - [p=<id_project> c=<request_id> a=<agent_id>] ...
```

Missing ids are shown as `-`; ids are cut to 64 characters and control characters (newlines) are
replaced by `?`. The first line of each request is
`start <endpoint> turn=<history turns> namespace=... model=... tags=...`. Outgoing HTTP lines (httpx, also in the TaskIQ
worker) show the URL as `scheme://host[:port]/…/<last path segment>`; the last segment only when it is a
known endpoint name (`responses`, `embed`, `mcp`, `…:generateContent`, …), otherwise `…`. Query,
`user:password@` and the rest of the path are always hidden, since they may hold tokens. In the access
log, a JWT in the path (`/api/namespace/{namespace}/{token}`) is replaced by `…`.

---

## Namespace Management APIs

### GET `/api/list/namespace/{token}`
Lists all namespaces with vector counts.

**Path Parameters**:
- `token`: JWT token containing engine configuration

**Response** (`RepositoryNamespaceResult`):
```json
{
  "namespaces": [
    {
      "namespace": "my-namespace",
      "vector_count": 1500
    }
  ]
}
```

---

### GET `/api/desc/namespace/{namespace}/{token}`
Gets description of a specific namespace.

**Response** (`RepositoryDescNamespaceResult`):
```json
{
  "namespace_desc": {
    "namespace": "my-namespace",
    "vector_count": 1500
  },
  "ids": [
    {
      "metadata_id": "doc-001",
      "source": "https://example.com",
      "chunks_count": 10
    }
  ]
}
```

---

### GET `/api/listitems/namespace/{namespace}/{token}`
Gets all items in a namespace.

**Response** (`RepositoryItems`):
```json
{
  "matches": [
    {
      "id": "chunk-001",
      "metadata_id": "doc-001",
      "metadata_source": "https://example.com",
      "metadata_type": "pdf",
      "date": "2025-11-08 16:30:00",
      "text": "Content..."
    }
  ]
}
```

---
### GET `/api/listcompleteitems/namespace/{namespace}/all`
Gets all items in a namespace with full text content. Uses Bearer token authentication (Authorization header).

**Path Parameters**:
- `namespace`: Namespace ID

**Authentication**: Bearer token (via `Authorization: Bearer <token>` header)

**Response** (`RepositoryItems`):
```json
{
  "matches": [
    {
      "id": "chunk-001",
      "metadata_id": "doc-001",
      "metadata_source": "https://example.com",
      "metadata_type": "pdf",
      "date": "2025-11-08 16:30:00",
      "text": "Content..."
    }
  ]
}
```

---

### GET `/api/id/{metadata_id}/namespace/{namespace}/{token}`
Retrieves all chunks of a specific document.

**Response**: Same as `/api/listitems/namespace`

---

### GET `/api/items`
Gets items filtered by source and namespace.

**Query Parameters**:
- `source`: Document URL or source
- `namespace`: Namespace ID
- `token`: JWT token

**Response**: Same as `/api/listitems/namespace`

---

### DELETE `/api/namespace/{namespace}/{token}`
Deletes an entire namespace.

**Response**:
```json
{
  "message": "Namespace {namespace} deleted"
}
```

---

### DELETE `/api/id/{metadata_id}/namespace/{namespace}/{token}`
Deletes all chunks of a specific document.

**Response**:
```json
{
  "message": "ids {metadata_id} in Namespace {namespace} deleted"
}
```

---

### DELETE `/api/chunk/{chunk_id}/namespace/{namespace}/{token}`
Deletes a single specific chunk.

**Response**:
```json
{
  "message": "ids {chunk_id} in Namespace {namespace} deleted"
}
```

---

## Conversion APIs

### POST `/api/convert`
Converts files between different formats.

**Request Body** (`ConversionRequest`):
```json
{
  "file_name": "document.pdf",
  "file_content": "base64_string or https://url.com/file.pdf",
  "conversion_type": "pdf_to_text"
}
```

**Conversion Types**:
- `xlsx_to_csv`: Converts each Excel sheet to separate CSV
- `pdf_to_text`: Extracts text from PDF
- `pdf_to_images`: Converts each PDF page to PNG image

**Response** (`List[ConvertedFile]`):
```json
[
  {
    "FileName": "output.txt",
    "FileExt": "txt",
    "FileSize": 1024,
    "File": "base64_encoded_content",
    "FileContent": "Plain text content..."
  }
]
```

---

## Knowledge Graph APIs (Neo4j)

The Knowledge Graph module provides GraphRAG (Graph-based Retrieval Augmented Generation) capabilities using Neo4j and MinIO.

### Utility Endpoints

#### `GET /api/kg/health`
Check Neo4j connection health.

**Response**:
```json
{
  "status": "healthy",
  "neo4j_version": "5.x.x",
  "database": "neo4j"
}
```

#### `GET /api/kg/stats`
Get database statistics.

**Response**:
```json
{
  "node_count": 1500,
  "relationship_count": 3000,
  "labels": ["Document", "Person", "Organization"],
  "relationship_types": ["REFERENCES", "RELATES_TO"]
}
```

### Node Management

#### `POST /api/kg/nodes`
Create a new node in the knowledge graph.

**Request Body** (`Node`):
```json
{
  "label": "Document",
  "properties": {
    "title": "Introduction to RAG",
    "content": "RAG stands for Retrieval Augmented Generation...",
    "embedding": [0.1, 0.2, 0.3]
  }
}
```

**Response**: Same as request with generated `id` field.

#### `GET /api/kg/nodes/{node_id}`
Retrieve a node by ID.

#### `GET /api/kg/nodes?label={label}&limit={limit}`
List nodes by label.

#### `DELETE /api/kg/nodes/{node_id}?detach={true|false}`
Delete a node (optionally delete connected relationships).

### Relationship Management

#### `POST /api/kg/relationships`
Create a relationship between two nodes.

**Request Body** (`Relationship`):
```json
{
  "source_id": "node-123",
  "target_id": "node-456",
  "type": "REFERENCES",
  "properties": {
    "weight": 0.8,
    "context": "citation"
  }
}
```

#### `GET /api/kg/nodes/{node_id}/relationships?direction={incoming|outgoing|both}`
Get all relationships connected to a node.

### Graph Operations

#### `POST /api/kg/create`
Create/import a knowledge graph from documents in a vector store namespace. It retrieves chunks from the vector store and uses an LLM to extract entities and relationships (GraphRAG).

**Request Body** (`GraphCreateRequest`):
```json
{
  "namespace": "my-documents",
  "index_name": "tilellm",
  "engine": {
    "name": "pinecone",
    "type": "serverless",
    "apikey": "your-api-key",
    "vector_size": 1536,
    "index_name": "tilellm"
  },
  "limit": 100,
  "overwrite": false
}
```

**Response**:
```json
{
  "namespace": "my-documents",
  "chunks_processed": 100,
  "nodes_created": 150,
  "relationships_created": 300,
  "status": "success"
}
```

#### `POST /api/kg/hierarchical`
Perform Hierarchical Clustering (Levels 0, 1, 2) using the Leiden algorithm. Generates community reports at multiple levels of granularity, enabling global search.

**Request Body** (`GraphClusterRequest`):
```json
{
  "namespace": "my-documents",
  "engine": { /* engine config */ },
  "overwrite": true
}
```

**Response** (`GraphClusterResponse`):
```json
{
  "status": "success",
  "communities_detected": 15,
  "reports_created": 15,
  "message": "Hierarchical clustering completed"
}
```

#### `POST /api/kg/louvain-cluster`
Perform Louvain clustering and generate community reports.

**Request Body**: Same as `/hierarchical`

#### `POST /api/kg/leiden-cluster`
Perform Leiden clustering (flat) and generate community reports.

**Request Body**: Same as `/hierarchical`

#### `POST /api/kg/add-document`
Add a single document to an existing knowledge graph and update community reports.

**Request Body** (`AddDocumentRequest`):
```json
{
  "metadata_id": "doc_12345_uuid",
  "namespace": "my-documents",
  "engine": {
    "name": "pinecone",
    "type": "serverless",
    "apikey": "your-api-key",
    "index_name": "tilellm"
  },
  "deduplicate_entities": true,
  "sparse_encoder": "splade",
  "llm_key": "my-llm-key",
  "model": "gpt-4"
}
```

**Response** (`AddDocumentResponse`):
```json
{
  "metadata_id": "doc_12345_uuid",
  "chunks_processed": 15,
  "entities_extracted": 25,
  "entities_new": 20,
  "entities_reused": 5,
  "relationships_created": 30,
  "status": "success",
  "community_reports_updated": true,
  "report_stats": {
    "communities_detected": 12,
    "reports_created": 36,
    "status": "success"
  }
}
```

**Note**: This endpoint performs incremental graph updates by:
1. Retrieving all chunks of the document from vector store using `metadata_id`
2. Extracting entities and relationships using GraphRAG
3. Adding new nodes and relationships to Neo4j (with optional deduplication)
4. **Automatically regenerating community reports** to keep summaries up-to-date

### Search & QA Endpoints

#### `POST /api/kg/qa`
**METHOD 1: Community/Global Search**
Performs global search ONLY on community reports. Efficient for high-level questions ("What are the main themes?").

**Request Body** (`GraphQARequest`):
```json
{
  "question": "Summarize the main topics",
  "namespace": "my-documents",
  "engine": { /* engine config */ },
  "max_results": 10
}
```

**Response** (`CommunityQAResponse`):
```json
{
  "answer": "The main topics are...",
  "reports_used": 5,
  "chat_history_dict": null
}
```

#### `POST /api/kg/hybrid`
**METHOD 2: Integrated Hybrid Search**
Unified pipeline: Global Search (Community Reports) + Parallel Retrieval (Vector + Keyword from Vector Store) + RRF + Graph Expansion (from Neo4j) + Reranking.
Best for complex queries requiring specific details and broader context.

**Request Body** (`GraphQAAdvancedRequest`):
```json
{
  "question": "What is the relationship between AI and machine learning?",
  "namespace": "my-documents",
  "engine": { /* engine config */ },
  "retrieval_strategy": "integrated_hybrid",
  "top_k": 10,
  "vector_weight": 1.0,
  "keyword_weight": 1.0,
  "graph_weight": 1.0,
  "query_type": "exploratory"
}
```

**Response** (`GraphQAAdvancedResponse`):
```json
{
  "answer": "AI is a broader field that encompasses machine learning...",
  "entities": [
    {
      "id": "node-123",
      "label": "Concept",
      "properties": {"name": "Artificial Intelligence"}
    }
  ],
  "relationships": [
    {
      "id": "rel-456",
      "type": "CONTAINS",
      "source_id": "node-123",
      "target_id": "node-789"
    }
  ],
  "retrieval_strategy": "integrated_hybrid",
  "scores": {
    "vector_weight": 1.0,
    "graph_weight": 1.0
  },
  "expanded_nodes": [],
  "expanded_relationships": []
}
```

#### `GET /api/kg/network`
Get the graph network (nodes + relationships) for visualization.

**Query Parameters**:
- `namespace`: Filter by namespace
- `index_name`: Filter by index name
- `node_limit`: Max nodes (default 1000)
- `relationship_limit`: Max relationships (default 5000)
- `node_labels`: Filter by labels (e.g. `PERSON`)
- `community`: If `true`, returns the community graph (`BELONGS_TO_COMMUNITY` relationships) instead of entity graph.

---

## Tag Filtering

Tag filtering allows you to filter documents by tags during indexing and querying. Tags can be assigned when indexing documents and used as filters during retrieval using boolean expressions or simple lists.

### Tag Grammar

- Single tag: `"python"`
- OR operator: `"python|api"` (matches documents tagged with either "python" OR "api")
- AND operator: `"python&api"` (matches documents tagged with both "python" AND "api")
- NOT operator: `"!legacy"` (excludes documents tagged with "legacy")
- Parentheses: `"(python|javascript)&(api|rest)&!legacy"` (complex nested expressions)
- List syntax: `["python", "api"]` (equivalent to `"python&api"`)

### Usage Examples

**Indexing with tags** (in `/api/scrape/single` or `/api/scrape/hybrid`):
```json
{
  "id": "doc-001",
  "source": "https://example.com",
  "content": "Document content...",
  "namespace": "my-docs",
  "tags": ["python", "api", "latest"]
}
```

**Querying with tag filter** (in `/api/qa`):
```json
{
  "question": "How to use the API?",
  "namespace": "my-docs",
  "tags": "(python|javascript)&api&!legacy"
}
```

**Supported Vector Stores**: Pinecone (Serverless and Pod) and Qdrant fully support tag filtering. Redis vector store is not affected (used only for caching/streaming).

**Implementation Details**: Tags are stored in vector store metadata under the `"tags"` field. Filter conversion happens automatically for different vector stores (Pinecone native filters, Qdrant via `build_filter()`). Works with all search types (`similarity`, `hybrid`, `mmr`) and reranking.

## System One API

### POST `/api/v1/systemone`

Typed, calibrated decisions instead of generated text, from any server speaking the Jev
wire protocol (`POST {url}/v1/systemone`): **TypeSafe Jev** (hosted), **Laya** via
`laya-serve` and **CLM** via `clm-serve` (self-hosted — profiles `laya` and `clm` of
`docker-compose-redis-tei-qdrant.yml`). The request carries a `state` and typed
questions; the answer gives each question a value with probabilities and confidence.
Module enabled by default (`ENABLE_SYSTEM_ONE`).

**Request**
```json
{
  "model": {"provider": "laya", "url": "http://laya-serve:8000", "name": "/models/laya-gare-ft"},
  "state": "The integration keeps failing for 3 days and I am losing sales.",
  "questions": {
    "department":  {"type": "choice", "instructions": "Which team should handle this",
                    "criteria": {"billing": "Payment issues", "technical": "Bugs or integration problems"}},
    "frustration": {"type": "score",  "instructions": "How frustrated", "criteria": ["calm", "frustrated", "angry"]},
    "is_urgent":   {"type": "noul",   "instructions": "The message conveys urgency"}
  },
  "parameters": {"max_len": 1024},
  "debug": false
}
```

| Field | Notes |
|-------|-------|
| `model.provider` | `jev`, `laya`, `clm` (`GET /api/v1/systemone/providers` lists them with their defaults) |
| `model.url` | server base url; default only for `jev` (`https://api.typesafe.ai`), required for self-hosted providers |
| `model.api_key` | required for `jev`; optional for `laya`/`clm` (their `LAYA_API_KEY`/`CLM_API_KEY`) |
| `model.name` | model/checkpoint; defaults: `jev-latest`, `clm-latest`, Laya chooses by language. Laya: `english`, `multilingual`, `typed-decisions` or a fine-tuned path served by `laya-serve` |
| `state` | text, object or list |
| `questions` | at least one. `noul` (yes/no, optional `criteria` `{"true","false"}`), `choice` (1–255 options), `score` (2–10 ordered levels) |
| `parameters` | provider-specific fields forwarded as-is (Laya: `lang`, `max_len`, `min_confidence`; CLM: `temperature`); cannot override `model`/`state`/`questions` |

Unknown fields, unknown question types or out-of-range option sets are rejected with 422.

**Response**
```json
{
  "provider": "laya",
  "model": "laya-rl-agent",
  "answers": {
    "department":  {"type": "choice", "choice": "technical", "confidence": 0.24,
                    "probabilities": {"billing": 0.22, "technical": 0.78}},
    "frustration": {"type": "score", "score": 1.14, "confidence": 0.53,
                    "probabilities": {"0": 0.02, "1": 0.83, "2": 0.16},
                    "legend": {"0": "calm", "1": "frustrated", "2": "angry"}},
    "is_urgent":   {"type": "noul", "noul": 0.8, "confidence": 0.8}
  },
  "usage": {"input_tokens": 134, "output_tokens": 0},
  "latency_ms": 41.3,
  "warnings": []
}
```
`raw` (the provider's full response) is added with `debug: true`.

**Errors** — never an empty 200: provider `401/403` → `401`; `400/422` → `422`; `429/503/529`
→ `503` (with `Retry-After` when given); other errors and an answer missing for a question → `502`;
unreachable server → `502`; timeout → `504`.

**Laya checks** — `laya-serve` (0.3.27) ignores an unknown model name and answers with the base
checkpoint chosen by language, with HTTP 200. When `model.name` is given, the response's `routing`
must name it, otherwise the call fails with `422` (a mistyped fine-tuned path never returns
base-model answers silently). Without `routing` (`LAYA_JEV_STRICT=1`) the response carries a
"non verificabile" warning; state truncation (`usage.truncated`) is reported in `warnings`.

---

## Tools Registry APIs

### GET `/api/tools`
Lists all available tools in the system.

**Response**:
```json
[
  {
    "name": "tool_name",
    "description": "Tool description",
    "parameters": {
      "param1": {
        "type": "string",
        "description": "Parameter description"
      }
    }
  }
]
```

---

## Knowledge Graph APIs (FalkorDB)

The Knowledge Graph module provides advanced graph-based retrieval using FalkorDB (Redis-based graph database). All endpoints are prefixed with `/api/kg-falkor/`.

### Utility Endpoints
- `GET /api/kg-falkor/health` - Check FalkorDB connection health
- `GET /api/kg-falkor/stats` - Get database statistics (node count, relationship count, etc.)
- `GET /api/kg-falkor/tasks/{task_id}` - Check status of an asynchronous task

### Node Management
- `POST /api/kg-falkor/nodes` - Create a new node
- `GET /api/kg-falkor/nodes/{node_id}` - Read node by ID
- `GET /api/kg-falkor/nodes` - List nodes (optional filters: label, namespace, index_name)
- `GET /api/kg-falkor/nodes/search` - Search nodes by text across searchable properties
- `PUT /api/kg-falkor/nodes/{node_id}` - Update node
- `PATCH /api/kg-falkor/nodes/{node_id}` - Partially update node
- `DELETE /api/kg-falkor/nodes/{node_id}` - Delete node

### Relationship Management
- `POST /api/kg-falkor/relationships` - Create relationship between nodes
- `GET /api/kg-falkor/relationships/{relationship_id}` - Read relationship by ID
- `GET /api/kg-falkor/nodes/{node_id}/relationships` - List relationships for a node (direction: incoming/outgoing/both)
- `PUT /api/kg-falkor/relationships/{relationship_id}` - Update relationship
- `PATCH /api/kg-falkor/relationships/{relationship_id}` - Partially update relationship
- `DELETE /api/kg-falkor/relationships/{relationship_id}` - Delete relationship

### Graph Operations
- `POST /api/kg-falkor/create` - Create/import knowledge graph from vector store namespace (async)
- `POST /api/kg-falkor/add-document` - Add a single document to existing knowledge graph and update community reports (async)
- `POST /api/kg-falkor/louvain-cluster` - Perform Louvain clustering with MinIO storage (async)
- `POST /api/kg-falkor/leiden-cluster` - Perform Leiden clustering (async)
- `POST /api/kg-falkor/hierarchical` - Perform Hierarchical Clustering (async)
- `POST /api/kg-falkor/community-analysis` - Perform community analysis (async)
- `POST /api/kg-falkor/optimize` - Deduplicate entity nodes via embedding similarity + DuckDB merge (async)
- `POST /api/kg-falkor/reimport` - Reimport graph from a MinIO Parquet snapshot (async)

### Search & QA
- `POST /api/kg-falkor/qa` - Community/Global search on community reports
- `POST /api/kg-falkor/hybrid` - Integrated hybrid search (Global + Local + Graph expansion)
- `POST /api/kg-falkor/advancedqa` - Advanced QA with context fusion, reranking, and adaptive expansion
- `POST /api/kg-falkor/agenticqa` - Agentic QA with iterative reasoning and tool usage
- `GET /api/kg-falkor/network` - Get network visualization data (nodes and relationships)
- `POST /api/kg-falkor/multimodal-search` - Multimodal search combining text and image embeddings

---

### `POST /api/kg-falkor/optimize`

Deduplicates entity nodes in a FalkorDB graph using embedding-based cosine similarity (SimSIMD) and a DuckDB merge plan. Near-duplicate entities are merged into a single canonical node; their `source_ids` (vector store references) are unioned, and all relationships are redirected. The optimised graph is saved as a Parquet snapshot on MinIO and then reimported into FalkorDB. Community reports are preserved without re-clustering.

> Runs as an async TaskIQ task when `ENABLE_TASKIQ=true`. Use `GET /api/kg-falkor/tasks/{task_id}` to poll status.

**Request body**

| Field | Type | Default | Description |
|---|---|---|---|
| `namespace` | string | required | Graph namespace |
| `engine` | Engine | required | Vector store configuration |
| `graph_db_name` | string | auto | FalkorDB graph name (computed from namespace + creation_prompt if not provided) |
| `creation_prompt` | string | `"generic"` | Must match the value used in `/create` |
| `similarity_threshold` | float | `0.92` | Cosine similarity above which two entities are merged. Range: 0.5–1.0. Recommended: 0.90–0.95. |
| `embedding_batch_size` | int | `256` | Entities embedded per LLM call. Raise for TEI/vLLM, lower for cloud APIs. |
| `dry_run` | bool | `false` | If `true`, computes and returns the merge plan without touching FalkorDB. |
| `webhook_url` | string | null | Called on task completion with the result payload. |
| `llm_key`, `llm`, `model` | string | — | LLM credentials and model (inherited from `QuestionAnswer`). |

**Example request**

```json
{
  "namespace": "asl-bari",
  "creation_prompt": "medical",
  "engine": {
    "name": "qdrant",
    "deployment": "local",
    "index_name": "asl-bari-index",
    "vector_size": 768
  },
  "similarity_threshold": 0.92,
  "embedding_batch_size": 256,
  "dry_run": false,
  "llm": "openai",
  "model": "text-embedding-3-small"
}
```

**Response (synchronous)**

```json
{
  "status": "success",
  "nodes_before": 33427,
  "nodes_after": 21083,
  "nodes_merged": 12344,
  "relationships_before": 41210,
  "relationships_after": 38965,
  "merge_pairs": 12344,
  "dry_run": false,
  "snapshot_timestamp": "20260426_152300"
}
```

**Response (dry_run=true)**

```json
{
  "status": "dry_run",
  "nodes_before": 33427,
  "nodes_after": 21083,
  "nodes_merged": 12344,
  "relationships_before": 41210,
  "relationships_after": 41210,
  "merge_pairs": 12344,
  "dry_run": true
}
```

---

### `POST /api/kg-falkor/reimport`

Wipes the current FalkorDB graph and reimports nodes + relationships from a previously saved MinIO Parquet snapshot. Useful for restoring after an optimize pass, reverting to an earlier version, or disaster recovery. Community reports stored in MinIO are optionally re-imported into FalkorDB.

> Runs as an async TaskIQ task when `ENABLE_TASKIQ=true`.

**Request body**

| Field | Type | Default | Description |
|---|---|---|---|
| `namespace` | string | required | Graph namespace |
| `engine` | Engine | required | Vector store configuration |
| `graph_db_name` | string | auto | FalkorDB graph name |
| `creation_prompt` | string | `"generic"` | Must match the original creation_prompt |
| `snapshot_timestamp` | string | null | Timestamp of the snapshot to restore (e.g. `"20260426_143000"`). If null, uses the most recent snapshot. |
| `preserve_community_reports` | bool | `true` | If `true`, community reports saved in MinIO are re-imported into FalkorDB. |
| `webhook_url` | string | null | Called on completion. |

**Example request**

```json
{
  "namespace": "asl-bari",
  "creation_prompt": "medical",
  "engine": {
    "name": "qdrant",
    "deployment": "local",
    "index_name": "asl-bari-index",
    "vector_size": 768
  },
  "snapshot_timestamp": "20260426_143000",
  "preserve_community_reports": true
}
```

**Response**

```json
{
  "status": "success",
  "nodes_imported": 21083,
  "relationships_imported": 38965,
  "community_reports_restored": 148,
  "snapshot_timestamp": "20260426_143000"
}
```

---

### MinIO Snapshot Storage Layout

The graph optimization pipeline uses the following MinIO bucket structure (bucket: `graphrag`):

```
graphrag/
├── checkpoints/{graph_name}/
│   └── window_{n:06d}.parquet      # Per-window extraction checkpoints (deleted on success)
├── community_reports/{graph_name}/
│   └── level_{n:02d}.parquet       # Community reports per Leiden level (saved after each clustering run)
└── graph_snapshots/{graph_name}/
    └── {timestamp}/
        ├── nodes.parquet            # All entity nodes (before or after optimization)
        └── relationships.parquet    # All relationships (before or after optimization)
```

Snapshots are created automatically by `/optimize` (before and after the merge). They can also be created manually or used as the source for `/reimport`.

---

For detailed request/response schemas and examples, refer to the [Knowledge Graph FalkorDB README](tilellm/modules/knowledge_graph_falkor/README.md).

---

## Temporal Digest APIs

Time-based document aggregation with digest generation and intelligent temporal/semantic routing.

Enable: `ENABLE_TEMPORAL_DIGEST=true` (default: enabled).

---

### POST `/api/digest/generate`

Generate temporal digests for one or more date windows.

**Request body:**

| Field | Type | Default | Description |
|---|---|---|---|
| `namespace` | `string` | required | Vector store namespace |
| `date_from` | `date` | required | Start date (ISO `YYYY-MM-DD`) |
| `date_to` | `date` | `date_from` | End date (inclusive) |
| `granularity` | `"daily"\|"weekly"\|"monthly"` | `"daily"` | Aggregation window size |
| `engine` | `Engine` | required | Vector store configuration |
| `gptkey` | `string` | required | LLM API key |
| `model` | `string` | `"gpt-4o-mini"` | LLM model for digest synthesis |
| `llm` | `string` | `"openai"` | LLM provider |
| `embedding` | `string` | `"text-embedding-3-small"` | Embedding model |
| `top_k` | `integer` | `1000` | Max chunks retrieved per window |
| `force_regenerate` | `boolean` | `false` | Re-generate even if digest exists |
| `domain` | `string\|null` | `null` | Domain prompt key (`pa_italiana`, `legal`, `generic`) |
| `system_prompt` | `string\|null` | `null` | Custom system prompt (overrides domain) |
| `date_metadata_field` | `string` | `"date"` | Payload field containing document date |
| `tags` | `string[]\|null` | `null` | Filter source chunks by tags |
| `webhook_url` | `string\|null` | `null` | URL notified on completion (TaskIQ async) |

With `ENABLE_TASKIQ=true`, returns immediately:
```json
{ "task_id": "...", "namespace": "...", "status": "queued", "message": "..." }
```

**Response (synchronous):**
```json
{
  "namespace": "asl-roma-1",
  "digests": [
    {
      "namespace": "asl-roma-1",
      "date_from": "2026-05-01",
      "date_to": "2026-05-01",
      "granularity": "daily",
      "content": "## Attività del 01/05/2026...",
      "chunk_count": 47,
      "act_types": { "acquisto_farmaci": 5, "assunzione_personale": 3 },
      "total_amount": 285000.0,
      "digest_vector_id": "a3f2c1b0-...",
      "already_existed": false
    }
  ],
  "total_chunks_processed": 47,
  "total_windows": 1,
  "skipped_windows": 0
}
```

---

### POST `/api/digest/query`

Query digests and/or raw chunks with explicit parameters.

**Request body:**

| Field | Type | Default | Description |
|---|---|---|---|
| `question` | `string` | required | Natural language question |
| `namespace` | `string` | required | Vector store namespace |
| `engine` | `Engine` | required | Vector store configuration |
| `gptkey` | `string` | required | LLM API key |
| `model` | `string` | `"gpt-4o-mini"` | LLM model |
| `llm` | `string` | `"openai"` | LLM provider |
| `embedding` | `string` | `"text-embedding-3-small"` | Embedding model |
| `date_from` | `date\|null` | `null` | Restrict retrieval to date range start |
| `date_to` | `date\|null` | `null` | Restrict retrieval to date range end |
| `query_mode` | `"auto"\|"temporal"\|"semantic"` | `"auto"` | Routing mode |
| `top_k` | `integer` | `5` | Number of results |
| `search_type` | `"similarity"\|"hybrid"` | `"similarity"` | Dense-only or dense+sparse |
| `sparse_encoder` | `string\|TEIConfig\|null` | `null` | Sparse encoder for hybrid search |
| `reranking` | `bool\|TEIConfig\|PineconeRerankerConfig` | `false` | Reranking strategy |
| `reranker_model` | `string` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local CrossEncoder model name |
| `reranking_multiplier` | `integer` | `3` | Candidate multiplier for reranking |
| `chat_history_dict` | `object\|null` | `null` | Conversation history (see below) |
| `max_history_messages` | `integer` | `10` | Max history turns to include in prompt |
| `date_metadata_field` | `string` | `"date"` | Payload field containing document date |
| `tags` | `string[]\|null` | `null` | Filter chunks by tags |

**`query_mode` values:**
- `auto`: Rule-based classifier detects temporal intent (IT+EN patterns). Logged as `[query_router] auto → 'temporal'|'semantic'`.
- `temporal`: Forces digest vector retrieval (filters `digest_type == "digest"`).
- `semantic`: Forces raw chunk search (filters `digest_type != "digest"`).

**`chat_history_dict` format:**
```json
{
  "0": { "question": "Cosa hanno fatto ad aprile?", "answer": "..." },
  "1": { "question": "E a marzo?", "answer": "..." }
}
```

**Response:**
```json
{
  "answer": "...",
  "query_mode": "temporal",
  "sources": [{ "digest_date_from": "2026-05-01", "chunk_count": 47, ... }],
  "digests_used": ["2026-05-01"],
  "chunk_count": 1
}
```

---

### POST `/api/digest/qa`

Agentic query — the LLM extracts date range and query mode from the free-form question and conversation history.

**Request body**: Same retrieval fields as `/api/digest/query` **except** `date_from`, `date_to`, `query_mode` (extracted automatically). Additional field:

| Field | Type | Default | Description |
|---|---|---|---|
| `today` | `date\|null` | server date | Reference date for relative expressions |
| `chat_history_dict` | `object\|null` | `null` | Conversation history for multi-turn context |

The agent:
1. Calls the LLM with a structured extraction prompt (today's date + conversation history)
2. Extracts `date_from`, `date_to`, `query_mode` as structured JSON
3. Executes the appropriate retrieval path
4. Returns the answer with extraction metadata

**Response:**
```json
{
  "answer": "La settimana scorsa l'ASL Roma 1 ha emesso...",
  "query_mode": "temporal",
  "sources": [...],
  "digests_used": ["2026-04-28", "2026-04-29"],
  "chunk_count": 2,
  "extracted_date_from": "2026-04-27",
  "extracted_date_to": "2026-05-02",
  "extracted_query_mode": "temporal",
  "agent_reasoning": "domanda aggregativa con riferimento temporale relativo 'la settimana scorsa'"
}
```

**LLM calls per request**: 2 (parameter extraction + answer synthesis).

---

### GET `/api/digest/{namespace}/{digest_date}`

Retrieve the pre-generated digest for a specific namespace and date.

**Path parameters:**

| Parameter | Type | Description |
|---|---|---|
| `namespace` | `string` | Vector store namespace |
| `digest_date` | `date` | Target date (`YYYY-MM-DD`) |

**Query parameters:** `engine_json` (JSON-encoded Engine), `gptkey`, `embedding`, `model`, `llm`, `date_metadata_field`.

Requires that a digest has already been generated for this date via `POST /api/digest/generate`.

---

### Temporal Digest — `additional_metadata` in PDF ingestion

When ingesting via `POST /api/pdf/scrape`, use `additional_metadata` to attach arbitrary key-value pairs to every chunk's payload. This is the recommended way to set the document date for temporal filtering:

```json
{
  "additional_metadata": {
    "date": "14/05/2026",
    "ente": "ASL Brindisi",
    "numero_atto": "DG-2026-0512"
  }
}
```

- `date` in `DD/MM/YYYY` format is auto-converted to ISO `YYYY-MM-DD`.
- All keys are merged into the payload of **every chunk** of the document.
- Keys in `additional_metadata` override the corresponding base metadata fields.

---

## Authentication

Many endpoints require a JWT token containing engine configuration.

**Token Format**: Passed as path parameter `{token}` in protected endpoints.

**Token Contents**: Engine configuration including:
- Vector store credentials (Pinecone/Qdrant)
- Index name
- Vector dimensions

**Caller authentication** is delegated to the Tiledesk platform: the service must be reachable only from its gateway, not from the internet.

### Restrictions on request-supplied URLs and configs

- **URLs fetched by the service** (`file_content`, `source`, `*_url`, `webhook`): only `http`/`https`. Loopback, link-local and cloud metadata addresses are rejected, also when reached through a redirect. Private networks are allowed unless `OUTBOUND_ALLOW_PRIVATE_NETWORKS=false`; `OUTBOUND_URL_ALLOWED_HOSTS` lists hosts that bypass the check. A local file path as `source` is rejected. Downloads larger than `OUTBOUND_MAX_RESPONSE_BYTES` (default 200 MB) are aborted. Browser scraping (`scrape_type` 2-5) applies the same URL check to every request the page makes (iframes, scripts, fetch); service workers are blocked. Text responses without a charset in `Content-Type` are decoded with the page's `<meta charset>`.
- **Crawling** (`type: "crawl"`): every page and redirect passes the same check; only the start origin (host and port) is followed, request headers are never sent to other hosts, pages are capped at 10 MB, `robots.txt` is honoured unless `ignore_robots=true`.
- **MCP servers** (`servers` in `/api/ask`, `/api/thinking`): only `streamable_http` and `sse`; `stdio` is rejected (422). The server `url` follows the same address rules as fetched URLs (a refused server is skipped and logged). Header values are never logged.
- **Graph labels / property keys** (Knowledge Graph FalkorDB APIs): must be identifiers (letters, digits, `_`); anything else is rejected.

---

## Data Models

### Engine
Vector store configuration.

```python
{
  "name": "pinecone" | "qdrant" | "milvus" | "redis",
  "type": "serverless" | "pod",  # Pinecone only
  "apikey": "string",  # Redis: the password (optional)
  "vector_size": 1536,
  "index_name": "index or collection name",
  "text_key": "text",  # optional. Pinecone default: "text" (serverless), "content" (pod). Set "content" on a serverless index migrated from a pod.
  "metric": "cosine",
  "host": "localhost",  # Qdrant, Milvus, Redis
  "port": 6333,  # Qdrant, Milvus, Redis (Redis default 6379)
  "deployment": "local" | "cloud",  # Qdrant, Milvus; Redis: "cloud" = TLS
  "database": "0"  # Milvus database; Redis: only 0 is accepted
}
```

#### Redis (`"name": "redis"`) — small datasets, minimum latency

A dedicated Redis 8 (or Redis Stack) with the Query Engine; not the `REDIS_URL` used by tilellm for queues and cache.

```json
"engine": {"name": "redis", "host": "redis-vectors", "port": 6379, "apikey": "password", "index_name": "kb"}
```

- **Dense similarity only**, cosine on an HNSW index (one index per namespace). `search_type: "hybrid"` and the
  sparse encoder are accepted but ignored: the search is the dense KNN (a warning is logged). No MMR.
- **Filters** (`tags`, metadata filters) work only on these metadata fields: `id`, `metadata_id`, `doc_id`, `source`,
  `type`, `tags`, `doc_type`, `file_name`, `digest_type`, `digest_granularity` (exact match, `$in`, `$nin`, `$ne`) and
  `chunk_index`, `page`, `date`, `digest_date_from`, `digest_date_to` and the fields in `REDIS_VS_EXTRA_DATE_FIELDS`
  (numbers or ISO dates: `$eq`, `$gt(e)`, `$lt(e)`, `$in`). A filter on any other field is rejected with an error
  (e.g. a digest `date_metadata_field` not listed there).
- **Size**: meant for namespaces up to about 100k chunks; the limit is the Redis memory (about 4-5 KB per chunk with
  1024-dimension embeddings, graph included). Tuning: `REDIS_VS_HNSW_*` in `.env.example`.
- A namespace keeps the embedding dimension it was created with: writing vectors of another size is an error.
- Not supported: RAPTOR, Redis Cluster, databases other than 0.

---

### LlmEmbeddingModel
Chat or embedding model configuration (dual-purpose — used for both `model` and
`embedding` fields across request bodies).

```python
{
  "provider": "openai" | "huggingface" | "ollama" | "google" | "cohere" | "voyage" | "vllm" | "anthropic" | "groq" | "tei" | "deepseek" | "openrouter",
  "name": "text-embedding-ada-002",
  "api_key": "string (optional)",
  "url": "string (optional)",
  "dimension": 1024,
  "custom_headers": {"header-name": "value"},  # optional
  "project": "string (optional, GCP project id — routes google provider to Vertex AI)",
  "location": "string (optional, GCP region for Vertex AI, e.g. europe-west8)",
  "provider_routing": {"order": ["azure", "openai"], "allow_fallbacks": true, "sort": "price"},  # optional, OpenRouter only
  "disable_thinking_mode": false  # optional, provider "vllm" only, default null (auto-inject)
}
```

`disable_thinking_mode` (provider `"vllm"` only): the `"vllm"` provider slot is used for
any custom OpenAI-compatible endpoint (self-hosted vLLM, but also e.g. Cerebras via a
custom `url`), not just genuine vLLM. By default (`null`/unset) every `"vllm"` request
gets `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` auto-injected —
required for Qwen3/thinking models actually served by vLLM (otherwise thinking consumes
all `max_tokens` and the response comes back empty). Some strict OpenAI-compatible
backends reject this as an unrecognized field with a 400 instead of ignoring it. **This
now self-heals automatically**: on that specific rejection the client retries once
without the field and remembers not to send it again, no config needed. Setting
`disable_thinking_mode: false` explicitly is only useful to skip that first failed
round-trip when you already know a given backend will reject it.

---

### ServerConfig (MCP)
MCP server configuration.

```json
{
  "transport": "sse | streamable_http",
  "url": "string (required)",
  "headers": {"header-name": "value"},
  "enabled_tools": ["all"],
  "parameters": {"tool_arguments": {"argument-name": "value"}},
  "protocol": "auto | legacy | 2026-07-28"
}
```

**`headers`** — arbitrary HTTP headers forwarded on every MCP request. Use this for:
- Provider API keys (`"x-api-key": "<key>"`)
- User-scoped identity (see Composio example below)

#### Composio integration

Composio requires the **user_id as a query parameter** in the URL and the **API key as an HTTP header**:

```json
"servers": {
  "composio": {
    "transport": "streamable_http",
    "url": "https://backend.composio.dev/v3/mcp/<composio-token>/mcp?user_id=<entity-id>",
    "headers": {
      "x-api-key": "<composio-api-key>"
    }
  }
}
```

| Parameter | Where | Description |
|---|---|---|
| `<composio-token>` | URL path | Composio MCP token (project-level) |
| `user_id` | URL query param | Composio entity/user ID for account lookup |
| `x-api-key` | HTTP header | Composio API key |

---

### ChatEntry
Conversation history entry.

```python
{
  "question": "string",
  "answer": "string"
}
```

---

### Citation
Source citation for answers.

```json
{
  "source_id": 1,
  "source_name": "https://example.com/doc",
  "source_file_name": "Home – Acme Corp"
}
```

| Field | Type | Description |
|---|---|---|
| `source_id` | `int` | Enumerated index of the source document in the retrieved context |
| `source_name` | `str` | Full URL or file path of the source |
| `source_file_name` | `str \| null` | Human-readable name from `metadata.file_name` (e.g. `"price-list.pdf"`, `"Home – Acme Corp"`). Use as link label: `[source_file_name](source_name)`. `null` if not present in metadata. |

---

### PromptTokenInfo
Token usage information.

```python
{
  "input_tokens": 100,
  "output_tokens": 50,
  "total_tokens": 150
}
```

---

## Configuration

### Environment Variables

**Required**:
- `REDIS_URL`: Redis connection URL

**Optional**:
- `ENABLE_PROFILER`: Enable performance profiling (`True`/`False`)
- `LOG_LEVEL`: Logging level (`DEBUG` | `INFO` | `WARNING` | `ERROR`)

## Error Handling

All APIs return standardized errors:

```json
{
  "detail": "Descriptive error message"
}
```

**Common Status Codes**:
- `200`: Success
- `201`: Resource created
- `204`: Success, no content
- `400`: Bad request (invalid parameters)
- `404`: Resource not found
- `422`: Validation error
- `500`: Internal server error
- `503`: Service unavailable

---

## Usage Examples

### Example 1: Index a Document

```bash
curl -X POST "http://localhost:8000/api/scrape/single" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "doc-001",
    "source": "https://example.com/doc.pdf",
    "content": "Document content to index...",
    "namespace": "my-docs",
    "tags": ["python", "api"],
    "embedding": "text-embedding-ada-002",
    "engine": {
      "name": "pinecone",
      "type": "serverless",
      "apikey": "your-api-key",
      "vector_size": 1536,
      "index_name": "tilellm"
    }
  }'
```

---

### Example 2: Query Knowledge Base

```bash
curl -X POST "http://localhost:8000/api/qa" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is RAG?",
    "namespace": "my-docs",
    "tags": "python",
    "gptkey": "your-openai-key",
    "model": "gpt-4o",
    "embedding": "text-embedding-ada-002",
    "engine": { /* engine config */ }
  }'
```

---

### Example 3: Convert PDF to Text

```bash
curl -X POST "http://localhost:8000/api/convert" \
  -H "Content-Type: application/json" \
  -d '{
    "file_name": "document.pdf",
    "file_content": "https://example.com/document.pdf",
    "conversion_type": "pdf_to_text"
  }'
```

---

### Example 5: Query LLM with MCP Tools

```bash
curl -X POST "http://localhost:8000/api/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Analyze this code repository",
    "llm_key": "your-openai-key",
    "llm": "openai",
    "model": "gpt-4o",
    "servers": {
      "github": {
        "transport": "sse",
        "url": "https://mcp-server.com/github"
      }
    },
    "tools": ["code-analyzer"]
  }'
```

### Example 6: Query LLM with Composio MCP (Gmail, etc.)

Composio requires the `user_id` as a URL query parameter and the API key as `x-api-key` header.

```bash
curl -X POST "http://localhost:8000/api/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "List my unread emails",
    "llm_key": "your-openai-key",
    "llm": "openai",
    "model": "gpt-4o",
    "servers": {
      "composio": {
        "transport": "streamable_http",
        "url": "https://backend.composio.dev/v3/mcp/<composio-token>/mcp?user_id=<entity-id>",
        "headers": {
          "x-api-key": "<composio-api-key>"
        }
      }
    }
  }'
```

---

## Semantic Cache APIs

The semantic cache reduces latency and LLM costs for recurring queries. Enable it per-request with `use_cache: true` in any `QuestionAnswer` payload. The cache uses L1 exact match and L2 cosine similarity (threshold: 0.90 by default, configurable via `CACHE_SIMILARITY_THRESHOLD` env var).

Cache is automatically invalidated when:
- A document is added/updated via `POST /api/scrape/single`, `POST /api/ingestion`, or `POST /api/pdf/scrape`
- A namespace is deleted via `DELETE /api/namespace/{namespace}/{token}`

### GET `/api/cache/stats`
Returns entry counts for the semantic cache.

**Query params**:
- `namespace` (optional): filter stats to a specific namespace

**Response**:
```json
{
  "available": true,
  "namespace": "my-bot",
  "semantic_entries": 42
}
```

---

### DELETE `/api/cache/namespace/{namespace}`
Manually invalidate all cache entries for a namespace.

**Response**:
```json
{
  "deleted": 15,
  "namespace": "my-bot"
}
```

---

**Environment variables**:

| Variable | Default | Description |
|----------|---------|-------------|
| `CACHE_SIMILARITY_THRESHOLD` | `0.90` | Cosine similarity threshold for L2 semantic match |
| `CACHE_TTL_EXACT` | `86400` | TTL in seconds for exact-match entries (24h) |
| `CACHE_TTL_SEMANTIC` | `21600` | TTL in seconds for semantic entries (6h) |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL (shared with TaskIQ) |

---

## Support

**Repository**: https://github.com/Tiledesk/tiledesk-llm

**Last updated**: 2026-04-07
