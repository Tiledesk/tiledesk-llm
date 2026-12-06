# **TILEDESK LLM - Changelog**

### **Authors**:
    * Gianluca Lorenzo
    * Andrea Sponziello
### **Copyright**: Tiledesk SRL


---
## [2026-12-06]
### 1.0.0-rc9 feat: GLiNER default for lgraph; dependencies update

- lgraph uses GLiNER as its default NER backend (`ner_backend: "gliner"`); spaCy is still available with
  `ner_backend: "spacy"`. Graphs built with spaCy keep their name: query them with `ner_backend: "spacy"`
  or rebuild them. The default `spacy_model` is now `xx_ent_wiki_sm`.
- Docker images with the graph extras download the GLiNER model at build time.
- Leiden community detection on updated libraries, with a fixed seed: community ids change on the next
  Leiden run, so regenerate community summaries after re-clustering a graph.
- `scrape_type: 3` returns the markdown of the page's main content.

---
## [2026-12-06]
### 1.0.0-rc8 feat: automatic sparse encoder on Qdrant

- New default `sparse_encoder: "auto"`. On Qdrant, new or empty collections use BM25; collections already
  indexed keep the encoder they were built with, so existing callers see no change. Other backends keep
  their current default.
- An explicit `sparse_encoder` still wins; on Qdrant it must match the collection.

---
## [2026-12-06]
### 1.0.0-rc7 feat: BM25 sparse encoder for Qdrant

- **BM25 hybrid search**: new `sparse_encoder: "bm25"` for Qdrant. Term weights are computed on CPU in a
  few milliseconds per document, with no model to download; the collection computes the IDF. Stemming
  language: `BM25_LANGUAGE` (default `italian`).
- A collection indexed with BM25 rejects the other sparse encoders, and a collection indexed with another
  encoder rejects BM25, both on ingestion and on queries, instead of returning wrong results.
- On Pinecone and Milvus `"bm25"` falls back to `"bge-m3"`.

---
## [2026-12-06]
### 1.0.0-rc6 feat: external PDF converter; chore: PDF libraries update; fix: embedding timeouts

- **PDF libraries update**: text extraction, page analysis and page rendering run on updated PDF libraries.
  Multi-column pages keep their columns apart, PDF processing is safe under concurrent requests, and the
  `mineru` value of `pdf_options.converter` is no longer available (use `docling` or `remote`).
- **External PDF converter**: new `pdf_options.converter: "remote"` sends the PDF to an external PDF → markdown
  service (`MD_SERVICE_URL`, `MD_SERVICE_API_KEY`, `MD_SERVICE_TIMEOUT`); the engine is chosen with
  `converter_options.engine`. Pages missing, duplicated or all empty in the answer make the job fail
  instead of indexing an incomplete document.
- **Embeddings**: PDF ingestion with a TEI embedding server no longer fails with a timeout when the server is
  under load (the timeout was 5 seconds instead of 60).
- **Docker**: the images install the exact dependency versions the tests run on (`uv.lock`).

---
## [2026-12-02]
### 1.0.0-rc5 feat: streaming with tools; fix: Claude 4.6+ thinking

- **Streaming with tools**: `/api/ask` and `/api/thinking` stream the answer also with MCP servers or tools
  (`stream: true`), with the same events as before; the text flows as it is written, also before a tool call.
  The final `completed` event is the same answer as without streaming.
- Optional `stream_tool_events: true`: one event per tool call and per tool result (tool name, argument names,
  outcome, duration, output size; never values), for audit and tracing.
- An error during the run ends the stream with a generic `status: "error"` event.
- **Claude thinking**: `/api/thinking` works with Claude 4.6 and later (Sonnet/Opus 5.x, Opus 4.7/4.8, Haiku 5.5,
  Fable): new `thinking.type: "adaptive"`; `enabled` + `budget_tokens` is converted where the model no longer
  accepts a budget; `reasoning_effort` sets the depth; the reasoning is returned as a summary. Before, these
  models answered with an error.

---
## [2026-12-01]
### 1.0.0-rc4 fix: compliance judge robustness, agentic session keys; feat: request ids in the logs

- Compliance: a number returned in an unexpected form by the judge (a list, text, NaN, Infinity) no longer
  makes the check fail with a 500, nor counts as maximum confidence; an answer cut at max_tokens keeps its
  complete fields and always goes to human review.
- Agentic compliance: the keys of embedding, model, vector store and reranker survive the session
  (encrypted); before, the tools received masked keys and every requirement ended "not verifiable".
- Chat clients are cached by their reasoning settings too (`thinking`).
- Every log line of a request carries `[p=<id_project> c=<request_id> a=<agent_id>]`; outgoing HTTP lines
  show the URL without query, credentials or path tokens; a JWT in the path is hidden in the access log.
- `agent_id` accepted by `/api/lgraph/qa`, `/api/raptor/qa` and the temporal digest `/qa`.

---
## [2026-11-12]
### 1.0.0-rc3

- **Docker image built from `uv.lock`**: the image now installs exactly the versions the tests
  run on (with hashes). Before, every build took the latest compatible release of each
  dependency: Playwright 1.65.1, released the day before, broke the 1.0.0-rc2 build.
  `libatomic1` added to the runtime image for newer Playwright drivers.
- **Dependencies**: langchain 1.5.0, langchain-core 1.8.0, langgraph 1.2.20, fastmcp 4.1.8
  (mcp 2.3.0 unchanged).

---
## [2026-11-12]
### 1.0.0-rc2

- **`/api/qa`**: new `prompt_token_info` with `input_tokens`, `output_tokens` and `total_tokens`,
  as in `/api/ask`; `prompt_token_size` (the total) is unchanged.
- **Agent tool calls are logged**: tool name, argument names, status, time and output size at
  INFO; argument values and a truncated excerpt of the output at DEBUG only.

---
## [2026-11-03]
### 1.0.0-rc1 — new major line (uv, Python 3.13, MCP 2026)

The 0.x line (Poetry, Python 3.12) continues on the `v0` branch (0.12.3, 0.13.0). HTTP API
changes are additive only: existing requests keep working. What changes for operators:

- **Build and runtime**: dependencies managed with uv (`uv.lock`), Python 3.13 in every
  Docker image, C compiler in the builder stage only; `.dockerignore` keeps secrets, VCS
  data, docs and tests out of the image. New settings are listed in `.env.example`.
- **MCP**: protocol 2026-07-28 negotiated per server (`langchain[mcp]` + `mcp` 2.3); only
  network transports for request-supplied servers; fixed tool arguments per server
  (`parameters.tool_arguments`); tool errors go back to the model.
- **API**: every `/api/<path>` endpoint is also served at `/api/v1/<path>`;
  `POST /api/v1/systemone` (Jev, Laya, CLM providers).
- **Ingestion**: `type: "crawl"` indexes a site from a start URL (same host, robots.txt,
  `max_depth`, `max_pages`, `crawl_file_types`); `POST /api/crawl/discover` lists what a
  crawl would index (`max_seconds`, default 5 minutes); hosts that fail at the connection
  level are skipped for a while (`UNREACHABLE_HOST_*`).
- **Vector stores**: Redis as a dense-only vector store for small datasets; Pinecone
  `text_key` can be set explicitly (serverless indexes migrated from pods) and is part of
  the client cache key; `get_chunks_by_index`.
- **Security**: request-supplied URLs, local paths, Cypher identifiers and MCP server
  configurations are validated; downloads capped while streaming; tokens kept out of logs;
  hidden text stripped from ingested content.
- **Compliance**: `agentic_compliance_checker` module (MCP server, evidence, criteria,
  report and trace); one evidence pipeline for every judge; rigor, retrieval and scoring
  fixes from a real tender review.
- **Performance and fixes**: lower latency on `/api/qa` and `/api/v2/qa`; Claude 5.x minor
  models; Cerebras `chat_template_kwargs` retry; Vertex AI cache key; cached chat clients no
  longer share `max_tokens`/`temperature`/`top_p`; TEI embeddings no longer block the event
  loop; Docling OCR engine selectable per request.
- **Dependencies**: langchain 1.4.8, langchain-core 1.7.4, langgraph 1.2.19, qdrant-client
  1.19.1, protego (robots.txt), fastapi 0.142 / starlette 1.7.

---
## [2026-09-15]
### 0.12.4-rc1 feat: `/api/compliance/v2/check/bulk` now accepts the client's real xlsx — no more bridge scripts

`requirements_xlsx_url` the end user directly provide the xlsx of the tender criteria,
making the transformation into YAML fully transparent (via requirements_xlsx_url,
deterministic, zero LLM) instead of a hand-maintained Python conversion script

---
## [2026-09-07]
### 0.12.3-rc1 fix: `/api/ask` returned 400 with `gemini-3.5-flash` — `ChatEntry.answer`

Gemini with Automatic Function Calling returns `AIMessage.content` as a list of text blocks
instead of a plain string; `ChatEntry.answer` only accepted `str`, so `ask_to_llm` crashed
with a pydantic `ValidationError` while updating chat history. Same normalization already
existed inline in `ask_reason_llm` for OpenAI's responses/v1 format but was never reused.
Fixed with a single shared helper, `_normalize_answer_content()`, applied at both call
sites. Tests: `tests/unit/controller/test_controller.py` (6 new tests).

### 0.12.3-rc1 feat: OpenRouter as an LLM provider

Merged from `feature/openrouter-integration` (tag `0.12.2-rc1`). OpenRouter reuses
`ChatOpenAI` with a different `base_url`; per-model provider routing and the unified
reasoning block travel as `extra_body` and are folded into the LLM cache key so routing
never leaks across clients. Tests: `tests/test_openrouter_routing.py`.

---
## [2026-08-03]
### 0.12.1-rc2 fix: pinned  mcp==1.26.0


---
## [2026-08-03]
### 0.12.1-rc1 fix: Claude Opus 5 / Sonnet 5 / Fable 5 / Opus 4.8 / Opus 4.7 rejected every request with "temperature is deprecated for this model"

Not a `langchain-anthropic` version issue (already on 1.4.0) — these five models removed
`temperature`/`top_p` from their API entirely and 400 on any explicit value. `get_llm_params()` in
`shared/llm_config.py` included `temperature` for every Anthropic model regardless of which one, so
all 7 `ChatAnthropic(...)` construction points across `shared/utility.py` (6) and
`shared/situated_context.py` (1) sent a parameter these models reject outright. Fixed with a single
model-aware choke point, `strip_unsupported_anthropic_sampling_params()`, called right before each
`ChatAnthropic()` construction; older Claude models (e.g. `claude-opus-4-6`) keep
`temperature`/`top_p` unchanged. Tests: `tests/unit/shared/test_anthropic_sampling_params.py`.
 

### feat: `/api/lgraph/community_summaries` now runs async via TaskIQ (was synchronous)

One LLM call per Leiden community blocked the HTTP request for graphs with many communities —
inconsistent with `/build` and `/leiden`, which already queue via TaskIQ. Now dispatches
`task_lgraph_community_summaries.kiq(...)` and returns `{task_id, status: "queued"}`, polled via
the existing `GET /api/lgraph/tasks/{id}`; response payload unchanged, just delivered async.
Tests: `tests/unit/modules/lgraph/test_community_summaries_async.py`.

---
## [2026-08-02]
### feat: situated-context enrichment concurrency is now configurable (`SITUATED_CONTEXT_MAX_CONCURRENT`)

Was hardcoded to 5 with no way to lower it; combined with TaskIQ's own concurrency this saturated
a RunPod LLM endpoint once. New env var, default unchanged (5) — mirrors `PDF_MAX_CONCURRENT`.
None of the 14 existing call sites passed `max_concurrent` explicitly, so they all inherit the new
configurable default without code changes.
Tests: `tests/unit/shared/test_situated_context_max_concurrent.py`.


### fix: vllm "thinking" models could silently return empty content outside situated-context

The `enable_thinking: False` workaround for thinking models (Qwen3 and similar spend all
`max_tokens` reasoning, leaving content empty) only existed in the situated-context enrichment
builder. Graph extraction/QA and other standard LLM calls routed through vllm had no such guard.
Added the same `extra_body` flag to the two standard (non-reasoning) LLM builders in
`shared/utility.py`; the dedicated reasoning builders used by `/api/thinking` are untouched on
purpose. Tests: `tests/unit/shared/test_vllm_enable_thinking.py`.


### chore: pin FalkorDB to v4.20.1 (was floating `:latest`)

The in-use version predates v4.18.1, which fixed a corrupted/misaligned RDB buffer bug
(use-after-free on release builds) matching the class of crash already documented for this
deployment.

---
## [2026-08-02]
### fix: `knowledge_graph_falkor/services/minio_storage.py` was a 1073-line byte-for-byte duplicate

Now inherits from `tilellm/shared/minio_storage.py::MinIOStorageService` instead of duplicating
it — 1073 → 432 lines, keeping only the 11 graph-specific methods (checkpoints, community
reports, graph snapshots). The 17 base upload/download/list/delete methods, including the
graceful-degradation `client` property, are now a single implementation instead of two that had
to be patched identically by hand (confirmed: this already happened once for the `confirm_destroy`
guard). Verified diff-clean before refactoring — the only real divergence was `delete_artifacts`'s
error message text, unified onto the base class's wording (zero callers of that method anywhere in
the codebase, so no behavior at risk). MinIO's optional-dependency behavior is unchanged: it lives
in the callers (`docx_processor.py`, `pdf_ocr/logic.py`, `community_graph_service.__init__` all
already catch unavailability and degrade gracefully), not in this class, and the constructor/
`client` property are inherited unmodified. Tests: 45 unchanged/fixed (2 test files patched `Minio`
at the old now-removed import location).

---
## [2026-08-02]
### feat: analytics audit — kb.content_indexed / kb.query_executed / ai.token_usage across lgraph, falkor, raptor, temporal_digest, api_v2

Every write endpoint now emits `kb.content_indexed` and every single-query read endpoint emits
`kb.query_executed`, matching the convention already used by `/api/scrape/single` and `/api/qa`.
Foreground LLM synthesis calls (one per request) also emit `ai.token_usage`/`ai.model_call`;
batch loops (many small LLM calls per request) emit `ai.token_usage` only, no `ai.model_call` per
item — same convention already established by the compliance judge.

Deliberately deferred: `ai.token_usage`/`ai.model_call` for `knowledge_graph_falkor` and
`temporal_digest`, whose LLM calls live several layers deep inside their service classes rather
than in the thin `logic.py` entry points — tracked as a documented ceiling, not silently dropped.

Found and fixed along the way: a dead `from cleo.ui import question` import in
`knowledge_graph_falkor/logic.py` was breaking that module's import whenever `cleo` isn't
installed — it had been silently blocking collection of the entire
`tests/unit/modules/knowledge_graph_falkor/` suite (0 tests ever ran in this environment).
Removing it surfaced 184 previously-uncollected tests, 28 of which fail on unrelated pre-existing
issues (tracked separately, not touched here).

Tests: new `test_analytics.py` in `lgraph`/`knowledge_graph_falkor`/`raptor`/`temporal_digest`
plus `api_v2/test_qa_analytics.py` (~44 tests). Design: `docs/MIGLIORIE_DA_FARE.md` P1#14/#15.

---
## [2026-08-01]
### feat: POST /api/v2/ingestion — unified ingestion, canonical MD+frontmatter form

New endpoint (`api_v2/controllers.py` + `api_v2/services/ingestion_v2_service.py`), same request
contract as the legacy `/api/ingestion` (untouched, still in production). Auto-detected type
routes to: the existing OCR/LLM-enrichment pipeline unchanged when `use_ocr=True`; legacy
`add_item`/`add_item_hybrid` for `regex_custom` (no canonical form defined for regex-delimited
chunks yet); everything else through `export_document()` → `write_extracted_document()`, giving
every chunk the same baseline provenance metadata (document identity + page/position/heading,
including a `file_name` field previously missing on this path) regardless of source file type.
PDF OCR is now decided per document (`classify_pdf`, previously wired but never called) instead
of a fixed default that could silently drop scanned content. Added a `url` converter (previously
unsupported by the canonical pipeline) and `situated_context` support on the write path (`ingest/
service.py` didn't apply it before). Dense-only vs dense+sparse indexing preserved
(`hybrid`/`sparse_encoder`). Emits `kb.content_indexed` analytics, matching every other indexing
path. Tests: `tests/unit/modules/api_v2/test_ingestion_v2_service.py` (14) plus additions to the
export/ingest converter and service test suites.

---
## [2026-08-01]
### feat: /api/lgraph/hybrid reports which seeds actually fed the PPR (`seeded_by`)

The vector-seeding step is wrapped in a try/except: on failure it silently falls back to
entity-only PPR, becoming response-shape-identical to plain /qa.

New `LGraphQAResponse.seeded_by: List[str]`, always populated (not gated by `debug`, unlike
`chunks_used`): reflects which seed sources actually had a non-empty seed list, not merely
attempted. Tests: `tests/unit/modules/lgraph/test_hybrid_search.py`.

---
## [2026-07-31]
### 0.12.0-rc1 fix: /api/ingestion routed every PDF into a dead-letter legacy queue

Found while importing a 118-document real-world batch: the 6 xlsx files were indexed,
the **112 PDFs vanished**. The API returned `200 {"status":"accepted", ...}` for all of
them, so nothing in the client-side log flagged a failure.

Root cause: `ItemSingle` didn't declare the PDF-pipeline fields (`use_docling`,
`strategy`, etc.), so Pydantic silently dropped them before building
`PDFScrapingRequest`. The pipeline-selection condition was therefore always false,
routing every request to the legacy path — an upload to object storage plus a Redis
list push with **no consumer anywhere in the codebase**. Documents stayed queued
forever.

Fix: default to the Docling/Taskiq pipeline unless the caller explicitly opts into the
legacy one; added `ItemSingle.pdf_options` with keys validated against
`PDFScrapingRequest` fields — an unknown key now raises HTTP 400 instead of being
ignored. Tests: `tests/unit/modules/test_ingestion_pdf_routing.py` (12).

### fix: ExcelLoader — malformed government-template spreadsheets

Real-world xlsx attachments broke extraction three ways: instruction rows before the
real header (row count varies per file, so a fixed offset doesn't work), fully-empty
columns padding chunks with over 80% unusable content, and wide tables losing their
header once split downstream. Fixed via header auto-detection over the first 10 rows,
`dropna` on fully-empty columns only, and size-based table splitting that reinjects the
header into every chunk. Tests: `tests/unit/tools/test_excel_loader_pa_templates.py`
(14).

---
## [2026-07-24]
### feat: POST /api/lgraph/hybrid — vector-seeded PPR + RRF fusion

New retrieval mode combining dense/sparse vector search with lgraph's graph-based PPR
reasoning: a same-question vector search returns top-K chunk ids, which seed the PPR
run alongside entity seeds; vector-rank and PPR-rank are then fused via reciprocal rank
fusion before LLM synthesis. Falls back to entity-only PPR if the vector search fails or
returns nothing.

Required exposing `chunk_ids` in `RetrievalChunksResult` across all vector-store
backends (Pinecone, Qdrant, Milvus) — the id was already read from the store but never
returned, which made vector-seeded PPR structurally impossible before this fix.

### fix: document/page provenance across /api/qa, lgraph and falkor /hybrid

Every chunk returned by a retrieval endpoint should be traceable to its source document
and page. Found and fixed 5 gaps, all the same pattern — metadata already available but
silently dropped before reaching the response: `regex_custom` not setting `file_name`;
`/api/qa` capturing `page_number` at ingest but never exposing it; `RepositoryQueryResult`
lacking a generic metadata passthrough; lgraph not propagating `page_number` through PPR;
falkor `/hybrid` missing source attribution entirely.

---
## [2026-07-23]
### fix: ingestion export/md — chunk provenance (page/position + document identity)

Two gaps fixed: document identity had no fallback to `file_name` when a file arrives via
base64 content without a `source` URL, so chunks were indexed without knowing which file
they came from; DOCX conversion was discarding `heading_path`/paragraph position already
extracted by the loader (DOCX has no real page concept, so a distinct `Block.position`
was added instead of fabricating a page number).

### feat: ingestion redesign F2 — POST /api/ingest/md (frontmatter → vector store)

Second phase of the ingestion redesign: ingests a document previously exported by
`/api/export/md` into the vector store via `repo.aadd_documents` (not `add_item`, whose
direct-content path silently drops `additional_metadata`). Table blocks route through
the existing adaptive table chunker; text blocks through
`RecursiveCharacterTextSplitter`. Note: hybrid indexing behavior is not uniform across
backends (pre-existing `aadd_documents` behavior, not introduced here). Tests: 20.

### feat: ingestion redesign F1 — POST /api/export/md (extraction, no vector store)

First phase of the `tilellm/modules/ingestion` redesign: document → Markdown with YAML
frontmatter, or lossless JSON, via a canonical `ExtractedDocument`/`Block` model with
round-trip-tested serializers. Converters for txt/md/csv/xlsx/pdf/docx. Purely stateless;
vector-store ingestion is the separate F2 phase. Tests: 45.

---
## [2026-07-22]
### feat: /api/thinking now supports MCP servers + internal tools (like /api/ask)

`/api/thinking` previously always called `ask_reason_llm` (no tool support). Now it mirrors
`/api/ask`: with `servers`/`tools` it runs the MCP agent, but with the **reasoning-capable**
chat model. Refactor (SOLID): the MCP agent cores (`ask_mcp_agent_llm` / `_simple`) are now
model-agnostic (no injector decorator); the simple-vs-complex routing lives in the shared
`_dispatch_mcp_agent`; two thin shims inject the model — `ask_mcp_agent` (`@inject_llm_async`,
for /ask) and `ask_mcp_agent_reason` (`@inject_reason_llm_async`, for /thinking). Both endpoints
share the exact same tool path. Tests: `tests/unit/controller/test_thinking_tools_routing.py`.

---
## [2026-07-16]
### 0.11.2-rc2 fix: scrape_type 0/1 indexed only the cookie banner on chrome-heavy pages

`_handle_trafilatura_scrape` used `favor_precision=True` unconditionally: on pages with tiny main
content and large nav/footer (e.g. PA portals) trafilatura discarded the content and kept only the
cookie banner. Now, when the precision extraction is shorter than 500 chars, extraction is retried
without `favor_precision` and the longer result wins. Tests: `tests/unit/tools/test_trafilatura_quality_guard.py`.

---
## [2026-06-30]
### 0.11.2-rc1 (feat: pdf_ocr md_simple — native markdown, image retrieval, LightOnOCR + MinerU converters)

**Native Docling markdown (`extract_md_simple: true`)** — replaced hand-assembled markdown with
`DoclingDocument.export_to_markdown(page_break_placeholder=...)` + `split_segment_pages`; lists,
inline formatting and reading order are now preserved correctly.

**Image retrieval via vector store** — LLM captions are merged back into image objects, each PNG is
uploaded to object storage (`MINIO_IMAGES_BUCKET`, compatible with AWS S3 via env-var), and captions
are indexed as separate vector-store documents (`chunk_type: image_caption`, `path` pointing to the
PNG). Gated by `include_images: true` + `index_images_to_vector_store: true` (both default). Failures
are soft (path left empty, caption still indexed). See §6 in `docs/PDF_INGEST_EXAMPLE.md`.

**Pluggable converter seam** — `converter_registry.py` (`PdfConverter` protocol + `ConverterResult`);
`converter_options` request field threads per-request engine config down to the converter.
- **`lighton` engine** (`lighton_converter.py`): rasterizes pages (PyMuPDF) → POST to an
  OpenAI-compatible vision endpoint. `endpoint_url` required in `converter_options`. No new dep.
- **`mineru` engine** (`mineru_converter.py`): local MinerU in subprocess (memory isolation); parses
  `content_list.json` → page bodies + PIL images + tables. Optional dep: `poetry install -E mineru`
  or `-E all`. Install absent → actionable error with hint.

**`export_md` flag** — uploads the assembled markdown to MinIO/S3 (`bucket_pdfs/{id}/{id}.md`) and
returns `markdown_path` in the result.

**`skip_ocr` flag** — passes `do_ocr=False` to Docling (native-digital PDFs only).

See `docs/PDF_INGEST_EXAMPLE.md` for curl examples of all new fields.

---
## [2026-06-17]
### 0.11.1-rc4 (feat: Compliance v2 — massive multi-operator evaluation)

**Massive batch evaluation across N operators** (`POST /v2/check/bulk`). One batch + list of namespaces 
(one Economic Operator each) → parallel check per operator, followed by **cross-operator proportional resolution** 
(range amplitude): the highest value gets the maximum score, and the others are scored proportionally. 
**Semi-automatic** proposal (flagged for human confirmation).

- **`services/bulk_check_service.py`** (new): `check_compliance_v2_bulk` (parallel orchestration 
  with `max_concurrent_operators`, reuses `check_compliance_v2` for each namespace 
  via `BulkComplianceRequestV2.to_operator_request`); `resolve_proportional` (pure, testable 
  function: `score = (q / q_max) × max_points`, `proportional_auto=True`, remains `human_review_required`).
- **judge** (`prompts/discretionary_judge.py`): new `measured_quantity` output (comparable numerical quantity 
  for proportional scoring); parsing implemented in `discretionary_check_service`.
- **`models_v2.py`**: `OperatorRef`, `BulkComplianceRequestV2` (+`to_operator_request`), `BulkOperatorReport`, 
  `BulkComplianceReport`; `DiscretionaryResult.measured_quantity` + `proportional_auto`.
- **`restituzione_xlsx_service.py`**: resolved proportional scoring now displays `<score> (to be confirmed)`.
- **`controllers_v2.py`**: `POST /v2/check/bulk` (json or massive restitution xlsx).


---
## [2026-06-15]
### 0.11.1-rc3 (feat: Compliance v2 — market-template taxonomy + restitution xlsx)

**Alignment with the market template `ipotesi tabella criteri.xlsx`** (business review + restitution). 3-value taxonomy:
`Tipo criterio` (Criterion type) = **Conformità (Compliance) / Tabellare (Tabular) / Discrezionale (Discretionary)** 
(resolves the naming collision of the term "Tabellare"): 
Conformità→`tabular`, Tabellare→`discretionary` (`on_off`|`proporzionale`), Discrezionale→`discretionary` (`variabile`).

- **`services/xlsx_taxonomy.py`** (new): single point of truth for taxonomy↔model mapping, modality deduction 
  from text (`ON/OFF`/`PROPORZIONALE`), cell helpers (SOLID — single responsibility).
- **`services/requirements_xlsx_service.py`**: review workbook rewritten based on the taxonomy + market template headers. 
  The parser **directly** reads a file containing only core columns (`Criterio`/`Tipo criterio`/`Punteggio previsto`): 
  modality is deduced from text, IDs are auto-generated; `Modalità`/`Obbligatorio`/`Solo revisione umana`/`ID` 
  columns are tolerated if missing.
- **`services/restituzione_xlsx_service.py`** (new): `RestituzioneXlsxService.build_workbook` renders the outcome 
  in the market template with an **Economic Operator** column; accepts a **list** of reports 
  (1 sheet per lot, rows **per criterion→operator**) → ready for multi-operator bulk processing.
- **`controllers_v2.py`**: new `POST /v2/check/xlsx` (downloadable single-operator restitution).
- **YAML → reviewable xlsx**: `POST /v2/requirements/to-xlsx` + `export_requirements_xlsx` 
  (deterministic, no LLM) — converts an existing requirements YAML into the review workbook, enabling 
  business operator review without running the extraction pipeline.
- **fix**: restored `YamlRequirementsLoader._load_from_url` (accidentally removed in rc2 → was 
  breaking the `requirements_yaml_url` branch of the check).


---
## [2026-06-15]
### 0.11.1-rc2 (feat: Compliance v2 — standardized xlsx round-trip for business review)

**Reviewable xlsx export + re-import into check** — business users do not read YAML: 
`POST /api/compliance/v2/requirements/extract` can now return a **standardized xlsx workbook** 
(`output_format=xlsx`, default `yaml`) — one sheet per lot, with a metadata block, a single 
table `Tipo | ID | Requisito/Criterio | Obbligatorio | Modalità | Punteggio massimo | Solo revisione umana | Note` 
and dropdowns for allowed values.

- **`tilellm/modules/compliance_checker/services/requirements_xlsx_service.py`** (new): 
  `RequirementsXlsxService.build_workbook` / `parse_workbook` — **deterministic round-trip (without LLM)**; 
  extraction warnings are rendered as guideline rows but ignored during import; `parse_workbook` 
  validates modality/score (ValueError → 400). `select_lot` handles lot selection.
- **`models_v2.py`**: `ExtractRequirementsRequest.output_format` (`yaml`|`xlsx`); 
  `ComplianceRequestV2.requirements_xlsx_url` (mutually exclusive with inline/url yaml) + `requirements_lot_id` 
  (lot selection on multi-lot xlsx).
- **`yaml_requirements_loader.py`**: new `_load_from_xlsx_url` branch (download max 10 MB, 
  deterministic parse, `select_lot`).
- **`controllers_v2.py`**: downloadable xlsx export from `extract`.


---
## [2026-06-14]
### 0.11.1-rc1 (feat: Compliance v2 — aggregate cross-operator report + reranking on discretionary path + citation audit + xlsx never-drop)

**Aggregate report (`POST /api/compliance/v2/reports/aggregate`)** — combines N v2 check reports (JSON) into a comparative table across operators, grouped by lot.

- **`tilellm/modules/compliance_checker/services/aggregate_report_service.py`** (new): `AggregateReportService` 
 (fetches reports, resolves operator from namespace or explicit label, groups by lot, handles scoring, deterministic 
 synthesis + optional LLM, extracts items for review); renderers `render_markdown`/`render_docx` 
 (python-docx)/`render_pdf` (reportlab); `render_report` with **Markdown fallback** if docx/pdf libraries are 
 missing (`X-Report-Format` / `X-Report-Warning` headers); `build_aggregate_report` DI entry point 
 (LLM resolved only if `synthesis_llm=true`).
- **`models_v2.py`**: `ReportSource`, `AggregateReportRequest` (output md/docx/pdf/json), `HumanReviewItem`, 
 `OperatorScore`, `LotComparison`, `AggregateReport`.
- **`pyproject.toml`**: added `reportlab ^4.2.0` for PDF export.

**Reranking on discretionary path** — previously applied only to tabular criteria. `ComplianceRequestV2` now includes 
the `reranker_config` property; `_evaluate_criterion` performs oversampling (`top_k × multiplier`) + `_rerank_chunks` 
with graceful fallback. Added `top_p` to `ComplianceRequestV2`/`ExtractRequirementsRequest` (`_create_llm_instance` 
reads it unconditionally).

**Citation audit** — `DiscretionaryResult.citation_attributed` + `ComplianceSummaryV2.citation_unattributed_count`; 
`⚠ unattributed citation` marker in Markdown. Strengthened judge prompt to enforce `source_chunk_index`/`evidence_text` 
when the requirement is found.

**XLSX never-drop** — `XlsxExtractionService.extract_requirements` returns `List[ExtractedLot]` (lot + warnings); 
criteria missing `max_points` are no longer discarded but kept with a placeholder and a warning for human review.


---
## [2026-06-13]
### 0.11.0-rc5 (feat: memory-bounded PDF conversion pipeline — crash-proof retry + degradation ladder for heavy PDFs)

**Problem**: heavy PDFs (e.g. conformity documents with a multi-page table of thousands of products)
OOM-killed the TaskIQ worker during Docling conversion. `SimpleRetryMiddleware` counts retries only
on exceptions — a SIGKILL raises nothing, the stream message is never XACKed, and the startup reclaim
re-publishes it with the original labels → infinite reprocessing loop.

#### Layer 1 — crash-proof attempt counter
**`tilellm/modules/pdf_ocr/services/attempt_tracker.py`** (new) — Redis counter
(`pdf_ocr:attempts:{ns}:{doc_id}`) incremented at task start, BEFORE the dangerous work, so it
survives worker death. `PDF_OCR_MAX_ATTEMPTS` (default 3); above it the task marks the doc failed,
sends the error webhook, and returns (ACK) instead of raising. Wired in
`task_executor/tasks.py::process_pdf_document_task`; counter cleared on success.

#### Layer 2 — subprocess isolation of Docling conversion
**`tilellm/modules/pdf_ocr/services/docling_subprocess.py`** (new) — conversion runs in a
single-worker spawn `ProcessPoolExecutor`; the child caches its converter (warm models across
segments). An OOM kill terminates only the child: the parent gets `ConversionProcessDied`, the
worker survives, normal retry logic applies. Pool self-heals after a kill. Per-segment timeout
`PDF_OCR_SEGMENT_TIMEOUT_S` (default 1800s) with hard child kill. DoclingDocument crosses the
process boundary via `export_to_dict()`/`model_validate()`.

#### Layer 3 — pre-flight profiling + segmented conversion
**`tilellm/modules/pdf_ocr/services/pdf_profiler.py`** (new) — PyMuPDF profile: pages, size,
dense pages. Thresholds: `PDF_SEGMENT_PAGE_THRESHOLD` (30), `PDF_SEGMENT_SIZE_MB` (20),
`PDF_DENSE_PAGE_WORDS` (1500).
**`tilellm/modules/pdf_ocr/services/pdf_segmenter.py`** (new) — splits heavy PDFs into page-range
sub-PDFs (`PDF_SEGMENT_PAGES`, default 20); each segment converts independently → peak RAM is
bounded by segment size, not document size. Page numbers corrected via `page_offset`, element
ids/order de-collided across segments.

#### Layer 4 — degradation ladder (attempt → strategy)
**`tilellm/modules/pdf_ocr/services/conversion_pipeline.py`** (new) — `select_plan(profile, attempt)`:
attempt 1 = full Docling (segmented if heavy); attempt 2 = light (no table structure, smaller
segments); attempt 3+ = native PyMuPDF (`process_pdf_native`, reused). Content is never truncated —
degradation reduces structural fidelity, not page coverage. Resulting quality recorded as
`extraction_quality` (`full` | `no_table_structure` | `degraded_native`) in chunk metadata,
task result and webhook payload.

#### Modified
- `markdown_extraction_agent.py` — `_extract_structure_node` uses the pipeline (no more in-process
  whole-document `converter.convert`); `_parse_docling_result` accepts a DoclingDocument +
  `page_offset`; new `_native_result_to_elements` adapter; `attempt` threaded through state.
- `pdf_ocr/logic.py` — `attempt` kwarg drives the ladder in both `process_pdf_markdown_extraction`
  and the default pipeline (attempt ≥ 3 forces `strategy='fast'`); `extraction_quality` added to
  chunk source metadata and result payload. Chunk metadata keeps `file_name`, `num_pages` and
  per-chunk `page` at every degradation level.
- `task_executor/tasks.py` — attempt-tracker wiring, terminal poison-pill path, counter reset.

#### Tests
**`tests/unit/modules/pdf_ocr/test_heavy_pdf_pipeline.py`** — 16 tests: profiler thresholds,
segmenter coverage/cleanup, strategy ladder, attempt tracker (fail-open), native adapter shapes,
run_conversion dispatch with segment offsets. Verified end-to-end: real Docling conversion in
subprocess + simulated OOM-kill → clean `ConversionProcessDied` + pool recovery.

---
## [2026-06-11]
### 0.11.0-rc4 (feat: Compliance Checker v2 — discretionary criteria scoring for Italian public procurement)

New module extension under `/api/compliance/v2/*`.  Existing v1 endpoints (`/api/compliance/*`) unchanged.

#### New endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/compliance/v2/check` | Full v2 check: tabular + discretionary scoring, returns `ComplianceReportV2` JSON |
| `POST` | `/api/compliance/v2/check/markdown` | Same check, returns Markdown table (⚠ marks for human-review criteria) |
| `POST` | `/api/compliance/v2/requirements/extract` | xlsx → YAML extraction (LLM-assisted, one document per lot) |

#### New files

**`tilellm/modules/compliance_checker/models_v2.py`** — v2 data models:
- `DiscretionaryMode` (StrEnum): `variabile`, `proporzionale`, `on_off`
- `DiscretionaryCriterion`: `id`, `text`, `mode`, `max_points`, `human_only`
- `TenderLotRequirements`: YAML root — tabular + discretionary requirements per lot; `from_yaml()`/`to_yaml()` with `mode="json"` for StrEnum-safe serialization
- `ComplianceRequestV2`: accepts `requirements_yaml` (inline) or `requirements_yaml_url` (URL), mutually exclusive; all v1 retrieval/LLM/reranking fields
- `DiscretionaryResult`: per-criterion output with `coefficient`, `score`, `measured_value`, `motivation`, `confidence`, `human_review_required`, `human_review_reason`, audit trail
- `ComplianceSummaryV2` / `TabularSummary`: aggregated counts; `from_results()` factory
- `ComplianceReportV2`: `tender + namespace + summary + tabular_results + discretionary_results`; `to_markdown()` generates Italian procurement table

**`tilellm/modules/compliance_checker/prompts/xlsx_extraction.py`** — LLM structured-output models and prompts for xlsx→YAML extraction:
- `_LLMTabularItem`, `_LLMDiscretionaryCriterion`, `_LLMLotExtractionResult`
- `XLSX_EXTRACTION_SYSTEM_PROMPT`: classifies rows as tabular vs discretionary, detects mode and `human_only` markers
- `XLSX_EXTRACTION_USER_TEMPLATE`

**`tilellm/modules/compliance_checker/prompts/discretionary_judge.py`** — Judge LLM prompt for per-criterion scoring:
- `DiscretionaryJudgeOutput`: `coefficient` (clamped 0–1), `measured_value`, `motivation`, `confidence`, `source_chunk_index`, `evidence_text`
- `DISCRETIONARY_JUDGE_SYSTEM_PROMPT`: anchored scale (0=absent, 0.25=inadequate, 0.5=sufficient, 0.75=good, 1.0=excellent)
- `build_judge_user_prompt()`: assembles message with mode-specific instructions

**`tilellm/modules/compliance_checker/services/yaml_requirements_loader.py`** — `YamlRequirementsLoader`: async download + parse YAML (inline or URL); size limit 1 MB.

**`tilellm/modules/compliance_checker/services/xlsx_extraction_service.py`** — `XlsxExtractionService`: download xlsx → openpyxl cell extraction → LLM structured output per sheet → `TenderLotRequirements`; sanitizes invalid mode (→ `variabile`) and `max_points ≤ 0` (skips criterion); size limit 10 MB.  `extract_requirements_di()` entry point decorated with `@inject_llm_chat_async`.

**`tilellm/modules/compliance_checker/services/discretionary_check_service.py`** — `DiscretionaryCheckService`: per-lot evaluation orchestrator:
- Tabular path: delegates to v1 `check_compliance` (its own DI decorators)
- Discretionary path: per-criterion retrieval via `repo.get_chunks_from_repo` + judge LLM call
- Human-review rules: `human_only=True`, no evidence found, `confidence < min_confidence`, `proporzionale` mode (cross-operator scoring)
- `check_compliance_v2()` entry point decorated with `@inject_llm_chat_async @inject_repo_async`

**`tilellm/modules/compliance_checker/controllers_v2.py`** — FastAPI router `router_v2` (prefix `/v2`), included in v1 `router` via `router.include_router(router_v2)`.

#### fix: situated_context silently skipped with vllm thinking models (Qwen3)

**Root cause**: Qwen3 and similar thinking models served via vllm enable thinking mode by default.
With `max_tokens=256` (the default for situated context), all tokens are consumed by the thinking
phase, leaving `content=null` or `content=""` in the response. `ctx` results empty → no enrichment.

**File**: `tilellm/shared/situated_context.py`

- `build_llm_from_config` — for `provider="vllm"`, adds `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` to `ChatOpenAI` constructor. Disables thinking mode so the model generates the response directly; non-thinking vllm models ignore the parameter silently.
- `_generate_situated_context` — added explicit `None` guard on `response.content` before `.strip()` to prevent `AttributeError` when content is null (silent exception → empty ctx).

---
## [2026-06-11]
### 0.11.0-rc3 (fix: Pinecone rejects null metadata fields on regex_custom ingestion)

**`tilellm/store/pinecone/pinecone_repository_serverless.py`** — `add_item` and `add_item_hybrid`, `regex_custom` branch:
- `MetadataItem(...).model_dump()` → `.model_dump(exclude_none=True)`: prevents optional fields (`namespace`, etc.) from being serialized as `null` in chunk metadata — Pinecone 400s with `"Metadata value must be a string, number, boolean or list of strings, got 'null'"`.
- Metadata merge expression hardened: `{k: v for k, v in {**document.metadata, **base_metadata}.items() if v is not None}` — filters any residual `None` values coming from `handle_regex_custom_chunk` fallback paths (e.g. `page_number: None` when no regex matches).


---
## [2026-05-27]
### 0.11.0-rc2 (fix: reranking logic to return full document context instead of single top chunk; feat: extended situated_context with DeepSeek support)


---
## [2026-05-19]
### 0.11.0-rc1 (feat: CacheConfig L1/L2/L4 granular control; feat: temporal_digest PA-ASL taxonomy + anomaly detection + LLM classifier + hierarchical rollup + community context; feat: lgraph community summaries dual storage FalkorDB + vector store)

#### TASK 1 — Cache granular control

**`tilellm/models/llm.py`** — Added `CacheConfig` Pydantic model with three independently toggleable levels:
- `L1: bool` — exact-match response cache (SHA256 key → Redis GET/SET, TTL 24h)
- `L2: bool` — semantic response cache (cosine similarity on stored embeddings, TTL 6h)
- `L4: bool` — embedding cache (transparent text→vector wrapper via `CachedEmbeddings`)
- `any_response_level` property: `L1 or L2`, used for early-exit in cache graph nodes.

`QuestionAnswer.use_cache` changed from `bool` to `Union[bool, CacheConfig]` with a `@field_validator("use_cache", mode="before")` that normalizes `True`/`False` shortcut → `CacheConfig(L1=v, L2=v, L4=v)` and plain dicts → `CacheConfig(**v)`. Fully backward-compatible at the API level.

**`tilellm/shared/cache/semantic_cache.py`** — `lookup()` and `store()` accept `check_l1/check_l2` and `store_l1/store_l2` boolean flags respectively. Early-return when no active level. L1 and L2 blocks individually gated.

**`tilellm/shared/embedding_factory.py`** — `CachedEmbeddings` wrapper now gated on `use_cache.L4`; wrapping skipped when `L4=False`.

**`tilellm/__main__.py`** — `/api/qa` endpoint uses `cache_cfg = question_answer.use_cache` (always `CacheConfig` post-validator). Embedding computed only when `cache_cfg.L2`. `lookup`/`store` called with per-level flags.

**`tilellm/agents/nodes.py`** — `cache_lookup_node` and `cache_store_node` use `cache_cfg.any_response_level` for early-exit; L2 embedding computed only when needed; `lookup`/`store` forwarded with per-level flags.

---

#### TASK 2-A — temporal_digest: PA-ASL domain prompt rewrite

**`tilellm/modules/temporal_digest/services/domain_prompts.py`** — Full rewrite of `pa_italiana` domain:
- `_PA_TAXONOMY` constant: 15-category taxonomy (LIQUIDAZIONE, DELIBERA_GARA, GARA_DESERTA, BANDO, PROCEDURA_NEGOZIATA, AFFIDAMENTO_DIRETTO, COMPENSO, ASSUNZIONE, INCARICO_PROFESSIONALE, ACQUISTO_FARMACI, ACQUISTO_DISPOSITIVI_MEDICI, RINNOVO_CONTRATTO, DELIBERA_PROGRAMMATICA, VARIAZIONE_BILANCIO, ALTRO).
- `_PA_SYSTEM` — mandatory **PUNTI DI ATTENZIONE** section with anomaly checklist: importi elevati, stesso fornitore più volte, gare deserte ripetute, CIG/CUP assenti su importi > €5000, liquidazioni in ritardo.
- `_PA_USER_TEMPLATE` — 5-section structured output (Quadro Generale, Acquisti e Forniture, Personale, Finanza e Bilancio, Punti di Attenzione).
- `_PA_QUERY_SYSTEM` — business-facing query prompt: zero "digest" terminology; refers to "rapporti sull'attività amministrativa".
- All domain dicts now expose `"query_system"` key used by `_query_temporal()` and `_query_semantic()`.

---

#### TASK 2-B — temporal_digest: digest_service major rewrite

**`tilellm/modules/temporal_digest/services/digest_service.py`**:

- **LLM act_type classifier** — `_classify_act_types()`: batches of 20 chunks sent to LLM; assigns PA taxonomy category to chunks missing `act_type` metadata. Controlled by `classify_act_types: bool` field in `DigestGenerationRequest` (default `True`; disable to reduce cost on high-volume batches).

- **Hierarchical rollup** — `_try_rollup()`: for weekly windows, synthesizes from existing daily digests; for monthly, from weekly (daily fallback if weekly coverage < 50%). Returns `None` if coverage below threshold, falling back to raw chunk aggregation.

- **lgraph community broadening** — `_fetch_chunks_from_lgraph()` extended: after DATE_IT entity match, also fetches community-sibling chunks (matched communities → `community_rows` query in FalkorDB) to broaden recall.

- **Community context injection** — `_fetch_community_context()`: queries `{namespace}__lgraph_communities` namespace in the vector store; prepends retrieved community summaries as additional LLM context when `use_lgraph=True`.

- **Evidence block** — `_build_evidence_block()`: headers use business vocabulary ("Atto", "Tipo", "Importo €"); amounts formatted as `€{float:,.2f}`.

- **Terminology cleanup** — `_query_temporal()` and `_query_semantic()` use `domain_prompts["query_system"]`; `_build_qa()` question prefixed with "atti amministrativi" instead of "digest".

**`tilellm/modules/temporal_digest/models/schemas.py`** — Added `classify_act_types: bool = Field(default=True)` to `DigestGenerationRequest`; updated `use_lgraph` description to mention community broadening and `__lgraph_communities` context.

---

#### TASK 2-C — lgraph: community summaries + community-aware PPR

**`tilellm/modules/lgraph/services/community_summarizer.py`** — New file. `generate_community_summaries()` entry point:
- Loads Leiden communities from FalkorDB (entities grouped by type + up to `max_chunks_per_community` chunk texts).
- Calls LLM (`_SUMMARIZE_SYSTEM` prompt) per community to produce a thematic summary (supplier clusters, procurement areas, personnel groups, etc.).
- Dual storage: **FalkorDB** `LCommunitySummary` node (MERGE) with `SUMMARIZES` edges to entities; **vector store** in namespace `{namespace}__lgraph_communities` as standard `Document` with metadata (`community_id`, `community_label`, `entity_count`, `source_namespace`, `summary_type: "community"`). Enables dense + sparse retrieval via standard RAG endpoints.
- `overwrite=False` skips communities that already have a summary node in FalkorDB.

**`tilellm/modules/lgraph/services/ppr_retriever.py`** — Added `ppr_community_aware_search()`:
- Runs standard PPR, then identifies `top_community_ids` from top-20 entity scores.
- Queries `chunk_community_map` from FalkorDB for community membership.
- Additive boost: `min(community_boost * len(shared_communities), 0.5) * score` (default `community_boost=0.15`).

**`tilellm/modules/lgraph/models/schemas.py`** — Added `LGraphCommunitySummarizationRequest` and `LGraphCommunitySummarizationResponse` models.

**`tilellm/modules/lgraph/logic.py`** — Added `_get_vector_repo_for_engine(engine)` async helper (direct repo instantiation bypassing `@inject_repo_async` for nested DI). Added `summarize_communities_lgraph(request)` decorated with `@inject_llm_chat_async`.

**`tilellm/modules/lgraph/controllers.py`** — Added `POST /api/lgraph/community_summaries` endpoint.

---
## [2026-05-18]
### 0.10.1-rc24 (feat: /api/v2/qa simplified agentic endpoint with optional guard/grader; fix: rag_node StreamingResponse in graph; fix: lgraph date filter findall tuple)

**`tilellm/modules/api_v2/controllers.py`** — rinominato l'endpoint agentico completo da `/qa` a `/query`; aggiunto `/qa` semplificato che usa `QASimpleRequest` e il nuovo `simple_app`. Helper `_build_response()` condiviso tra i due endpoint.

**`tilellm/modules/api_v2/models.py`** — `QASimpleRequest` (già presente): estende `QuestionAnswer` con `use_guard: bool = True` e `use_hallucination_grader: bool = True`.

**`tilellm/agents/workflow.py`** — aggiunto `simple_app`: workflow LangGraph ridotto per `/api/v2/qa`. Pipeline: `_start → [guardia] → intent_router → compliance_node | rag_core → [validatore] → fail_safe_node`. Routing dinamico tramite `_simple_guard_router` (salta `guardia` se `use_guard=False`) e `_simple_after_rag_router` (salta `validatore` se `use_hallucination_grader=False`). Il workflow completo `app` (con HyDE, cache, RAPTOR) rimane invariato per `/api/v2/query`.

**`tilellm/agents/nodes.py`** — `rag_node`: forza `stream=False` prima di chiamare `ask_with_memory`/`ask_hybrid_with_memory` quando `question_answer.stream=True`; il grafo richiede un `RetrievalResult` ispezionabile, non una `StreamingResponse`. `fail_safe_node`: gestione esplicita di `RetrievalResult` (`.model_dump()`), `JSONResponse` (`.body` bytes) e fallback a `{}` per qualsiasi altro tipo, evitando `AttributeError` su oggetti `StreamingResponse`.

**`tilellm/modules/lgraph/logic.py`** — `_filter_chunks_by_date`: corretto `date_re.findall(chunk.text)` → `date_re.finditer(chunk.text)` con `.group(0)`. `findall` con regex a gruppi catturanti restituisce tuple invece di stringhe, causando `TypeError: expected string or bytes-like object, got 'tuple'` in `_parse_it_date`.

---
## [2026-05-15]
### 0.10.1-rc23 (perf: /api/qa parallel init + retrieval_query propagation; fix: Docling GPU meta-tensor fallback + async linker)

**`tilellm/controller/controller.py`** — `ask_hybrid_with_memory`: `initialize_embeddings_and_index` and `create_contextualize_query` now run in parallel via `asyncio.gather`, saving one sequential LLM round-trip per request. Contextualized query is propagated as `retrieval_query` **before** `fetch_question_vectors` so the dense/sparse embedding is computed on the reformulated text (improves recall in chat-history sessions). When the query changes, `precomputed_query_embedding` is invalidated to prevent a stale semantic-cache hit. Removed stale Italian inline comments.

**`tilellm/controller/controller_utils.py`** — `fetch_question_vectors` and `fetch_question_vectors_nopar`: use `retrieval_query or question` as the text for both dense and sparse encoding.

**`tilellm/modules/pdf_ocr/services/docling_processor.py`** — `_init_docling`: added CPU fallback via `AcceleratorOptions(device="cpu")` when a `RuntimeError: meta tensor` is raised during GPU init. Prevents hard crashes on pods where the GPU memory state is stale after a prior OOM.

**`tilellm/modules/pdf_ocr/services/markdown_extractor.py`** — same CPU fallback pattern in `_init_docling`.

**`tilellm/modules/pdf_ocr/logic.py`** — `_generate_image_semantic_links` and `_generate_table_descriptions`: pass `graph_repository=None` to `ImageSemanticLinker`/`TableSemanticLinker` (both are sync-only; passing an `AsyncFalkorGraphRepository` caused `RuntimeWarning: coroutine 'update_node' was never awaited`).

---
## [2026-05-11]
### 0.10.1-rc19 (fix: TaskIQ double-processing of same document after worker crash)

Fixed a bug where a PDF document could be processed twice after a worker crash.

**Root cause**: when a worker crashes (e.g. OOM from concurrent Docling runs) between `"Task finished"` log and the Redis `XACK`, the stream message stays in PEL. On restart, `_startup_reclaim` re-queued it as a fresh `attempt 1/3` even if the task had already completed.

**`tilellm/modules/task_executor/broker.py`** — `_startup_reclaim`: before re-dispatching a PEL entry, checks if a result key already exists in Redis for that `task_id`. If found, only `XACK` is sent (no `XADD`). Logs `"già completato, solo ACK"` and tracks `total_skipped` in the startup summary.

**`tilellm/modules/task_executor/tasks.py`** — moved `"Task finished"` log outside the webhook block so it always appears; added comment documenting that `XACK` happens after this point.

**Recommendation**: set `PDF_MAX_CONCURRENT=1` on GPU pods to prevent the concurrent Docling OOM that triggers this condition.

---
## [2026-05-04]
### 0.10.1-rc17 (perf: RAM reduction for /api/pdf/scrape ingestion)

Reduces RAM consumption during PDF ingestion by eliminating per-task model reload, releasing PIL image data early, and forcing Python GC at task boundaries.

#### Fix A — `ProductionDocumentProcessor` singleton

- `tilellm/modules/pdf_ocr/services/docling_processor.py`: added module-level `_processor_instance` singleton and `get_or_create_processor()` async factory.
- Previously, every `/api/pdf/scrape` task instantiated a new `ProductionDocumentProcessor`, which calls `DocumentConverter.__init__()` and loads all Docling ONNX models (layout EfficientDet, TableFormer, RapidOCR) — 2-4 GB RAM per instantiation. Under concurrent load (multiple tasks dispatched by TaskIQ) this caused model copies to accumulate until GC ran.
- `get_or_create_processor()` uses double-checked locking (`asyncio.Lock`) to initialize once on first call and reuse across all subsequent tasks. Models stay resident; each task pays only the conversion cost.
- Removed `finally: await processor.close()` from `process_pdf_document_with_embeddings` in `logic.py` — the singleton must not have its Redis client closed between tasks.
- Removed `duckdb_conn.register(safe_table_name, df)` from `_process_single_table`: the registration kept Python DataFrame references alive inside the DuckDB connection for the process lifetime. The registered view was never queried in the current codebase; removed it and the `table_data['duckdb_table']` field.

#### Fix B — Release PIL image data after captioning

- `tilellm/modules/pdf_ocr/logic.py` (`_generate_image_captions`): sets `image_data['image_data'] = None` after converting the PIL Image to bytes and generating the caption. A 300 DPI A4 page as RGB numpy array ≈ 26 MB; a 50-page scanned PDF produces ≈ 1.3 GB of image data held unnecessarily for the rest of the task.
- Additional bulk cleanup in `process_pdf_document_with_embeddings`: after the image captioning block (regardless of `include_images` flag) iterates `result['images']` and sets `image_data = None` for any remaining PIL objects, covering the case where images were extracted by Docling but captioning was skipped.

#### Fix C — `gc.collect()` in `GpuCleanupMiddleware`

- `tilellm/modules/task_executor/broker.py`: added `gc.collect()` call immediately after `cuda_empty_cache_safe()` in `GpuCleanupMiddleware.post_execute`.
- Forces Python's cyclic garbage collector to run at task boundaries, releasing PIL objects, DataFrames, and LangChain document lists that may have cyclic references preventing prompt reference-count cleanup.

#### Files changed

`tilellm/modules/pdf_ocr/services/docling_processor.py`,
`tilellm/modules/pdf_ocr/logic.py`,
`tilellm/modules/task_executor/broker.py`

---
## [2026-05-04]
### 0.10.1-rc16 (perf: GPU load reduction for TaskIQ ingestion workers)

Reduces performance degradation on GPU pods running `/api/pdf/scrape` with a local SPLADE sparse encoder under sustained ingestion load.

#### `GpuCleanupMiddleware` — VRAM cache flush between tasks

- New `TaskiqMiddleware` in `tilellm/modules/task_executor/broker.py` that calls `torch.cuda.empty_cache()` after every task with `task_type` in `{"pdf_ocr", "scraping", "raptor_build"}`.
- PyTorch's caching allocator retains freed blocks for reuse across tasks; under sustained load with variable-length chunk inputs these accumulate and reduce the pool available for new allocations, eventually triggering OOM recovery (budget halving → slower batches → queue buildup). Flushing the cache at task boundaries — not per batch — resets the allocator to a clean state for the next task.
- Logs a `[GPU] cache flushed after <task_type>: freed X MB | VRAM Y → Z MB / <total> MB` line at `INFO` level after every flush. `freed > 0` indicates fragmented blocks were recovered; `freed ≈ 0` means the previous task left no cached blocks (normal for light tasks).
- `torch.cuda.empty_cache()` is a no-op when CUDA is not available — safe on CPU-only workers.
- `PDF_MAX_CONCURRENT` (env var, default `2`) limits how many PDF tasks enter the Docling pipeline simultaneously per worker process. Set to `1` on single-GPU pods to prevent two Docling instances from competing for VRAM. Note: TaskIQ dispatches all received tasks as async coroutines immediately (the "Task started" log fires before the semaphore), so seeing N task starts in the log does not mean N Doclings are running — only `PDF_MAX_CONCURRENT` tasks actually enter processing at a time.

#### Dedicated single-thread GPU executor — replaces `GLOBAL_GPU_LOCK`

The previous design used a process-wide `threading.Lock` (`GLOBAL_GPU_LOCK`) acquired per batch inside `asyncio.to_thread` workers. Under concurrent ingestion this caused thread pool growth (blocked threads accumulate in the default `ThreadPoolExecutor`) and lock contention latency.

The new design routes all local GPU inference through a single-thread `ThreadPoolExecutor`:

- **`tilellm/tools/_gpu_concurrency.py`**: new `_GPU_EXECUTOR = ThreadPoolExecutor(max_workers=1)` and `async def run_on_gpu(fn, *args, **kwargs)` coroutine. `GLOBAL_GPU_LOCK` retained as a no-op for backward compatibility.
- **`tilellm/tools/sparse_encoders.py`**: removed `GLOBAL_GPU_LOCK` from `_run_sparse_batched_with_oom_recovery`, `TiledeskSpladeEncoder.encode_queries`, `TiledeskBGEM3.encode_queries`, and `TiledeskBGEM3.encode_documents` (legacy path). Added `aencode_documents` and `aencode_queries` async methods to `TiledeskSparseEncoders`: local GPU encoders (SPLADE, BGE-M3) use `run_on_gpu`; TEI encoders use `asyncio.to_thread` (remote HTTP, must not block the GPU thread).
- **`tilellm/tools/reranker.py`**: removed `_gpu_lock = GLOBAL_GPU_LOCK` class attribute and `with self._gpu_lock:` from `_predict_local_with_oom_recovery`. `TileReranker.arerank_documents` now uses `run_on_gpu`. `PineconeReranker.arerank_documents` unchanged (remote API call).
- **All call sites** updated to `await encoder.aencode_documents(...)` / `await encoder.aencode_queries(...)`, eliminating the remaining sync calls that were blocking the event loop: `controller_utils.py` (`fetch_question_vectors`, `fetch_question_vectors_nopar`), `qdrant_repository_local.py` (×3), `pinecone_repository_serverless.py` (×3), `pinecone_repository_base.py` (×1), `milvus_repository.py` (×2).

#### Files changed

`tilellm/tools/_gpu_concurrency.py`,
`tilellm/tools/sparse_encoders.py`,
`tilellm/tools/reranker.py`,
`tilellm/controller/controller_utils.py`,
`tilellm/store/qdrant/qdrant_repository_local.py`,
`tilellm/store/pinecone/pinecone_repository_serverless.py`,
`tilellm/store/pinecone/pinecone_repository_base.py`,
`tilellm/store/milvus/milvus_repository.py`,
`tilellm/modules/task_executor/broker.py`

---
## [2026-05-03]
### 0.10.1-rc15 (feat: Temporal Digest — agentic query, hybrid search, reranking, history, multi-backend metadata filter)

Complete overhaul of the `temporal_digest` module with production-ready retrieval quality features and a new agentic query endpoint.

#### New endpoint: `POST /api/digest/qa` (agentic query)

- LLM extracts `date_from`, `date_to`, and `query_mode` from free-form natural language questions and conversation history (e.g. "cosa hanno fatto la settimana scorsa?" → `date_from: 2026-04-27`, `date_to: 2026-05-02`, `query_mode: temporal`).
- Relative date expressions resolved against server date or optional `today` field.
- Returns `extracted_date_from`, `extracted_date_to`, `extracted_query_mode`, `agent_reasoning` alongside the answer.
- 2 LLM calls per request: parameter extraction + answer synthesis.

#### Hybrid search + reranking in digest query

- `DigestQueryRequest` and `DigestAgentRequest` now support `search_type: "hybrid"`, `sparse_encoder` (`string` or `TEIConfig`), `reranking` (`bool`, `TEIConfig`, `PineconeRerankerConfig`), `reranker_model`, `reranking_multiplier`.
- When reranking is enabled, the semantic path fetches `top_k × reranking_multiplier` candidates and reranks via `TileReranker.arerank_documents()` before passing to the LLM.
- Temporal path also reranks digest candidates when `reranking` is set.

#### Conversation history

- `DigestQueryRequest` and `DigestAgentRequest` accept `chat_history_dict` (same format as `/api/qa`) and `max_history_messages`.
- History is prepended to the LLM prompt before the evidence block in both `_query_temporal` and `_query_semantic`.

#### `additional_metadata` in `POST /api/pdf/scrape`

- New `additional_metadata: Dict[str, Any]` field in `PDFScrapingRequest`.
- Arbitrary key-value pairs merged into every chunk's payload at ingestion time.
- `date` value in `DD/MM/YYYY` auto-converted to ISO `YYYY-MM-DD`.
- Applied at all 4 indexing paths: text chunks, table chunks, image captions, markdown pipeline.

#### `_metadata_filter` applied to all vector store backends

- `get_chunks_from_repo` now reads `getattr(question_answer, '_metadata_filter', None)` and applies it as a filter on all backends:
  - **Qdrant**: `FieldCondition` + `DatetimeRange` for ISO date strings (`_is_iso_date` guard).
  - **Pinecone serverless/pod**: MongoDB-style filter dict, merged with tags filter via `$and`.
  - **Milvus**: `build_filter` extended with `metadata_filter` parameter; `convert_to_expression` handles `{field: {$op: value}}` → Milvus string expressions.
- Fixes false-positive `already_existed: true` on digest generation (digests were not being found due to ignored type/date filters).

#### Query router observability

- `classify_query_debug(question)` returns `(mode, matched_pattern)`.
- `DigestService.query()` logs routing decisions: `[query_router] auto → 'temporal' | pattern=... | question=...`.

#### Bug fixes

- **`TiledeskSparseEncoders(None)` crash** in `aadd_documents`: `sparse_encoder` initialization and all sparse encoding steps are now conditional on `sparse_encoder is not None`.
- **Qdrant `DatetimeRange`**: `models.Range` only accepts floats; ISO date strings now routed to `models.DatetimeRange`.
- **`RetrievalChunksResult` missing `namespace`**: fallback objects in `_fetch_source_chunks` and `_fetch_digests` now include `namespace=qa.namespace`.
- **Duplicate digest vectors**: removed `skip_delete=True` from `_index_digest` — `aadd_documents` now deletes by `metadata_id` before inserting.
- **Evidence block date headers**: `_build_evidence_block` uses `digest_date_from`/`digest_date_to` as header for digest chunks (was showing empty `file_name`/`source`), giving the LLM explicit date context per digest.
- **Double embedding (Qdrant non-hybrid)**: `langchain_qdrant._validate_collection_for_dense()` was calling `embed_documents(["dummy_text"])` on every search. Non-hybrid path now bypasses LangChain `asearch` and calls `index.query_points()` directly.

#### Files changed

`tilellm/modules/temporal_digest/models/schemas.py`,
`tilellm/modules/temporal_digest/services/digest_service.py`,
`tilellm/modules/temporal_digest/services/query_router.py`,
`tilellm/modules/temporal_digest/logic.py`,
`tilellm/modules/temporal_digest/controllers.py`,
`tilellm/modules/pdf_ocr/models/pdf_scraping.py`,
`tilellm/modules/pdf_ocr/logic.py`,
`tilellm/store/qdrant/qdrant_repository_local.py`,
`tilellm/store/pinecone/pinecone_repository_serverless.py`,
`tilellm/store/pinecone/pinecone_repository_pod.py`,
`tilellm/store/milvus/milvus_repository.py`

---
## [2026-04-27]
### 0.10.1-rc14 (feat: RAPTOR performance optimizations)

Performance improvements across the entire RAPTOR hierarchical summarization pipeline, addressing the main throughput bottlenecks.

#### `tilellm/modules/raptor/services/raptor_service.py`
- **Parallelized LLM summary generation.** The per-cluster summary loop now uses `asyncio.gather()`, running all LLM calls for a level concurrently instead of sequentially. This reduces wall-clock time roughly proportional to the number of clusters per level.
- **Batched vector store writes.** Leaf-node indexing and summary-node indexing both previously issued one `aadd_documents([doc])` call per node. Each call now collects all documents first and issues a single `aadd_documents(all_docs)` call per phase, eliminating round-trip overhead.
- **UMAP+GMM offloaded to thread pool.** `RAPTORClustering.perform_clustering` is now wrapped in `asyncio.to_thread()`, preventing the CPU-bound UMAP dimensionality reduction and GMM fitting from blocking the event loop.

#### `tilellm/modules/raptor/utils/clustering.py`
- **Eliminated O(n²) float comparison in `perform_clustering`.** The previous implementation used `np.allclose` in a nested loop (`find_matching_indices`) to map local-cluster embeddings back to their original indices. The rewritten code tracks array indices directly through UMAP slicing operations, reducing complexity from O(n²·d) to O(n).
- **BIC early stopping in `get_optimal_clusters`.** GMM fitting previously tried all values from 1 to `max_clusters` (default: 50) unconditionally. The function now stops after 3 consecutive iterations without improvement, reducing the average number of fits from 50 to a fraction of that on typical RAPTOR inputs.

#### `tilellm/modules/raptor/repository/raptor_repository.py`
- **Added `batch_index_nodes`.** New method that builds all `Document` objects from a node list and delegates to a single `aadd_documents` call, used by `RaptorService` instead of looping `index_summary_embedding`.
- **Pipeline Redis deletes in `delete_tree`.** Node key deletions now execute in a single pipelined round-trip instead of one `await redis.delete()` per node.
- **MGET in `list_trees` and `get_tree_by_doc_id`.** Both methods previously fetched tree metadata with N individual `GET` calls after `scan_iter`. They now issue a single `MGET` for all scanned keys.

#### `tilellm/modules/raptor/controllers.py`
- **Parallelized `/summarize` endpoint.** The per-group LLM summarization loop in `_summarize_logic` now uses `asyncio.gather()`.

---
## [2026-04-26]
### 0.10.1-rc13 (feat: FalkorDB graph robustness, clustering fixes, entity deduplication, graph optimization)

A comprehensive set of fixes and improvements for the FalkorDB Knowledge Graph pipeline, addressing data loss during concurrent execution, incorrect clustering due to FalkorDB's internal result cap, LLM context-window saturation, and entity duplication across extraction runs.

#### Graph creation robustness

- **Fixed: node deletion during concurrent runs.**
  Two TaskIQ workers picking up the same graph-creation task would delete each other's work via the `delete_nodes_by_metadata` call at the start of a new run. Three complementary fixes:
  1. **Redis distributed lock** on `create_community_graph` prevents a second worker from entering the creation flow while one is already running. Lock key: `graph_lock:{graph_name}`, TTL controlled by `GRAPH_LOCK_TTL_SECONDS` (default: 86400 s / 24 h).
  2. **`retry_on_error=False`** on `task_falkor_graph_create`: TaskIQ's retry-on-error mechanism re-submitted the task with `overwrite=True`, which caused the wipe+restart cycle on transient failures. Auto-retry is now disabled; failures must be re-submitted explicitly.
  3. **Fixed `LIMIT 10000` bug** in `delete_nodes_by_metadata` (`async_falkor_repository.py` and `falkor_repository.py`): the deletion query ran only once, leaving nodes beyond the first 10 000 untouched. It now loops in batches until FalkorDB reports 0 deleted rows.

- **Added: MinIO checkpoint / resume for graph extraction.**
  If the TaskIQ worker is killed mid-extraction, the next run with `overwrite=False` resumes from the last completed window instead of restarting from scratch.
  - `MinIOStorageService.save_checkpoint(graph_name, window_idx, entity_node_map_delta, chunk_ids)` — saves a per-window Parquet file to `checkpoints/{graph_name}/window_{n:06d}.parquet`.
  - `MinIOStorageService.load_checkpoints(graph_name)` — aggregates all checkpoint files and returns `(entity_node_map, processed_chunk_ids, last_window_idx)`.
  - `MinIOStorageService.delete_checkpoints(graph_name)` — cleans up checkpoint files after a successful run.
  - `import_from_vector_store`: on `overwrite=False`, loads checkpoints to restore `entity_node_map` and skip already-processed chunks; saves a checkpoint after each window; deletes all checkpoints on completion.

#### Clustering robustness

- **Fixed: Redis lock on community report generation.**
  `generate_hierarchical_reports` is now protected by the same Redis lock (`graph_lock:{graph_name}`) used for graph creation, preventing concurrent clustering workers from triggering redundant cleanup and report deletion.

- **Fixed: `retry_on_error=False`** on all three FalkorDB clustering tasks: `task_falkor_louvain_cluster`, `task_falkor_leiden_cluster`, `task_falkor_hierarchical_cluster`. Prevents destructive re-runs on transient failures.

- **Fixed: FalkorDB `Query timed out` during clustering on large graphs.**
  The single `OPTIONAL MATCH` query for fetching the full graph caused a timeout on graphs with 30 000+ nodes (connection-level default: 1 s).
  - `_execute_query` now accepts an optional `timeout` parameter (ms), passed directly to `graph.query(..., timeout=timeout)`.
  - `get_all_nodes_and_relationships` rewritten as two separate queries (nodes then relationships, excluding `CommunityReport` nodes) with `query_timeout=300000` (5 minutes).

- **Fixed: FalkorDB `resultset_size=10000` cap truncating clustering input.**
  FalkorDB silently caps query results at 10 000 rows. On a 33 000-node graph both queries returned exactly 10 000 rows, causing Leiden to cluster a partial graph and produce 2 600+ spurious communities.
  Both queries in `get_all_nodes_and_relationships` now paginate with `SKIP $skip LIMIT 5000`, looping until the last page is shorter than the page size.

- **Added: configurable Leiden resolution and minimum community size.**
  `GraphClusterRequest` now exposes:
  - `resolutions: Optional[List[float]]` — per-level resolution `[L0, L1, L2]`. Defaults to `[0.05, 0.15, 0.35]` (lowered from the previous hardcoded `[1.2, 0.8, 0.5]`), producing fewer and larger communities on sparse graphs.
  - `min_community_size: int` (default: 8) — communities below this threshold are discarded without generating a report.

- **Fixed: LLM context-window saturation during community report generation.**
  `_generate_community_report_igraph` now caps prompt content via `max_prompt_chars` (default: 18 000 chars ≈ 4 500 tokens). Entity descriptions are truncated to 200 characters each; entities get 2/3 of the budget and relationships 1/3; excess items are replaced by a `[... N more not shown]` marker.
  `GraphClusterRequest` exposes `max_community_prompt_chars: int` (default: 18 000) so callers can tune it per-request for smaller-context models.

#### Entity deduplication (Level 1 + Level 2)

Root cause of graph sparsity: each extraction run created new nodes for every entity, even if an identical or near-identical node already existed in the graph, inflating node counts, breaking connectivity, and causing Leiden to detect thousands of isolated communities.

- **Level 1 — Name normalization.**
  Added `AsyncFalkorGraphRepository._normalize_name(name)` → `name.strip().lower()`. All `entity_node_map` keys are now normalized, so "ASL Bari", "asl bari", and " ASL Bari " resolve to the same node. Applied in `batch_create_nodes` (UNWIND path and individual-create fallback) and `batch_create_relationships` (source/target lookup).

- **Level 2 — Pre-load existing nodes before extraction.**
  Added `AsyncFalkorGraphRepository.load_entity_name_map(namespace, graph_name)` — paginates the graph in batches of 5 000, returning `normalized_name → node_id` for all existing non-`CommunityReport` nodes.
  In `import_from_vector_store`, when `overwrite=False`, the entity map is pre-populated from the graph before the window loop. Checkpoint data (if present) is merged on top as the more recent source of truth.

- **Deduplication during window loop.**
  `batch_create_nodes` now accepts `existing_entity_node_map`. Entities whose normalized name already appears in it are skipped (no `CREATE` issued) and their existing `node_id` is returned directly. Callers pass the current `entity_node_map` on every window, so entities seen in window 1 are not re-created in window 400.

#### Graph optimization and reimport

- **Added: `POST /api/kg-falkor/optimize` — embedding-based entity deduplication.**
  New `GraphOptimizer` service (`services/graph_optimizer.py`) runs the full pipeline as an async TaskIQ task:
  1. Export the full graph from FalkorDB → Parquet bytes.
  2. Batch-embed all entity `name: description` strings via the configured LLM embedder (optimised for TEI/vLLM).
  3. Find near-duplicate pairs with **SimSIMD** `cdist` (cosine, chunked at 2 000 rows to cap peak memory) + Union-Find transitive grouping.
  4. Build the merge plan with **DuckDB** (used as in-memory SQL engine via pandas bridge): canonical nodes get unioned `source_ids` (vector store references preserved), relationships are redirected and deduplicated.
  5. Save the optimised snapshot to MinIO (`graph_snapshots/{graph_name}/{timestamp}/`).
  6. Wipe FalkorDB and reimport from the optimised snapshot. Community reports are restored from MinIO as-is — no re-clustering required.
  - `dry_run=true` returns the merge plan stats without touching FalkorDB.
  - `similarity_threshold` (default 0.92) and `embedding_batch_size` (default 256) are API parameters.

- **Added: `POST /api/kg-falkor/reimport` — restore graph from MinIO snapshot.**
  Wipes FalkorDB and reimports nodes + relationships from any saved snapshot (latest by default, or a specific `snapshot_timestamp`). Community reports optionally restored from MinIO. Useful for rollback after a failed optimization, version management, or disaster recovery.

- **Added: Community reports persisted to MinIO Parquet per Leiden level.**
  After each Leiden level in `_generate_hierarchical_reports_locked`, community reports are saved to `community_reports/{graph_name}/level_{n:02d}.parquet` via `MinIOStorageService.save_community_reports`. This makes reports available for the reimport pipeline without re-clustering.

- **Added: MinIO graph snapshot API** (`save_graph_snapshot`, `load_graph_snapshot`, `list_graph_snapshots`) in `MinIOStorageService`.
  Path: `graph_snapshots/{graph_name}/{timestamp}/nodes.parquet` and `.../relationships.parquet`.

- **New schemas**: `GraphOptimizeRequest`, `GraphOptimizeResponse`, `GraphReimportRequest`, `GraphReimportResponse`.
- **New TaskIQ tasks**: `task_falkor_optimize_graph`, `task_falkor_reimport_graph` (both `retry_on_error=False`).

---
## [2026-04-25]
### 0.10.1-rc12
- Added: **Situated Context Profiles** support. Prompts for Contextual Retrieval can now be stored as YAML files in `tilellm/shared/profiles/situated_context/`.
- Added: New `determina.yaml` profile optimized for administrative acts, helping Knowledge Graph extraction by anchoring facts to dates and document IDs.
- Improved: Global support for `profile` and `custom_prompt` in `SituatedContextConfig` across all ingestion pipelines (PDF OCR, DOCX) and repositories (Qdrant, Pinecone, Milvus).
- Fixed: Double description noise in PDF OCR. The system now intelligently skips redundant situated context LLM calls for tables and images that already have semantic descriptions.
- Fixed: `TypeError` in `top_p_range` validator in `tilellm/models/llm.py` when `top_p` is None.

## [2026-04-24]
### 0.10.1-rc11
- Fixed: Semantic cache validation error in `POST /api/qa` where `RetrievalResult` failed due to missing required `namespace` field.
- Improved: Robust result extraction for caching. The system now correctly handles `JSONResponse` objects from the controller, preventing empty or failed results from being stored in Redis.
- Added: New fields `cache_level` and `cache_similarity` to `RetrievalResult` model.
- Improved: Cache metadata mapping in both `/api/qa` and `/api/v2/qa` (LangGraph). Hits now return explicit cache level ('exact' or 'semantic') and similarity score in the JSON response.
- Fixed: LangGraph `cache_lookup_node` and `cache_store_node` now correctly inject `namespace` and handle serialization using `jsonable_encoder`.

---
### 0.10.1-rc10
- Added: `table_chunker.py`



---
## [2026-04-23]
### 0.10.1-rc5 (feat: HTML page title as file_name + source_file_name in citations)

Two complementary improvements for UX-friendly source attribution on HTML content:

#### HTML page title as chunk `file_name`
For web pages (all `type=url` scrape paths), `metadata.file_name` is now set to the text of the HTML `<title>` tag instead of the URL basename. A URL like `https://example.com/products/123` would previously produce `"123"` as the label; it now produces `"Product Alpha – Acme Store"`. The title is extracted from the raw HTML, so no extra network request is needed.

- Added: `_extract_html_title(html: str) -> str` helper in `tilellm/tools/document_tools.py` — parses `<title>` via BeautifulSoup (already available), returns empty string on failure.
- Changed: `_handle_trafilatura_scrape()` — sets `file_name` on all returned docs (text + table) from the `<title>` of the downloaded HTML. Covers scrape_type 0 and 1.
- Changed: `handle_chromium_loader()` — builds a `{url → title}` map from `raw_htmls` before transformation; applies `file_name` to all resulting docs by matching `source`. Covers scrape_type 3 and 4.
- Changed: `scrape_page()` — sets `file_name` on text and table docs from `<title>` of Playwright-fetched HTML. Covers scrape_type 2.
- Changed: `scrape_page_complex()` — same pattern. Covers scrape_type 5.
- Changed: `scrape_page_fallback_selectors()` — same pattern. Covers the robust fallback path.
- Unchanged: `handle_unstructured_loader()` (rare fallback) — `file_name` still falls back to URL basename via repository safety net. Acceptable; UnstructuredURLLoader does not expose raw HTML.

#### `source_file_name` in `Citation`
Added `source_file_name` to the `Citation` object returned when `citations=true`. The field contains the human-readable file or page name stored in `metadata.file_name` at ingestion time (e.g. `"price-list.pdf"`, `"Home – Acme Corp"`). Useful for building labelled links in UX (`[source_file_name](source_name)`) instead of exposing raw URLs. The field is `null` when metadata is absent. Fully backward-compatible — existing consumers that ignore unknown fields are unaffected.

- Changed: `tilellm/models/schemas/retrieval_schemas.py` — added `source_file_name: Optional[str] = None` to `Citation`.
- Changed: `tilellm/controller/controller_utils.py` — `extract_ids_sources()` now builds a `{source_url → file_name}` map from retrieved document metadata; `format_result()` populates `Citation.source_file_name` via this map (post-LLM enrichment, no prompt change required).

---
## [2026-04-22]
### 0.10.1-rc4 (fix: situated context regression on per-row table chunks)

Fixed a retrieval regression introduced when `situated_context` was enabled on table data: per-row chunks all received the same generic table-level description, causing near-identical embeddings and making row-level retrieval unreliable.

- Added `_SITUATED_CONTEXT_TABLE_ROW_PROMPT` — a dedicated prompt for `element_type=table_rows` chunks that generates a specific natural-language sentence for each row referencing its actual cell values (e.g. *"Product Alpha (SKU: A001) costs €9.99."*). Previously, all rows shared one table-level description → embeddings collapsed → queries like *"price of product X"* returned wrong rows.
- Fixed `doc_context` selection for table chunks: `enrich_chunks_with_situated_context` now uses `metadata["source"]` (the source URL) instead of the first 150 characters of pipe-delimited markdown content, which was useless as document context.
- Added 12 unit tests in `tests/unit/shared/test_situated_context_table.py` covering prompt routing by `element_type`, source URL as doc_context, uniqueness of per-row responses, and integration with `enrich_chunks_with_situated_context`.

---
### 0.10.1-rc3 (table-aware web ingestion)

Optimization of the ingestion pipeline for web pages containing HTML tables (product catalogs, price lists, data tables). Tables are now preserved as structured chunks instead of being fragmented by the generic text splitter.

#### New files
- Added: `tilellm/modules/ingestion/table_chunker.py` — centralised table splitter with three strategies:
  - `atomic` — one chunk per table, always.
  - `per_row` — one chunk per data row, header repeated in each chunk. Best for product-catalog queries ("give me product X").
  - `adaptive` (default) — atomic if total table size ≤ `max_table_chars` (default 8 000 chars ≈ 2 000 tokens), split by row groups otherwise. Balances cost and retrieval quality.
  - Each chunk carries enriched metadata: `element_type` (`"table"` or `"table_rows"`), `chunk_type="table"`, `col_names`, `table_index`, `row_range` (string `"start-end"`, Pinecone-compatible), `total_rows`, `row_index`.
  - Fallback: if markdown parsing fails, returns the document intact (graceful degradation).

#### Modified files
- Changed: `tilellm/models/llm.py` — new `TableOptions` Pydantic model (`enable`, `strategy`, `max_table_chars`, `header_repeat`). Added `table_options: Optional[TableOptions] = None` to `ItemSingle`. Default `TableOptions()` applies adaptively with zero config; `{"enable": false}` restores previous behaviour.
- Changed: `tilellm/models/__init__.py` — exports `TableOptions` and `SituatedContextConfig`.
- Changed: `tilellm/tools/document_tools.py`:
  - `_extract_html_tables` — fallback when `tabulate` is not installed now produces proper pipe-delimited markdown natively (previously fell back to `df.to_string()` which has no `|` delimiters and broke downstream parsing).
  - `handle_chromium_loader` — captures raw HTML before the transformer runs; calls `_extract_html_tables(raw_html, url)` and appends table Documents to the result. Covers **scrape_type 3** (Html2TextTransformer) and **scrape_type 4** (BeautifulSoupTransformer), which previously discarded table structure entirely. scrape_type 0/1/2/5 already extracted tables; behaviour unchanged.
- Changed: `tilellm/store/pinecone/pinecone_repository_serverless.py` — `chunk_documents`: if `element_type == "table"` and `table_options.enable=True`, routes to `split_table_document` instead of `chunk_data_extended`. Non-table documents follow the existing splitter path unchanged.
- Changed: `tilellm/store/qdrant/qdrant_repository_local.py` — same bypass as above.
- Changed: `tilellm/store/milvus/milvus_repository.py` — same bypass as above.
- Changed: `tilellm/shared/situated_context.py`:
  - Added `_SITUATED_CONTEXT_TABLE_PROMPT` — table-aware prompt that injects `col_names` and instructs the LLM to describe the table's topic and data type (e.g. *"Product pricing table with columns SKU, Name, Price; this row describes product X."*).
  - `_generate_situated_context` now accepts optional `chunk_metadata: dict` and selects the table prompt when `element_type` is `"table"` or `"table_rows"`.
  - `enrich_chunks_with_situated_context` passes each doc's metadata to `_generate_situated_context` — fully backward-compatible (existing callers without table metadata use the original generic prompt).


With `strategy="per_row"`, each product row becomes an independent chunk with its header repeated — optimal for queries like *"what is the price of product X?"*. With `strategy="adaptive"` (default), small tables remain as a single chunk and large ones are split by row groups.

---
## [2026-04-12]
### 0.10.1-rc2 (unified ingestion — auto type detection)
- Added: `tilellm/models/document_type.py` — `DocumentType(str, Enum)` with 11 canonical values: `auto`, `url`, `pdf`, `docx`, `text`, `txt`, `md`, `xlsx`, `xls`, `csv`, `regex_custom`. Extends `str` so all existing string comparisons in repositories are backward-compatible without modification.
- Added: `tilellm/modules/ingestion/type_detector.py` — deterministic, zero-cost (no network, no LLM) auto-detection with 6-level priority chain: (1) magic bytes from base64 `file_content` — PDF (`%PDF`), OLE2/XLS (`\xD0\xCF\x11\xE0`), ZIP-ambiguous DOCX/XLSX falls through; (2) extension from `file_name`; (3) extension from `source` URL path (query-string/fragment stripped); (4) URL heuristic — `http(s)` source with no known file extension → `url`; (5) direct text content (`content` field, no source) → `text`; (6) no signal → `None`. Public API: `detect_document_type(source, content, file_name, file_content)` and `resolve_item_type(current_type, ...)`.
- Changed: `ItemSingle.type` — from `str | None` to `Optional[DocumentType]` with full description of accepted values. Pydantic validates and rejects unknown values; `"auto"` and `None` both trigger auto-detection. Backward-compatible — callers that already pass `"pdf"`, `"docx"` etc. are unaffected.
- Added: `DocumentType.TEXT = "text"` — new explicit type for direct text content passed in the `content` field. Routed to the `process_auto_detected_text` path in all repositories (markdown, tabular, or plain sub-format auto-detected at chunk time). Previously only worked implicitly via `type=None`; now first-class.
- Changed: `tilellm/modules/ingestion/controllers.py` — `unified_ingestion` calls `_resolve_type(item)` at entry, applies `model_copy(update={"type": resolved})` to propagate the resolved type, logs auto-detection events. Routing conditions updated to `DocumentType` enum comparisons. Fixed latent bug: `type=None + source="file.pdf"` previously fell into the direct-text `else` branch (attempting `process_auto_detected_text(content=None)`); now correctly resolved to `pdf` before routing.
- Added: `tests/unit/modules/ingestion/test_type_detector.py` — 51 tests across `TestMagicFromBase64`, `TestExtFromPath`, `TestDetectDocumentType`, `TestResolveItemType`. All pure-function, no network, no GPU.

---
## [2026-04-02]
### 0.10.0
- Feature: Unified ingestion for all document types (PDF, DOCX, HTML with scraping) through the new endpoint `POST /api/ingestion`. Automatic routing to the appropriate pipeline (OCR, hybrid, default) based on the provided options.
- Feature: Automatic extraction of all HTML tables from web pages in every scraping path (Trafilatura, Playwright+BS4, Playwright+stealth, fallback selector). For each table, a specific document is generated with metadata (columns, index, type), converted to markdown, with structure preserved.
- Feature: Extraction of embedded images for DOCX documents — the loader now finds both modern (`w:drawing`) and legacy (`w:pict`) images, stores them locally, and generates automatic captions with LLM vision. Captions are associated with/around the relevant text paragraphs and referenced in the `"ref_images"` metadata.
- Improvement: Introduced the `CommonChunkMetadata` Pydantic schema as the single metadata contract between pipeline and vectorstore, with safe defaults and forward compatibility.
- Feature: Optional generation of “situated context” via LLM for each ingested chunk, following Anthropic's Contextual Retrieval technique. Allows configuration of LLM provider and model directly from the API call.
- Fix: Resolved bug in hybrid Pinecone upsert caused by unwanted inclusion of `namespace: None` in metadata (which resulted in error 400).
- Fix: Improved chat history management for gpt-5.x and situational context for text content.
- Docs: Updated roadmap and unified ingestion documentation detailing implementation status, pipelines, technical details of image and table extraction, OCR engines, and notes on future developments.

---
## [2026-04-11]
### 0.10.1-rc1 (local inference performance — Fase 1)
- Added: `tilellm/tools/_gpu_concurrency.py` — shared primitives for local GPU inference. Exposes `GLOBAL_GPU_LOCK` (single process-wide `threading.Lock` that serializes forward pass across **all** local models — reranker + sparse encoders — to prevent concurrent-allocation OOMs on the same CUDA device), `is_cuda_oom(exc)`, `cuda_empty_cache_safe()`, and `build_token_budget_batches()` (TEI-inspired greedy packing: sort by length + pack while `batch_size * max_len <= budget`).
- Changed: `tilellm/tools/reranker.py` — `TileReranker._gpu_lock` now aliases `GLOBAL_GPU_LOCK` (was a local `Lock()`). `build_token_budget_batches` moved to `_gpu_concurrency.py` and re-exported from `reranker.py` for backward compatibility with `tests/unit/tools/test_local_reranker_batching.py`. No behavioral changes to the OOM-recovery path — existing tests unchanged.
- Added: `TiledeskSpladeEncoder` (local path) — **fp16 on CUDA at load** (`self.splade.model.half()`, ~2× speedup, halved VRAM), **warmup dummy predict** on load (moves cuDNN autotune off the hot path), **token-budget batching** with `_run_sparse_batched_with_oom_recovery`, **`GLOBAL_GPU_LOCK`** serializing every forward pass (including `encode_queries`), **OOM recovery** with halving budget and max 3 retries. New ctor params: `token_budget_per_batch=2048`, `max_items_per_batch=16`, `max_oom_retries=3`. Removed `torch.cuda.empty_cache()` from the happy path (was called after every batch — 100–200 ms per call of wasted sync).
- Added: `TiledeskBGEM3` (local path) — **warmup** on load (fp16 already handled internally by FlagEmbedding via `use_fp16=True`), **token-budget batching** + **`GLOBAL_GPU_LOCK`** + **OOM recovery** (same pattern as Splade). New ctor params: `token_budget_per_batch=2048`, `max_items_per_batch=8` (lower default — BGE-M3 is heavier), `max_oom_retries=3`. Removed `torch.cuda.empty_cache()` from the happy path.
- Fixed: `TiledeskSparseEncoders._get_cached_encoder` — LRU eviction now properly releases VRAM (`del oldest_encoder` + `cuda_empty_cache_safe()`). Previously `OrderedDict.pop` only dropped the Python reference while PyTorch retained the CUDA allocation until the next GC cycle, causing gradual VRAM leaks across model swaps.
- Fixed: `TiledeskSparseEncoders.clear_cache` — now clears inside `_cache_lock` (was racing with concurrent `_get_cached_encoder` calls) and uses `cuda_empty_cache_safe()` (previously crashed if `torch` import had failed because the `and` chain referenced `torch.cuda` before the None check).
- Refactored: `_chunk_text` now takes `max_words` parameter (Splade uses 300 words / ~390 tokens given 512 ctx; default kept at 300 for other callers). Extracted `_estimate_text_tokens` helper (~1.3 tokens/word heuristic, same as reranker).
- Expected impact: local reranker latency ~3–4 s → ~1–1.5 s (fp16 speedup + no `empty_cache` per batch); elimination of OOM failures under concurrent upserts (single lock serializes all forward passes); stable p99 latency under concurrency. `autocast`/`bfloat16` considered but not adopted — for our models (bge-reranker-v2-m3, Splade, BGE-M3) pure `.half()` is strictly better (same speedup, half the memory, no runtime casting). Documented as fallback if numerical issues arise.
- Note: Remote paths unaffected — `TEIReranker`, `PineconeReranker`, `TEISparseEncoder` do not touch local GPU and inherit no changes.
- Added: Semantic cache for recurring queries (`tilellm/shared/cache/semantic_cache.py`). Two-level architecture: L1 exact match (SHA-256 hash, 24h TTL) and L2 semantic match (cosine similarity on query embeddings computed in Python with numpy, 6h TTL). No additional infrastructure required — uses the existing Redis instance already in use by TaskIQ.
- Added: `use_cache: bool = False` field to `QuestionAnswer` (`tilellm/models/llm.py`). Cache is opt-in per request; disabled by default.
- Added: `cache_hit: Optional[bool]` and `cache_similarity: Optional[float]` fields to `GraphState` (`tilellm/models/graph_state.py`).
- Added: `cache_lookup_node` and `cache_store_node` LangGraph nodes in `tilellm/agents/nodes.py`. `cache_lookup` is placed after `intent_router` (QA path only); `cache_store` is placed after `validatore` on successful response. On cache hit, `rag_core`/`raptor`/LLM are fully bypassed.
- Added: Cache integration in `POST /api/qa` (`tilellm/__main__.py`) — same L1+L2 lookup/store logic for the non-agentic endpoint.
- Added: Cache invalidation hooks in `add_item` and `add_item_hybrid` (`tilellm/controller/controller.py`) — strategy B (full namespace invalidation) on any document update.
- Added: Cache invalidation in `DELETE /api/namespace/{namespace}` (`tilellm/__main__.py`).
- Added: `GET /api/cache/stats` and `DELETE /api/cache/namespace/{namespace}` admin endpoints.
- Added: Unit tests in `tests/unit/shared/test_semantic_cache.py` covering exact/semantic hit/miss, case-insensitive normalization, namespace invalidation isolation, stats, and `use_cache=False` bypass (uses `fakeredis`).
- Docs: `docs/CACHE_IMPLEMENTATION_PLAN.md` updated to reflect implementation status.
- Docs: `API_DOCUMENTATION.md` — added Semantic Cache APIs section; updated `QuestionAnswer` fields.
- Config: Threshold and TTL configurable via env vars: `CACHE_SIMILARITY_THRESHOLD` (default 0.90), `CACHE_TTL_EXACT` (default 86400), `CACHE_TTL_SEMANTIC` (default 21600).

---
## [2026-04-07] (3)
### 0.10.0-rc8 (evaluation)
- Added: `evaluation/` standalone benchmark module (Opzione B — separato da `tests/`). Install with `pip install tilellm[evaluation]`.
- Added: `evaluation/config.py` — `EvalConfig` dataclass with all pipeline flags + `matrix_configs()` helper for the 8-run benchmark matrix.
- Added: `evaluation/datasets/` — loaders for HotpotQA (`hotpotqa_loader.py`), QASPER (`qasper_loader.py`), MS MARCO (`msmarco_loader.py`) via HuggingFace `datasets`. Shared `EvalSample` + `Passage` models in `base.py`.
- Added: `evaluation/pipeline/ingest.py` — async ingest of passages via `POST /api/ingestion` with configurable concurrency (default 10).
- Added: `evaluation/pipeline/query.py` — async querying via `POST /api/v2/qa` with tqdm progress bar, fills `sample.answer` + `sample.contexts`.
- Added: `evaluation/pipeline/cleanup.py` — `DELETE /api/namespace/{ns}/{token}` after each run.
- Added: `evaluation/evaluate.py` — RAGAS evaluation (5 metrics: faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness) + `EvalReport` with RAG Score (harmonic mean) + JSON persistence.
- Added: `evaluation/compare.py` — loads multiple `EvalReport` JSON files and renders a markdown comparison table sorted by RAG Score.
- Added: `evaluation/run_benchmark.py` — CLI entrypoint: `python -m evaluation.run_benchmark [--matrix] [--dataset] [--hybrid] [--situated] [--hyde] [--raptor] ...`
- Added: `ragas>=0.2.0`, `datasets>=2.0.0`, `tqdm>=4.0.0` as optional deps under `[evaluation]` extra in `pyproject.toml`.
- Docs: `docs/RAGAS_EVALUATION_PLAN.md` — all phases marked as implemented.

---
## [2026-04-07] (2)
### 0.10.0-rc8 (patch)
- Fixed: `create_embedding_instance` returns a tuple `(model, dimension)` — unpacked correctly in `cache_lookup_node`, `cache_store_node`, and `/api/qa` cache blocks (`embedding_model, _ = await create_embedding_instance(...)`).
- Added: L4 embedding cache (`tilellm/shared/cache/embedding_cache.py`) — `CachedEmbeddings` wraps any LangChain `Embeddings` object, caches `aembed_query` results in Redis with key `sha256(text)`, TTL configurable via `CACHE_TTL_EMBEDDING` (default 3600s). Integrated transparently in `create_embedding_instance`.
- Added: pdf_ocr cache invalidation hook in `tilellm/modules/task_executor/tasks.py` — `SemanticCache.invalidate_namespace` called after `process_pdf_document_with_embeddings` completes successfully (before webhook notification).
- Added: Prometheus metrics module `tilellm/shared/cache/metrics.py` with counters/histograms: `tiledesk_cache_requests_total`, `tiledesk_cache_lookup_duration_seconds`, `tiledesk_cache_store_duration_seconds`, `tiledesk_cache_invalidations_total`, `tiledesk_embedding_cache_requests_total`. Graceful no-op fallback if `prometheus-client` not installed.
- Added: `GET /metrics` endpoint — standard Prometheus scrape endpoint (excluded from OpenAPI schema).
- Added: `prometheus-client ^0.21.0` to `pyproject.toml` dependencies.
- Docs: `docs/CACHE_IMPLEMENTATION_PLAN.md` — all 7 implementation phases now marked complete.

---
## [2026-04-02]
### 0.10.0-rc7
- Fixed: Hybrid upsert failing for text content — `MetadataItem.model_dump()` included `namespace: None` in vector metadata causing Pinecone `400 Bad Request`. Applied `exclude_none=True`.

---
## [2026-03-26]
### 0.10.0-rc6
- Added: `_extract_html_tables(html, source_url)` in `tilellm/tools/document_tools.py` — extracts all `<table>` elements from raw HTML using BeautifulSoup, converts each to a pandas DataFrame via `pd.read_html()`, renders as markdown (`df.to_markdown()` with `df.to_string()` fallback), and returns one `Document` per table with metadata: `element_type="table"`, `col_names` (comma-separated headers), `table_index`, `type="url"`. Tables with no data rows and tables where pandas fails to parse are silently skipped.
- Added: HTML table extraction integrated into all scraping paths: Trafilatura (`scrape_type=0/1`, appended to text doc), Playwright+BS4 (`scrape_page`, `scrape_type=2`), Playwright+stealth (`scrape_page_complex`, `scrape_type=5`), and fallback selectors (`scrape_page_fallback_selectors`). In each path the raw HTML is available before the BS4/Trafilatura text-only transform, so table structure is preserved.
- Docs: `docs/ROADMAP.md` — marked "HTML Tables from Web Scraping" as implemented; listed future TODOs (LLM semantic description, MinIO parquet upload — same as PDF tables).

---
## [2026-03-26]
### 0.10.0-rc5
- Added: Embedded image extraction for DOCX documents. `StructuredDocxLoader` now exposes `load_with_images()` returning `(documents, image_records)` and `_extract_images(doc)` which scans all paragraphs for modern `w:drawing` (via `a:blip r:embed`) and legacy `w:pict` (via `v:imagedata r:id`) image relationships. Each image is identified by `docx_img_{para_index}_{md5[:8]}`.
- Added: `tilellm/modules/ingestion/docx_processor.py` — async pipeline `process_docx_with_images()` decorated with `@inject_llm_chat_async` + `@inject_repo_async`. Uploads images to MinIO (`{doc_id}/docx_images/`), generates vision LLM captions via `generate_image_caption` (same function used by pdf_ocr), populates `ref_images` in metadata of paragraphs within ±1 para_index, applies situated context if enabled, then indexes image captions + text/tables to vector store with the skip_delete pattern.
- Added: Routing `type=docx + use_ocr=True` in `POST /api/ingestion` → `process_docx_with_images`. `_build_pdf_request` updated to also map `llm_provider → llm` and `llm_model → model` (required by `@inject_llm_chat_async`).
- Refactored: `StructuredDocxLoader` — extracted `_open_doc()`, `_extract_documents(doc)` private helpers; `load()` backward-compatible; paragraphs now carry `_para_index` internal metadata key for cross-referencing with images.
- Docs: `docs/ROADMAP.md` — marked Embedded Images in DOCX as done; added OCR Engine Analysis section documenting RapidOCR (current default), EasyOCR, Tesseract options via Docling, and a review of all advanced methods implemented in the pdf_ocr pipeline (`extract_md_simple=False`) with known issues table.
- Docs: `docs/UNIFIED_INGESTION_PLAN.md` — section 4.4 DOCX fully updated with new pipeline diagram, metadata schema, and ref_images spec.

---
## [2026-03-26]
### 0.10.0-rc4
- Added: `POST /api/ingestion` unified ingestion endpoint (`tilellm/modules/ingestion/controllers.py`) — single entry point that routes to the correct pipeline based on document type and configuration: `pdf + use_ocr=True` → Docling OCR pipeline, `hybrid=True` → `add_item_hybrid`, default → `add_item`. Old endpoints `/api/scrape/single` and `/api/pdf/scrape` remain active for backward compatibility.
- Fixed: `unified_ingestion` controller no longer reads the raw HTTP request body (`await request.json()`); instead builds `PDFScrapingRequest` from `item.model_dump()` via the new `_build_pdf_request()` helper, avoiding body-consumption issues and fragile field mapping.
- Docs: Updated `docs/UNIFIED_INGESTION_PLAN.md` — section 1.1 marked as implemented, section 1.2 (HyDE) expanded with concrete TODOs and LangGraph integration notes.
- Docs: Removed duplicate HyDE entry from `docs/ROADMAP.md` (was listed twice as sections 2 and 4).

---
## [2026-03-24]
### 0.10.0-rc3
- Fixed: Situated context for text content.


---
## [2026-03-24]
### 0.10.0-rc2
- Fixed: Chat history management for gpt-5.x.

---
## [2026-03-14]
### 0.10.0-rc1
- Added: `CommonChunkMetadata` Pydantic schema (`tilellm/models/chunk_metadata.py`) as the canonical metadata contract shared across all ingestion pipelines and vector stores, with safe defaults and `extra="allow"` for forward compatibility.
- Added: `tilellm/shared/situated_context.py` implementing Anthropic's Contextual Retrieval technique: `enrich_chunks_with_situated_context()` prepends an LLM-generated situating sentence to each chunk before embedding, with concurrency control via semaphore and graceful fallback on LLM error.
- Added: `use_situated_context` flag (default `False`) to `ItemSingle` and `PDFScrapingRequest`; also `llm_provider` and `llm_model` fields to `ItemSingle` to configure the LLM used for enrichment without requiring the full QA model stack.
- Added: `tilellm/shared/markdown_utils.py` exposing `MarkdownChunker` as a shared utility importable outside the `pdf_ocr` module.
- Added: `heading_path` metadata field populated by `load_document()` for Markdown documents using the element hierarchy from `UnstructuredMarkdownLoader` (e.g. `"Introduction > Background > Methods"`).
- Added: `_compute_cross_modal_refs()` in `pdf_ocr/logic.py` computing real bbox-proximity-based `surrounding_text` for tables and images, and `ref_tables`/`ref_images` cross-references for text chunks, replacing the previous `"Element on page N"` stub.
- Added: Tables saved as `.md` (pipe-delimited Markdown) on MinIO in addition to Parquet (`{doc_id}/tables/{table_id}.md`); `md_path` propagated to vector store metadata.
- Fixed: Namespace collision in `pdf_ocr` pipeline where sequential `aadd_documents` calls (tables → images → text) each deleted the previous call's vectors. Resolved via `skip_delete` kwarg on `aadd_documents` (Pinecone, Milvus, Qdrant) tracked by `_first_index_done` in the orchestrator.
- Fixed: Pinecone `aadd_documents` now deletes by `metadata_id` filter instead of `delete_all=True` when `metadata_id` is provided, preventing accidental namespace wipe of other documents.
- Fixed: `id` and `metadata_id` standard fields added to all metadata dicts in `pdf_ocr` `_index_*` functions, ensuring Tiledesk filter compatibility.
- Added: `trafilatura>=2.0` as dependency; `get_content_by_url()` now tries Trafilatura first (fast path, strips JS/ads/nav) for `scrape_type=0` and `scrape_type=1`, with automatic fallback to `UnstructuredURLLoader` on empty content or failure.
- Added: `_extract_file_name()` helper in `document_tools.py` extracting clean filenames from HTTP URLs, presigned MinIO/S3 URLs, and local paths; `load_document()` now always sets `file_name` and normalises `page` (PyPDFLoader 0-indexed → 1-indexed; DOCX/TXT/MD default to 1).
- Added: `file_name` and `page` safety net in `chunk_documents` for Pinecone Serverless, Qdrant, and Milvus repositories.
- Added: Warning log when `PyPDFLoader` is used on a PDF, recommending the `/api/pdf/scrape` endpoint with Docling for complex documents.
- Updated: `pdf_ocr` `_index_text_chunks`, `_index_tables_to_vector_store`, and `_index_images_to_vector_store` use `CommonChunkMetadata` for metadata construction.

---
## [2026-03-13]
### 0.9.0
- Fixed: Resolved `BlockingIOError` in containerized environments by implementing a custom `TruncatingFormatter` for stdout.
- Added: Enhanced logging observability with a dual-handler system: truncated console output and full-length rotating file logs.
- Added: Dynamic logging configuration via environment variables (`LOG_FILE_PATH`, `LOG_LEVEL_STDOUT`, `LOG_LEVEL_FILE`).
- Updated: Standardized Gunicorn and Uvicorn log formats to ensure consistency across the application stack.
- Fixed: Refactored `handle_exception` utility to use standard logging with `exc_info=True` instead of direct `traceback.print_exc()`, ensuring full error persistence in rotating logs and preventing stdout buffer overflows.

---
## [2026-03-02]
### 0.9.0-rc4
- Fixed: tags management in `add_item` function, when `type="text"`

---
## [2026-02-27]
### 0.9.0-rc3
- Fixed: MinIO connection error on startup

---
## [2026-02-25]
### 0.9.0-rc2
- Fixed: ModuleNotFoundError in the multimodal_search module
- Updated: API documentation and README.md with a new section on conversation history management 

---
## [2026-02-25]
### 0.9.0-rc1
- Added: GraphRAG support integrated with FalkorDB for enhanced information retrieval.
- Added: Taskiq integration configured with Redis to handle heavy asynchronous tasks.
- Added: Experimental pdf_ocr module for extracting Markdown from PDF files (unstable).
- Modified: Offloaded heavy processing workloads to dedicated workers via Taskiq/Redis.

---
## [2026-01-27]
### 0.8.2-rc1
- Added: tags field to the `ItemSingle` and `QuestionAnswer` model in order to allow filter documents by tags during querying.

---
## [2026-01-14]
### 0.8.1-rc1
- Added: Pinecone reranker profile for reranking.

---
## [2026-01-13]
### 0.8.0-rc3
- Fixed: Correctly display errors in `/api/ask`.

---
## [2026-01-03]
### 0.8.0-rc2
- Added: Docker management in the `docker` folder.
- Added: Knowledge Graph creation from vector store chunks via `/api/kg/create`.
- Added: Hierarchical clustering using Leiden algorithm.
- Added: Global search capability on community reports.

---
## [2025-12-23]
### 0.7.3-rc2
- Updated: tiledesk-train-jobworker to version 0.0.41
---

## [2025-12-23]
### 0.7.3-rc1
- Fixed: Correct error messages and set response status to 400 on error.
- Modified: MCP servers can now filter tools to be used via `enabled_tools` parameter.
- Added: New endpoint `/api/listcompleteitems/namespace/{namespace}/all` for retrieving all items with full text content.
- Added: Knowledge Graph managed with Neo4j.
  - Graph creation starting from chunks in the repository.
  - Advanced query using 3. Balancing Matrix.
---


## [2025-12-19]
### 0.7.2-rc2
- Fixed: Restored missing Groq provider in the providers list.
---


## [2025-12-17]
### 0.7.2-rc1
- Added: implemented structured output response for /api/ask endpoint
- Added: structured output for /api/ask.
- Improved: interfaces for /api/scrape/single and /api/qa.
- Added: custom_headers and api_key for /api/ask to support vLLM.
---


## [2025-12-13]
### 0.7.1-rc2
- Fixed: Session leak issues in web scraping functions by adding proper try-finally blocks for browser cleanup.
- Fixed: Improved CAPTCHA error handling to propagate clear error messages to users instead of returning empty results.
- Fixed: Added proper resource cleanup for UnstructuredURLLoader sessions.
- Added: Documentation for reasoning models management via `/api/thinking` endpoint, including support for GPT-5, Claude 4/4.5, Gemini 2.5/3.0, and DeepSeek reasoner models.
---


## [2025-12-09]
### 0.7.1-rc1
- Added: New parameters for the /api/ask endpoint:
  - structured_output: Boolean flag indicating if the response should be a structured JSON output.
  - output_schema: The JSON schema the LLM must conform to in its response.
---


## [2025-12-07]
### 0.7.0-rc1
- Upgrade: Updated LangChain dependency to version 1.1.0.
- Changed: Reworked history management to support direct injection or context summarization.
- Added: New parameters for the /api/ask endpoint:
  - contextualize_prompt: Toggles injecting history as text vs. structured messages.
  - max_history_messages: Sets the maximum number of turns to retain.
  - summarize_old_history: Enables summarization of old history before discarding.
- Added: New parameter for the /api/qa endpoint:
  - contextualize_prompt: Toggles contextualize_q_system_prompt usage.
---


## [2025-12-01]
### 0.6.2-rc3
- Fixed: Injected chat history directly into the prompt. 
- Added: contextualize_prompt field (default=False) to enable/disable chat history system prompt contextualization
---


## [2025-11-28]
### 0.6.2-rc2
- Added: doc_batch_size to hybrid scraper to manage embedding generation for large documents
---

## [2025-11-27]
### 0.6.2-rc1
- Fixed: Issue resolved in the cache key management for vector stores.
- 
---

## [2025-11-11]
### 0.6.1
---

## [2025-10-28]
### 0.6.1-rc2
- Added: tools_log field to /api/ask response JSON.
---

## [2025-10-27]
### 0.6.1-rc1
- Added: Internal tools for pdf->images file conversion.
- Added: /api/convert API for pdf->images file conversion.
---

## [2025-10-25]
### 0.6.0-rc1
- Added: MCP support with multimodal LLM.
- Added: Internal tools for pdf->text and xlsx->csv file conversion.
- Added: Parameter tools:[] to /api/ask to support internal tools.
- Added: /api/tools API for internal tool discovery.
- Minor Fixed: General improvements and fixes.

---


## [2025-10-08]
### 0.5.3-rc1
- Updated: Conversion functionality.
- Minor Fixed: **Library dependencies** resolved.

---

## [2025-10-08]
### 0.5.2-rc3
- Minor Fixed: OpenAI cache key logic.

---

## [2025-10-07]
### 0.5.2-rc2
- Fixed: Cache key issue.

---

## [2025-09-19]
### 0.5.1-rc1
- Added: New endpoint `/api/convert`.
- Added: **Base64 file upload support** to `/api/ask`.

---

## [2025-09-19]
### 0.5.1-rc1
- Fixed: **Scraping logic** to wait for `networkidle`.

---

## [2025-09-09]
### 0.5.0-rc3
- Fixed: Qdrant integration when cache is enabled.

---

## [2025-09-09]
### 0.5.0-rc2
- Fixed: Filter is now correctly disabled if `_similarity_threshold_` is `1.0`.

---

## [2025-09-09]
### 0.5.0-rc1
- Added: **Global cache** implemented.
- Improved: Performance optimization for the `/api/qa` endpoint.

---

## [2025-08-29]
### 0.4.12-rc3
- Updated: Playwright to version `1.55.0`.

---

## [2025-08-06]
### 0.4.11-rc2
- Fixed: Asynchronous re-ranking function.

---

## [2025-08-01]
### 0.4.11-rc1
- Updated: Cache now managed with **TTL (Time-To-Live)** and `max_size`.

---

## [2025-07-30]
### 0.4.10-rc2
- Added: `browser_headers` parameter for the scraping process.

---

## [2025-07-21]
### 0.4.10-rc1
- Added: Cache support for the re-ranking feature.

---

## [2025-07-14]
### 0.4.9-rc1
- Added: **Re-ranking** functionality introduced.

---

## [2025-07-21]
### 0.4.8-rc1
- Added: **Mistral AI support**.

---

## [2025-07-16]
### 0.4.8-rc1
- Added: Simple **MCP (Multi-Container Project)** support.

---

## [2025-07-04]
### 0.4.7
- (No specific changes listed for this version)

---

## [2025-07-04]
### 0.4.7-rc1
- Added: **Hybrid batch size** parameter.

---

## [2025-06-20]
### 0.4.6-rc1
- Added: **Timed cache** implemented for embedding, vector store, and chat.

---

## [2025-06-20]
### 0.4.5-rc2
- Added: Timed cache implemented for embedding, vector store, and chat. (Duplicated entry, kept for consistency).

---

## [2025-05-16]
### 0.4.5-rc2
- Updated: `/api/qa` now includes the `chunk_only` parameter.
- Added: Local **hybrid search** enabled on Qdrant.

---

## [2025-05-16]
### 0.4.5-rc1
- Fixed: Hybrid indexing logic.

---

## [2025-05-16]
### 0.4.3-rc2
- Upgraded: **Torch library** dependency.

---

## [2025-05-16]
### 0.4.3-rc1
- Added: Chunks parameters added to `/api/qa`.
- Added: Support for **Qdrant vector store**.

---

## [2025-05-16]
### 0.4.2-rc4
- Fixed: Issue with `/api/qa` endpoint.

---

## [2025-05-16]
### 0.4.2-rc3
- Fixed: Asynchronous connection.

---

## [2025-05-16]
### 0.4.2-rc2
- Fixed: Scraping error handling.

---

## [2025-05-07]
### 0.4.2-rc1
- Upgraded: Python version to **3.12**.
- Upgraded: LangChain version to **0.3.25**.
- Added: **Stream support** for `/api/ask`, `/api/thinking`, and `/api/qa`.

---

## [2025-03-08]
### 0.4.1-rc2
- Added: Stream support for `/api/thinking`.

---

## [2025-02-16]
### 0.4.1-rc1
- Fixed: Parsing of Claude-3.7 response when thinking is enabled.

---

## [2025-02-16]
### 0.4.0-rc3
- Added: `/api/thinking` endpoint for **O1 and Claude-3.7**.

---

## [2025-02-16]
### 0.4.0-rc2
- Minor Fixed.

---

## [2025-02-16]
### 0.4.0-rc1
- Added: General **stream support**.

---

## [2024-10-10]
### 0.3.2-rc2
- Fixed: `/api/id/{id}/namespace/{namespace}/{token}` endpoint.
- Added: **Sentence embedding with `bge-m3`**.
- Added: Hybrid search with `bg3-m3`.
- Modified: Deleted the environment variable for vector store configuration.

---

## [2024-09-23]
### 0.3.0
- Added: **Hybrid search** capability.
- Added: Indexing based on **Spade**.
- Minor Fixed.

---

## [2024-09-17]
### 0.2.20
- Upgraded: Worker to version `0.0.27`.

---

## [2024-09-14]
### 0.2.19
- Upgraded: Worker to version `0.0.25`.

---

## [2024-09-14]
### 0.2.18
- Upgraded: Worker component.
- Modified: Default value for `scrape_type` is now `4`.

---

## [2024-09-05]
### 0.2.17
- Fixed: NLTK download issue in the Dockerfile.

---

## [2024-09-04]
### 0.2.16
- Fixed: `max_tokens` set to `1024` if `citations=True`.

---

## [2024-09-04]
### 0.2.15
- Fixed: Citations appearing without quotes.

---

## [2024-09-04]
### 0.2.14
- Modified: Citations now appear **without quotes**.

---

## [2024-09-04]
### 0.2.13
- Modified: Source logic on QA.

---

## [2024-08-31]
### 0.2.12
- Added: **Citations** feature.

---

## [2024-07-31]
### 0.2.11
- Fixed: Logging issue.

---

## [2024-07-31]
### 0.2.10
- Fixed: Write log functionality.
- Updated: Library versions.

---

## [2024-07-29]
### 0.2.9
- Added: `n_messages` parameter to `/api/ask` to set the maximum number of messages to include.

---

## [2024-07-27]
### 0.2.8
- Added: **History** support on `/api/ask`.

---

## [2024-07-26]
### 0.2.7
- Added: `scrape_type=3|4` options.
- Added: `similarity_threshold` parameter to `/api/qa`.

---

## [2024-07-09]
### 0.2.6
- Added: `DELETE /api/chunk/<chunk_id>/namespace/<namespace>` endpoint.
- Added: `search_type` parameter with options `similarity` or `mmr`.

---

## [2024-07-01]
### 0.2.5
- Fixed: User-agent setting for scraping.

---

## [2024-07-01]
### 0.2.4
- Fixed: `scrape_type=0` functionality.
- Added: **`/api/ask`** endpoint for LLM querying.

---

## [2024-06-21]
### 0.2.3
- Fixed: Deletion of chunks from a namespace by metadata ID.
- Added: `/api/desc/namespace/{ns}` endpoint for namespace description.

---

## [2024-06-15]
### 0.2.2
- Fixed: Indexing of `.txt` documents.

---

## [2024-06-15]
### 0.2.1
- Updated: LangChain to version `0.1.16`.
- Modified: Prompt for Q&A functionality.

---

## [2024-06-08]
### 0.2.0
- Refactored: Repository structure to manage both **Pod and Serverless** environments.

---

## [2024-06-07]
### 0.1.21
- Added: Support for **PDF, DOCX, and TXT** file formats.

---

## [2024-06-06]
### 0.1.20
- Added: `log_conf.json` file.

---

## [2024-06-06]
### 0.1.19
- Minor Fixed: Returns `400` status code if the URL is incorrect.

---

## [2025-05-20]
### 0.1.18
- Added: `scrape_type = 0|1` options.
- Added: **`trainer_worker`** as a Node.js application.

---

## [2025-05-20]
### 0.1.17
- Added: `PIENCONE_TYPE = "serverless|pod"` environment variable.

---

## [2025-05-18]
### 0.1.16
- Added: `/api/scrape/single` endpoint without Redis queue.
- Added: `/api/scrape/enqueue` to enqueue items into the Redis queue.

---

## [2025-05-14]
### 0.1.15
- Minor Fixed: Dockerfile adjustments.

---

## [2025-05-07]
### 0.1.14
- Added: Parameter to `entrypoint.sh`.

---

## [2025-05-06]
### 0.1.13
- Fixed: Deletion of IDs from namespace (max `top_k` limit is now `10k`).

---

## [2025-05-03]
### 0.1.12
- Fixed: Sends status `200` to webhook and ID for status `400`.
- Added: **DELETE of namespace** via POST method.
- Fixed: `/api/scrape/status` now checks status in both Redis and Pinecone.

---

## [2025-05-02]
### 0.1.11
- Fixed: `log_conf.json` configuration.

---

## [2025-05-02]
### 0.1.10
- Fixed: Metadata fields cannot be `None`.
- Added: `TILELLM_ROLE=qa|train` to manage QA and training roles.

---

## [2025-05-01]
### 0.1.9
- Modified: `log_conf.json` level changed to **INFO**.

---

## [2024-04-30]
### 0.1.8
- Added: `log_conf.json` to the Dockerfile.

---

## [2024-04-24]
### 0.1.7
- Fixed: Logging functionality.

---

## [2024-04-22]
### 0.1.6
- Fixed: JSON response for `/api/delete/id`.

---

## [2024-04-20]
### 0.1.5
- Added: `GET /api/listitems/namespace/{namespace}` to list items by namespace.
- Added: `POST /api/list/namespace` to list all namespaces.
- Fixed: Several asynchronous functions.

---

## [2024-04-19]
### 0.1.4
- Updated: Webhook now supports status codes `300` and `400`.

---

### 0.1.3
- Added: Delete chunk by ID/namespace using a POST method.
- Added: **Expiration time** to the Redis cache.
