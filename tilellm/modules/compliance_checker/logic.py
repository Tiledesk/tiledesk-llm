"""
ComplianceChecker — core async logic.

For each requirement in ComplianceRequest:
  1. Hybrid-search the vector store for relevant chunks.
  2. Pass requirement + chunks to a judge LLM with a domain-specific system prompt.
  3. Parse the structured JSON response into ComplianceResult.
  4. Aggregate into ComplianceReport with summary statistics.

The algorithm is fully domain-agnostic: the only domain-specific input is
ComplianceConfig.system_prompt, set by the caller or picked from built-in prompts.

LLM and repository are injected by the shared decorators @inject_llm_chat_async and
@inject_repo_async, which handle caching, provider routing, and all supported backends.
"""
import asyncio
import json
import math
import logging
import re
import unicodedata
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from tilellm.models import QuestionAnswer
from tilellm.modules.compliance_checker.models import (
    ComplianceConfig,
    ComplianceReport,
    ComplianceRequest,
    ComplianceResult,
    ComplianceSummary,
    RequirementItem,
)
from tilellm.shared.utility import inject_llm_chat_async, inject_repo_async
from tilellm.shared import token_tracking
from tilellm.shared.token_tracking import TokenUsageCollector, model_name_of

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Judge-LLM user-turn prompt
# ---------------------------------------------------------------------------

_JUDGE_USER_PROMPT = """\
<requisito>
ID: {req_id}
Testo: {req_text}
</requisito>

<evidenze_recuperate>
{evidence_block}
</evidenze_recuperate>

Basandoti ESCLUSIVAMENTE sulle evidenze recuperate sopra, valuta se il requisito è soddisfatto.
Rispondi con un singolo oggetto JSON valido (senza fence markdown) con esattamente queste chiavi:
  "judgment"           : uno tra {valid_judgments}
  "confidence"         : numero float tra 0.0 e 1.0
  "source_chunk_index" : intero — l'indice [N] del chunk (tra quelli sopra etichettati) il cui testo \
supporta meglio il tuo giudizio; usa 0 se nessun chunk è rilevante
  "evidence_text"      : citazione verbatim (copia-incolla) dal chunk scelto che supporta meglio \
il giudizio; stringa vuota se assente
  "justification"      : 1-3 frasi in italiano che spiegano il giudizio

Se non vi sono evidenze rilevanti, imposta judgment a "not_verifiable", confidence a 0.0, \
source_chunk_index a 0 ed evidence_text a ""."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

class JudgeInvocationError(ValueError):
    """The judge's answer holds no usable JSON object."""


def _parse_judge_json(raw: str) -> dict:
    """First JSON object in *raw*, wherever it sits: models wrap it in markdown
    fences, put a sentence before it, or add notes after it. An answer cut at max_tokens
    keeps its complete fields, marked "_truncated" (the callers send it to human review)."""
    decoder = json.JSONDecoder()
    first = start = raw.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(raw, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            if start == first:
                # The outer object is broken: salvage it before trying the objects nested inside it.
                salvaged = _salvage_truncated_json(raw[first:])
                if salvaged:
                    logger.warning("Risposta del giudice troncata (max_tokens?): recuperati i campi completi %s",
                                   sorted(k for k in salvaged if not k.startswith("_")))
                    return salvaged
        start = raw.find("{", start + 1)
    # An empty body is what an overloaded provider looks like (HTTP 200, no content).
    raise JudgeInvocationError(f"Nessun oggetto JSON nella risposta del giudice: {raw[:200]!r}")


def _salvage_truncated_json(raw: str) -> dict:
    """The complete fields of a JSON object cut short (e.g. a model copying a whole table into
    evidence_text): close the object after the last top-level field that still parses; the cut field
    is dropped. One pass over the text records the commas outside strings at depth 1. {} if nothing."""
    start = raw.find("{")
    if start == -1:
        return {}
    commas, depth, in_string, escaped = [], 0, False, False
    for i in range(start, len(raw)):
        ch = raw[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif ch == "," and depth == 1:
            commas.append(i)
    for cut in reversed(commas):
        try:
            obj = json.loads(raw[start:cut] + "}")
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj:
            obj["_truncated"] = True
            return obj
    return {}


def _judge_float(value, default: Optional[float] = 0.0) -> Optional[float]:
    """A number field of the judge's JSON, which comes from an LLM: a list keeps its first element;
    anything not a finite number (text, NaN, Infinity, 1e400, a boolean) gives `default`.
    A real 4-operator bulk failed on "source_chunk_index": [3, 5]; NaN confidence used to become 1.0."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _judge_int(value, default: int = 0) -> int:
    number = _judge_float(value, default=None)
    return default if number is None else int(number)


def _judge_str(value) -> Optional[str]:
    """A text field of the judge's JSON: a bare number (14) is not a validation error."""
    return None if value is None else str(value)


# Reason shown when the judge's answer was cut (max_tokens): its fields are only a proposal.
TRUNCATED_JUDGE_NOTE = "Risposta del giudice troncata (max_tokens): verdetto da verificare manualmente."


def _build_evidence_block(chunks: List[str], metadata: List[dict]) -> str:
    """Format retrieved chunks + source metadata into a numbered block for the LLM."""
    lines = []
    for i, (chunk, meta) in enumerate(zip(chunks, metadata), 1):
        file_name = meta.get("file_name", meta.get("source", "unknown"))
        page = meta.get("page", "?")
        section = meta.get("heading_path", "")
        header = f"[{i}] {file_name} | page {page}"
        if section:
            header += f" | {section}"
        lines.append(header)
        lines.append(chunk[:1500])
        lines.append("")
    return "\n".join(lines)


def _normalize(text: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation — for fuzzy comparison."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _meta_fields(meta: dict) -> Tuple[str, int, str]:
    return (
        meta.get("file_name", meta.get("source", "")),
        int(meta.get("page", 1)),
        meta.get("heading_path", ""),
    )


def _pick_best_source(
    chunks: List[str],
    metadata: List[dict],
    evidence_text: str,
    source_index: int = 0,
) -> Tuple[str, int, str, int]:
    """
    Return (file_name, page, heading_path, matched_chunk_1based) for the chunk
    that best matches the LLM-quoted evidence.

    Resolution order (most to least reliable):
    1. LLM-provided source_chunk_index  — direct, no string matching needed
    2. Exact substring match on evidence_text (tries 200 / 80 / 40 char snippets)
    3. Fuzzy difflib match (SequenceMatcher ratio >= 0.35)
    4. First chunk fallback (with a warning so the caller can inspect)
    """
    if not metadata:
        return ("", 1, "", 0)

    # 1. Primary: LLM explicitly told us which chunk it used
    if 1 <= source_index <= len(metadata):
        logger.debug("Citation resolved via source_chunk_index=%d", source_index)
        return (*_meta_fields(metadata[source_index - 1]), source_index)

    if evidence_text:
        # 2. Exact substring — progressively shorter snippets
        for snippet_len in (200, 80, 40):
            snippet = evidence_text[:snippet_len].strip()
            if not snippet:
                continue
            for i, (chunk, meta) in enumerate(zip(chunks, metadata), 1):
                if snippet in chunk:
                    logger.debug("Citation resolved via substring match (len=%d), chunk %d", snippet_len, i)
                    return (*_meta_fields(meta), i)

        # 3. Fuzzy match via difflib
        ev_norm = _normalize(evidence_text[:300])
        best_score, best_i = 0.0, -1
        for i, chunk in enumerate(chunks):
            score = SequenceMatcher(None, ev_norm, _normalize(chunk[:600])).ratio()
            if score > best_score:
                best_score, best_i = score, i
        if best_score >= 0.35 and best_i >= 0:
            logger.debug("Citation resolved via fuzzy match (score=%.2f), chunk %d", best_score, best_i + 1)
            return (*_meta_fields(metadata[best_i]), best_i + 1)

    # 4. Last resort — first chunk, with a warning
    logger.warning(
        "Could not attribute citation to any chunk — falling back to chunk 1. "
        "evidence_text[:80]=%r  source_index=%d",
        evidence_text[:80], source_index,
    )
    return (*_meta_fields(metadata[0]), 0)


async def _rerank_chunks(
    query: str,
    chunks: List[str],
    metadata: List[dict],
    reranker_config,
    top_k: int,
) -> Tuple[List[str], List[dict]]:
    """Re-order chunks by relevance to *query* using TileReranker, keep top_k."""
    from tilellm.tools.reranker import TileReranker  # deferred import

    docs = [Document(page_content=c, metadata=m) for c, m in zip(chunks, metadata)]
    reranker = TileReranker(reranker_config)
    loop = asyncio.get_event_loop()
    reranked: List[Document] = await loop.run_in_executor(
        None, lambda: reranker.rerank_documents(query, docs, top_k)
    )
    return [d.page_content for d in reranked], [d.metadata for d in reranked]


async def _judge_requirement(
    req: RequirementItem,
    chunks: List[str],
    metadata: List[dict],
    config: ComplianceConfig,
    llm,
    token_collector: TokenUsageCollector = None,
    model_name: str = "",
) -> ComplianceResult:
    """Run the judge LLM for a single requirement and return a ComplianceResult."""
    chunk_ids = [str(m.get("id", m.get("doc_id", ""))) for m in metadata]

    if not chunks:
        return ComplianceResult(
            requirement_id=req.id,
            requirement_text=req.text,
            category=req.category,
            mandatory=req.mandatory,
            judgment="not_verifiable",
            confidence=0.0,
            evidence_text="",
            justification="No relevant evidence found in the knowledge base.",
            evidence_document="",
            evidence_page=1,
            evidence_section="",
            evidence_chunk_ids=chunk_ids,
        )

    evidence_block = _build_evidence_block(chunks, metadata)
    user_msg = _JUDGE_USER_PROMPT.format(
        req_id=req.id,
        req_text=req.text,
        evidence_block=evidence_block,
        valid_judgments=str(config.judgment_labels),
    )

    parsed: dict = {}
    try:
        response = await llm.ainvoke([
            SystemMessage(content=config.system_prompt),
            HumanMessage(content=user_msg),
        ])
        if token_collector is not None:
            token_collector.record(response, operation="compliance_judge", model=model_name)
        content = response.content
        # Reasoning models (gpt-5.x, o-series) return content as a list of blocks
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif "text" in part:
                        text_parts.append(part["text"])
                elif isinstance(part, str):
                    text_parts.append(part)
            raw = "\n".join(text_parts).strip()
        else:
            raw = str(content).strip()
        # Strip markdown code fences if the model added them
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.lower().startswith("json"):
                raw = raw[4:]
        parsed = _parse_judge_json(raw)
    except Exception as e:
        logger.warning(f"Judge LLM call failed for requirement '{req.id}': {e}")

    truncated = bool(parsed.get("_truncated"))
    judgment = parsed.get("judgment", "not_verifiable")
    if judgment not in config.judgment_labels:
        judgment = "not_verifiable"
    if truncated:
        # A cut answer is only a proposal: never a merit judgment (this model has no judge_failed flag).
        logger.warning("Requisito '%s': risposta del giudice troncata, verdetto non verificabile", req.id)
        parsed = {"justification": (f"{TRUNCATED_JUDGE_NOTE} Verdetto proposto: {judgment} "
                                    f"(confidenza {_judge_float(parsed.get('confidence'))}).")}
        judgment = "not_verifiable"

    confidence = _judge_float(parsed.get("confidence"))
    source_index = _judge_int(parsed.get("source_chunk_index"))
    evidence_text = str(parsed.get("evidence_text", ""))
    justification = str(parsed.get("justification", "LLM response could not be parsed."))

    evidence_doc, evidence_page, evidence_section, matched_idx = _pick_best_source(
        chunks, metadata, evidence_text, source_index
    )

    return ComplianceResult(
        requirement_id=req.id,
        requirement_text=req.text,
        category=req.category,
        mandatory=req.mandatory,
        judgment=judgment,
        confidence=confidence,
        evidence_text=evidence_text,
        justification=justification,
        evidence_document=evidence_doc,
        evidence_page=evidence_page,
        evidence_section=evidence_section,
        evidence_chunk_index=matched_idx,
        evidence_chunk_ids=chunk_ids,
    )


def _compute_summary(results: List[ComplianceResult]) -> ComplianceSummary:
    total = len(results)
    counts = {"compliant": 0, "non_compliant": 0, "partial": 0, "not_verifiable": 0}
    for r in results:
        key = r.judgment if r.judgment in counts else "not_verifiable"
        counts[key] += 1
    verifiable = total - counts["not_verifiable"]
    rate = counts["compliant"] / verifiable if verifiable > 0 else 0.0
    return ComplianceSummary(
        total=total,
        compliance_rate=round(rate, 4),
        **counts,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

@inject_llm_chat_async
@inject_repo_async
async def check_compliance(
    request: ComplianceRequest,
    repo=None,
    llm=None,
    llm_embeddings=None,    # injected by @inject_llm_chat_async, not used directly
    callback_handler=None,  # injected by @inject_llm_chat_async, not used directly
    embedding_config_key=None,
    token_collector: TokenUsageCollector = None,
    **kwargs,
) -> ComplianceReport:
    """
    Run a full compliance check for all requirements in *request*.

    Both the vector-store repository and the judge LLM are resolved by the shared
    infrastructure decorators:
    - ``@inject_repo_async`` — resolves the correct vector-store backend from
      ``request.engine`` (Pinecone serverless/pod, Qdrant, Milvus) with caching.
    - ``@inject_llm_chat_async`` — resolves the judge LLM from ``request.llm`` /
      ``request.model`` / ``request.gptkey`` with ``TimedCache`` (all providers
      supported by the platform: openai, anthropic, google, cohere, mistral,
      groq, deepseek, ollama, vllm, …).

    Requirements are evaluated concurrently up to ``request.max_concurrent_requirements``.
    """
    # When a caller (e.g. the v2 discretionary service) passes its own collector,
    # we only RECORD into it and let the caller own analytics emission + the
    # debug token_usage block. Standalone (v1 endpoint) we own both.
    owns_collector = token_collector is None
    collector = token_collector if token_collector is not None else TokenUsageCollector()
    model_name = model_name_of(request.model)

    semaphore = asyncio.Semaphore(request.max_concurrent_requirements)

    async def _process_one(req: RequirementItem) -> ComplianceResult:
        async with semaphore:
            reranker_config = request.reranker_config
            search_top_k = (
                request.top_k * request.reranking_multiplier
                if reranker_config
                else request.top_k
            )
            qa = QuestionAnswer(
                question=req.text,
                namespace=request.namespace,
                engine=request.engine,
                embedding=request.embedding,
                sparse_encoder=request.sparse_encoder,
                gptkey=request.gptkey,
                model=request.model,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_k=search_top_k,
                search_type=request.search_type,
            )
            try:
                retrieval = await repo.get_chunks_from_repo(qa)
                chunks = retrieval.chunks
                metadata = retrieval.metadata
            except Exception as e:
                logger.warning(f"Retrieval failed for requirement '{req.id}': {e}")
                chunks = []
                metadata = []

            if reranker_config and chunks:
                try:
                    chunks, metadata = await _rerank_chunks(
                        req.text, chunks, metadata, reranker_config, request.top_k
                    )
                except Exception as e:
                    logger.warning(f"Reranking failed for requirement '{req.id}': {e} — proceeding without reranking")

            return await _judge_requirement(
                req, chunks, metadata, request.config, llm,
                token_collector=collector, model_name=model_name,
            )

    results = list(await asyncio.gather(*[_process_one(r) for r in request.requirements]))
    summary = _compute_summary(results)

    report = ComplianceReport(
        domain=request.config.domain,
        namespace=request.namespace,
        summary=summary,
        results=results,
    )

    if owns_collector:
        # Always attempt analytics (fire-and-forget); attach token detail only on debug.
        token_tracking.emit_analytics(
            collector,
            id_project=getattr(request, "id_project", None),
            source="compliance",
            provider=request.llm,
            request_id=getattr(request, "request_id", None),
        )
        if request.debug:
            report.token_usage = collector.to_dict()

    return report
