"""
Behaviour of both compliance judges with malformed or truncated answers (review of 2026-12-01).

The judge's JSON comes from an LLM conditioned by untrusted documents. Whatever it returns, the
check must neither crash (one bad field failed a whole 4-operator bulk with a 500) nor turn a broken
answer into a silent verdict: a truncated answer, NaN or infinite numbers go to human review.
"""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tilellm.modules.compliance_checker.logic import (
    _judge_float,
    _judge_int,
    _judge_requirement,
    _parse_judge_json,
)
from tilellm.modules.compliance_checker.models import ComplianceReport, ComplianceSummary, RequirementItem
from tilellm.modules.compliance_checker.prompts import get_builtin_config

CHUNKS = ["Pagina di copertina.", "Scheda di sicurezza del prodotto disponibile."]
METADATA = [{"file_name": "a.pdf", "page": 1}, {"file_name": "sds.pdf", "page": 3}]


def _llm(content: str):
    response = MagicMock()
    response.content = content
    llm = AsyncMock()
    llm.ainvoke = AsyncMock(return_value=response)
    return llm


# --- numbers ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [float("inf"), "1e400", float("nan"), "NaN", "Infinity", True, False])
def test_non_finite_and_boolean_numbers_fall_back_to_the_default(value):
    assert _judge_int(value) == 0
    assert _judge_float(value) == 0.0
    assert _judge_float(value, default=None) is None


# --- parser ------------------------------------------------------------------------------

def test_salvage_works_with_many_commas_in_the_cut_field():
    table = ", ".join(f"{i},5 mm" for i in range(600))          # Italian decimals: >1000 commas
    raw = f'{{"judgment": "compliant", "confidence": 0.9, "evidence_text": "{table}'
    parsed = _parse_judge_json(raw)
    assert parsed["judgment"] == "compliant" and parsed["_truncated"] is True


def test_salvage_keeps_the_outer_object_not_a_nested_one():
    raw = '{"judgment": "compliant", "meta": {"k": 1}, "evidence_text": "taglio'
    parsed = _parse_judge_json(raw)
    assert parsed["judgment"] == "compliant" and parsed["_truncated"] is True


# --- tabular judge ------------------------------------------------------------------------

async def _tabular(content: str):
    return await _judge_requirement(RequirementItem(id="C12", text="Scheda di sicurezza"), CHUNKS, METADATA,
                                    get_builtin_config("e_procurement"), _llm(content))


@pytest.mark.asyncio
async def test_tabular_truncated_answer_goes_to_human_review_with_the_proposed_verdict():
    result = await _tabular('{"judgment": "compliant", "confidence": 0.95, "source_chunk_index": 2, '
                            '"evidence_text": "SCHEDADISICUREZZA | tabella copiata')
    assert result.judgment == "not_verifiable"       # v0: no judge_failed field, the reason is in the text
    assert "troncata" in result.justification and "compliant" in result.justification


@pytest.mark.asyncio
async def test_tabular_verdict_after_the_cut_is_not_a_merit_judgment():
    result = await _tabular('{"justification": "ok", "confidence": 0.9, "source_chunk_index": 2, '
                            '"evidence_text": "taglio')
    assert result.judgment == "not_verifiable" and "troncata" in result.justification


@pytest.mark.asyncio
async def test_tabular_nan_confidence_does_not_break_the_response():
    result = await _tabular('{"judgment": "compliant", "confidence": NaN, "source_chunk_index": Infinity, '
                            '"evidence_text": "Scheda di sicurezza", "justification": "ok"}')
    assert result.confidence == 0.0
    json.dumps(result.model_dump(), allow_nan=False)    # the API serializes with allow_nan=False


# --- discretionary judge -------------------------------------------------------------------

async def _discretionary(content: str, mode: str = "variabile"):
    from tilellm.modules.compliance_checker.models_v2 import ComplianceRequestV2, TenderLotRequirements
    from tilellm.models.schemas.retrieval_schemas import RetrievalChunksResult
    from tilellm.modules.compliance_checker.services.discretionary_check_service import DiscretionaryCheckService
    lot = TenderLotRequirements.from_yaml(
        'tender:\n  title: "t"\n  lot_id: "1"\n  lot_name: "L"\nrequirements:\n  tabular: []\n  discretionary:\n'
        f'    - id: P1\n      text: "resistenza"\n      mode: {mode}\n      max_points: 10\n')
    repo = AsyncMock()
    repo.get_chunks_from_repo = AsyncMock(return_value=RetrievalChunksResult(
        namespace="ns", chunks=CHUNKS, metadata=METADATA))
    request = ComplianceRequestV2(
        requirements_yaml="x", namespace="ns", min_confidence=0.6,
        engine={"name": "pinecone", "type": "serverless", "apikey": "k", "vector_size": 1536, "index_name": "i"})
    with patch("tilellm.modules.compliance_checker.services.discretionary_check_service.check_compliance") as cc:
        cc.return_value = ComplianceReport(domain="e_procurement", namespace="ns",
                                           summary=ComplianceSummary(total=0), results=[])
        report = await DiscretionaryCheckService(repo=repo, llm=_llm(content), request=request).evaluate_lot(lot)
    return report.discretionary_results[0]


@pytest.mark.asyncio
async def test_discretionary_truncated_answer_goes_to_human_review():
    result = await _discretionary('{"coefficient": 1.0, "confidence": 0.95, "source_chunk_index": 2, '
                                  '"motivation": "ok", "evidence_text": "Scheda di sicurezza | tabella copiata')
    assert result.human_review_required is True
    assert "troncata" in result.human_review_reason


@pytest.mark.asyncio
async def test_discretionary_nan_confidence_and_coefficient_never_score_silently():
    result = await _discretionary('{"coefficient": NaN, "confidence": NaN, "source_chunk_index": 2, '
                                  '"motivation": "ok", "evidence_text": "Scheda di sicurezza"}')
    assert result.coefficient is None and result.score is None
    assert result.human_review_required is True


@pytest.mark.asyncio
async def test_discretionary_odd_field_types_do_not_crash():
    result = await _discretionary('{"coefficient": "alto", "confidence": 0.9, "source_chunk_index": 2, '
                                  '"measured_value": 14, "measured_quantity": [14], "measured_unit": 7, '
                                  '"motivation": "ok", "evidence_text": "Scheda di sicurezza"}',
                                  mode="proporzionale")
    assert result.measured_value == "14"
    assert result.measured_quantity == 14.0
