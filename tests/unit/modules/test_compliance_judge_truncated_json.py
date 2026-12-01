"""
A judge answer cut at max_tokens must not be thrown away when its verdict is already complete.

Seen with Qwen3.6-35B-A3B on a real tender: the model copied a whole table into evidence_text, the
answer stopped at max_tokens and the JSON was never closed. The parser found "no JSON object", both
attempts failed and the requirement went to human review although judgment, confidence and the
cited chunk were already there.
"""
import pytest

from tilellm.modules.compliance_checker.logic import JudgeInvocationError, _parse_judge_json

TRUNCATED = ('{\n  "judgment": "compliant",\n  "confidence": 1.0,\n  "source_chunk_index": 5,\n'
             '  "evidence_text": "SCHEDADISICUREZZASDSDEIPRODOTTI(SEPREVISTAPERLEGGE) | Safety Data Sheet, Synimed')


def test_truncated_answer_keeps_the_complete_fields():
    parsed = _parse_judge_json(TRUNCATED)
    assert parsed["judgment"] == "compliant"
    assert parsed["confidence"] == 1.0
    assert parsed["source_chunk_index"] == 5
    assert "evidence_text" not in parsed      # the cut field is dropped, not half-kept
    assert parsed["_truncated"] is True


def test_complete_answer_in_fences_is_unchanged():
    parsed = _parse_judge_json('```json\n{"judgment": "non_compliant", "confidence": 0.8}\n```')
    assert parsed == {"judgment": "non_compliant", "confidence": 0.8}


def test_no_json_at_all_still_fails():
    with pytest.raises(JudgeInvocationError):
        _parse_judge_json("Mi dispiace, non posso rispondere.")


def test_truncated_before_any_complete_field_still_fails():
    with pytest.raises(JudgeInvocationError):
        _parse_judge_json('{\n  "judgment": "compl')
