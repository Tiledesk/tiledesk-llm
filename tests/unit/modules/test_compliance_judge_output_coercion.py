"""
The judge's JSON comes from an LLM: a field that should be a number can arrive as a list or a string.

Seen on a real 4-operator bulk with Qwen3.6-35B-A3B: "source_chunk_index": [3, 5]. int() on the list
raised TypeError and the whole bulk failed with a 500 after 12 minutes. A malformed field must fall
back to a default, not stop the check.
"""
import pytest

from tilellm.modules.compliance_checker.logic import _judge_float, _judge_int


@pytest.mark.parametrize("value, expected", [
    (3, 3), ("4", 4), (2.0, 2), ([3, 5], 3), (["7"], 7), ([], 0), (None, 0), ("x", 0), ({"a": 1}, 0),
])
def test_judge_int_never_raises(value, expected):
    assert _judge_int(value) == expected


@pytest.mark.parametrize("value, expected", [
    (0.8, 0.8), ("0.9", 0.9), ([0.7, 0.2], 0.7), ([], 0.0), (None, 0.0), ("alta", 0.0),
])
def test_judge_float_never_raises(value, expected):
    assert _judge_float(value) == expected


def test_both_judges_use_the_tolerant_parsers():
    """Tabular (logic.py) and discretionary judges must not call bare int()/float() on raw fields."""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[3] / "tilellm/modules/compliance_checker"
    bare = re.compile(r'(?<![\w])(int|float)\((parsed|raw_output)\.get\("(source_chunk_index|confidence)"')
    for rel in ("logic.py", "services/discretionary_check_service.py"):
        assert not bare.search((root / rel).read_text()), rel
