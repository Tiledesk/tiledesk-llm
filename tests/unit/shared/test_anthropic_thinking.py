"""/api/thinking with Claude: the request body the factory builds for each model generation.

Claude 5.x / Opus 4.7-4.8 reject `budget_tokens` (400) and want `{"type": "adaptive"}`; their thinking
text is omitted unless `display: "summarized"`. Older models with thinking accept only temperature 1.
Built offline through the real factory + ChatAnthropic._get_request_payload (no network)."""
import pytest
from langchain_core.messages import HumanMessage

from tilellm.models.llm import QuestionToLLM
from tilellm.shared.utility import _create_reasoning_llm_instance


async def _body(model, thinking, **extra):
    q = QuestionToLLM(question="x", llm="anthropic", model=model, llm_key="sk-ant-test",
                      max_tokens=4096, temperature=0.0, thinking=thinking, **extra)
    llm = await _create_reasoning_llm_instance(q)
    return llm._get_request_payload([HumanMessage("x")])


def _sampling(body, name):
    """langchain-anthropic 1.7 moves the sampling params into extra_body."""
    return body.get(name, (body.get("extra_body") or {}).get(name))


def _effort(body):
    return (body.get("output_config") or {}).get("effort") or body.get("effort")


@pytest.mark.asyncio
async def test_adaptive_is_accepted_and_shows_the_summarized_reasoning():
    body = await _body("claude-sonnet-5-5", {"type": "adaptive"})
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert _sampling(body, "temperature") is None and _sampling(body, "top_p") is None


@pytest.mark.asyncio
async def test_enabled_with_budget_becomes_adaptive_on_models_that_reject_the_budget():
    body = await _body("claude-sonnet-5-5", {"type": "enabled", "budget_tokens": 2048})
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}


@pytest.mark.asyncio
async def test_older_models_keep_the_budget_and_lose_the_temperature():
    body = await _body("claude-sonnet-4-6", {"type": "enabled", "budget_tokens": 2048})
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert all(_sampling(body, k) is None for k in ("temperature", "top_p", "top_k"))


@pytest.mark.asyncio
async def test_without_thinking_the_temperature_stays_on_older_models():
    body = await _body("claude-sonnet-4-6", None)
    assert "thinking" not in body and _sampling(body, "temperature") == 0.0


@pytest.mark.asyncio
async def test_reasoning_effort_reaches_claude_only_with_a_valid_level():
    assert _effort(await _body("claude-sonnet-5-5", {"type": "adaptive", "reasoning_effort": "high"})) == "high"
    assert _effort(await _body("claude-sonnet-5-5", {"type": "adaptive", "reasoning_effort": "minimal"})) is None


@pytest.mark.asyncio
async def test_disabled_is_passed_through():
    body = await _body("claude-sonnet-4-6", {"type": "disabled"})
    assert body["thinking"] == {"type": "disabled"}
    assert _sampling(body, "temperature") == 0.0


def test_openrouter_turns_reasoning_on_for_adaptive():
    from tilellm.models.schemas.general_schemas import ReasoningConfig
    from tilellm.shared.llm_config import build_openrouter_reasoning
    assert build_openrouter_reasoning(ReasoningConfig(type="adaptive")) == {"reasoning": {"enabled": True}}


@pytest.mark.parametrize("model", ["claude-opus-4-7", "claude-opus-4-8", "claude-sonnet-5-5-20261001"])
@pytest.mark.asyncio
async def test_every_modern_model_gets_adaptive(model):
    body = await _body(model, {"type": "enabled", "budget_tokens": 2048})
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize("thinking", [{"type": "adaptive"}, {"type": "enabled"}])
@pytest.mark.asyncio
async def test_models_before_4_6_get_a_budget_instead_of_adaptive(thinking):
    """Adaptive thinking exists from Claude 4.6: older models need enabled + a budget (minimum 1024)."""
    body = await _body("claude-haiku-4-5", thinking)
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}


@pytest.mark.asyncio
async def test_effort_is_not_sent_to_models_before_4_6():
    body = await _body("claude-haiku-4-5", {"type": "enabled", "budget_tokens": 2048, "reasoning_effort": "high"})
    assert _effort(body) is None
