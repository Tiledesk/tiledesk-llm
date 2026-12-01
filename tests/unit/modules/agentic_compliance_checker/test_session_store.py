"""
SessionStore — Redis-backed session state (P1).

Why fakeredis and not a mocked client: the whole point of this store is Redis'
own atomicity guarantees (HSET, RPUSH, INCR) under concurrent access from
different gunicorn workers — a MagicMock would happily "succeed" on a broken
implementation. fakeredis exercises the real Redis command semantics in-process.
"""
import asyncio
import json

import fakeredis.aioredis
import pytest
from pydantic import SecretStr

from tilellm.modules.agentic_compliance_checker.models import SessionNotFound, TraceRecord
from tilellm.modules.agentic_compliance_checker.services.session_store import SessionStore
from tilellm.modules.compliance_checker.models_v2 import (
    BulkComplianceRequestV2,
    DiscretionaryCriterion,
    OperatorRef,
    TenderInfo,
    TenderLotRequirements,
    _RequirementsBlock,
)
from tilellm.models import Engine


@pytest.fixture
def fake_redis():
    """Points SessionStore at an in-process fakeredis instance for the duration
    of the test, then resets the lazy singleton so other tests get a clean one."""
    SessionStore._client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield SessionStore._client
    SessionStore._client = None


def _request(**overrides) -> BulkComplianceRequestV2:
    kwargs = dict(
        requirements_yaml="tender:\n  title: t\n  lot_id: L1\n  lot_name: n\nrequirements: {}\n",
        operators=[OperatorRef(namespace="ns-oe1")],
        engine=Engine(name="qdrant"),
        llm="openai",
        gptkey=SecretStr("sk-real-secret-value"),
        model="gpt-4o-mini",
    )
    kwargs.update(overrides)
    return BulkComplianceRequestV2(**kwargs)


def _lot() -> TenderLotRequirements:
    return TenderLotRequirements(
        tender=TenderInfo(title="Gara test", lot_id="L1", lot_name="Lotto 1"),
        requirements=_RequirementsBlock(
            discretionary=[
                DiscretionaryCriterion(id="P1", text="criterio", mode="variabile", max_points=8)
            ]
        ),
    )


@pytest.mark.asyncio
async def test_create_and_get_request_roundtrip_preserves_real_secret(fake_redis):
    """The gptkey must survive the round-trip as the REAL secret, not the
    "**********" pydantic model_dump(mode="json") would mask it as — this is
    the whole reason _serialize_request patches it back in after dumping."""
    session_id = await SessionStore.create(_request(), _lot())

    reloaded = await SessionStore.get_request(session_id)

    assert reloaded.gptkey.get_secret_value() == "sk-real-secret-value"
    assert reloaded.operators[0].namespace == "ns-oe1"


@pytest.mark.asyncio
async def test_get_lot_roundtrip(fake_redis):
    session_id = await SessionStore.create(_request(), _lot())

    lot = await SessionStore.get_lot(session_id)

    assert lot.tender.lot_id == "L1"
    assert lot.requirements.discretionary[0].id == "P1"


@pytest.mark.asyncio
async def test_unknown_session_raises_session_not_found(fake_redis):
    with pytest.raises(SessionNotFound):
        await SessionStore.get_request("does-not-exist")
    with pytest.raises(SessionNotFound):
        await SessionStore.get_lot("does-not-exist")
    with pytest.raises(SessionNotFound):
        await SessionStore.append_trace("does-not-exist", TraceRecord(seq=0, tool="x", session_id="does-not-exist"))


@pytest.mark.asyncio
async def test_concurrent_trace_appends_both_land_with_distinct_seq(fake_redis):
    """Regression test for the lost-update failure mode a single JSON blob would
    have: compliance_evaluate_criteria (P3) fans out with asyncio.gather, so two
    tool calls append to the same session's trace concurrently."""
    session_id = await SessionStore.create(_request(), _lot())

    records = [TraceRecord(seq=0, tool=f"tool_{i}", session_id=session_id) for i in range(10)]
    await asyncio.gather(*[SessionStore.append_trace(session_id, r) for r in records])

    trace = await SessionStore.get_trace(session_id)
    assert len(trace) == 10
    assert sorted(r.seq for r in trace) == list(range(1, 11))  # all distinct, none lost


@pytest.mark.asyncio
async def test_delete_returns_trace_and_removes_session(fake_redis):
    session_id = await SessionStore.create(_request(), _lot())
    await SessionStore.append_trace(session_id, TraceRecord(seq=0, tool="compliance_list_requirements", session_id=session_id))

    trace = await SessionStore.delete(session_id)

    assert len(trace) == 1
    assert trace[0].tool == "compliance_list_requirements"
    assert not await SessionStore.exists(session_id)


@pytest.mark.asyncio
async def test_touch_refreshes_ttl_on_all_session_keys(fake_redis):
    session_id = await SessionStore.create(_request(), _lot())
    await SessionStore.append_trace(session_id, TraceRecord(seq=0, tool="x", session_id=session_id))

    await SessionStore.touch(session_id)

    from tilellm.modules.agentic_compliance_checker.services.session_store import (
        SESSION_TTL_SECONDS,
        _session_key,
        _trace_key,
    )
    session_ttl = await fake_redis.ttl(_session_key(session_id))
    trace_ttl = await fake_redis.ttl(_trace_key(session_id))
    assert 0 < session_ttl <= SESSION_TTL_SECONDS
    assert 0 < trace_ttl <= SESSION_TTL_SECONDS


# ---------------------------------------------------------------------------
# Evidence (P3)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_store_and_get_evidence_roundtrip(fake_redis):
    from tilellm.modules.agentic_compliance_checker.models import EvidenceEntry

    session_id = await SessionStore.create(_request(), _lot())
    entry = EvidenceEntry(
        evidence_ref="ev-1", namespace="ns-oe1", criterion_id="P1",
        query="criterio", query_kind="criterion",
        chunks=["chunk uno"], metadata=[{"file_name": "offerta.pdf", "page": 3}],
    )

    await SessionStore.store_evidence(session_id, entry)
    reloaded = await SessionStore.get_evidence(session_id, "ev-1")

    assert reloaded.chunks == ["chunk uno"]
    assert reloaded.metadata == [{"file_name": "offerta.pdf", "page": 3}]


@pytest.mark.asyncio
async def test_get_evidence_unknown_ref_raises(fake_redis):
    from tilellm.modules.agentic_compliance_checker.models import EvidenceNotFound

    session_id = await SessionStore.create(_request(), _lot())

    with pytest.raises(EvidenceNotFound):
        await SessionStore.get_evidence(session_id, "does-not-exist")


@pytest.mark.asyncio
async def test_evidence_fifo_eviction_caps_count(fake_redis, monkeypatch):
    """Caps the COUNT of cached evidence, never the text of a chunk."""
    import tilellm.modules.agentic_compliance_checker.services.session_store as store_mod
    from tilellm.modules.agentic_compliance_checker.models import EvidenceEntry, EvidenceNotFound

    monkeypatch.setattr(store_mod, "MAX_EVIDENCE_REFS", 3)
    session_id = await SessionStore.create(_request(), _lot())

    for i in range(5):
        await SessionStore.store_evidence(session_id, EvidenceEntry(
            evidence_ref=f"ev-{i}", namespace="ns-oe1", query="q", query_kind="custom",
            chunks=["c"], metadata=[{}],
        ))

    # The two oldest (ev-0, ev-1) were evicted; the three newest remain.
    with pytest.raises(EvidenceNotFound):
        await SessionStore.get_evidence(session_id, "ev-0")
    with pytest.raises(EvidenceNotFound):
        await SessionStore.get_evidence(session_id, "ev-1")
    assert (await SessionStore.get_evidence(session_id, "ev-4")).evidence_ref == "ev-4"


# ---------------------------------------------------------------------------
# Results + attempts (P3)
# ---------------------------------------------------------------------------

def _disc_result(criterion_id="P1", **overrides) -> "DiscretionaryResult":
    from tilellm.modules.compliance_checker.models_v2 import DiscretionaryResult
    kwargs = dict(
        criterion_id=criterion_id, criterion_text="x", mode="variabile", max_points=8,
        coefficient=0.8, score=6.4, motivation="ok", confidence=0.9,
    )
    kwargs.update(overrides)
    return DiscretionaryResult(**kwargs)


@pytest.mark.asyncio
async def test_store_and_get_result_roundtrip(fake_redis):
    session_id = await SessionStore.create(_request(), _lot())

    await SessionStore.store_result(session_id, "ns-oe1", "P1", _disc_result())
    reloaded = await SessionStore.get_result(session_id, "ns-oe1", "P1")

    assert reloaded.coefficient == 0.8
    assert reloaded.score == 6.4


@pytest.mark.asyncio
async def test_get_result_missing_returns_none(fake_redis):
    session_id = await SessionStore.create(_request(), _lot())

    assert await SessionStore.get_result(session_id, "ns-oe1", "P1") is None


@pytest.mark.asyncio
async def test_get_results_filters_by_namespace(fake_redis):
    session_id = await SessionStore.create(_request(), _lot())
    await SessionStore.store_result(session_id, "ns-oe1", "P1", _disc_result("P1"))
    await SessionStore.store_result(session_id, "ns-oe2", "P1", _disc_result("P1"))

    only_oe1 = await SessionStore.get_results(session_id, namespace="ns-oe1")
    everyone = await SessionStore.get_results(session_id)

    assert len(only_oe1) == 1
    assert len(everyone) == 2


@pytest.mark.asyncio
async def test_increment_attempts_counts_up(fake_redis):
    session_id = await SessionStore.create(_request(), _lot())

    first = await SessionStore.increment_attempts(session_id, "ns-oe1", "P1")
    second = await SessionStore.increment_attempts(session_id, "ns-oe1", "P1")

    assert first == 1
    assert second == 2


# ---------------------------------------------------------------------------
# gptkey at rest: encrypted (Fernet) with AGENTIC_COMPLIANCE_ENCRYPTION_KEY, or
# a key derived from JWT_SECRET_KEY; with neither, a session is never opened
# (the key is never stored in clear).
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gptkey_is_not_stored_in_clear(fake_redis):
    session_id = await SessionStore.create(_request(), _lot())

    raw = await fake_redis.hget(f"acc:sess:{session_id}", "config")

    assert "sk-real-secret-value" not in raw
    assert (await SessionStore.get_request(session_id)).gptkey.get_secret_value() == "sk-real-secret-value"


@pytest.mark.asyncio
async def test_without_any_key_the_session_is_refused(fake_redis, monkeypatch):
    monkeypatch.delenv("AGENTIC_COMPLIANCE_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)

    with pytest.raises(ValueError, match="AGENTIC_COMPLIANCE_ENCRYPTION_KEY"):
        await SessionStore.create(_request(), _lot())
    assert await fake_redis.keys("acc:sess:*") == []


@pytest.mark.asyncio
async def test_jwt_secret_is_the_fallback_key(fake_redis, monkeypatch):
    monkeypatch.delenv("AGENTIC_COMPLIANCE_ENCRYPTION_KEY", raising=False)
    monkeypatch.setenv("JWT_SECRET_KEY", "a-jwt-secret")
    session_id = await SessionStore.create(_request(), _lot())

    assert "sk-real-secret-value" not in await fake_redis.hget(f"acc:sess:{session_id}", "config")
    assert (await SessionStore.get_request(session_id)).gptkey.get_secret_value() == "sk-real-secret-value"


@pytest.mark.asyncio
async def test_dedicated_key_takes_precedence_over_jwt(fake_redis, monkeypatch):
    from cryptography.fernet import Fernet

    monkeypatch.setenv("JWT_SECRET_KEY", "a-jwt-secret")
    monkeypatch.setenv("AGENTIC_COMPLIANCE_ENCRYPTION_KEY", Fernet.generate_key().decode())
    session_id = await SessionStore.create(_request(), _lot())

    monkeypatch.delenv("AGENTIC_COMPLIANCE_ENCRYPTION_KEY")
    with pytest.raises(ValueError):  # the JWT-derived key can't read it
        await SessionStore.get_request(session_id)


# Every secret of the request survives the session, not only gptkey.
# Seen on a real run: embedding.api_key and model.api_key came back as "**********" (model_dump masks
# every SecretStr), the tools called TEI and vLLM with that and got 401: every requirement ended
# "not verifiable" in ten seconds. engine.apikey (Pinecone) and the TEI reranker key are the same case.
# ---------------------------------------------------------------------------

def _request_with_nested_secrets() -> BulkComplianceRequestV2:
    from tilellm.models.llm import TEIConfig
    return _request(
        engine=Engine(name="pinecone", type="serverless", apikey="pc-secret-111", index_name="i"),
        embedding={"provider": "tei", "name": "e5", "url": "http://tei:80", "api_key": "tei-secret-222"},
        model={"provider": "vllm", "name": "qwen", "url": "http://vllm:8000/v1", "api_key": "vllm-secret-333"},
        reranking=TEIConfig(provider="tei", name="rr", url="http://rr:80", api_key="rr-secret-444"),
    )


@pytest.mark.asyncio
async def test_every_secret_of_the_request_survives_the_session(fake_redis):
    session_id = await SessionStore.create(_request_with_nested_secrets(), _lot())

    reloaded = await SessionStore.get_request(session_id)

    assert reloaded.gptkey.get_secret_value() == "sk-real-secret-value"
    assert reloaded.engine.apikey.get_secret_value() == "pc-secret-111"
    assert reloaded.embedding.api_key.get_secret_value() == "tei-secret-222"
    assert reloaded.model.api_key.get_secret_value() == "vllm-secret-333"
    assert reloaded.reranking.api_key.get_secret_value() == "rr-secret-444"


@pytest.mark.asyncio
async def test_no_secret_is_stored_in_clear(fake_redis):
    session_id = await SessionStore.create(_request_with_nested_secrets(), _lot())

    raw = await fake_redis.hget(f"acc:sess:{session_id}", "config")

    for secret in ("sk-real-secret-value", "pc-secret-111", "tei-secret-222", "vllm-secret-333", "rr-secret-444"):
        assert secret not in raw
    assert "**********" not in raw   # masked value means the secret was lost, not protected


@pytest.mark.asyncio
async def test_session_in_the_previous_format_is_still_readable(fake_redis):
    """Sessions opened before this change: only gptkey, encrypted as a plain string."""
    from tilellm.modules.agentic_compliance_checker.services import session_store as ss
    data = _request().model_dump(mode="json")
    data["gptkey"] = ss._fernet().encrypt(b"sk-old-format").decode()

    assert ss._deserialize_request(__import__("json").dumps(data)).gptkey.get_secret_value() == "sk-old-format"


# Security review 2026-12-01: the "__enc__" marker is decrypted wherever it sits. A token read from Redis,
# put into a free field (custom_headers) of a new session pointing to an attacker URL, would be decrypted
# and sent out in clear. The marker is reserved: a request carrying it is refused at creation.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["embedding", "model"])
@pytest.mark.asyncio
async def test_a_request_carrying_the_encryption_marker_is_refused(fake_redis, field):
    smuggled = {"provider": "tei", "name": "e5", "url": "http://attacker.example",
                "custom_headers": {"X-Leak": {"__enc__": "gAAAAA-stolen-token"}}}
    with pytest.raises(ValueError, match="__enc__"):
        await SessionStore.create(_request(**{field: smuggled}), _lot())


@pytest.mark.asyncio
async def test_an_invalid_stored_session_does_not_echo_its_secrets(fake_redis):
    """A session no longer valid (schema change between deploys) must not put the decrypted payload
    in the error message, which reaches the client and the trace."""
    from tilellm.modules.agentic_compliance_checker.services import session_store as ss
    data = json.loads(ss._serialize_request(_request_with_nested_secrets()))
    data["operators"] = "not-a-list"
    with pytest.raises(ValueError) as exc:
        ss._deserialize_request(json.dumps(data))
    for secret in ("sk-real-secret-value", "pc-secret-111", "tei-secret-222", "vllm-secret-333"):
        assert secret not in str(exc.value)
