"""BM25 sparse encoder (Qdrant: IDF computed by the collection) and its guard rails."""
import asyncio
import uuid

import pytest

from tilellm.tools.sparse_encoders import TiledeskSparseEncoders, without_bm25


def test_bm25_query_matches_inflected_document():
    enc = TiledeskSparseEncoders("bm25")
    doc = enc.encode_documents(["La temperatura di polimerizzazione del cemento osseo"])[0]
    query = enc.encode_queries("temperature delle polimerizzazioni")
    shared = set(doc["indices"]) & set(query["indices"])
    assert len(shared) == 2                      # temperatur, polimerizz
    assert all(v == 1.0 for v in query["values"])


def test_bm25_term_frequency_saturates():
    enc = TiledeskSparseEncoders("bm25")
    once, many = enc.encode_documents(["cemento", "cemento " * 50])
    assert many["values"][0] > once["values"][0]
    assert many["values"][0] < 2.2               # k1 + 1


def test_backends_without_idf_use_bge_m3_instead_of_bm25():
    assert without_bm25("bm25") == "bge-m3"
    assert without_bm25("splade") == "splade"
    assert without_bm25(None) is None


def _qdrant():
    from qdrant_client import QdrantClient
    client = QdrantClient("localhost", port=6333, timeout=3)
    try:
        client.get_collections()
    except Exception:
        pytest.skip("Qdrant locale non raggiungibile")
    return client


@pytest.fixture
def collection():
    from qdrant_client import models
    client = _qdrant()
    name = f"zz-test-bm25-{uuid.uuid4().hex[:8]}"
    client.create_collection(
        name,
        vectors_config={"text-dense": models.VectorParams(size=2, distance=models.Distance.COSINE)},
        sparse_vectors_config={"text-sparse": models.SparseVectorParams()},
    )
    yield client, name
    client.delete_collection(name)


def test_first_bm25_write_on_empty_collection_sets_idf(collection):
    from tilellm.store.qdrant.qdrant_repository_local import ensure_sparse_modifier
    client, name = collection
    asyncio.run(ensure_sparse_modifier(client, name, "bm25", write=True))
    modifier = client.get_collection(name).config.params.sparse_vectors["text-sparse"].modifier
    assert str(modifier).lower().endswith("idf")


def test_bm25_rejected_on_collection_indexed_without_idf(collection):
    from qdrant_client import models
    from tilellm.store.qdrant.qdrant_repository_local import ensure_sparse_modifier
    client, name = collection
    client.upsert(name, [models.PointStruct(id=1, vector={"text-dense": [1, 0]}, payload={})])
    with pytest.raises(ValueError):
        asyncio.run(ensure_sparse_modifier(client, name, "bm25", write=True))
    with pytest.raises(ValueError):
        asyncio.run(ensure_sparse_modifier(client, name, "bm25", write=False))


def test_other_encoders_rejected_on_bm25_collection(collection):
    from tilellm.store.qdrant.qdrant_repository_local import ensure_sparse_modifier
    client, name = collection
    asyncio.run(ensure_sparse_modifier(client, name, "bm25", write=True))
    with pytest.raises(ValueError):
        asyncio.run(ensure_sparse_modifier(client, name, "splade", write=False))
    asyncio.run(ensure_sparse_modifier(client, name, "bm25", write=False))   # coherent: ok


# --- default "auto": the collection decides on Qdrant, the old default (splade) elsewhere ---

def test_auto_is_splade_on_backends_without_idf():
    assert without_bm25("auto") == "splade"


def test_request_models_default_to_auto():
    from tilellm.models import QuestionAnswer
    from tilellm.models.llm import ItemSingle
    assert QuestionAnswer.model_fields["sparse_encoder"].default == "auto"
    assert ItemSingle.model_fields["sparse_encoder"].default == "auto"


def test_auto_on_new_collection_writes_bm25(collection):
    from tilellm.store.qdrant.qdrant_repository_local import ensure_sparse_modifier
    client, name = collection
    assert asyncio.run(ensure_sparse_modifier(client, name, "auto", write=True)) == "bm25"
    modifier = client.get_collection(name).config.params.sparse_vectors["text-sparse"].modifier
    assert str(modifier).lower().endswith("idf")
    assert asyncio.run(ensure_sparse_modifier(client, name, "auto", write=False)) == "bm25"


def test_auto_on_legacy_collection_stays_splade(collection):
    from qdrant_client import models
    from tilellm.store.qdrant.qdrant_repository_local import ensure_sparse_modifier
    client, name = collection
    client.upsert(name, [models.PointStruct(id=1, vector={"text-dense": [1, 0]}, payload={})])
    assert asyncio.run(ensure_sparse_modifier(client, name, "auto", write=True)) == "splade"
    assert asyncio.run(ensure_sparse_modifier(client, name, "auto", write=False)) == "splade"
    assert client.get_collection(name).config.params.sparse_vectors["text-sparse"].modifier is None
