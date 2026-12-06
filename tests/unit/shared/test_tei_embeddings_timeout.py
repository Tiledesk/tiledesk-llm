"""Il client per-loop di TEIEmbeddings (percorso senza client condiviso: ingestion PDF, /api/qa) deve avere
lo stesso timeout degli altri client di embedding (60 s), non il default httpx di 5 s: con TEI su CPU un
batch da 32 chunk sotto carico supera i 5 s e l'ingestion fallisce (httpx.ReadTimeout)."""
import pytest


@pytest.mark.asyncio
async def test_loop_client_has_embedding_timeout():
    from tilellm.shared.embeddings.embedding_client_manager import TEIEmbeddings

    client = TEIEmbeddings(base_url="http://tei.example", model="m")._loop_client.get()
    try:
        assert client.timeout.read >= 60
    finally:
        await client.aclose()
