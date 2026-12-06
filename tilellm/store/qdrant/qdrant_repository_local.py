import asyncio
import datetime
import time
import uuid

from langchain_core.documents import Document
from langchain_qdrant import  QdrantVectorStore
from qdrant_client import models, AsyncQdrantClient, QdrantClient

from tilellm.shared.untrusted_content import strip_invisible_documents
from tilellm.models.schemas import (RepositoryQueryResult,
                                    RepositoryItems,
                                    IndexingResult,
                                    RepositoryNamespaceResult,
                                    RepositoryItemNamespaceResult,
                                    RepositoryIdSummaryResult,
                                    RepositoryDescNamespaceResult,
                                    RepositoryNamespace, RetrievalChunksResult
                                    )
from tilellm.models import (MetadataItem,
                            Engine,
                            ItemSingle,
                            QuestionAnswer
                            )

from typing import Dict, List, Optional, Union

import logging

from tilellm.models.llm import TEIConfig
from tilellm.models.document_type import FETCHED_TYPES

from tilellm.shared.embeddings.embedding_client_manager import inject_embedding_async_optimized, \
    inject_embedding_qa_async_optimized
from tilellm.shared.sparse_util import hybrid_score_norm
from tilellm.shared.timed_cache import TimedCache
from tilellm.shared.utility import _hash_api_key
from tilellm.store.vector_store_repository import VectorStoreRepository, VectorStoreIndexingError
from tilellm.tools.document_tools import fetch_documents, calc_embedding_cost, _extract_file_name, chunk_source
from tilellm.tools.sparse_encoders import TiledeskSparseEncoders
from tilellm.modules.ingestion.text_processor import process_auto_detected_text

logger = logging.getLogger(__name__)


def _rrf_prefetch(dense, sparse, limit: int) -> List[models.Prefetch]:
    """Dense + sparse branches for an RRF hybrid query, each fetching `limit` candidates.

    The limit is not optional in practice: Qdrant defaults every Prefetch to 10, which
    silently capped the fused pool at 20 whatever top_k asked for (top_k=45 -> 20 on
    real data), making the reranking oversample a no-op.
    """
    return [
        models.Prefetch(query=dense, using="text-dense", limit=limit),
        models.Prefetch(query=sparse, using="text-sparse", limit=limit),
    ]


class CachedVectorStore:
    """
    Una classe wrapper per gestire in modo asincrono e con caching
    un client Qdrant e la relativa VectorStore di LangChain.
    """

    def __init__(self, engine, embeddings, emb_dimension):
        self.engine = engine
        self.embeddings = embeddings
        self.emb_dimension = emb_dimension

        self._qdrant_client: QdrantClient | None = None
        self._lock = asyncio.Lock()
        self._loop = None
        self._collection_ready = False  # True dopo che la collection è confermata esistente

        # Logica di throttling per i test di connessione (invariata)
        self._last_check = 0.0
        self._check_every_sec = 60

    async def _ensure_client(self):
        """
        Assicura che il client Qdrant sia inizializzato, sia in esecuzione
        sull'event loop corretto e che la collection esista.
        """
        cur_loop = asyncio.get_running_loop()
        # Fast path: skip lock acquisition when already fully initialised on the
        # current event loop.  Safe in asyncio (single-threaded) because there
        # are no await points between the read and the return.
        if self._collection_ready and self._qdrant_client is not None and self._loop is cur_loop:
            return
        async with self._lock:
            # Se il client non esiste o l'event loop è cambiato, lo ricreiamo
            if self._qdrant_client is None or self._loop is not cur_loop:
                if self._qdrant_client:
                    try:
                        await self._qdrant_client.close()
                    except Exception as e:
                        logger.warning(f"Errore durante la chiusura del vecchio client Qdrant: {e}")

                logger.info(f"Creazione di un nuovo client QdrantClient per l'host: {self.engine.host}")
                if self.engine.deployment == "local":
                    self._qdrant_client = QdrantClient(host=self.engine.host, port=self.engine.port)
                else:
                    url = f"{self.engine.host}:{self.engine.port}" if self.engine.port else self.engine.host
                    self._qdrant_client = QdrantClient(
                        url=url,
                        api_key=self.engine.apikey.get_secret_value()
                    )
                self._loop = cur_loop
                self._collection_ready = False  # Reset: nuovo client, collection da verificare

            # Crea la collection solo se non già confermata in questa sessione
            if not self._collection_ready:
                await self._create_collection_if_not_exists()
                self._collection_ready = True

    async def get_index(self):
        await self._ensure_client()
        return self._qdrant_client

    async def get_vector_store(self) -> QdrantVectorStore:
        """
        Restituisce un'istanza di QdrantVectorStore (da LangChain) pronta all'uso.
        """
        await self._ensure_client()
        return QdrantVectorStore(
            client=self._qdrant_client,
            collection_name=self.engine.index_name,
            embedding=self.embeddings,
            vector_name="text-dense",
            sparse_vector_name="text-sparse",
            # The validation embeds a dummy text with a SYNC embed_documents call from
            # inside the event loop, on every retrieval — it deadlocked a worker.
            # _ensure_client already checks the collection asynchronously.
            validate_collection_config=False,
        )

    async def get_client(self) -> QdrantClient:
        """
        Restituisce il client Qdrant asincrono.
        """
        await self._ensure_client()
        return self._qdrant_client

    async def test_connection(self) -> bool:
        """
        Verifica la connessione con il servizio Qdrant, con throttling per evitare controlli eccessivi.
        Include una logica di recovery per riconnettersi in caso di fallimento.
        """
        now = time.time()
        if now - self._last_check < self._check_every_sec:
            return True

        try:
            client = await self.get_client()
            # Un modo semplice per testare la connessione è ottenere info sulla collection
            await client.get_collection(collection_name=self.engine.index_name)
            self._last_check = now
            return True
        except Exception as e:
            logger.warning(f"Test di connessione a Qdrant fallito: {e}. Tento il ripristino.")
            # Logica di recovery: resetta il client per forzare una nuova creazione
            async with self._lock:
                if self._qdrant_client:
                    try:
                        self._qdrant_client.close()
                    except Exception as e:
                        logger.debug(f"Close problem {repr(e)}")
                        pass
                self._qdrant_client = None
                self._collection_ready = False  # Reset: la collection andrà riverificata

            # Singolo tentativo di retry
            try:
                logger.info("Nuovo tentativo di connessione dopo il fallimento...")
                client = await self.get_client()
                await client.get_collection(collection_name=self.engine.index_name)
                self._last_check = time.time()
                logger.info("Connessione a Qdrant ripristinata con successo.")
                return True
            except Exception as retry_e:
                logger.error(f"Il tentativo di ripristino della connessione è fallito: {retry_e}")
                return False

    async def _create_collection_if_not_exists(self):
        """
        Crea la collection Qdrant se non esiste.
        Gestisce la race condition tra worker concorrenti (409 Conflict ignorato).
        """
        from qdrant_client.http.exceptions import UnexpectedResponse

        collection_name = self.engine.index_name

        # Fast-path: controlla se la collection esiste già
        try:
            if self._qdrant_client.collection_exists(collection_name=collection_name):
                logger.debug(f"Collection '{collection_name}' già esistente, nessuna azione.")
                return
        except Exception as check_err:
            # Se il check fallisce (es. errore di rete), proviamo comunque a creare:
            # il 409 sotto gestirà il caso in cui esiste già.
            logger.warning(f"Impossibile verificare l'esistenza della collection '{collection_name}': {check_err}. Tentativo di creazione...")

        logger.info(f"Collection '{collection_name}' non trovata. Avvio creazione...")
        metric_distance = models.Distance[self.engine.metric.upper()]
        try:
            self._qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config={"text-dense": models.VectorParams(
                    size=self.emb_dimension,
                    distance=metric_distance
                )},
                sparse_vectors_config={
                    "text-sparse": models.SparseVectorParams(
                        index=models.SparseIndexParams(
                            on_disk=True,
                        )
                    )
                }
            )
            logger.info(f"Collection '{collection_name}' creata con successo.")
        except UnexpectedResponse as e:
            if e.status_code == 409:
                # Race condition: un altro worker ha creato la collection in contemporanea.
                # Non è un errore: la collection esiste e possiamo procedere.
                logger.info(f"Collection '{collection_name}' già creata da un altro processo (409 ignorato).")
            else:
                raise

    async def close(self):
        """Chiude la connessione del client Qdrant."""
        if self._qdrant_client:
            try:
                self._qdrant_client.close()
                logger.info("Client Qdrant chiuso correttamente.")
            finally:
                self._qdrant_client = None
                self._loop = None



class QdrantRepository(VectorStoreRepository):
    sparse_enabled = True

    @staticmethod
    async def create_index_cache_wrapper(engine, embeddings, emb_dimension, embedding_config_key=None,
                                         cache_suffix=None) -> CachedVectorStore:
        """
        Ottiene un'istanza di CachedVectorStore dalla cache o ne crea una nuova.
        La chiave della cache è basata sui parametri di connessione di Qdrant e sulla configurazione embedding.
        """
        cache_key = (
            engine.host,
            engine.port,
            engine.index_name,
            _hash_api_key(engine.apikey.get_secret_value()) if engine.apikey else "",
            embedding_config_key if embedding_config_key is not None else "default"
        # Aggiunto per evitare conflitti cache tra diversi embedding
        )
        if cache_suffix is not None:
            cache_key = cache_key + (cache_suffix,)

        async def _wrapper_creator():
            return await _create_vector_store_instance(engine, embeddings, emb_dimension)

        wrapper = await TimedCache.async_get(
            object_type="qdrant_vector_store_wrapper",
            key=cache_key,
            constructor=_wrapper_creator
        )
        return wrapper

    async def create_index(self, engine, embeddings, emb_dimension, embedding_config_key=None) -> QdrantVectorStore:
        """
        Metodo principale per ottenere la VectorStore finale.
        Utilizza il wrapper cachato per gestire la connessione.
        """
        cached_vs_wrapper = await self.create_index_cache_wrapper(
            engine, embeddings, emb_dimension, embedding_config_key
        )
        return await cached_vs_wrapper.get_vector_store()

    def build_filter(
        self,
        namespace: str,
        filter_dict: Optional[Dict] = None,
        metadata_filter: Optional[Dict] = None,
    ) -> models.Filter:
        """
        Build Qdrant Filter from namespace, optional tag filter, and optional
        arbitrary payload field filter.

        ``metadata_filter`` accepts a flat dict of ``{field: {operator: value}}``
        conditions where operators are ``$eq``, ``$ne``, ``$gte``, ``$lte``, ``$in``.
        Example::

            {
                "digest_type": {"$ne": "digest"},
                "date": {"$gte": "2026-04-14", "$lte": "2026-04-14"},
            }

        Fields are mapped to ``metadata.<field>`` in the Qdrant payload.
        """
        from qdrant_client import models

        # Namespace is always required
        must_conditions = [
            models.FieldCondition(
                key="metadata.namespace",
                match=models.MatchValue(value=namespace),
            )
        ]
        must_not_conditions = []

        # --- Tags filter (legacy, from build_tags_filter) ---
        if filter_dict:
            def convert_tags_condition(fd: Dict):
                if "$and" in fd:
                    return models.Filter(must=[convert_tags_condition(s) for s in fd["$and"]])
                if "$or" in fd:
                    return models.Filter(should=[convert_tags_condition(s) for s in fd["$or"]])
                if "$not" in fd:
                    return models.Filter(must_not=[convert_tags_condition(fd["$not"])])
                if "tags" in fd:
                    tag_cond = fd["tags"]
                    if "$in" in tag_cond:
                        return models.FieldCondition(key="metadata.tags", match=models.MatchAny(any=tag_cond["$in"]))
                    if "$nin" in tag_cond:
                        return models.FieldCondition(key="metadata.tags", match=models.MatchExcept(except_=tag_cond["$nin"]))
                logger.warning(f"Unsupported tag filter structure: {fd}")
                return models.Filter()

            tag_cond = convert_tags_condition(filter_dict)
            dump = tag_cond.model_dump() if isinstance(tag_cond, models.Filter) else {}
            if not isinstance(tag_cond, models.Filter) or any(dump.get(k) for k in ("must", "should", "must_not")):
                must_conditions.append(tag_cond)

        # --- Arbitrary payload field filter ---
        if metadata_filter:
            for field, condition in metadata_filter.items():
                key = f"metadata.{field}"
                if not isinstance(condition, dict):
                    # Plain equality shorthand
                    must_conditions.append(
                        models.FieldCondition(key=key, match=models.MatchValue(value=condition))
                    )
                    continue

                if "$eq" in condition:
                    must_conditions.append(
                        models.FieldCondition(key=key, match=models.MatchValue(value=condition["$eq"]))
                    )
                elif "$ne" in condition:
                    must_not_conditions.append(
                        models.FieldCondition(key=key, match=models.MatchValue(value=condition["$ne"]))
                    )
                else:
                    # Range: $gte / $lte (may appear together)
                    gte = condition.get("$gte")
                    lte = condition.get("$lte")
                    if gte is not None or lte is not None:
                        def _is_iso_date(val) -> bool:
                            if not isinstance(val, str):
                                return False
                            try:
                                datetime.datetime.fromisoformat(val)
                                return True
                            except ValueError:
                                return False

                        if _is_iso_date(gte) or _is_iso_date(lte):
                            must_conditions.append(
                                models.FieldCondition(
                                    key=key,
                                    range=models.DatetimeRange(
                                        gte=datetime.datetime.fromisoformat(gte) if gte else None,
                                        lte=datetime.datetime.fromisoformat(lte) if lte else None,
                                    ),
                                )
                            )
                        else:
                            must_conditions.append(
                                models.FieldCondition(
                                    key=key,
                                    range=models.Range(gte=gte, lte=lte),
                                )
                            )
                    if "$in" in condition:
                        must_conditions.append(
                            models.FieldCondition(key=key, match=models.MatchAny(any=condition["$in"]))
                        )

        return models.Filter(
            must=must_conditions or None,
            must_not=must_not_conditions or None,
        )

    async def aadd_documents(self, engine: Engine, documents: List[Document], namespace: str, embedding_model: any, sparse_encoder: Union[str, TEIConfig, None] = None, **kwargs):
        logger.info(f"Adding {len(documents)} documents to namespace '{namespace}' with hybrid embeddings.")
        documents = strip_invisible_documents(documents)  # F1

        # 1. Get Qdrant Client
        cached_vs_wrapper = await self.create_index_cache_wrapper(engine, embedding_model, await self.get_embeddings_dimension(embedding_model))
        qdrant_client = await cached_vs_wrapper.get_client()
        collection_name = engine.index_name
        sparse_encoder = await ensure_sparse_modifier(qdrant_client, collection_name, sparse_encoder, write=True)
        sparse_encoder = TiledeskSparseEncoders(sparse_encoder) if sparse_encoder is not None else None

        try:
            # 1.5 Create payload indexes if they don't exist
            try:
                qdrant_client.create_payload_index(
                    collection_name=collection_name,
                    field_name="metadata.namespace",
                    field_schema="keyword"
                )
                qdrant_client.create_payload_index(
                    collection_name=collection_name,
                    field_name="metadata.id",
                    field_schema="keyword"
                )
                logger.info(f"Payload indexes created for 'metadata.namespace' and 'metadata.id' in collection '{collection_name}'.")
            except Exception as e:
                # Ignore if already exists, but log other errors
                if "already exists" not in str(e).lower() and "already present" not in str(e).lower():
                    logger.warning(f"Could not create payload indexes: {e}")

            # 2. Clear namespace before adding new documents
            # If metadata_id is provided, clear only that specific document
            skip_delete = kwargs.get('skip_delete', False)
            metadata_id = kwargs.get('metadata_id')
            if skip_delete:
                logger.info(f"skip_delete=True, skipping deletion for namespace '{namespace}'.")
            elif metadata_id:
                logger.info(f"Clearing document '{metadata_id}' from namespace '{namespace}' before upserting.")
                delete_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.namespace",
                            match=models.MatchValue(value=namespace)
                        ),
                        models.FieldCondition(
                            key="metadata.id",
                            match=models.MatchValue(value=metadata_id)
                        )
                    ]
                )
            else:
                logger.info(f"No metadata_id provided. Clearing entire namespace '{namespace}' before upserting.")
                delete_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.namespace",
                            match=models.MatchValue(value=namespace)
                        )
                    ]
                )

            # Get event loop for executor tasks (used in sparse embedding and upsert)
            loop = asyncio.get_event_loop()

            if not skip_delete:
                # Use executor for synchronous delete.
                # If the collection does not exist yet there is nothing to delete;
                # in that case we reset the readiness flag so that _ensure_client()
                # creates it before the upsert below.
                try:
                    await loop.run_in_executor(
                        None,
                        lambda: qdrant_client.delete(
                            collection_name=collection_name,
                            points_selector=models.FilterSelector(filter=delete_filter)
                        )
                    )
                    logger.info(f"Cleared existing points for filter in collection '{collection_name}'.")
                except Exception as del_err:
                    err_str = str(del_err).lower()
                    if "not found" in err_str or "doesn't exist" in err_str or "404" in str(del_err):
                        logger.info(f"Collection '{collection_name}' does not exist yet – will be created on upsert.")
                        # Force re-creation before the upsert step
                        cached_vs_wrapper._collection_ready = False
                        await cached_vs_wrapper._ensure_client()
                    else:
                        raise

            # 3. Prepare data and embeddings
            doc_batch_size = 32 # Reduced to match TEI server batch limit
            contents = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]

            point_ids_generated = []

            for i in range(0, len(documents), doc_batch_size):
                batch_contents = contents[i: i + doc_batch_size]
                batch_metadatas = metadatas[i: i + doc_batch_size]
                batch_ids = [str(uuid.uuid4()) for _ in batch_contents]

                # Generate dense embeddings
                dense_embeds = await embedding_model.aembed_documents(batch_contents)

                # Generate sparse embeddings only when a sparse encoder is configured
                if sparse_encoder is not None:
                    sparse_embeds = await sparse_encoder.aencode_documents(batch_contents)
                else:
                    sparse_embeds = None

                # 4. Upsert to Qdrant (run in executor as client is synchronous)
                points_to_upsert = []
                for j, content in enumerate(batch_contents):
                    # Combine metadata and ensure namespace is present
                    combined_metadata = {
                        **batch_metadatas[j],
                        "namespace": namespace, # Ensure namespace is in metadata
                    }

                    vectors: dict = {"text-dense": dense_embeds[j]}
                    if sparse_embeds is not None:
                        vectors["text-sparse"] = models.SparseVector(
                            indices=sparse_embeds[j]['indices'],
                            values=sparse_embeds[j]['values']
                        )

                    points_to_upsert.append(
                        models.PointStruct(
                            id=batch_ids[j],
                            vector=vectors,
                            payload={
                                "metadata": combined_metadata,
                                "page_content": content # Store page_content at root for retrieval
                            }
                        )
                    )
                
                # Run synchronous upsert in an executor
                response = await loop.run_in_executor(
                    None,
                    lambda: qdrant_client.upsert(
                        collection_name=collection_name,
                        points=points_to_upsert,
                        wait=True
                    )
                )
                point_ids_generated.extend([p.id for p in points_to_upsert])
                logger.info(f"Upserted batch {i//doc_batch_size + 1} with {len(points_to_upsert)} points to namespace '{namespace}'. Status: {response.status.name}")
            
            logger.info(f"Successfully added {len(documents)} documents to namespace '{namespace}'.")
            return point_ids_generated

        except Exception as e:
            logger.error(f"Error adding documents to Qdrant: {e}")
            raise

    async def search_community_report(self, question_answer, index, dense_vector, sparse_vector):
        
        # Apply alpha weighting if specified, otherwise default to raw vectors (which Qdrant will fuse via RRF)
        if question_answer.alpha == 0.5:
            dense = dense_vector
            sparse = sparse_vector
        else:
            dense, sparse = hybrid_score_norm(dense_vector, sparse_vector, alpha=question_answer.alpha)

        filter_qdrant = models.Filter(
            should=[
                models.FieldCondition(
                    key="metadata.namespace",
                    match=models.MatchValue(
                        value=question_answer.namespace
                    ),
                ),
            ]
        )

        search_result = (await asyncio.to_thread(  # sync client: HTTP off the event loop
            index.query_points,
            collection_name=question_answer.engine.index_name,
            query=models.FusionQuery(
                fusion=models.Fusion.RRF  # we are using reciprocal rank fusion here
            ),
            prefetch=_rrf_prefetch(dense, sparse, question_answer.top_k),
            query_filter=filter_qdrant,  # If you don't want any filters for now
            limit=question_answer.top_k,  # 5 the closest results
        )).points

        # search_result = index.query_points(
        #    query_vector=dense,
        #    query_sparse_vector=models.SparseVector(
        #        indices=sparse.get('indices'),
        #        values=sparse.get('values')
        #    ),
        #    filter=filter_qdrant,
        #    limit=question_answer.top_k,
        #    with_payload=True
        # )

        metadata = [point.payload for point in search_result]

        results = {"matches": metadata}
        return results


    async def perform_hybrid_search(self, question_answer, index, dense_vector, sparse_vector, filter=None):
        if question_answer.alpha ==0.5:
            dense = dense_vector
            sparse = sparse_vector
        else:
            dense, sparse = hybrid_score_norm(dense_vector, sparse_vector, alpha=question_answer.alpha)
        filter_qdrant = self.build_filter(question_answer.namespace, filter)

        search_result = (await asyncio.to_thread(  # sync client: HTTP off the event loop
            index.query_points,
            collection_name=question_answer.engine.index_name,
            query=models.FusionQuery(
                fusion=models.Fusion.RRF  # we are using reciprocal rank fusion here
            ),
            prefetch=_rrf_prefetch(dense, sparse, question_answer.top_k),
            query_filter=filter_qdrant,  # If you don't want any filters for now
            limit=question_answer.top_k,  # 5 the closest results
        )).points

        #search_result = index.query_points(
        #    query_vector=dense,
        #    query_sparse_vector=models.SparseVector(
        #        indices=sparse.get('indices'),
        #        values=sparse.get('values')
        #    ),
        #    filter=filter_qdrant,
        #    limit=question_answer.top_k,
        #    with_payload=True
        #)

        #metadata = [point.payload for point in search_result]

        documents = []
        for point in search_result:
            if point.payload and "page_content" in point.payload:
                payload = point.payload
                payload["metadata"]["text"] = payload.pop("page_content")
                payload["id"] = point.id
                documents.append(payload)

        results = {"matches": documents}
        return results

    async def initialize_embeddings_and_index(self, question_answer, llm_embeddings, emb_dimension=None, embedding_config_key=None, cache_suffix=None):
        logger.info(f"Embedding parameter type: {type(question_answer.embedding)}, value: {question_answer.embedding}")
        # Use provided dimension if available, otherwise compute from embedding model
        if emb_dimension is None:
            emb_dimension = await self.get_embeddings_dimension(question_answer.embedding)
        else:
            logger.info(f"Using provided embedding dimension: {emb_dimension}")
        logger.info(f"Embedding dimension for collection: {emb_dimension}")
        vector_store = await self.create_index(question_answer.engine, llm_embeddings, emb_dimension, embedding_config_key)
        index = vector_store.client
        sparse_encoder = TiledeskSparseEncoders(await ensure_sparse_modifier(
            index, question_answer.engine.index_name, question_answer.sparse_encoder, write=False))

        return emb_dimension, sparse_encoder, index

    @inject_embedding_async_optimized()
    async def add_item(self, item: ItemSingle, embedding_obj=None, embedding_dimension=None):
        """
        Add items to name
        space into Pinecone index
        :param item:
        :param embedding_obj:
        :param embedding_dimension:
        :return:
        """
        logger.info(item)


        vector_store = await self.create_index(engine=item.engine,
                                               embeddings=embedding_obj,
                                               emb_dimension=embedding_dimension)

        qdrant_client = vector_store.client

        try:
            await self.delete_ids_from_namespace(client=qdrant_client, collection_name=item.engine.index_name, metadata_id=item.id, namespace=item.namespace)

        except Exception as ex:
            logger.warning(ex)
            pass
        chunks = []
        total_tokens = 0
        cost = 0

        try:

            try:
                qdrant_client.create_payload_index(
                    collection_name=item.engine.index_name,
                    field_name="metadata.namespace",
                    field_schema="keyword"  # 'keyword' è buono per ID di tenant
                )

                qdrant_client.create_payload_index(
                    collection_name=item.engine.index_name,
                    field_name="metadata.id",
                    field_schema="keyword"  # 'keyword' è buono per ID di tenant
                )
                logger.info(f"Payload index created on 'tenant_id' for collection '{item.engine.index_name}'.")
            except Exception as e:
                if "already exists" in str(e).lower() or "already present" in str(e).lower():  # Adatta il controllo dell'errore
                    logger.error(
                        f"Payload index on 'tenant_id' likely already exists for collection '{item.engine.index_name}'.")
                else:
                    logger.error(f"Could not create payload index (it might already exist or another error): {e}")

            if item.type in FETCHED_TYPES:
                documents = await fetch_documents(type_source=item.type,
                                                  source=item.source,
                                                  scrape_type=item.scrape_type,
                                                  parameters_scrape_type_4=item.parameters_scrape_type_4,
                                                  browser_headers=item.browser_headers,
                                                  crawl_options=item.crawl_options())

                chunks = await self.chunk_documents(item=item,
                                                    documents=documents,
                                                    embeddings=embedding_obj
                                                    )
            elif item.type == 'regex_custom':
                documents = await fetch_documents(type_source=item.type,
                                                  source=item.source,
                                                  scrape_type=item.scrape_type,
                                                  parameters_scrape_type_4=item.parameters_scrape_type_4,
                                                  browser_headers=item.browser_headers,
                                                  chunk_regex=item.chunk_regex)
                chunks = self._build_regex_custom_chunks(item, documents)
            else:
                # Direct text content — use auto-detection for format
                metadata = MetadataItem(id=item.id,
                                        source=item.source,
                                        type=item.type,
                                        embedding=str(item.embedding),
                                        namespace=item.namespace).model_dump(exclude_none=True)
                if item.tags:
                    metadata["tags"] = item.tags

                # Auto-detect format (markdown, tabular, or plain) and chunk appropriately
                chunks.extend(await process_auto_detected_text(
                    content=item.content,
                    source=item.source,
                    doc_id=item.id,
                    chunk_size=item.chunk_size,
                    chunk_overlap=item.chunk_overlap,
                    metadata=metadata,
                    semantic_chunk=item.semantic_chunk,
                    embeddings=embedding_obj
                ))

                #from pprint import pprint
                #pprint(chunks)

            sc_token_usage = None
            if getattr(item, 'situated_context', None) and chunks:
                try:
                    from tilellm.shared.situated_context import enrich_chunks_with_situated_context, build_llm_from_item
                    situated_llm = await build_llm_from_item(item)
                    if situated_llm:
                        sc_result = await enrich_chunks_with_situated_context(
                            chunks, 
                            situated_llm,
                            profile=item.situated_context.profile,
                            custom_prompt=item.situated_context.custom_prompt,
                            metadata_extraction_prompt=item.situated_context.metadata_extraction_prompt
                        )
                        chunks = sc_result.documents
                        sc_token_usage = sc_result.token_usage
                        logger.info(f"Situated context applied to {len(chunks)} chunks. Tokens: {sc_token_usage}")
                except Exception as sc_err:
                    logger.warning(f"Situated context enrichment failed, continuing without: {sc_err}")

            if len(chunks) == 0:
                raise Exception("No chunks generated from source")


            total_tokens, cost = calc_embedding_cost(chunks, item.embedding)

            returned_ids = await self.upsert_vector_store(vector_store=vector_store,
                                                     chunks=chunks,
                                                     metadata_id=item.id,
                                                     namespace=item.namespace)

            logger.debug(returned_ids)

            return IndexingResult(id=item.id,
                                  chunks=len(chunks),
                                  total_tokens=total_tokens,
                                  cost=f"{cost:.6f}",
                                  sc_input_tokens=sc_token_usage["input_tokens"] if sc_token_usage else None,
                                  sc_output_tokens=sc_token_usage["output_tokens"] if sc_token_usage else None,
                                  sc_total_tokens=sc_token_usage["total_tokens"] if sc_token_usage else None)

        except Exception as ex:
            import traceback
            traceback.print_exc()
            logger.error(repr(ex))

            index_res = IndexingResult(id=item.id,
                                  chunks=len(chunks),
                                  total_tokens=total_tokens,
                                  status=400,
                                  cost=f"{cost:.6f}",
                                  error=str(ex)
                                       )
            raise VectorStoreIndexingError(index_res.model_dump())

    @inject_embedding_async_optimized()
    async def add_item_hybrid(self, item, embedding_obj=None, embedding_dimension=None):
        """
                Add item for hybrid search
                :param item:
                :param embedding_obj:
                :param embedding_dimension:
                :return:
                """
        logger.info(item)
        try:
            await self.delete_ids_namespace(engine=item.engine,
                                            metadata_id=item.id,
                                            namespace=item.namespace)
        except Exception as ex:
            logger.warning(ex)
            pass

        vector_store = await self.create_index(engine=item.engine,
                                               embeddings=embedding_obj,
                                               emb_dimension=embedding_dimension)

        # default text-embedding-ada-002 1536, text-embedding-3-large 3072, text-embedding-3-small 1536

        chunks = []
        total_tokens = 0
        cost = 0

        qdrant_client = vector_store.client
        try:

            try:
                qdrant_client.create_payload_index(
                    collection_name=item.engine.index_name,
                    field_name="metadata.namespace",
                    field_schema="keyword"  # 'keyword' è buono per ID di tenant
                )

                qdrant_client.create_payload_index(
                    collection_name=item.engine.index_name,
                    field_name="metadata.id",
                    field_schema="keyword"  # 'keyword' è buono per ID di tenant
                )
                logger.info(f"Payload index created on 'tenant_id' for collection '{item.engine.index_name}'.")
            except Exception as e:
                if "already exists" in str(e).lower() or "already present" in str(e).lower():  # Adatta il controllo dell'errore
                    logger.error(
                        f"Payload index on 'tenant_id' likely already exists for collection '{item.engine.index_name}'.")
                else:
                    logger.error(f"Could not create payload index (it might already exist or another error): {e}")

            if item.type in FETCHED_TYPES:
                documents = await self.fetch_documents(type_source=item.type,
                                                       source=item.source,
                                                       scrape_type=item.scrape_type,
                                                       parameters_scrape_type_4=item.parameters_scrape_type_4,
                                                       browser_headers=item.browser_headers,
                                                       crawl_options=item.crawl_options())



                chunks = await self.chunk_documents(item=item,
                                                    documents=documents,
                                                    embeddings=embedding_obj
                                                    )
            elif item.type == 'regex_custom':
                documents = await self.fetch_documents(type_source=item.type,
                                                       source=item.source,
                                                       scrape_type=item.scrape_type,
                                                       parameters_scrape_type_4=item.parameters_scrape_type_4,
                                                       browser_headers=item.browser_headers,
                                                       chunk_regex=item.chunk_regex)
                chunks = self._build_regex_custom_chunks(item, documents)

            else:
                # Direct text content — use auto-detection for format
                metadata = MetadataItem(id=item.id,
                                        source=item.source,
                                        type=item.type,
                                        embedding=str(item.embedding),
                                        namespace=item.namespace).model_dump(exclude_none=True)
                if item.tags:
                    metadata["tags"] = item.tags

                # Auto-detect format (markdown, tabular, or plain) and chunk appropriately
                chunks.extend(await process_auto_detected_text(
                    content=item.content,
                    source=item.source,
                    doc_id=item.id,
                    chunk_size=item.chunk_size,
                    chunk_overlap=item.chunk_overlap,
                    metadata=metadata,
                    semantic_chunk=item.semantic_chunk,
                    embeddings=embedding_obj
                ))

            if len(chunks) == 0:
                raise Exception("No chunks generated from source")

            sc_token_usage = None
            if getattr(item, 'situated_context', None) and chunks:
                try:
                    from tilellm.shared.situated_context import enrich_chunks_with_situated_context, build_llm_from_item
                    situated_llm = await build_llm_from_item(item)
                    if situated_llm:
                        sc_result = await enrich_chunks_with_situated_context(
                            chunks, 
                            situated_llm,
                            profile=item.situated_context.profile,
                            custom_prompt=item.situated_context.custom_prompt,
                            metadata_extraction_prompt=item.situated_context.metadata_extraction_prompt
                        )
                        chunks = sc_result.documents
                        sc_token_usage = sc_result.token_usage
                        logger.info(f"Situated context applied to {len(chunks)} chunks. Tokens: {sc_token_usage}")
                except Exception as sc_err:
                    logger.warning(f"Situated context enrichment failed, continuing without: {sc_err}")

            contents = [chunk.page_content for chunk in chunks]
            total_tokens, cost = calc_embedding_cost(chunks, item.embedding)

            sparse_encoder = TiledeskSparseEncoders(await ensure_sparse_modifier(
                qdrant_client, item.engine.index_name, item.sparse_encoder, write=True))

            doc_sparse_vectors = await sparse_encoder.aencode_documents(contents, item.hybrid_batch_size)


            #async with vector_store.async_index as indice:
            await self.upsert_vector_store_hybrid(vector_store,
                                                      contents,
                                                      chunks,
                                                      item.id,
                                                      namespace=item.namespace,
                                                      engine=item.engine,
                                                      embeddings=embedding_obj,
                                                      sparse_vectors=doc_sparse_vectors)

            return IndexingResult(id=item.id, chunks=len(chunks), total_tokens=total_tokens,
                                  cost=f"{cost:.6f}",
                                  sc_input_tokens=sc_token_usage["input_tokens"] if sc_token_usage else None,
                                  sc_output_tokens=sc_token_usage["output_tokens"] if sc_token_usage else None,
                                  sc_total_tokens=sc_token_usage["total_tokens"] if sc_token_usage else None)

        except Exception as ex:
            import traceback
            traceback.print_exc()
            logger.error(repr(ex))
            index_res= IndexingResult(id=item.id, chunks=len(chunks), total_tokens=total_tokens,
                                   status=400,
                                   cost=f"{cost:.6f}",
                                   error=str(ex))
            raise VectorStoreIndexingError(index_res.model_dump())

    @inject_embedding_qa_async_optimized()
    async def get_chunks_from_repo(self, question_answer:QuestionAnswer, embedding_obj=None, embedding_dimension=None):
        """

        :param question_answer:
        :param embedding_obj:
        :param embedding_dimension:
        :return:
        """
        try:
            vector_store = await self.create_index(engine=question_answer.engine,
                                               embeddings=embedding_obj,
                                               emb_dimension=embedding_dimension)

            from tilellm.shared.tags_query_parser import build_tags_filter
            pinecone_filter = build_tags_filter(question_answer.tags) if question_answer.tags else None
            metadata_filter = getattr(question_answer, '_metadata_filter', None)
            filter_qdrant = self.build_filter(question_answer.namespace, pinecone_filter, metadata_filter)

            start_time = datetime.datetime.now() if question_answer.debug else 0

            # HyDE (and future Self-RAG) set retrieval_query to a hypothetical document
            # meant to be embedded in place of the raw question — falls back to .question
            # when unset, so this is a no-op for every existing caller.
            retrieval_q = question_answer.retrieval_query or question_answer.question

            if question_answer.search_type == 'hybrid':
                emb_dimension = await self.get_embeddings_dimension(question_answer.embedding)
                logger.debug(f"emb_dimension: {emb_dimension}")
                sparse_encoder = TiledeskSparseEncoders(await ensure_sparse_modifier(
                    vector_store.client, question_answer.engine.index_name,
                    question_answer.sparse_encoder, write=False))
                index = vector_store.client
                sparse_vector = await sparse_encoder.aencode_queries(retrieval_q)
                dense_vector = await embedding_obj.aembed_query(retrieval_q)
                if question_answer.alpha == 0.5:
                    dense = dense_vector
                    sparse = sparse_vector
                else:
                    dense, sparse = hybrid_score_norm(dense_vector, sparse_vector, alpha=question_answer.alpha)

                search_result = (await asyncio.to_thread(  # sync client: HTTP off the event loop
                    index.query_points,
                    collection_name=question_answer.engine.index_name,
                    query=models.FusionQuery(
                        fusion=models.Fusion.RRF  # we are using reciprocal rank fusion here
                    ),
                    prefetch=_rrf_prefetch(dense, sparse, question_answer.top_k),
                    query_filter=filter_qdrant,  # If you don't want any filters for now
                    limit=question_answer.top_k,  # 5 the closest results
                )).points


                results = []
                for point in search_result:

                    if point.payload and "page_content" in point.payload:
                        document = Document(
                            id=point.id,
                            metadata=point.payload.get('metadata',''),
                            page_content=point.payload.pop('page_content')
                        )
                        results.append(document)

            else:
                # Direct Qdrant client query — bypasses langchain_qdrant's
                # _validate_collection_for_dense() which embeds "dummy_text" on every
                # call to check vector dimensions, causing an extra unnecessary TEI round-trip.
                index = vector_store.client
                dense_vector = await embedding_obj.aembed_query(retrieval_q)
                search_result = (await asyncio.to_thread(  # sync client: HTTP off the event loop
                    index.query_points,
                    collection_name=question_answer.engine.index_name,
                    query=dense_vector,
                    using="text-dense",
                    query_filter=filter_qdrant,
                    limit=question_answer.top_k,
                    with_payload=True,
                    with_vectors=False,
                )).points
                results = []
                for point in search_result:
                    if point.payload and "page_content" in point.payload:
                        results.append(Document(
                            id=point.id,
                            metadata=point.payload.get('metadata', ''),
                            page_content=point.payload.pop('page_content')
                        ))

            end_time = datetime.datetime.now() if question_answer.debug else 0
            duration = (end_time - start_time).total_seconds() if question_answer.debug else 0.0

            if not results:
                raise ValueError("No chunks found with the current filters.")

            retrieval = RetrievalChunksResult(success=True,
                                              namespace=question_answer.namespace,
                                              chunks=[chunk.page_content for chunk in results],
                                              metadata=[chunk.metadata for chunk in results],
                                              chunk_ids=[str(chunk.id) for chunk in results],
                                              error_message=None,
                                              duration=duration
                                              )

            return retrieval
        except Exception as ex:

            logger.error(ex)

            raise ex

    async def delete_namespace(self, namespace_to_delete: RepositoryNamespace):
        """
        Delete namespace from Qdrant index
        :param namespace_to_delete:
        :return:
        """

        if namespace_to_delete.engine.deployment == "local":
            qdrant_client = AsyncQdrantClient(host=namespace_to_delete.engine.host, port=namespace_to_delete.engine.port)
        else:
            qdrant_client = AsyncQdrantClient(url=namespace_to_delete.engine.host+":"+str(namespace_to_delete.engine.port),api_key=namespace_to_delete.engine.apikey.get_secret_value())

        collection_name = namespace_to_delete.engine.index_name

        try:
            delete_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.namespace",
                        match=models.MatchValue(value=namespace_to_delete.namespace)
                    )
                ]
            )

            response = await qdrant_client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=delete_filter
                )
            )

            if response.status == models.UpdateStatus.COMPLETED:
                logger.info(f"Eliminazione completata. Stato: {response.status}")
            else:
                logger.error(f"Eliminazione in corso o fallita. Stato: {response.status}")
                logger.error(f"Dettagli: {response.error}")

        except Exception as e:
            logger.error(f"Errore durante l'eliminazione dei punti: {e}")
            raise e

    async def delete_ids_namespace(self, engine: Engine, metadata_id: str, namespace: str):

        try:
            if engine.deployment == "local":
                qdrant_client = AsyncQdrantClient(host=engine.host, port=engine.port)
            else:
                qdrant_client = AsyncQdrantClient(url=engine.host+":"+str(engine.port),api_key=engine.apikey.get_secret_value())

            collection_name = engine.index_name

            delete_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.id",
                        match=models.MatchValue(value=metadata_id)
                    ),
                    models.FieldCondition(
                        key="metadata.namespace",
                        match=models.MatchValue(value=namespace)
                    )
                ]
            )

            response = await qdrant_client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=delete_filter
                )
            )

            if response.status == models.UpdateStatus.COMPLETED:
                logger.info(f"Eliminazione completata. Stato: {response.status}")
                logger.info(f"Punti eliminati con metadata_id = '{metadata_id}'.")
            else:
                logger.error(f"Eliminazione in corso o fallita. Stato: {response.status}")
                logger.error(f"Dettagli: {response.error}")

        except Exception as e:
            logger.error(f"Errore durante l'eliminazione dei punti: {e}")
            raise e

    async def delete_chunk_id_namespace(self, engine: Engine, chunk_id: str, namespace: str):
        """
        delete chunk from pinecone
        :param engine: Engine
        :param chunk_id:
        :param namespace:
        :return:
        """

        try:
            if engine.deployment == "local":
                qdrant_client = AsyncQdrantClient(host=engine.host, port=engine.port)
            else:
                qdrant_client = AsyncQdrantClient(url=engine.host+":"+str(engine.port),api_key=engine.apikey.get_secret_value())

            collection_name = engine.index_name

            #delete_filter = models.Filter(
            #    must=[
            #        models.FieldCondition(
            #            key="metadata.id",
            #            match=models.MatchValue(value=metadata_id)
            #        ),
            #        models.FieldCondition(
            #            key="metadata.namespace",
            #            match=models.MatchValue(value=namespace)
            #        )
            #    ]
            #)

            response = await qdrant_client.delete(
                collection_name=collection_name,points_selector=[chunk_id]
            )

            if response.status == models.UpdateStatus.COMPLETED:
                logger.info(f"Eliminazione completata. Stato: {response.status}")
            else:
                logger.error(f"Eliminazione in corso o fallita. Stato: {response.status}")
                logger.error(f"Dettagli: {response.error}")

        except Exception as e:
            logger.error(f"Errore durante l'eliminazione dei punti: {e}")
            raise e

    async def get_chunks_by_index(self, engine: Engine, namespace: str, doc_id: str,
                                  chunk_indexes: List[int]) -> List[Document]:
        if not chunk_indexes:
            return []
        # Called once per criterion per document: reuse a cached client (a new one per
        # call cost a version-check round trip and leaked a connection each time). Own
        # cache key — a wrapper built without embeddings must never reach ingestion.
        wrapper = await self.create_index_cache_wrapper(engine, None, None, cache_suffix="neighbours")
        client = await wrapper.get_client()
        points, _ = client.scroll(
            collection_name=engine.index_name,
            scroll_filter=models.Filter(must=[
                models.FieldCondition(key="metadata.doc_id", match=models.MatchValue(value=doc_id)),
                models.FieldCondition(key="metadata.namespace", match=models.MatchValue(value=namespace)),
                models.FieldCondition(key="metadata.chunk_index", match=models.MatchAny(any=list(chunk_indexes))),
            ]),
            limit=len(chunk_indexes),
            with_payload=["page_content", "metadata"],
            with_vectors=False,
        )
        return [
            Document(id=p.id, page_content=p.payload.get("page_content", ""), metadata=p.payload.get("metadata", {}))
            for p in points
        ]

    async def get_by_doc_id(self, engine:Engine, namespace: str, doc_id: str):
        """
        GEt from Qdrant all item from namespace given document id
        :param engine:
        :param namespace:
        :param doc_id:
        :return:
        """
        try:
            if engine.deployment == "local":
                client = AsyncQdrantClient(host=engine.host, port=engine.port)
            else:
                client = AsyncQdrantClient(url=engine.host+":"+str(engine.port),api_key=engine.apikey.get_secret_value())

            result = []
            all_object_filter = models.Filter(
                must=[models.FieldCondition(
                    key="metadata.doc_id",
                    match=models.MatchValue(value=doc_id)
                ),
                    models.FieldCondition(
                    key="metadata.namespace",
                    match=models.MatchValue(value=namespace)
                )
                ]
            )
            result = []
            
            if await client.collection_exists(engine.index_name):
                # collection = client.get_collection(namespace)

                all_points = []
                next_page_offset = None

                while True:
                    # Esegue la richiesta di scroll
                    # payload_selector include solo i campi specifici che ci interessano
                    # limit imposta il numero di punti da recuperare per ogni richiesta (puoi aumentarlo o diminuirlo)
                    # offset è utilizzato per la paginazione
                    scroll_result, next_page_offset = await client.scroll(
                        collection_name=engine.index_name,
                        scroll_filter=all_object_filter,
                        offset=next_page_offset,
                        limit=100,  # Puoi modificare il limite per recuperare più o meno punti per volta
                        with_payload=['page_content','metadata'],  # Specifica i campi di metadata da recuperare
                        with_vectors=False  # Non recuperare i vettori, a meno che non ti servano

                    )

                    all_points.extend(scroll_result)

                    # Se non ci sono più punti o l'offset è nullo, abbiamo finito
                    if next_page_offset is None:
                        break

                logger.debug(f"Qdrant total vector in {namespace}: {len(all_points)}")
                result = []
                for point in all_points:
                    metadata = point.payload.get("metadata")
                    result.append(RepositoryQueryResult(id=point.id,
                                                        metadata_id=metadata.get('id'),
                                                        metadata_source=metadata.get('source'),
                                                        metadata_type=metadata.get('type', ''),
                                                        date=metadata.get('date', 'Date not defined'),
                                                        text=point.payload.get("page_content")
                                                        # su pod content, su Serverless text
                                                        )
                                  )

            res = RepositoryItems(matches=result)
            logger.debug(res)
            return res
        except Exception as ex:

            logger.error(ex)

            raise ex


    async def get_ids_namespace(self, engine: Engine, metadata_id: str, namespace: str) -> RepositoryItems:
        """
        Get from Qdrant all items from namespace given document id
        :param engine: Engine
        :param metadata_id:
        :param namespace:
        :return:
        """
        try:
            if engine.deployment == "local":
                client = AsyncQdrantClient(host=engine.host, port=engine.port)
            else:
                client = AsyncQdrantClient(url=engine.host+":"+str(engine.port),api_key=engine.apikey.get_secret_value())

            result = []
            all_object_filter = models.Filter(
                must=[models.FieldCondition(
                    key="metadata.id",
                    match=models.MatchValue(value=metadata_id)
                ),
                    models.FieldCondition(
                    key="metadata.namespace",
                    match=models.MatchValue(value=namespace)
                )
                ]
            )
            result = []
            if await client.collection_exists(engine.index_name):
                # collection = client.get_collection(namespace)

                all_points = []
                next_page_offset = None

                while True:
                    # Esegue la richiesta di scroll
                    # payload_selector include solo i campi specifici che ci interessano
                    # limit imposta il numero di punti da recuperare per ogni richiesta (puoi aumentarlo o diminuirlo)
                    # offset è utilizzato per la paginazione
                    scroll_result, next_page_offset = await client.scroll(
                        collection_name=engine.index_name,
                        scroll_filter=all_object_filter,
                        offset=next_page_offset,
                        limit=100,  # Puoi modificare il limite per recuperare più o meno punti per volta
                        with_payload=['page_content','metadata'],  # Specifica i campi di metadata da recuperare
                        with_vectors=False  # Non recuperare i vettori, a meno che non ti servano

                    )

                    all_points.extend(scroll_result)

                    # Se non ci sono più punti o l'offset è nullo, abbiamo finito
                    if next_page_offset is None:
                        break

                logger.debug(f"Qdrant total vector in {namespace}: {len(all_points)}")
                result = []
                for point in all_points:
                    metadata = point.payload.get("metadata")
                    result.append(RepositoryQueryResult(id=point.id,
                                                        metadata_id=metadata.get('id'),
                                                        metadata_source=metadata.get('source'),
                                                        metadata_type=metadata.get('type', ''),
                                                        date=metadata.get('date', 'Date not defined'),
                                                        text=point.payload.get("page_content")
                                                        # su pod content, su Serverless text
                                                        )
                                  )

            res = RepositoryItems(matches=result)
            logger.debug(res)
            return res
        except Exception as ex:

            logger.error(ex)

            raise ex

    async def get_all_obj_namespace(self, engine: Engine, namespace: str, with_text:bool = False) -> RepositoryItems:
        """
        Query Qdrant to get all object
        :param engine: Engine
        :param namespace:
        :param with_text:
        :return:
        """


        try:
            if engine.deployment== "local":
                client = AsyncQdrantClient(host=engine.host, port=engine.port)
            else:
                client = AsyncQdrantClient(url=engine.host+":"+str(engine.port),api_key=engine.apikey.get_secret_value())

            result = []
            all_object_filter = models.Filter(
                must=[models.FieldCondition(
                        key="metadata.namespace",
                        match=models.MatchValue(value=namespace)
                    )
                ]
            )

            if await client.collection_exists(engine.index_name):
                #collection = client.get_collection(namespace)

                all_points = []
                next_page_offset = None
                with_payload = ['metadata','page_content'] if with_text else ['metadata']

                while True:
                    # Esegue la richiesta di scroll
                    # payload_selector include solo i campi specifici che ci interessano
                    # limit imposta il numero di punti da recuperare per ogni richiesta (puoi aumentarlo o diminuirlo)
                    # offset è utilizzato per la paginazione
                    scroll_result, next_page_offset = await client.scroll(
                        collection_name=engine.index_name,
                        scroll_filter=all_object_filter,
                        offset=next_page_offset,
                        limit=100,  # Puoi modificare il limite per recuperare più o meno punti per volta
                        with_payload=with_payload,  # Specifica i campi di metadata da recuperare
                        with_vectors=False  # Non recuperare i vettori, a meno che non ti servano

                    )

                    all_points.extend(scroll_result)

                    # Se non ci sono più punti o l'offset è nullo, abbiamo finito
                    if next_page_offset is None:
                        break

                logger.debug(f"Qdrant total vector in {namespace}: {len(all_points)}")


                for point in all_points:
                    logger.debug(point)
                    point_id = point.id
                    metadata = point.payload.get("metadata") if point.payload else {}

                    # Ensure metadata is at least an empty dict to avoid errors
                    if metadata is None:
                        metadata = {}

                    # Robust metadata extraction with fallbacks to avoid validation errors
                    metadata_id = metadata.get('id') or metadata.get('metadata_id') or str(point_id)
                    metadata_source = metadata.get('source') or metadata.get('file_name') or "unknown"
                    
                    # Try different type keys used in different modules
                    metadata_type = (
                        metadata.get('type') or 
                        metadata.get('doc_type') or 
                        metadata.get('chunk_type') or 
                        "unknown"
                    )
                    
                    metadata_date = metadata.get('date', 'Date not defined')
                    text_content = point.payload.get("page_content") if with_text else None

                    logger.debug(f"Point ID: {point_id}")
                    logger.debug(f"  Metadata ID: {metadata_id}")
                    logger.debug(f"  Metadata Source: {metadata_source}")
                    logger.debug(f"  Metadata Type: {metadata_type}")
                    logger.debug("-" * 20)
                    
                    result.append(RepositoryQueryResult(
                        id=str(point_id),
                        metadata_id=str(metadata_id),
                        metadata_source=str(metadata_source),
                        metadata_type=str(metadata_type),
                        date=str(metadata_date),
                        text=text_content,
                        metadata=metadata,
                    ))

            res = RepositoryItems(matches=result)
            logger.debug(res)
            return res

        except Exception as ex:

            logger.error(ex)

            raise ex

    async def get_desc_namespace(self, engine: Engine, namespace: str) -> RepositoryDescNamespaceResult:
        """
        Query Qdrant to get all object
        :param engine: Engine
        :param namespace:
        :return: PineconeDescNamespaceResult
        """

        try:
            if engine.deployment == "local":
                client = AsyncQdrantClient(host=engine.host, port=engine.port)
            else:
                client = AsyncQdrantClient(url=engine.host+":"+str(engine.port),api_key=engine.apikey.get_secret_value())

            # result = []
            all_object_filter = models.Filter(
                must=[models.FieldCondition(
                    key="metadata.namespace",
                    match=models.MatchValue(value=namespace)
                )
                ]
            )

            all_points = []
            if await client.collection_exists(engine.index_name):
                # collection = client.get_collection(namespace)


                next_page_offset = None

                while True:
                    # Esegue la richiesta di scroll
                    # payload_selector include solo i campi specifici che ci interessano
                    # limit imposta il numero di punti da recuperare per ogni richiesta (puoi aumentarlo o diminuirlo)
                    # offset è utilizzato per la paginazione
                    scroll_result, next_page_offset = await client.scroll(
                        collection_name=engine.index_name,
                        scroll_filter=all_object_filter,
                        offset=next_page_offset,
                        limit=100,  # Puoi modificare il limite per recuperare più o meno punti per volta
                        with_payload=['metadata.id',"metadata.source"],  # Specifica i campi di metadata da recuperare
                        with_vectors=False  # Non recuperare i vettori, a meno che non ti servano

                    )

                    all_points.extend(scroll_result)

                    # Se non ci sono più punti o l'offset è nullo, abbiamo finito
                    if next_page_offset is None:
                        break

                logger.debug(f"Qdrant total vector in {namespace}: {len(all_points)}")

            ids_count: Dict[str, RepositoryIdSummaryResult] = {}


            total=len(all_points)
            for obj in all_points:
                metadata_id = obj.payload.get('metadata').get('id')
                if metadata_id in ids_count:
                    ids_count[metadata_id].chunks_count += 1
                else:
                    ids_count[metadata_id] = RepositoryIdSummaryResult(metadata_id=metadata_id,
                                                                       source=obj.payload.get('metadata').get('source'),
                                                                       chunks_count=1)


            description = RepositoryItemNamespaceResult(namespace=namespace, vector_count=total)

            res = RepositoryDescNamespaceResult(namespace_desc=description, ids=list(ids_count.values()))

            logger.debug(res)
            return res

        except Exception as ex:

            logger.error(ex)

            raise ex

    async def get_sources_namespace(self, engine: Engine, source: str, namespace: str) -> RepositoryItems:
        """
        Get from Qdrant all items from namespace given source
        :param engine: Engine
        :param source:
        :param namespace:
        :return:
        """
        try:
            if engine.deployment == "local":
                client = AsyncQdrantClient(host=engine.host, port=engine.port)
            else:
                client = AsyncQdrantClient(url=engine.host+":"+str(engine.port),api_key=engine.apikey.get_secret_value())

            result = []
            all_object_filter = models.Filter(
                must=[models.FieldCondition(
                    key="metadata.source",
                    match=models.MatchValue(value=source)
                ),
                    models.FieldCondition(
                        key="metadata.namespace",
                        match=models.MatchValue(value=namespace)
                    )
                ]
            )
            result = []
            if await client.collection_exists(engine.index_name):
                # collection = client.get_collection(namespace)

                all_points = []
                next_page_offset = None

                while True:
                    # Esegue la richiesta di scroll
                    # payload_selector include solo i campi specifici che ci interessano
                    # limit imposta il numero di punti da recuperare per ogni richiesta (puoi aumentarlo o diminuirlo)
                    # offset è utilizzato per la paginazione
                    scroll_result, next_page_offset = await client.scroll(
                        collection_name=engine.index_name,
                        scroll_filter=all_object_filter,
                        offset=next_page_offset,
                        limit=100,  # Puoi modificare il limite per recuperare più o meno punti per volta
                        with_payload=['page_content', 'metadata'],  # Specifica i campi di metadata da recuperare
                        with_vectors=False  # Non recuperare i vettori, a meno che non ti servano

                    )

                    all_points.extend(scroll_result)

                    # Se non ci sono più punti o l'offset è nullo, abbiamo finito
                    if next_page_offset is None:
                        break

                logger.debug(f"Qdrant total vector in {namespace}: {len(all_points)}")
                result = []
                for point in all_points:
                    metadata = point.payload.get("metadata")
                    result.append(RepositoryQueryResult(id=point.id,
                                                        metadata_id=metadata.get('id'),
                                                        metadata_source=metadata.get('source'),
                                                        metadata_type=metadata.get('type', ''),
                                                        date=metadata.get('date', 'Date not defined'),
                                                        text=point.payload.get("page_content")
                                                        # su pod content, su Serverless text
                                                        )
                                  )

            res = RepositoryItems(matches=result)
            logger.debug(res)
            return res
        except Exception as ex:

            logger.error(ex)

            raise ex


    async def list_namespaces(self, engine: Engine) -> RepositoryNamespaceResult:
        try:
            if engine.deployment== "local":
                client = AsyncQdrantClient(host=engine.host, port=engine.port)
            else:
                client = AsyncQdrantClient(url=engine.host+":"+str(engine.port),api_key=engine.apikey.get_secret_value())



            results = []

            qdrant_response = await client.facet(
                collection_name=engine.index_name,
                key="metadata.namespace"
            )

            for hit in qdrant_response.hits:

                pc_item_namespace = RepositoryItemNamespaceResult(namespace=hit.value, vector_count=hit.count)
                results.append(pc_item_namespace)
                logger.debug(f"{hit.value}, {hit.count}")


            logger.info(f"Collections {engine.index_name}")
            return RepositoryNamespaceResult(namespaces=results)
        except Exception as ex:
            logger.error(f"No Collections available '{ex}' does not exist. Creating it ...")
            raise ex

    @staticmethod
    async def list_all_collections(engine: Engine) -> RepositoryNamespaceResult:
        try:
            if engine.deployment== "local":
                client = AsyncQdrantClient(host=engine.host, port=engine.port)
            else:
                client = AsyncQdrantClient(url=engine.host+":"+str(engine.port),api_key=engine.apikey.get_secret_value())

            qdrant_collections = await client.get_collections()

            results = []
            for collection in qdrant_collections.collections:

                details = await client.get_collection(collection_name=collection.name)
                pc_item_namespace = RepositoryItemNamespaceResult(namespace=collection.name, vector_count=details.points_count)
                results.append(pc_item_namespace)
                logger.debug(f"{collection.name}, {details.points_count}")


            logger.info(f"Collections {qdrant_collections}")
            return RepositoryNamespaceResult(namespaces=results)
        except Exception as ex:
            logger.error(f"No Collections available '{ex}' does not exist. Creating it ...")
            raise ex



    @staticmethod
    async def create_index_old(engine, embeddings, emb_dimension) ->  QdrantVectorStore :
        """
        Create or return existing Qdrant collection and return a Qdrant vector store instance.
        :param engine: Configuration object containing host, port.
        :param collection: Collection name
        :param embeddings: An instance of SentenceTransformerEmbeddings for dense vectors.
        :param emb_dimension: The dimension of the dense embeddings.
        :return: An instance of Qdrant (LangChain VectorStore).
        """

        if engine.deployment== "local":
            client = QdrantClient(host=engine.host, port=engine.port)
        else:
            client = QdrantClient(url=engine.host+":"+str(engine.port), api_key=engine.apikey.get_secret_value())

        collection_name = engine.index_name
        metric_distance = models.Distance[engine.metric.upper()]

        # Verifica se la collection esiste
        try:
            qdrant_collection = client.get_collection(collection_name=collection_name)
            logger.info(f"Collection '{collection_name}' already exists. Loading embeddings ... {qdrant_collection}")
        except Exception:
            logger.info(f"Collection '{collection_name}' does not exist. Creating it ...")
            # Crea la collection con supporto per la ricerca ibrida (dense e sparse)
            is_collection_exist = client.collection_exists(collection_name=collection_name)
            if not is_collection_exist:
                qdrant_collection = client.create_collection(
                    collection_name=collection_name,
                    vectors_config={"text-dense":models.VectorParams(
                        size=emb_dimension,
                        distance=metric_distance
                    )},
                    sparse_vectors_config={
                        "text-sparse": models.SparseVectorParams(
                            index=models.SparseIndexParams(
                                on_disk=True,
                                full_scan_threshold=10000  # Opzionale, per ottimizzare le scansioni
                            )
                        )
                    }
                )
            logger.info(f"Collection '{collection_name}' created. ")

        vector_store =  QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding=embeddings,
            vector_name="text-dense",
            sparse_vector_name="text-sparse",
            validate_collection_config=False,  # checked just above; see get_vector_store
        )


        return vector_store

    @staticmethod
    def _normalize_upsert_metadata(metadata: dict, namespace: str) -> dict:
        """
        Ensure namespace/tags are always correct and present before upsert,
        regardless of how the ingestion branch built the chunk metadata
        (e.g. regex_custom's MetadataItem omits namespace, defaulting to None
        and clobbering it via the metadata merge; tags is only set when
        truthy, leaving the key absent for untagged chunks). tags defaults to
        an empty list rather than being omitted since it's used for metadata
        filtering (build_tags_filter / build_filter).
        """
        metadata["namespace"] = namespace
        metadata["tags"] = metadata.get("tags") or []
        return metadata

    @staticmethod
    async def upsert_vector_store(vector_store:QdrantVectorStore, chunks, metadata_id, namespace):
        for chunk in chunks:
            QdrantRepository._normalize_upsert_metadata(chunk.metadata, namespace)
        ids = [f"{uuid.uuid4().hex}" for _ in range(len(chunks))]
        returned_ids = await vector_store.aadd_documents(documents=chunks, ids=ids)
        logger.debug(f"Upserted {len(returned_ids)} documents into {namespace}")


    @staticmethod
    async def get_embeddings_dimension(embedding):
        """
        Get embedding dimension for embedding model
        :param embedding: string or LlmEmbeddingModel or LangChain Embeddings object
        :return:
        """
        from tilellm.models import LlmEmbeddingModel
        
        # First check if the object has a dimension attribute (e.g., ResilientEmbeddings)
        if hasattr(embedding, 'dimension') and embedding.dimension is not None:
            return embedding.dimension
        
        # Handle LlmEmbeddingModel
        if isinstance(embedding, LlmEmbeddingModel):
            # Use the dimension from the model if provided
            if embedding.dimension is not None:
                return embedding.dimension
            # Otherwise fallback to default mapping
            embedding_str = embedding.name
        # Handle string
        elif isinstance(embedding, str):
            embedding_str = embedding
        # Handle LangChain embedding objects (ResilientEmbeddings, OpenAIEmbeddings, etc.)
        elif hasattr(embedding, 'model'):
            # Try to get model name from LangChain embedding
            embedding_str = str(embedding.model)
        elif hasattr(embedding, 'model_name'):
            embedding_str = embedding.model_name
        else:
            # Fallback to string representation
            embedding_str = str(embedding)
            logger.warning(f"Unknown embedding type: {type(embedding)}, using string representation: {embedding_str}")
        
        # Map known embedding model names to dimensions
        # OpenAI models
        if embedding_str == "text-embedding-3-large":
            return 3072
        elif embedding_str in ["text-embedding-3-small", "openai/text-embedding-3-small"]:
            return 1536
        elif embedding_str in ["text-embedding-ada-002", "openai/text-embedding-ada-002"]:
            return 1536
        # Azure OpenAI models
        elif isinstance(embedding_str, str) and "text-embedding-3" in embedding_str and "small" in embedding_str.lower():
            return 1536
        elif isinstance(embedding_str, str) and "text-embedding-ada" in embedding_str:
            return 1536
        # Sentence Transformers
        elif embedding_str == "sentence-transformers/all-MiniLM-L6-v2":
            return 384
        elif embedding_str == "sentence-transformers/all-mpnet-base-v2":
            return 768
        # BAAI models
        elif embedding_str == "BAAI/bge-m3":
            return 1024
        elif embedding_str == "BAAI/bge-large-en":
            return 1024
        # Cohere models
        elif isinstance(embedding_str, str) and "cohere" in embedding_str.lower() and "embed" in embedding_str.lower():
            return 1024
        # TEI models (commonly 1024 dimensions)
        elif isinstance(embedding_str, str) and ("e5-large" in embedding_str.lower() or "multilingual-e5" in embedding_str.lower()):
            return 1024
        # If model name contains "1536" assume it's a 1536-dim model
        elif isinstance(embedding_str, str) and "1536" in embedding_str:
            return 1536
        # If model name contains "1024" assume it's a 1024-dim model
        elif isinstance(embedding_str, str) and "1024" in embedding_str:
            return 1024
        # If model name contains "3072" assume it's a 3072-dim model
        elif isinstance(embedding_str, str) and "3072" in embedding_str:
            return 3072
        # If model name contains "768" assume it's a 768-dim model
        elif isinstance(embedding_str, str) and "768" in embedding_str:
            return 768
        # Add more mappings as needed
        # Default fallback for unknown models
        logger.warning(f"Unknown embedding model '{embedding_str}', using default dimension 768. "
                      f"To fix this, set the 'dimension' field in LlmEmbeddingModel.")
        return 768


    @staticmethod
    def chunk_data_extended(data, chunk_size=256, chunk_overlap=10, **kwargs):
        """
        Chunk document in small pieces. Semantic chunking is implemented too with
        percentile, standard_deviation, interquartile, gradient

        :param data:
        :param chunk_size:
        :param chunk_overlap:
        :param kwargs:
        :return:
        """

        use_semantic_chunk = kwargs['semantic']
        if use_semantic_chunk:
            embeddings = kwargs['embeddings']
            breakpoint_threshold_type = kwargs['breakpoint_threshold_type']
            logger.info(f"Semantic chunk with {breakpoint_threshold_type}")
            from langchain_experimental.text_splitter import SemanticChunker
            text_splitter = SemanticChunker(
                embeddings,
                breakpoint_threshold_type=breakpoint_threshold_type
            )
            chunks = text_splitter.split_documents(data)
        else:
            from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            chunks = text_splitter.split_documents(data)

        return chunks


    async def chunk_documents(self, item, documents, embeddings):
    #    print(f"in chunk_documents item: {item} \n documents {documents} emb: {embeddings}")
        from tilellm.models.llm import TableOptions
        from tilellm.modules.ingestion.table_chunker import split_table_document
        table_opts = getattr(item, 'table_options', None) or TableOptions()

        chunks = []
        for document in documents:
            document.metadata["id"] = item.id
            document.metadata["source"] = chunk_source(item.type, item.source, document.metadata)
            document.metadata["type"] = item.type
            document.metadata["embedding"] = str(item.embedding)
            document.metadata["namespace"] = item.namespace
            if item.tags:
                document.metadata["tags"] = item.tags
            # Ensure file_name and page are always present.
            if not document.metadata.get("file_name"):
                document.metadata["file_name"] = _extract_file_name(document.metadata["source"] or "")
            if "page" not in document.metadata:
                document.metadata["page"] = 1
            processed_document = self.process_document_metadata(document, document.metadata)

            if table_opts.enable and processed_document.metadata.get("element_type") == "table":
                chunks.extend(split_table_document(
                    processed_document,
                    strategy=table_opts.strategy,
                    max_table_chars=table_opts.max_table_chars,
                    header_repeat=table_opts.header_repeat,
                ))
            else:
                chunks.extend(self.chunk_data_extended(
                    data=[processed_document],
                    chunk_size=item.chunk_size,
                    chunk_overlap=item.chunk_overlap,
                    semantic=item.semantic_chunk,
                    embeddings=embeddings,
                    breakpoint_threshold_type=item.breakpoint_threshold_type)
                )
        #from pprint import pprint
        #pprint(chunks)
        return chunks

    @staticmethod
    def _build_regex_custom_chunks(item, documents) -> List[Document]:
        """
        Build chunks for the regex_custom ingestion type. Shared by add_item and
        add_item_hybrid so both paths stay consistent: same metadata fields
        (namespace, tags, file_name, page) as the standard chunk_documents path.
        """
        base_metadata = MetadataItem(
            id=item.id,
            source=item.source,
            type=item.type,
            embedding=str(item.embedding),
            namespace=item.namespace,
        ).model_dump(exclude_none=True)

        if item.tags:
            base_metadata["tags"] = item.tags

        chunks = []
        for document in documents:
            if not document.metadata.get("file_name"):
                document.metadata["file_name"] = _extract_file_name(item.source or "")
            if "page" not in document.metadata:
                document.metadata["page"] = 1
            chunks.append(Document(
                page_content=document.page_content,
                metadata={**document.metadata, **base_metadata}  # Unisci i metadati del documento con i metadati base
            ))
        return chunks

    @staticmethod
    def process_document_metadata(document, metadata):
        document.metadata.update(metadata)
        document.metadata['date'] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")
        for key, value in document.metadata.items():
            if isinstance(value, list) and all(item is None for item in value):
                document.metadata[key] = [""]
            elif value is None:
                document.metadata[key] = ""
        return document

    @staticmethod
    async def process_contents(type_source, source, metadata, content):
        document = Document(page_content=content, metadata=MetadataItem(**metadata).model_dump())
        return [document]

    @staticmethod
    async def delete_ids_from_namespace(client: QdrantClient, collection_name: str, metadata_id: str, namespace: str):
        try:
            # Crea una QueryFilter per specificare la condizione di eliminazione
            # Stiamo cercando payloads in cui il campo `metadata_id_field` è uguale a `id_to_delete`
            delete_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.id",
                        match=models.MatchValue(value=metadata_id)
                    ),
                    models.FieldCondition(
                        key="metadata.namespace",
                        match=models.MatchValue(value=namespace)
                    )
                ]
            )

            response = client.delete(
                collection_name=collection_name,
                points_selector=models.FilterSelector(
                    filter=delete_filter
                )
            )

            if response.status == models.UpdateStatus.COMPLETED:
                logger.info(f"Eliminazione completata. Stato: {response.status}")
                logger.info(f"Punti eliminati con metadata_id = '{metadata_id}'.")
            else:
                logger.error(f"Eliminazione in corso o fallita. Stato: {response.status}")
                logger.error(f"Dettagli: {response.error}")

        except Exception as e:
            logger.error(f"Errore durante l'eliminazione dei punti: {e}")

    @staticmethod
    async def upsert_vector_store_hybrid(vector_store: QdrantVectorStore, contents, chunks, metadata_id, engine, namespace, embeddings,
                                         sparse_vectors):
        embedding_chunk_size = 32
        # batch_size: int = 32

        ids = [f"{uuid.uuid4().hex}" for _ in range(len(chunks))]
        metadatas = [
            QdrantRepository._normalize_upsert_metadata({**chunk.metadata}, namespace)
            for chunk in chunks
        ]


        for i in range(0, len(contents), embedding_chunk_size):
            chunk_texts = contents[i: i + embedding_chunk_size]
            chunk_ids = ids[i: i + embedding_chunk_size]
            chunk_metadatas = metadatas[i: i + embedding_chunk_size]
            embedding_values = await embeddings.aembed_documents(chunk_texts)  # embeddings[i: i + embedding_chunk_size]
            sparse_values = sparse_vectors[i: i + embedding_chunk_size]


            logger.info(f" collection {engine.index_name}")
            resp = vector_store.client.upsert(collection_name=engine.index_name,
                                                    points=[
                                                        models.PointStruct(
                                                            id=idr, # Un ID univoco per ogni chunk
                                                            vector={
                                                                "text-dense": embedding,
                                                                "text-sparse": sparse_value
                                                            },
                                                            payload={"metadata":chunk,
                                                                     "page_content": page_content}
                                                        )
                                                        for idr, embedding, chunk, sparse_value, page_content in
                                                        zip(chunk_ids, embedding_values, chunk_metadatas, sparse_values, chunk_texts)])
            logger.info(f"response upsert: {resp}")


async def _create_vector_store_instance(engine, embeddings, emb_dimension) -> CachedVectorStore:
    """Crea una nuova istanza del wrapper CachedVectorStore per Qdrant."""
    logger.info(f"Creazione del wrapper cached vector store per la collection: {engine.index_name}")
    cached_vs = CachedVectorStore(engine, embeddings, emb_dimension)
    # Esegue un warm-up per creare il client e la collection se necessario
    await cached_vs._ensure_client()
    return cached_vs

_sparse_resolved: dict = {}


async def ensure_sparse_modifier(client, collection_name: str, sparse_encoder, write: bool):
    """Returns the sparse encoder to use on this collection; IDF modifier on "text-sparse" <=> BM25.

    "auto" (the request default) lets the collection decide: BM25 when it has the IDF modifier or is
    empty (a write turns IDF on), "splade" (the old default) when it already holds points without it.
    An explicit encoder that does not match the collection is an error, never meaningless scores.
    Resolved once per client, collection and requested encoder per process.
    """
    key = (id(client), collection_name, sparse_encoder if isinstance(sparse_encoder, str) else "other")
    if sparse_encoder is None:
        return None
    if key in _sparse_resolved:
        return _sparse_resolved[key]
    info = await asyncio.to_thread(client.get_collection, collection_name)
    params = (info.config.params.sparse_vectors or {}).get("text-sparse")
    has_idf = params is not None and params.modifier == models.Modifier.IDF
    empty = not info.points_count
    if sparse_encoder == "auto":
        effective = "bm25" if has_idf or empty else "splade"
    else:
        effective = sparse_encoder
    if effective == "bm25" and not has_idf:
        if not empty:
            raise ValueError(f"Collection '{collection_name}' is not indexed with sparse_encoder 'bm25'")
        if not write:
            return effective          # empty collection: nothing to match yet, decide on the first write
        await asyncio.to_thread(
            client.update_collection, collection_name,
            sparse_vectors_config={"text-sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    elif effective != "bm25" and has_idf:
        raise ValueError(f"Collection '{collection_name}' is indexed with sparse_encoder 'bm25', "
                         f"not '{sparse_encoder}'")
    _sparse_resolved[key] = effective
    return effective
