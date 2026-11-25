import asyncio
import logging
import os
from typing import Optional, Dict, Any
from tilellm.modules.raptor.repository import RaptorRepository


import httpx


from taskiq import TaskiqDepends, TaskiqState, Context
from tilellm.modules.task_executor.broker import broker
from tilellm.shared.outbound_url import outbound_client
from tilellm.shared.logging_utils import start_request_log


logger = logging.getLogger(__name__)

# Semaphore per limitare la concorrenza dei task PDF (Docling è CPU/RAM heavy).
# Ogni worker process ha il proprio semaforo — con N worker in totale la
# concorrenza effettiva è N × PDF_MAX_CONCURRENT.
# Creato lazily al primo uso per evitare problemi di event-loop a import time.
_pdf_semaphore: Optional[asyncio.Semaphore] = None


def _get_pdf_semaphore() -> asyncio.Semaphore:
    global _pdf_semaphore
    if _pdf_semaphore is None:
        limit = int(os.environ.get("PDF_MAX_CONCURRENT", "2"))
        _pdf_semaphore = asyncio.Semaphore(limit)
        logger.info(f"PDF semaphore initialized: max_concurrent={limit}")
    return _pdf_semaphore

async def send_webhook(url: Optional[str], payload: dict):
    if not url:
        return
    try:
        async with outbound_client() as client:
            await client.post(url, json=payload)
            logger.info(f"Webhook sent to {url}")
    except Exception as e:
        logger.error(f"Failed to send webhook to {url}: {e}")



@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "neo4j_graph_create"})
async def task_graph_create(request_dict: dict, state: TaskiqState = TaskiqDepends()) -> dict:
    """
    Task to create/import a community graph.
    """
    from tilellm.modules.knowledge_graph import logic as kg_logic
    from tilellm.modules.knowledge_graph.models import GraphCreateRequest
    webhook_url = request_dict.get("webhook_url")
    task_id = state.task_id
    try:
        # Convert dict back to Pydantic model
        logger.info(f"TASK [{task_id}] => {request_dict}")
        request = GraphCreateRequest(**request_dict)
        logger.info(f"Starting graph_create task for namespace: {request.namespace}")
        # ✅ Send Initial heartbeat
        await state.send_heartbeat()

        #result = await kg_logic.create_graph(request)
        result = await kg_logic.create_graph(request)

        logger.info(f"Finished graph_create task for namespace: {request.namespace}")
        if webhook_url:
            await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in graph_create task: [{task_id}]: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "neo4j_add_document"})
async def task_add_document(request_dict: dict) -> dict:
    """
    Task to add a document to the graph.
    """
    from tilellm.modules.knowledge_graph import logic as kg_logic
    from tilellm.modules.knowledge_graph.models.schemas import AddDocumentRequest
    webhook_url = request_dict.get("webhook_url")
    try:
        # Convert dict back to Pydantic model
        request = AddDocumentRequest(**request_dict)
        logger.info(f"Starting add_document task for metadata_id: {request.metadata_id}")
        result = await kg_logic.add_document_to_graph(request)
        logger.info(f"Finished add_document task for metadata_id: {request.metadata_id}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in add_document task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "neo4_louvain_cluster"})
async def task_louvain_cluster(request_dict: dict) -> dict:
    """
    Task to perform Louvain clustering.
    """
    from tilellm.modules.knowledge_graph import logic as kg_logic
    from tilellm.modules.knowledge_graph.models.schemas import GraphClusterRequest
    webhook_url = request_dict.get("webhook_url")
    try:
        # Convert dict back to Pydantic model
        request = GraphClusterRequest(**request_dict)
        logger.info(f"Starting louvain_cluster task for namespace: {request.namespace}")
        result = await kg_logic.cluster_graph_louvain(request)
        logger.info(f"Finished louvain_cluster task for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in louvain_cluster task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "neo4j_leiden_cluster"})
async def task_leiden_cluster(request_dict: dict) -> dict:
    """
    Task to perform Leiden clustering.
    """
    from tilellm.modules.knowledge_graph import logic as kg_logic
    from tilellm.modules.knowledge_graph.models.schemas import GraphClusterRequest

    webhook_url = request_dict.get("webhook_url")
    try:
        # Convert dict back to Pydantic model
        request = GraphClusterRequest(**request_dict)
        logger.info(f"Starting leiden_cluster task for namespace: {request.namespace}")
        result = await kg_logic.cluster_graph_leiden(request)
        logger.info(f"Finished leiden_cluster task for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in leiden_cluster task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "neo4j_hierarchical_cluster"})
async def task_hierarchical_cluster(request_dict: dict) -> dict:
    """
    Task to perform Hierarchical clustering.
    """
    from tilellm.modules.knowledge_graph import logic as kg_logic
    from tilellm.modules.knowledge_graph.models.schemas import GraphClusterRequest

    webhook_url = request_dict.get("webhook_url")
    try:
        # Convert dict back to Pydantic model
        request = GraphClusterRequest(**request_dict)
        logger.info(f"Starting hierarchical_cluster task for namespace: {request.namespace}")
        result = await kg_logic.cluster_graph_hierarchical(request)
        logger.info(f"Finished hierarchical_cluster task for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in hierarchical_cluster task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "neo4j_community_analysis"})
async def task_community_analysis(request_dict: dict) -> dict:
    """
    Task to analyze document collection for communities.
    """
    from tilellm.modules.knowledge_graph import logic as kg_logic
    from tilellm.modules.knowledge_graph.models.schemas import GraphClusterRequest

    webhook_url = request_dict.get("webhook_url")
    try:
        # Reuse GraphClusterRequest as it has namespace and engine
        request = GraphClusterRequest(**request_dict)
        logger.info(f"Starting community_analysis task for namespace: {request.namespace}")
        
        # Call logic function
        result = await kg_logic.analyze_community(request)
        
        logger.info(f"Finished community_analysis task for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in community_analysis task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e


# ==================== FALKORDB TASKS ====================

async def _result_already_stored(ctx) -> bool:
    """
    True if this exact task_id already has a stored result, i.e. we are seeing a
    re-delivery of work that already completed.

    RedisStreamBroker.listen() calls xautoclaim(min_idle_time=IDLE_TIMEOUT_MS) on
    every loop iteration, so any task still in-flight past that threshold gets
    re-delivered under the SAME task_id (no new stream entry — invisible in xlen).
    Tasks whose first action is destructive must therefore be idempotent; this is
    the same check _startup_reclaim performs for the startup reclaim path.
    Never blocks real work: an unreachable backend returns False.
    """
    try:
        task_id = ctx.message.task_id
        return bool(await broker.result_backend.is_result_ready(task_id))
    except Exception as e:  # noqa: BLE001 — guard must never mask the real task
        logger.warning(f"Duplicate-delivery guard check failed, proceeding: {e}")
        return False


@broker.task(retry_on_error=False, labels={"task_type": "falkor_graph_create"})
async def task_falkor_graph_create(request_dict: dict, ctx: Context = TaskiqDepends()) -> dict:
    """
    Task to create/import a community graph using FalkorDB.
    """
    if await _result_already_stored(ctx):
        logger.warning(
            f"♻️ Skipping duplicate delivery of falkor_graph_create "
            f"(task_id={ctx.message.task_id}, namespace={request_dict.get('namespace')}): "
            f"a result is already stored. Re-running would wipe the graph it just built."
        )
        return {"status": "skipped_duplicate", "namespace": request_dict.get("namespace")}

    try:
        from tilellm.modules.knowledge_graph_falkor import logic as falkor_logic
        from tilellm.modules.knowledge_graph_falkor.models.schemas import GraphCreateRequest as FalkorGraphCreateRequest
        FALKORDB_AVAILABLE=True
    except ImportError:
        FALKORDB_AVAILABLE=False
        falkor_logic=None
        FalkorGraphCreateRequest=None

    webhook_url = request_dict.get("webhook_url")
    if not FALKORDB_AVAILABLE or falkor_logic is None:
        raise RuntimeError("FalkorDB module not available. Install with 'poetry install --extras graph'.")
    try:
        # Convert dict back to Pydantic model
        logger.info(f"FALKORDB TASK {request_dict}")
        request = FalkorGraphCreateRequest(**request_dict)
        logger.info(f"Starting falkor_graph_create task for namespace: {request.namespace}")
        result = await falkor_logic.create_graph(request)
        logger.info(f"Finished falkor_graph_create task for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in falkor_graph_create task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "falkor_add_document"})
async def task_falkor_add_document(request_dict: dict) -> dict:
    """
    Task to add a document to the FalkorDB graph.
    """
    try:
        from tilellm.modules.knowledge_graph_falkor import logic as falkor_logic
        from tilellm.modules.knowledge_graph_falkor.models.schemas import AddDocumentRequest as FalkorAddDocumentRequest
        FALKORDB_AVAILABLE=True
    except ImportError:
        FALKORDB_AVAILABLE=False
        falkor_logic=None
        FalkorAddDocumentRequest=None


    webhook_url = request_dict.get("webhook_url")
    if not FALKORDB_AVAILABLE or falkor_logic is None:
        raise RuntimeError("FalkorDB module not available. Install with 'poetry install --extras graph'.")
    try:
        # Convert dict back to Pydantic model
        request = FalkorAddDocumentRequest(**request_dict)
        logger.info(f"Starting falkor_add_document task for metadata_id: {request.metadata_id}")
        result = await falkor_logic.add_document_to_graph(request)
        logger.info(f"Finished falkor_add_document task for metadata_id: {request.metadata_id}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in falkor_add_document task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=False, labels={"task_type": "falkor_louvain_cluster"})
async def task_falkor_louvain_cluster(request_dict: dict) -> dict:
    """
    Task to perform Louvain clustering on FalkorDB graph.
    """
    try:
        from tilellm.modules.knowledge_graph_falkor import logic as falkor_logic
        from tilellm.modules.knowledge_graph_falkor.models.schemas import GraphClusterRequest as FalkorGraphClusterRequest
        FALKORDB_AVAILABLE=True
    except ImportError:
        FALKORDB_AVAILABLE=False
        falkor_logic=None
        FalkorGraphClusterRequest=None

    webhook_url = request_dict.get("webhook_url")
    if not FALKORDB_AVAILABLE or falkor_logic is None:
        raise RuntimeError("FalkorDB module not available. Install with 'poetry install --extras graph'.")
    try:
        # Convert dict back to Pydantic model
        request = FalkorGraphClusterRequest(**request_dict)
        logger.info(f"Starting falkor_louvain_cluster task for namespace: {request.namespace}")
        result = await falkor_logic.cluster_graph_louvain(request)
        logger.info(f"Finished falkor_louvain_cluster task for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in falkor_louvain_cluster task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=False, labels={"task_type": "falkor_leiden_cluster"})
async def task_falkor_leiden_cluster(request_dict: dict) -> dict:
    """
    Task to perform Leiden clustering on FalkorDB graph.
    """
    try:
        from tilellm.modules.knowledge_graph_falkor import logic as falkor_logic
        from tilellm.modules.knowledge_graph_falkor.models.schemas import \
            GraphClusterRequest as FalkorGraphClusterRequest
        FALKORDB_AVAILABLE = True
    except ImportError:
        FALKORDB_AVAILABLE = False
        falkor_logic = None
        FalkorGraphClusterRequest = None

    webhook_url = request_dict.get("webhook_url")
    if not FALKORDB_AVAILABLE or falkor_logic is None:
        raise RuntimeError("FalkorDB module not available. Install with 'poetry install --extras graph'.")
    try:
        # Convert dict back to Pydantic model
        request = FalkorGraphClusterRequest(**request_dict)
        logger.info(f"Starting falkor_leiden_cluster task for namespace: {request.namespace}")
        result = await falkor_logic.cluster_graph_leiden(request)
        logger.info(f"Finished falkor_leiden_cluster task for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in falkor_leiden_cluster task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=False, labels={"task_type": "falkor_hierarchical_cluster"})
async def task_falkor_hierarchical_cluster(request_dict: dict) -> dict:
    """
    Task to perform Hierarchical clustering on FalkorDB graph.
    """
    try:
        from tilellm.modules.knowledge_graph_falkor import logic as falkor_logic
        from tilellm.modules.knowledge_graph_falkor.models.schemas import \
            GraphClusterRequest as FalkorGraphClusterRequest
        FALKORDB_AVAILABLE = True
    except ImportError:
        FALKORDB_AVAILABLE = False
        falkor_logic = None
        FalkorGraphClusterRequest = None

    webhook_url = request_dict.get("webhook_url")
    if not FALKORDB_AVAILABLE or falkor_logic is None:
        raise RuntimeError("FalkorDB module not available. Install with 'poetry install --extras graph'.")
    try:
        # Convert dict back to Pydantic model
        request = FalkorGraphClusterRequest(**request_dict)
        logger.info(f"Starting falkor_hierarchical_cluster task for namespace: {request.namespace}")
        result = await falkor_logic.cluster_graph_hierarchical(request)
        logger.info(f"Finished falkor_hierarchical_cluster task for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in falkor_hierarchical_cluster task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e

@broker.task(retry_on_error=False, labels={"task_type": "falkor_optimize_graph"})
async def task_falkor_optimize_graph(request_dict: dict) -> dict:
    """Task to deduplicate entities in a FalkorDB graph via embedding similarity."""
    try:
        from tilellm.modules.knowledge_graph_falkor import logic as falkor_logic
        from tilellm.modules.knowledge_graph_falkor.models.schemas import GraphOptimizeRequest as Req
        FALKORDB_AVAILABLE = True
    except Exception:
        FALKORDB_AVAILABLE = False
        falkor_logic = None
        Req = None

    webhook_url = request_dict.get("webhook_url")
    if not FALKORDB_AVAILABLE or falkor_logic is None:
        raise RuntimeError("FalkorDB module not available.")
    try:
        request = Req(**request_dict)
        logger.info(f"Starting falkor_optimize_graph for namespace: {request.namespace}")
        result = await falkor_logic.optimize_graph(request)
        logger.info(f"Finished falkor_optimize_graph for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in falkor_optimize_graph task: {e}")
        if webhook_url:
            await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e


@broker.task(retry_on_error=False, labels={"task_type": "falkor_reimport_graph"})
async def task_falkor_reimport_graph(request_dict: dict) -> dict:
    """Task to reimport a FalkorDB graph from a MinIO Parquet snapshot."""
    try:
        from tilellm.modules.knowledge_graph_falkor import logic as falkor_logic
        from tilellm.modules.knowledge_graph_falkor.models.schemas import GraphReimportRequest as Req
        FALKORDB_AVAILABLE = True
    except Exception:
        FALKORDB_AVAILABLE = False
        falkor_logic = None
        Req = None

    webhook_url = request_dict.get("webhook_url")
    if not FALKORDB_AVAILABLE or falkor_logic is None:
        raise RuntimeError("FalkorDB module not available.")
    try:
        request = Req(**request_dict)
        logger.info(f"Starting falkor_reimport_graph for namespace: {request.namespace}")
        result = await falkor_logic.reimport_graph(request)
        logger.info(f"Finished falkor_reimport_graph for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in falkor_reimport_graph task: {e}")
        if webhook_url:
            await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e


@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "falkor_community_analysis"})
async def task_falkor_community_analysis(request_dict: dict) -> dict:
    """
    Task to analyze document collection for communities in FalkorDB graph.
    """
    try:
        from tilellm.modules.knowledge_graph_falkor import logic as falkor_logic
        from tilellm.modules.knowledge_graph_falkor.models.schemas import \
            GraphClusterRequest as FalkorGraphClusterRequest
        FALKORDB_AVAILABLE = True
    except ImportError:
        FALKORDB_AVAILABLE = False
        falkor_logic = None
        FalkorGraphClusterRequest = None

    webhook_url = request_dict.get("webhook_url")
    if not FALKORDB_AVAILABLE or falkor_logic is None:
        raise RuntimeError("FalkorDB module not available. Install with 'poetry install --extras graph'.")
    try:
        # Reuse GraphClusterRequest as it has namespace and engine
        request = FalkorGraphClusterRequest(**request_dict)
        logger.info(f"Starting falkor_community_analysis task for namespace: {request.namespace}")
        
        # Call logic function
        result = await falkor_logic.analyze_community(request)
        
        logger.info(f"Finished falkor_community_analysis task for namespace: {request.namespace}")
        await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"Error in falkor_community_analysis task: {e}")
        if webhook_url:
             await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e


EXPIRATION_SECONDS = 48 * 60 * 60


@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "raptor_build"})
async def task_raptor_build(request_dict: dict) -> dict:
    """
    Task to build RAPTOR tree.
    """
    from tilellm.modules.raptor.services.raptor_service import RaptorService
    from tilellm.modules.raptor.repository import RaptorRepository
    from tilellm.modules.raptor.config_loader import get_raptor_config_from_env
    from tilellm.shared.utility import inject_llm_chat_async, inject_repo_async
    import redis.asyncio as redis
    
    webhook_url = request_dict.get("webhook_url")
    try:
        # Convert dict back to Pydantic model
        from tilellm.modules.raptor.models.models import RaptorRequest
        request = RaptorRequest(**request_dict)
        logger.info(f"Starting raptor_build task for doc_id: {request.doc_id}")
        
        # Setup dependencies using injection pattern similar to controllers
        @inject_llm_chat_async
        @inject_repo_async
        async def _build_raptor_tree_injected(
            req: RaptorRequest,
            repo=None,
            llm=None,
            llm_embeddings=None,
            **kwargs,
        ):
            from tilellm.modules.raptor.services.raptor_service import RaptorService
            from tilellm.modules.raptor.config_loader import get_raptor_config_from_env
            
            config = req.config or get_raptor_config_from_env()
            
            # Get RAPTOR repository
            raptor_repo = await get_raptor_repo()
            service = RaptorService(repo=raptor_repo)
            
            # Retrieve chunks from vector store (similar to controller logic)
            from tilellm.modules.raptor.controllers import _retrieve_document_chunks, _to_documents
            chunks = await _retrieve_document_chunks(
                namespace=req.namespace,
                doc_id=req.doc_id,
                chunk_ids=req.chunk_ids,
                vector_repo=repo,
                engine=req.engine,
            )
            
            # Ensure chunks is a List[Document] (defensive programming)
            if not isinstance(chunks, list):
                chunks = _to_documents(chunks)
            
            return await service.build_raptor_tree(
                chunks=chunks,
                namespace=req.namespace,
                doc_id=req.doc_id,
                llm=llm,
                embeddings=llm_embeddings,
                vector_repo=repo,
                engine=req.engine,
                config=config,
                sparse_encoder=req.sparse_encoder,
            )
        
        # Execute the injected function
        result = await _build_raptor_tree_injected(request)
        
        logger.info(f"Finished raptor_build task for doc_id: {request.doc_id}")
        if webhook_url:
            # Convert RaptorResponse to dict for webhook payload
            if hasattr(result, 'model_dump'):
                payload = result.model_dump()
            elif hasattr(result, 'dict'):
                payload = result.dict()
            else:
                payload = dict(result)
            await send_webhook(webhook_url, payload)
        # Return dict for Taskiq result_backend
        if hasattr(result, 'model_dump'):
            return result.model_dump()
        elif hasattr(result, 'dict'):
            return result.dict()
        else:
            return dict(result)
    except Exception as e:
        logger.error(f"Error in raptor_build task: {e}")
        if webhook_url:
            await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise e


# Helper function to get RAPTOR repository (similar to controllers.py)
async def get_raptor_repo() -> RaptorRepository:
    """Get RaptorRepository instance backed by Redis."""
    import redis.asyncio as redis
    from tilellm.shared.utility import get_service_config

    config = get_service_config()
    redis_url = f"redis://{config['redis']['host']}:{config['redis']['port']}/{config['redis']['db']}"
    redis_client = redis.from_url(redis_url)
    return RaptorRepository(redis_client=redis_client)


@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "scraping"})
async def task_scrape_item_single(item_dict: dict) -> dict:
    """
    Task to scrape and index a single item.
    Handles both standard and hybrid indexing.
    """
    from tilellm.models import ItemSingle
    from tilellm.controller.controller import add_item, add_item_hybrid
    from tilellm.models.schemas.repository_schemas import IndexingResult

    item = ItemSingle(**item_dict)
    start_request_log("task scrape", item, ids_in_message=True)
    webhook = ""
    token = ""

    try:
        raw_webhook = item.webhook
        if raw_webhook and '?' in raw_webhook:
            webhook, raw_token = raw_webhook.split('?')
            if raw_token.startswith('token='):
                _, token = raw_token.split('=')
        else:
            webhook = raw_webhook or ""

        logger.info(f"Starting scrape task for item {item.id}, hybrid={item.hybrid} ")

        if item.hybrid:
            pc_result = await add_item_hybrid(item)
        else:
            pc_result = await add_item(item)



        if webhook:
            try:
                async with outbound_client() as client:
                    await client.post(
                        webhook,
                        json=pc_result.model_dump(exclude_none=True),
                        headers={
                            "Content-Type": "application/json",
                            "X-Auth-Token": token
                        }
                    )
                    logger.info(f"Webhook sent to {webhook}")
            except Exception as e:
                logger.error(f"Webhook error: {e}")

        logger.info(f"Finished scrape task for item {item.id}")
        return pc_result.model_dump(exclude_none=True)

    except Exception as e:
        logger.error(f"Error in scrape task for item {item.id}: {e}")

        if webhook:
            try:
                res = IndexingResult(id=item.id, status=400, error=repr(e))
                async with outbound_client() as client:
                    await client.post(
                        webhook,
                        json=res.model_dump(exclude_none=True),
                        headers={
                            "Content-Type": "application/json",
                            "X-Auth-Token": token
                        }
                    )
            except Exception as we:
                logger.error(f"Webhook error notification failed: {we}")

        raise e


@broker.task(retry_on_error=True, max_retries=3, labels={"task_type": "pdf_ocr"})
async def process_pdf_document_task(
        doc_id: str,
        file_path: Optional[str] = None,
        bucket_name: Optional[str] = None,
        object_name: Optional[str] = None,
        webhook_url: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        ctx: Context = TaskiqDepends(),
) -> Dict[str, Any]:
    """
    Taskiq task to process a PDF document using the advanced logic layer.
    Can process from local path OR MinIO bucket/object.

    Returns a lightweight result for Taskiq result_backend (no large markdown content).
    Full result is sent to webhook if configured.

    Concurrency is bounded by _get_pdf_semaphore() (PDF_MAX_CONCURRENT env, default 2)
    to prevent event-loop starvation and OOM from simultaneous Docling initializations.

    On failure, re-raises so SimpleRetryMiddleware can retry up to max_retries=3 times.
    The error webhook is sent only on the final attempt.
    """
    from tilellm.modules.pdf_ocr.services.attempt_tracker import (
        MAX_ATTEMPTS,
        clear_attempts,
        incr_attempt,
    )

    namespace = (config or {}).get("namespace")

    async with _get_pdf_semaphore():
        logger.debug(f"PDF semaphore acquired for {doc_id}")

        # Crash-proof attempt counter: incremented BEFORE the dangerous work, so it
        # survives an OOM-kill of the worker. SimpleRetryMiddleware's label-based
        # counter does NOT survive a SIGKILL (the message is re-published by the
        # startup reclaim with its original labels), which caused infinite
        # reprocessing loops on memory-heavy PDFs.
        attempt = await incr_attempt(namespace, doc_id)
        logger.info(f"Task started: process_pdf_document_task for {doc_id} (attempt {attempt}/{MAX_ATTEMPTS})")

        if attempt > MAX_ATTEMPTS:
            # Poison pill: every strategy (including the native fallback) has
            # crashed the worker. Stop retrying, mark failed, notify, ACK.
            logger.error(f"Max attempts ({MAX_ATTEMPTS}) exhausted for {doc_id} — giving up")
            try:
                from tilellm.modules.pdf_ocr.services.pdf_dedup_service import set_failed
                await set_failed(namespace, doc_id)
            except Exception as _de:
                logger.warning(f"pdf_dedup set_failed skipped: {_de}")
            await clear_attempts(namespace, doc_id)
            if webhook_url:
                import httpx
                try:
                    async with outbound_client() as client:
                        await client.post(webhook_url, json={
                            "status": "failed",
                            "doc_id": doc_id,
                            "error": f"Processing crashed the worker on all {MAX_ATTEMPTS} attempts "
                                     f"(degradation ladder exhausted)",
                        }, timeout=10)
                except Exception as we:
                    logger.warning(f"Error webhook failed for {doc_id}: {we}")
            # Return (not raise) so the message is ACKed and never redelivered.
            return {
                "job_id": doc_id,
                "status": "failed",
                "progress": 0,
                "message": f"Max attempts ({MAX_ATTEMPTS}) exhausted",
                "result": None,
                "error_message": "max_attempts_exhausted",
            }

        result = await _process_pdf_document_task_inner(
            doc_id=doc_id,
            file_path=file_path,
            bucket_name=bucket_name,
            object_name=object_name,
            webhook_url=webhook_url,
            config=config,
            is_final_attempt=(attempt >= MAX_ATTEMPTS),
            attempt=attempt,
        )
        # Successful run — reset the counter so future re-submissions of the
        # same doc_id start from a clean slate.
        await clear_attempts(namespace, doc_id)
        return result


async def _process_pdf_document_task_inner(
        doc_id: str,
        file_path: Optional[str],
        bucket_name: Optional[str],
        object_name: Optional[str],
        webhook_url: Optional[str],
        config: Optional[Dict[str, Any]],
        is_final_attempt: bool = True,
        attempt: int = 1,
) -> Dict[str, Any]:
    """Inner implementation — runs under the PDF semaphore."""
    try:
        # Convert config dict to PDFScrapingRequest
        if config is None:
            config = {}

        # Ensure config has required id field (use doc_id if missing)
        if 'id' not in config:
            config['id'] = doc_id

        # Create request object
        from tilellm.modules.pdf_ocr.models.pdf_scraping import PDFScrapingRequest
        request = PDFScrapingRequest(**config)

        namespace = request.namespace

        # Transition dedup state: queued → processing
        try:
            from tilellm.modules.pdf_ocr.services.pdf_dedup_service import set_processing
            await set_processing(namespace, doc_id)
        except Exception as _de:
            logger.warning(f"pdf_dedup set_processing skipped: {_de}")

        # Import logic function
        from tilellm.modules.pdf_ocr.logic import process_pdf_document_with_embeddings

        # Process using logic layer with dependency injection
        full_result = await process_pdf_document_with_embeddings(
            question=request,
            bucket_name=bucket_name,
            object_name=object_name,
            file_path=file_path,
            attempt=attempt  # drives the conversion degradation ladder
            # repo, llm, llm_embeddings will be injected by decorators
        )

        # Mark document as successfully indexed — prevents any re-submission
        try:
            from tilellm.modules.pdf_ocr.services.pdf_dedup_service import set_completed
            await set_completed(namespace, doc_id)
        except Exception as _de:
            logger.warning(f"pdf_dedup set_completed skipped: {_de}")

        # Build lightweight result for Taskiq result_backend
        # Excludes large fields like Markdown_preview, Markdown_content, etc.
        light_result = {
            "job_id": doc_id,
            "status": "completed",
            "progress": 100,
            "message": "Job completed successfully",
            "result": {
                "markdown_length": full_result.get("markdown_length", 0),
                "num_chunks": full_result.get("num_chunks", 0),
                "num_images": full_result.get("num_images", 0),
                "num_tables": full_result.get("num_tables", 0),
                "extraction_quality": full_result.get("extraction_quality", "full"),
                "metadata": full_result.get("metadata", {})
            },
            "error_message": None
        }

        # Cache invalidation (strategy B): invalidate namespace after pdf_ocr completes
        if namespace:
            try:
                from tilellm.shared.cache import SemanticCache
                await SemanticCache.invalidate_namespace(namespace)
                logger.info(f"Cache invalidated for namespace={namespace} after pdf_ocr task")
            except Exception as cache_exc:
                logger.warning(f"Cache invalidation failed after pdf_ocr task: {cache_exc}")

        # Notify webhook with FULL result (if configured)
        if webhook_url:
            import httpx
            try:
                async with outbound_client() as client:
                    response = await client.post(webhook_url, json={
                        "status": "completed",
                        "doc_id": doc_id,
                        "result": full_result  # Full result to webhook
                    })

                response.raise_for_status()
            except httpx.ConnectError:
                logger.warning(f"Webhook unreachable, skipping: {webhook_url}")
            except httpx.TimeoutException:
                logger.warning(f"Webhook timed out, skipping: {webhook_url}")
            except httpx.HTTPStatusError as e:
                logger.warning(f"Webhook returned error {e.response.status_code}, skipping")
            except Exception as e:
                logger.warning(f"Webhook failed unexpectedly, skipping: {e}")

        # Logged here (not inside webhook block) so it always appears in logs
        # regardless of whether a webhook_url was set.
        # NOTE: at this point the task work is done but XACK has NOT yet happened —
        # TaskIQ sends the XACK only after storing the result in the result_backend.
        logger.info(f"Task finished: process_pdf_document_task for {doc_id}")

        # Return lightweight result - Taskiq will save this to result_backend
        return light_result

    except Exception as e:
        logger.error(f"Task failed for {doc_id} (final={is_final_attempt}): {e}", exc_info=True)

        # On final failure: mark as failed with short TTL so the doc can be
        # re-submitted after the cooldown period (PDF_OCR_DEDUP_FAILED_TTL, default 1h).
        if is_final_attempt:
            try:
                namespace = (config or {}).get("namespace")
                from tilellm.modules.pdf_ocr.services.pdf_dedup_service import set_failed
                await set_failed(namespace, doc_id)
            except Exception as _de:
                logger.warning(f"pdf_dedup set_failed skipped: {_de}")

        # Send error webhook only on the final attempt — intermediate failures are
        # retried silently so the client doesn't receive a premature "failed" event.
        if is_final_attempt and webhook_url:
            import httpx
            try:
                async with outbound_client() as client:
                    await client.post(webhook_url, json={
                        "status": "failed",
                        "doc_id": doc_id,
                        "error": str(e),
                    }, timeout=10)
            except Exception as we:
                logger.warning(f"Error webhook failed for {doc_id}: {we}")

        # Re-raise so SimpleRetryMiddleware schedules a retry.
        # Returning instead of raising makes the task appear successful to TaskIQ
        # and silently disables all retry logic.
        raise


@broker.task(retry_on_error=False, labels={"task_type": "lgraph_leiden"})
async def task_lgraph_leiden(request_dict: dict) -> dict:
    """Run Leiden community detection on the LEntity CO_OCCURS graph."""
    from tilellm.modules.lgraph.models.schemas import LGraphLeidenRequest
    from tilellm.modules.lgraph.logic import leiden_lgraph

    webhook_url = request_dict.get("webhook_url")
    try:
        request = LGraphLeidenRequest(**request_dict)
        logger.info(f"[lgraph_leiden] Starting namespace={request.namespace} index={request.engine.index_name}")
        result = await leiden_lgraph(request)
        payload = result.model_dump(mode="json")
        logger.info(f"[lgraph_leiden] Done: {payload}")
        if webhook_url:
            await send_webhook(webhook_url, payload)
        return payload
    except Exception as e:
        logger.error(f"[lgraph_leiden] Failed namespace={request_dict.get('namespace')}: {e}", exc_info=True)
        if webhook_url:
            await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise


@broker.task(retry_on_error=False, labels={"task_type": "lgraph_community_summaries"})
async def task_lgraph_community_summaries(request_dict: dict) -> dict:
    """Generate LLM summaries for each Leiden community and index them (LinearRAG-style)."""
    from tilellm.modules.lgraph.models.schemas import LGraphCommunitySummarizationRequest
    from tilellm.modules.lgraph.logic import summarize_communities_lgraph

    webhook_url = request_dict.get("webhook_url")
    try:
        request = LGraphCommunitySummarizationRequest(**request_dict)
        logger.info(f"[lgraph_community_summaries] Starting namespace={request.namespace} index={request.engine.index_name}")
        result = await summarize_communities_lgraph(request)
        payload = result.model_dump(mode="json")
        logger.info(f"[lgraph_community_summaries] Done: {payload}")
        if webhook_url:
            await send_webhook(webhook_url, payload)
        return payload
    except Exception as e:
        logger.error(f"[lgraph_community_summaries] Failed namespace={request_dict.get('namespace')}: {e}", exc_info=True)
        if webhook_url:
            await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise


@broker.task(retry_on_error=False, labels={"task_type": "lgraph_build"})
async def task_lgraph_build(request_dict: dict) -> dict:
    """Build the Light GraphRAG graph (spaCy + NPMI + FalkorDB) for a namespace."""
    from tilellm.modules.lgraph.models.schemas import LGraphBuildRequest
    from tilellm.modules.lgraph.logic import build_lgraph

    webhook_url = request_dict.get("webhook_url")
    try:
        request = LGraphBuildRequest(**request_dict)
        logger.info(f"[lgraph_build] Starting namespace={request.namespace} index={request.engine.index_name}")
        result = await build_lgraph(request)
        logger.info(f"[lgraph_build] Done: {result}")
        if webhook_url:
            await send_webhook(webhook_url, result)
        return result
    except Exception as e:
        logger.error(f"[lgraph_build] Failed namespace={request_dict.get('namespace')}: {e}", exc_info=True)
        if webhook_url:
            await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise


@broker.task(retry_on_error=True, max_retries=2, labels={"task_type": "digest_generate"})
async def task_digest_generate(request_dict: dict) -> dict:
    """
    Task to generate temporal digests for one or more date windows.

    Runs asynchronously so that large date ranges (monthly backfills, multi-ASL
    batches) do not block HTTP workers. Results are sent to webhook_url on
    completion or failure.
    """
    from tilellm.modules.temporal_digest.logic import generate_digest
    from tilellm.modules.temporal_digest.models.schemas import DigestGenerationRequest

    webhook_url = request_dict.get("webhook_url")
    try:
        request = DigestGenerationRequest(**request_dict)
        logger.info(
            f"[digest_generate] Starting for namespace={request.namespace} "
            f"date_from={request.date_from} granularity={request.granularity}"
        )
        result = await generate_digest(request)
        logger.info(
            f"[digest_generate] Finished namespace={request.namespace}: "
            f"{result.total_windows} windows, {result.total_chunks_processed} chunks"
        )
        payload = result.model_dump(mode="json")
        if webhook_url:
            await send_webhook(webhook_url, payload)
        return payload
    except Exception as e:
        logger.error(f"[digest_generate] Failed for namespace={request_dict.get('namespace')}: {e}", exc_info=True)
        if webhook_url:
            await send_webhook(webhook_url, {"error": str(e), "status": "failed"})
        raise