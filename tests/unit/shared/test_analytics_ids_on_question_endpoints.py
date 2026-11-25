"""
Every question endpoint accepts the Tiledesk analytics ids (id_project, request_id, agent_id)
and starts its log context from them, so every log line of the request carries them.
"""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
IDS = {"id_project", "request_id", "agent_id"}


def _request_models():
    from tilellm.models.llm import QuestionAnswer, QuestionToLLM
    from tilellm.modules.lgraph.models.schemas import LGraphQARequest
    from tilellm.modules.raptor.models.models import RaptorQARequest
    from tilellm.modules.temporal_digest.models.schemas import DigestAgentRequest
    return [QuestionAnswer, QuestionToLLM, LGraphQARequest, RaptorQARequest, DigestAgentRequest]


@pytest.mark.parametrize("model", _request_models(), ids=lambda m: m.__name__)
def test_question_request_models_accept_the_analytics_ids(model):
    assert IDS <= set(model.model_fields)


HANDLERS = [
    ("tilellm/__main__.py", "post_ask_with_memory_main"),
    ("tilellm/__main__.py", "post_ask_to_llm_main"),
    ("tilellm/__main__.py", "post_ask_to_llm_reason_main"),
    ("tilellm/__main__.py", "enqueue_scrape_item_main"),
    ("tilellm/__main__.py", "create_scrape_item_single"),
    ("tilellm/__main__.py", "create_scrape_item_hybrid"),
    ("tilellm/modules/ingestion/controllers.py", "unified_ingestion"),
    ("tilellm/modules/api_v2/controllers.py", "ask_question_full"),
    ("tilellm/modules/lgraph/controllers.py", "qa_graph"),
    ("tilellm/modules/raptor/controllers.py", "raptor_qa"),
    ("tilellm/modules/temporal_digest/controllers.py", "agent_query_digest_endpoint"),
    ("tilellm/modules/knowledge_graph_falkor/controllers.py", "graph_qa_community"),
    ("tilellm/modules/knowledge_graph_falkor/controllers.py", "advanced_qa_search"),
    ("tilellm/modules/knowledge_graph_falkor/controllers.py", "agentic_qa_search"),
    ("tilellm/modules/task_executor/tasks.py", "task_scrape_item_single"),
    ("tilellm/modules/lgraph/controllers.py", "qa_graph_hybrid"),
    ("tilellm/modules/api_v2/controllers.py", "ask_question_simple"),
    ("tilellm/modules/api_v2/controllers.py", "unified_ingestion_v2"),
    ("tilellm/modules/knowledge_graph_falkor/controllers.py", "graph_qa_hybrid"),
    ("tilellm/modules/knowledge_graph_falkor/controllers.py", "multimodal_search"),
]


@pytest.mark.parametrize("path, handler", HANDLERS, ids=[h for _, h in HANDLERS])
def test_handler_starts_the_log_context(path, handler):
    tree = ast.parse((ROOT / path).read_text())
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == handler)
    calls = [n.func.id for n in ast.walk(func) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert "start_request_log" in calls
