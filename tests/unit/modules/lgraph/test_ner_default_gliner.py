"""lgraph defaults to GLiNER: no default may lead to the non-commercial spaCy Italian models."""
import inspect

import pytest

from tilellm.modules.lgraph.models import schemas
from tilellm.modules.lgraph import controllers, logic
from tilellm.modules.lgraph.services import (
    community_summarizer, entity_extractor, graph_builder, leiden_service,
)
from tilellm.modules.temporal_digest.models.schemas import DigestGenerationRequest


def _models():
    return [c for c in vars(schemas).values()
            if inspect.isclass(c) and issubclass(c, schemas.BaseModel) and c.__module__ == schemas.__name__]


def test_request_models_default_to_gliner_and_never_to_italian_spacy():
    checked = 0
    for model in _models():
        fields = model.model_fields
        if "ner_backend" in fields:
            assert fields["ner_backend"].default == "gliner", model.__name__
            checked += 1
        if "spacy_model" in fields:
            assert not str(fields["spacy_model"].default).startswith("it_core_news"), model.__name__
    assert checked >= 5
    assert not DigestGenerationRequest.model_fields["lgraph_spacy_model"].default.startswith("it_core_news")


@pytest.mark.parametrize("fn", [
    graph_builder.make_graph_name, graph_builder.build_light_graph, leiden_service.run_leiden,
    community_summarizer.generate_community_summaries, entity_extractor.extract_entities,
    entity_extractor.build_chunk_entity_matrix, logic.delete_lgraph, logic.get_lgraph_network,
    controllers.delete_graph, controllers.get_network,
])
def test_function_defaults_are_gliner(fn):
    default = inspect.signature(fn).parameters["ner_backend"].default
    default = getattr(default, "default", default)          # FastAPI Query(...)
    assert default == "gliner", fn.__qualname__


def test_default_graph_name_is_the_gliner_one():
    assert graph_builder.make_graph_name("ns", "idx").endswith("_gliner")
    assert not graph_builder.make_graph_name("ns", "idx", "spacy").endswith("_spacy")   # old names unchanged
