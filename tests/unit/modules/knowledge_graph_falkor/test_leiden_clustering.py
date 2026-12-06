"""Falkor Leiden clustering end to end without igraph: communities, entity ids, relationships in the prompt."""
import asyncio
import json

from tilellm.modules.knowledge_graph_falkor.services.clustering import ClusterService


def _clique(prefix, n=8):
    nodes = [{"id": f"{prefix}{i}", "properties": {"name": f"{prefix}-name-{i}", "description": f"d{i}"}}
             for i in range(n)]
    rels = [{"source_id": f"{prefix}{i}", "target_id": f"{prefix}{j}", "type": f"REL_{prefix}"}
            for i in range(n) for j in range(i + 1, n)]
    return nodes, rels


class _Repo:
    def __init__(self):
        na, ra = _clique("a")
        nb, rb = _clique("b")
        self.data = {"nodes": na + nb, "relationships": ra + rb + [
            {"source_id": "a0", "target_id": "b0", "type": "BRIDGE"}]}
        self.saved = []

    async def get_all_nodes_and_relationships(self, **_):
        return self.data

    async def save_community_report(self, **kw):
        self.saved.append(kw)


class _LLM:
    def __init__(self):
        self.prompts = []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        return json.dumps({"title": "t", "summary": "s"})


def test_two_cliques_give_two_reports_with_their_own_entities_and_relationships():
    repo, llm = _Repo(), _LLM()
    out = asyncio.run(ClusterService(repo, llm=llm).perform_clustering_leiden(namespace="ns", min_community_size=8))
    entity_sets = sorted(sorted(r["entities"]) for r in out["reports"])
    assert entity_sets == [[f"a{i}" for i in range(8)], [f"b{i}" for i in range(8)]]
    for p in llm.prompts:
        assert "BRIDGE" not in p                      # edge across communities is not in either prompt
        assert ("REL_a" in p) != ("REL_b" in p)       # only the community's own relationships
        assert "a-name-1 -> a-name-2" in p or "b-name-1 -> b-name-2" in p
    assert len(repo.saved) == 2
