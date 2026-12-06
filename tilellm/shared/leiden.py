"""Leiden community detection (modularity) on graspologic-native, MIT licensed.

Same output shape as the previous implementation:
a list of communities, each a list of node indices 0..n_nodes-1, every node assigned.
"""
from typing import List, Optional, Sequence, Tuple


def leiden_partition(
    n_nodes: int,
    edges: Sequence[Tuple[int, int]],
    weights: Optional[Sequence[float]] = None,
    resolution: float = 1.0,
    seed: int = 42,
) -> List[List[int]]:
    """Communities sorted by size (largest first); isolated nodes are singletons.

    A fixed seed makes community ids stable across reruns on the same graph.
    """
    import graspologic_native as gn

    weights = weights or [1.0] * len(edges)
    weighted = [(str(a), str(b), float(w)) for (a, b), w in zip(edges, weights) if a != b]
    membership = {}
    if weighted:
        _, membership = gn.leiden(edges=weighted, resolution=resolution, use_modularity=True, seed=seed)
    groups: dict = {}
    for node in range(n_nodes):
        groups.setdefault(membership.get(str(node), ("isolated", node)), []).append(node)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))
