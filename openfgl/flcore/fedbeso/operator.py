"""METIS partitioning helper from OpenFGL."""
import numpy as np
import torch
from torch_geometric.utils import to_undirected


def metis_membership(
    edge_index: torch.Tensor,
    num_nodes: int,
    num_clients: int,
    seed: int,
) -> np.ndarray:
    import pymetis

    undirected = to_undirected(edge_index.detach().cpu(), num_nodes=int(num_nodes))
    rows: list[list[int]] = [[] for _ in range(int(num_nodes))]
    for source, target in undirected.t().tolist():
        if source != target:
            rows[int(source)].append(int(target))
    rows = [sorted(set(neighbors)) for neighbors in rows]
    options = pymetis.Options(seed=int(seed))
    _, membership = pymetis.part_graph(
        int(num_clients), adjacency=rows, options=options
    )
    return np.asarray(membership, dtype=np.int64)
