"""
S8 - Chow-Liu Maximum Spanning Tree (MST) adversary.

Tree-structured model built from the exact correlators <Z_i> and <Z_i Z_j>:
1. exact 2-qubit joint distributions P(x_i, x_j) for all pairs;
2. pairwise mutual information I(i, j);
3. maximum spanning tree of I (Kruskal);
4. exact ancestral sampling  P_tree(x) = P(x_root) * prod_{u != root} P(x_u | x_parent(u)).

Usage: spoof_s8(n, N, angles, rng, out_path)
"""
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree

from common import parse_angles, one_two_body, write_samples


def fit_s8(n, T1, T2):
    """Exact 1- and 2-qubit probabilities, mutual information, spanning tree and conditional tables."""
    p1 = 0.5 * (1.0 - T1)
    p0 = 1.0 - p1
    T1_i, T1_j = T1[:, None], T1[None, :]
    p11 = np.clip(0.25 * (1.0 - T1_i - T1_j + T2), 1e-15, 1.0)
    p10 = np.clip(0.25 * (1.0 - T1_i + T1_j - T2), 1e-15, 1.0)
    p01 = np.clip(0.25 * (1.0 + T1_i - T1_j - T2), 1e-15, 1.0)
    p00 = np.clip(0.25 * (1.0 + T1_i + T1_j + T2), 1e-15, 1.0)
    I_mat = (p00 * np.log2(p00 / (p0[:, None] * p0[None, :])) + p01 * np.log2(p01 / (p0[:, None] * p1[None, :]))
             + p10 * np.log2(p10 / (p1[:, None] * p0[None, :])) + p11 * np.log2(p11 / (p1[:, None] * p1[None, :])))
    np.fill_diagonal(I_mat, 0.0)

    mst = minimum_spanning_tree(-I_mat).toarray()
    adj = (mst != 0) | (mst.T != 0)

    # breadth-first search from every not yet visited node: if an edge weight is exactly zero, scipy drops it
    # and the spanning tree is a forest; every component then gets its own root (parent -1)
    parents = np.full(n, -1, dtype=np.int64)
    visited = np.zeros(n, dtype=bool)
    order = []
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        order.append(start)
        queue = [start]
        while queue:
            curr = queue.pop(0)
            for nbr in np.where(adj[curr])[0]:
                if not visited[nbr]:
                    visited[nbr] = True
                    parents[nbr] = curr
                    order.append(nbr)
                    queue.append(nbr)

    # roots: P(x_u = 1) regardless of the (nonexistent) parent
    cond0 = p1.astype(np.float32).copy()
    cond1 = p1.astype(np.float32).copy()
    for u in order:
        p = parents[u]
        if p >= 0:
            cond0[u] = np.clip(p01[p, u] / p0[p], 0.0, 1.0)
            cond1[u] = np.clip(p11[p, u] / p1[p], 0.0, 1.0)
    return dict(order=np.array(order, dtype=np.int64), parents=parents, cond0=cond0, cond1=cond1)


def _sample(size, rng, n, order, parents, cond0, cond1):
    bits = np.zeros((size, n), dtype=np.uint8, order="F")
    for u in order:
        par = parents[u]
        prob = cond1[u] if par < 0 else np.where(bits[:, par] == 1, cond1[u], cond0[u])
        bits[:, u] = rng.random(size, dtype=np.float32) < prob
    return bits


def spoof_s8(n, N, angles, rng, out_path, chunk=1 << 20):
    """Writes N bit strings of adversary S8 to out_path."""
    T1, T2 = one_two_body(*parse_angles(n, angles))
    fit = fit_s8(n, T1, T2)
    write_samples(out_path, N, n, lambda size: _sample(size, rng, n, **fit), chunk)
