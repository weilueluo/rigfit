"""QEM proposals checked against the simplicial link condition before detail transfer."""

from threading import Lock

import numpy as np
from scipy.sparse.csgraph import connected_components

from rigfit.core.topology import graph

_native_state = Lock()


def _legal_collapses(faces, n, collapses):
    rings = graph(faces, n)
    neighbors = [set(rings.indices[a:b].tolist()) for a, b in zip(rings.indptr, rings.indptr[1:])]
    raw = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    e, count = np.unique(raw, axis=0, return_counts=True)
    pinned = set(e[count != 2].ravel().tolist())
    keep = []
    for a, b in collapses.tolist():
        na, nb = neighbors[a], neighbors[b]
        if a in pinned or b in pinned or b not in na or len(na & nb) != 2:
            continue
        if len(na) == len(nb) == 3:  # last tetrahedron, links also share an edge
            continue
        for i in nb - {a}:
            neighbors[i].discard(b)
            neighbors[i].add(a)
        na.update(nb)
        na.difference_update((a, b))
        nb.clear()
        keep.append((a, b))
    return np.asarray(keep, dtype=np.int32).reshape(-1, 2)


def proxy(v, f):
    """Budget per component; protect rims, nonmanifold edges and small disconnected parts."""
    if len(f) <= 25_000:
        return v, f, np.arange(len(v))
    from fast_simplification import replay_simplification, simplify

    _, labels = connected_components(graph(f, len(v)), directed=False)
    vertices, faces, offset = [], [], 0
    owner = np.full(len(v), -1, int)
    for label in np.unique(labels):
        selected = f[labels[f[:, 0]] == label]
        if not len(selected):
            continue
        ids, local = np.unique(selected, return_inverse=True)
        x, tri = v[ids], local.reshape(-1, 3)
        lineage = np.arange(len(ids))
        budget = max(16, round(12_000 * len(tri) / len(f)))
        for _ in range(3):
            if len(tri) <= budget * 1.1:
                break
            origin, scale = x.mean(0), np.ptp(x, axis=0).max()
            normalized = (x - origin) / scale
            # The native library's load/simplify/return sequence shares buffers.
            with _native_state:
                _, _, proposals = simplify(
                    normalized,
                    tri,
                    target_count=budget,
                    preserve_border=True,
                    return_collapses=True,
                )
            legal = _legal_collapses(tri, len(x), proposals)
            if not len(legal):
                break
            with _native_state:
                y, reduced, parent = replay_simplification(normalized.astype("float32"), tri, legal)
            if not len(reduced) or len(reduced) >= len(tri):
                break
            x, tri = y.astype(float) * scale + origin, reduced
            lineage = parent[lineage]
        vertices.append(x)
        faces.append(tri + offset)
        owner[ids] = lineage + offset
        offset += len(x)
    return np.vstack(vertices), np.vstack(faces), owner
