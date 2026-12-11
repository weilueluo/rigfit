"""Exact C++ ipctk inter-mesh crossing audit & inner-to-outer topological ordering."""

from __future__ import annotations

import numpy as np

from rigfit.core.predicates import crossing_pairs
from rigfit.core.topology import edges as mesh_edges
from rigfit.core.types import Mesh


def _topological_order(pnames: list[str], over_edges: dict[str, set[str]]) -> list[str]:
    """Return inner-to-outer topological ordering (if A is over B, B precedes A)."""
    in_deg = {p: 0 for p in pnames}
    children: dict[str, list[str]] = {p: [] for p in pnames}
    for a, bs in over_edges.items():
        if a not in in_deg:
            continue
        for b in bs:
            if b in in_deg and b != a:
                children[b].append(a)
                in_deg[a] += 1
    q = [p for p in pnames if in_deg[p] == 0]
    order: list[str] = []
    while q:
        q.sort()
        cur = q.pop(0)
        order.append(cur)
        for nxt in children[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                q.append(nxt)
    for p in pnames:
        if p not in order:
            order.append(p)
    return order


def _crop_mesh_to_aabb(mesh: Mesh, lo: np.ndarray, hi: np.ndarray) -> tuple[Mesh | None, np.ndarray]:
    """Keep only triangles whose AABB overlaps [lo, hi]; returns (sub_mesh, orig_vert_ids)."""
    v = mesh.vertices
    f = mesh.faces
    if len(f) == 0:
        return None, np.empty(0, dtype=np.int64)
    tv = v[f]
    keep = np.all((tv.max(axis=1) >= lo[None, :]) & (tv.min(axis=1) <= hi[None, :]), axis=1)
    if not keep.any():
        return None, np.empty(0, dtype=np.int64)
    f_sub = f[keep]
    used_v, inv = np.unique(f_sub.ravel(), return_inverse=True)
    sub_m = Mesh(
        vertices=np.ascontiguousarray(v[used_v], dtype=np.float64),
        faces=inv.reshape(-1, 3).astype(np.int32),
        name=mesh.name,
    )
    return sub_m, used_v.astype(np.int64)


def count_intermesh_crossings(mesh_a: Mesh, mesh_b: Mesh) -> tuple[int, np.ndarray, np.ndarray]:
    """Exact C++ ipctk LBVH edge-triangle intersection count between two meshes."""
    if len(mesh_a.faces) == 0 or len(mesh_b.faces) == 0:
        return 0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    lo = np.maximum(mesh_a.vertices.min(axis=0), mesh_b.vertices.min(axis=0)) - 1e-4
    hi = np.minimum(mesh_a.vertices.max(axis=0), mesh_b.vertices.max(axis=0)) + 1e-4
    if np.any(lo > hi):
        return 0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    sub_a, map_a = _crop_mesh_to_aabb(mesh_a, lo, hi)
    sub_b, map_b = _crop_mesh_to_aabb(mesh_b, lo, hi)
    if sub_a is None or sub_b is None:
        return 0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    ea = mesh_edges(sub_a.faces)
    eb = mesh_edges(sub_b.faces)
    cnt = 0
    va_hits, vb_hits = [], []
    for ei, fi in crossing_pairs(sub_a, ea, sub_b):
        cnt += len(ei)
        va_hits.append(map_a[ea[ei].ravel()])
        vb_hits.append(map_b[sub_b.faces[fi].ravel()])
    for ei, fi in crossing_pairs(sub_b, eb, sub_a):
        cnt += len(ei)
        vb_hits.append(map_b[eb[ei].ravel()])
        va_hits.append(map_a[sub_a.faces[fi].ravel()])
    va_out = np.unique(np.concatenate(va_hits)).astype(np.int64) if va_hits else np.empty(0, dtype=np.int64)
    vb_out = np.unique(np.concatenate(vb_hits)).astype(np.int64) if vb_hits else np.empty(0, dtype=np.int64)
    return int(cnt), va_out, vb_out


def audit_full_stack_crossings(base_mesh: Mesh, part_meshes: list[Mesh]) -> tuple[dict[str, int], int]:
    """Audit exact C++ ipctk intersections across base<->part and every part_i<->part_j."""
    res: dict[str, int] = {}
    tot = 0
    for m in part_meshes:
        c, _, _ = count_intermesh_crossings(base_mesh, m)
        res[f"base<->{m.name}"] = c
        tot += c
    for i in range(len(part_meshes)):
        for j in range(i + 1, len(part_meshes)):
            c, _, _ = count_intermesh_crossings(part_meshes[i], part_meshes[j])
            res[f"{part_meshes[i].name}<->{part_meshes[j].name}"] = c
            tot += c
    return res, tot
