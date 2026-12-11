"""Split-vertex correspondence, edge graphs and discrete surface operators."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .types import Mesh, SkinWeights

__all__ = [
    "Weld",
    "components",
    "cotangent",
    "edges",
    "face_normals",
    "graph",
    "join_meshes",
    "unit",
    "unweld",
    "vertex_normals",
    "weld",
    "welded_surface",
]


def unit(v):
    a = np.asarray(v, dtype=float)
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.divide(a, length, out=np.zeros_like(a), where=length != 0)


def edges(faces, *, return_counts=False):
    """Sorted undirected edges, optionally with their triangle incidences."""
    f = np.asarray(faces)
    if not f.size:
        e = np.empty((0, 2), dtype=f.dtype)
        return (e, np.empty(0, int)) if return_counts else e
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    n = int(hi.max()) + 1
    if lo.min() >= 0 and n <= 2**31:
        # Sorting packed integers avoids comparison-sorting structured records.
        key = np.sort(lo.astype(np.int64) * n + hi)
        first = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
        e = np.column_stack(np.divmod(key[first], n)).astype(f.dtype, copy=False)
    else:
        order = np.lexsort((hi, lo))
        lo, hi = lo[order], hi[order]
        first = np.r_[0, np.flatnonzero((lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])) + 1]
        e = np.column_stack((lo[first], hi[first]))
    return (e, np.diff(np.r_[first, len(a)])) if return_counts else e


def graph(faces, n):
    e = edges(faces)
    a, b = np.concatenate((e, e[:, ::-1])).T
    return sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))


@dataclass(frozen=True, slots=True)
class Weld:
    vertices: np.ndarray
    faces: np.ndarray
    inverse: np.ndarray
    first: np.ndarray


def weld(vertices, faces, *, tolerance=0.0) -> Weld:
    """Return one point per stitch and an index for each original vertex."""
    v = np.asarray(vertices, float)
    xyz, first, inv = np.unique(v, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("weld tolerance must be finite and nonnegative")
    if tolerance:
        pairs = cKDTree(xyz).query_pairs(tolerance, output_type="ndarray")
        adj = sparse.coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(xyz),) * 2)
        _, labels = connected_components(adj, directed=False)
        _, representatives = np.unique(labels, return_index=True)
        first = first[representatives]
        inv = labels[inv]
        xyz = np.column_stack([np.bincount(inv, a) / np.bincount(inv) for a in v.T])
    return Weld(xyz, inv[faces], inv, first)


def unweld(values, mapping: Weld):
    return np.asarray(values)[mapping.inverse]


def welded_surface(mesh: Mesh) -> Mesh:
    """Untextured collision geometry; leave the indexed render mesh and its UVs intact."""
    w = weld(mesh.vertices, mesh.faces, tolerance=mesh.extent * 1e-6)
    return Mesh(w.vertices, w.faces, mesh.name)


def components(mesh: Mesh, *, tolerance=0.0):
    w = weld(mesh.vertices, mesh.faces, tolerance=tolerance)
    return connected_components(graph(w.faces, len(w.vertices)), directed=False)[1][w.inverse]


def face_normals(vertices, faces, *, normalize=True):
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces)
    a = v[f[:, 0]]
    ab = v[f[:, 1]] - a
    ac = v[f[:, 2]] - a
    n = np.empty_like(ab)
    n[:, 0] = ab[:, 1] * ac[:, 2] - ab[:, 2] * ac[:, 1]
    n[:, 1] = ab[:, 2] * ac[:, 0] - ab[:, 0] * ac[:, 2]
    n[:, 2] = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    return unit(n) if normalize else n


def vertex_normals(vertices, faces):
    n = face_normals(vertices, faces, normalize=False)
    out = np.zeros_like(vertices, dtype=float)
    for i in np.asarray(faces).T:
        np.add.at(out, i, n)
    return unit(out)


def cotangent(vertices, faces):
    """Positive-semidefinite cotangent stiffness and lumped area mass."""
    v, f = np.asarray(vertices), np.asarray(faces)
    t = v[f]
    area2 = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    mass = np.bincount(f.ravel(), weights=np.repeat(area2 / 6, 3), minlength=len(v))
    a, b, val = [], [], []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        prod = np.einsum("ij,ij->i", t[:, i] - t[:, k], t[:, j] - t[:, k])
        coeff = np.divide(prod, 2 * area2, out=np.zeros_like(area2), where=area2 > 0)
        a.extend((f[:, i], f[:, j]))
        b.extend((f[:, j], f[:, i]))
        val.extend((coeff, coeff))
    adj = sparse.csr_matrix(
        (np.concatenate(val), (np.concatenate(a), np.concatenate(b))), shape=(len(v),) * 2
    )
    return sparse.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj, mass


def join_meshes(meshes, name="mesh") -> Mesh:
    """Concatenate primitives without welding UVs, colors or skin assignments."""
    meshes = tuple(meshes)
    if not meshes:
        raise ValueError("no meshes to join")
    vs, fs, materials, ids = [], [], [], []
    offset = 0
    for m in meshes:
        vs.append(m.vertices)
        fs.append(m.faces + offset)
        ids.append(np.where(m.material_ids < 0, -1, m.material_ids + len(materials)))
        materials.extend(m.materials)
        offset += len(m.vertices)
    attrs = {}
    for k in sorted(set().union(*(m.attributes for m in meshes))):
        example = next(m.attributes[k] for m in meshes if k in m.attributes)
        values = []
        for m in meshes:
            if k in m.attributes:
                a = m.attributes[k]
            elif k == "NORMAL":
                a = vertex_normals(m.vertices, m.faces)
            else:
                a = np.full(
                    (len(m.vertices), *example.shape[1:]),
                    int(k.startswith("COLOR")),
                    dtype=example.dtype,
                )
                if k == "TANGENT":
                    a[:, [0, 3]] = 1
            if (
                k.startswith("COLOR_")
                and a.shape[1] == 3
                and any(
                    k in other.attributes and other.attributes[k].shape[1] == 4 for other in meshes
                )
            ):
                a = np.column_stack((a, np.ones(len(a), dtype=a.dtype)))
            values.append(a)
        attrs[k] = np.concatenate(values)
    skin = None
    if any(m.skin is not None for m in meshes):
        if any(m.skin is None for m in meshes):
            raise ValueError("cannot combine skinned and static primitives into one weight donor")
        width = max(m.skin.joints.shape[1] for m in meshes)
        same = len({m.skin.weights.dtype for m in meshes}) == 1
        joints, weights = [], []
        for m in meshes:
            pad = ((0, 0), (0, width - m.skin.joints.shape[1]))
            joints.append(np.pad(m.skin.joints, pad))
            weights.append(np.pad(m.skin.weights if same else m.skin.values, pad))
        skin = SkinWeights(np.concatenate(joints), np.concatenate(weights))
    return Mesh(
        np.concatenate(vs),
        np.concatenate(fs),
        name,
        skin,
        attrs,
        tuple(materials),
        np.concatenate(ids),
    )
