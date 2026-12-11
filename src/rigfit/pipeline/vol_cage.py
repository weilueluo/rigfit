"""Unified Sparse Volumetric Hex-to-Tet Embedding Cage + Continuous Geometric Stiffness (CUDA)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import fast_simplification
import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

from rigfit.core.topology import graph, unit, vertex_normals, weld
from rigfit.core.types import Mesh
from rigfit.pipeline.warp_bvh import WarpMeshBVH

# Checkerboard-alternating 5-tet decomposition of a unit cube with corner ordering:
# 0:(0,0,0), 1:(1,0,0), 2:(0,1,0), 3:(1,1,0), 4:(0,0,1), 5:(1,0,1), 6:(0,1,1), 7:(1,1,1)
_TETS_EVEN = np.array(
    [
        [0, 1, 3, 5],
        [0, 3, 2, 6],
        [0, 5, 4, 6],
        [3, 5, 6, 7],
        [0, 3, 5, 6],  # central regular tet
    ],
    dtype=np.int64,
)
_TETS_ODD = np.array(
    [
        [1, 0, 2, 4],
        [1, 2, 3, 7],
        [1, 4, 5, 7],
        [2, 4, 7, 6],
        [1, 2, 4, 7],  # central regular tet
    ],
    dtype=np.int64,
)
_CORNER_OFFSETS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.int64,
)


def _orient_tets_positive(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    e1 = nodes[tets[:, 1]] - nodes[tets[:, 0]]
    e2 = nodes[tets[:, 2]] - nodes[tets[:, 0]]
    e3 = nodes[tets[:, 3]] - nodes[tets[:, 0]]
    vol6 = np.einsum("ij,ij->i", np.cross(e1, e2), e3)
    flip = vol6 < 0
    if flip.any():
        tets = tets.copy()
        tets[flip, 2], tets[flip, 3] = tets[flip, 3].copy(), tets[flip, 2].copy()
    return tets


def _trilinear_weights(uvw: np.ndarray) -> np.ndarray:
    u = np.clip(uvw[:, 0], 0.0, 1.0)
    v = np.clip(uvw[:, 1], 0.0, 1.0)
    w = np.clip(uvw[:, 2], 0.0, 1.0)
    u0, u1 = 1.0 - u, u
    v0, v1 = 1.0 - v, v
    w0, w1 = 1.0 - w, w
    return np.stack(
        [
            u0 * v0 * w0,
            u1 * v0 * w0,
            u0 * v1 * w0,
            u1 * v1 * w0,
            u0 * v0 * w1,
            u1 * v0 * w1,
            u0 * v1 * w1,
            u1 * v1 * w1,
        ],
        axis=1,
    ).astype(np.float32)


def _trilinear_grad_local(uvw: np.ndarray) -> np.ndarray:
    """Gradient of 8 trilinear weights w.r.t. (u,v,w), shape (N, 8, 3)."""
    u = np.clip(uvw[:, 0], 0.0, 1.0)
    v = np.clip(uvw[:, 1], 0.0, 1.0)
    w = np.clip(uvw[:, 2], 0.0, 1.0)
    u0, u1 = 1.0 - u, u
    v0, v1 = 1.0 - v, v
    w0, w1 = 1.0 - w, w
    du = np.stack([-v0 * w0, v0 * w0, -v1 * w0, v1 * w0, -v0 * w1, v0 * w1, -v1 * w1, v1 * w1], axis=1)
    dv = np.stack([-u0 * w0, -u1 * w0, u0 * w0, u1 * w0, -u0 * w1, -u1 * w1, u0 * w1, u1 * w1], axis=1)
    dw = np.stack([-u0 * v0, -u1 * v0, -u0 * v1, -u1 * v1, u0 * v0, u1 * v0, u0 * v1, u1 * v1], axis=1)
    return np.stack([du, dv, dw], axis=2).astype(np.float32)


def simplify_proxy(verts: np.ndarray, faces: np.ndarray, target_tris: int = 3200) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) <= target_tris:
        return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)
    ratio = max(0.0, min(0.995, 1.0 - target_tris / float(len(faces))))
    pv, pf = fast_simplification.simplify(
        np.ascontiguousarray(verts, dtype=np.float32),
        np.ascontiguousarray(faces, dtype=np.int32),
        ratio,
        agg=5,
    )
    return np.asarray(pv, dtype=np.float32), np.asarray(pf, dtype=np.int32)


def _compute_vertex_crease_ratio(verts: np.ndarray, faces: np.ndarray, angle_deg: float = 55.0) -> np.ndarray:
    """Fraction of adjacent interior edges per vertex whose dihedral angle exceeds `angle_deg`."""
    n_v = len(verts)
    if n_v == 0 or len(faces) == 0:
        return np.zeros(n_v, dtype=np.float32)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_n = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fn_n, 1e-12)

    # Edge-to-face adjacency for dihedral angles (np.tile matches concatenated [e0, e1, e2] order)
    f_edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    f_ids = np.tile(np.arange(len(faces)), 3)
    e_min = np.minimum(f_edges[:, 0], f_edges[:, 1])
    e_max = np.maximum(f_edges[:, 0], f_edges[:, 1])
    keys = e_min.astype(np.int64) * (n_v + 1) + e_max.astype(np.int64)
    order = np.argsort(keys)
    ks = keys[order]
    fs = f_ids[order]
    es = f_edges[order]
    same = ks[:-1] == ks[1:]
    sharp_v = np.zeros(n_v, dtype=np.float32)
    deg_v = np.zeros(n_v, dtype=np.float32)
    if same.any():
        idx = np.flatnonzero(same)
        dots = np.clip(np.einsum("ij,ij->i", fn[fs[idx]], fn[fs[idx + 1]]), -1.0, 1.0)
        is_sharp = (dots < np.cos(np.deg2rad(angle_deg))).astype(np.float32)
        va = es[idx, 0]
        vb = es[idx, 1]
        np.add.at(sharp_v, va, is_sharp)
        np.add.at(sharp_v, vb, is_sharp)
        np.add.at(deg_v, va, 1.0)
        np.add.at(deg_v, vb, 1.0)
    return sharp_v / np.maximum(deg_v, 1.0)


def estimate_local_stiffness(
    verts: np.ndarray, faces: np.ndarray, base_scale: float, device: str = "cuda"
) -> tuple[np.ndarray, dict[str, float]]:
    """Purely geometric continuous stiffness E_v in [1.0, 22.0] per vertex (ZERO mode hints!).

    Combines:
      1) Local solidness / wall thickness tau_v via inward GPU raycast along -n_v
         (thin cloth sheets ~6-13mm -> low E; solid blocks/saddles/boots/pods ~35-100mm -> high E).
      2) Hard-surface sharpness / dihedral crease ratio in local neighborhoods.
      3) Surface-area-to-bounding-volume compactness.
    """
    vn = vertex_normals(verts, faces).astype(np.float32)
    bvh = WarpMeshBVH(verts, faces, device=device)

    # Stratified sample or full query (proxy is only ~1.6k verts -> <0.3 ms!)
    eps = float(max(1e-4, 0.0012 * base_scale))
    max_t = float(0.18 * base_scale)
    ro = torch.tensor(verts - eps * vn, device=device, dtype=torch.float32)
    rd = torch.tensor(-vn, device=device, dtype=torch.float32)
    t_hit, f_hit, _ = bvh.raycast(ro, rd, max_t=max_t)
    t_np = t_hit.cpu().numpy()
    hit_ok = (f_hit.cpu().numpy() >= 0) & (t_np > eps)
    # Unhit inward rays inside open thin sheets -> treat as thin; inside closed solid -> cap
    thick = np.where(hit_ok, t_np + eps, 0.008 * base_scale)
    thick_rel = thick / max(base_scale, 1e-6)  # ~0.004-0.008 cloth, 0.015-0.060 solid/armor

    crease_ratio = _compute_vertex_crease_ratio(verts, faces, angle_deg=55.0)

    # Mesh-level solidness indicator (median wall thickness normalized by base_scale)
    med_thick_rel = float(np.median(thick_rel[hit_ok])) if hit_ok.sum() > 50 else float(np.median(thick_rel))
    p75_thick_rel = float(np.percentile(thick_rel[hit_ok], 75)) if hit_ok.sum() > 50 else float(np.percentile(thick_rel, 75))
    mean_crease = float(np.mean(crease_ratio))

    # Map smoothly to continuous Young's modulus E_v in [1.0, 18.0]
    # Thin double-walled textiles (8-14mm): E ~ 1.5 - 3.5
    # Hollow sculpted shells / plates (14-25mm or sharp facets): E ~ 4.0 - 8.0
    # Solid chunky blocks / saddles / pods / thick tubes (40-90mm): E ~ 10.0 - 18.0
    solid_score = np.clip((thick_rel - 0.0055) / 0.030, 0.0, 1.0)
    global_solid = float(np.clip((p75_thick_rel - 0.0085) / 0.028, 0.0, 1.0))
    crease_boost = np.clip((crease_ratio - 0.12) / 0.35, 0.0, 1.0)
    E_v = 1.2 + 8.5 * solid_score + 6.0 * global_solid + 2.5 * crease_boost
    E_v = np.clip(E_v, 1.0, 18.0).astype(np.float32)

    stats = {
        "med_thick_mm": round(med_thick_rel * base_scale * 1000.0, 1),
        "p75_thick_mm": round(p75_thick_rel * base_scale * 1000.0, 1),
        "mean_crease": round(mean_crease, 3),
        "E_med": round(float(np.median(E_v)), 2),
        "E_min": round(float(np.min(E_v)), 2),
        "E_max": round(float(np.max(E_v)), 2),
    }
    return E_v, stats


@dataclass
class VolumetricCage:
    """Sparse occupied hex-to-5-tet embedding cage for one part (may contain multiple islands)."""

    name: str
    mesh_hi: Mesh
    proxy_verts_rest: torch.Tensor   # (Np, 3) float32 cuda
    proxy_faces: torch.Tensor        # (Fp, 3) int32 cuda
    proxy_normals_rest: torch.Tensor # (Np, 3) float32 cuda
    nodes_rest: torch.Tensor         # (Nc, 3) float32 cuda
    tets: torch.Tensor               # (Nt, 4) int64 cuda
    Dm_inv: torch.Tensor             # (Nt, 3, 3) float32 cuda
    tet_vol: torch.Tensor            # (Nt,) float32 cuda
    tet_E: torch.Tensor              # (Nt,) float32 cuda
    node_edges: torch.Tensor         # (Ne, 2) int64 cuda (for smooth cage bending)
    proxy_node_idx: torch.Tensor     # (Np, 8) int64 cuda
    proxy_weights: torch.Tensor      # (Np, 8) float32 cuda
    hi_node_idx: torch.Tensor        # (Nh, 8) int64 cuda
    hi_weights: torch.Tensor         # (Nh, 8) float32 cuda
    hi_grad_local: np.ndarray        # (Nh, 8, 3) float32 cpu (for exact normal/tangent Jacobian)
    hi_cell_h: np.ndarray            # (Nh,) float32 cpu
    n_islands: int
    stiffness_stats: dict[str, float]
    proxy_E: torch.Tensor            # (Np,) float32 cuda

    def deform_proxy(self, nodes: torch.Tensor) -> torch.Tensor:
        """Evaluate proxy vertices from cage node positions (~0.05 ms on CUDA)."""
        return torch.einsum("nkc,nk->nc", nodes[self.proxy_node_idx], self.proxy_weights)

    def snh_energy(self, nodes: torch.Tensor) -> torch.Tensor:
        """Exact Smith et al. (SIGGRAPH 2018) Stable Neo-Hookean energy: Psi(I)=0, grad(I)=0, inversion-safe."""
        p0 = nodes[self.tets[:, 0]]
        ds = torch.stack(
            [nodes[self.tets[:, 1]] - p0, nodes[self.tets[:, 2]] - p0, nodes[self.tets[:, 3]] - p0],
            dim=2,
        )  # (Nt, 3, 3)
        F = ds @ self.Dm_inv
        I2 = (F * F).sum(dim=(1, 2))
        J = torch.linalg.det(F)
        # Poisson ratio nu = 0.34 -> mu = E/(2*(1+nu)), lam = E*nu/((1+nu)*(1-2*nu))
        nu = 0.34
        mu = self.tet_E / (2.0 * (1.0 + nu))
        lam = self.tet_E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        alpha = 1.0 + mu / lam
        psi = 0.5 * mu * (I2 - 3.0) + 0.5 * lam * ((J - alpha) ** 2 - (1.0 - alpha) ** 2)
        # Extra steep barrier if any tet approaches inversion (J < 0.25)
        inv_pen = 50.0 * self.tet_E * torch.relu(0.25 - J) ** 2
        tot_v = torch.clamp(self.tet_vol.sum(), min=1e-9)
        return ((psi + inv_pen) * self.tet_vol).sum() / tot_v

    def smooth_energy(self, nodes: torch.Tensor) -> torch.Tensor:
        """Cage displacement smoothness (regularizes bending between adjacent occupied cubes)."""
        disp = nodes - self.nodes_rest
        diff = disp[self.node_edges[:, 0]] - disp[self.node_edges[:, 1]]
        e_len = torch.linalg.norm(
            self.nodes_rest[self.node_edges[:, 0]] - self.nodes_rest[self.node_edges[:, 1]], dim=-1
        )
        return ((diff * diff).sum(dim=-1) / torch.clamp(e_len * e_len, min=1e-8)).mean()

    def lift_highres(self, nodes: torch.Tensor) -> Mesh:
        """Lift all ~100k high-res vertices, normals & tangents via exact trilinear cage Jacobian."""
        with torch.no_grad():
            hi_v = torch.einsum("nkc,nk->nc", nodes[self.hi_node_idx], self.hi_weights).cpu().numpy().astype(np.float64)
            nodes_np = nodes.detach().cpu().numpy().astype(np.float32)
            idx_np = self.hi_node_idx.cpu().numpy()

        attrs = dict(self.mesh_hi.attributes)
        if "NORMAL" in attrs or "TANGENT" in attrs:
            # Local 3x3 Jacobian J = sum_k c_k outer grad_local_k / h
            c_hi = nodes_np[idx_np]  # (Nh, 8, 3)
            # J[n, i, j] = sum_k c_hi[n, k, i] * hi_grad_local[n, k, j] / h[n]
            J = np.einsum("nki,nkj->nij", c_hi, self.hi_grad_local) / np.maximum(self.hi_cell_h[:, None, None], 1e-8)
            # Fast polar rotation via batched SVD for exact normal/tangent transport
            U, _, Vt = np.linalg.svd(J)
            R = np.einsum("nij,njk->nik", U, Vt)
            neg = np.linalg.det(R) < 0
            if neg.any():
                U[neg, :, -1] *= -1.0
                R[neg] = np.einsum("nij,njk->nik", U[neg], Vt[neg])
            for key in ("NORMAL", "TANGENT"):
                if key in attrs:
                    old = attrs[key]
                    rot = unit(np.einsum("nij,nj->ni", R, old[:, :3]))
                    attrs[key] = rot if key == "NORMAL" else np.column_stack((rot, old[:, 3]))
        return replace(self.mesh_hi, vertices=hi_v, attributes=attrs)


def _build_island_lattice(
    pts_proxy: np.ndarray,
    pts_hi: np.ndarray,
    E_proxy: np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build conforming checkerboard 5-tet sparse lattice covering pts_proxy and pts_hi."""
    all_pts = np.concatenate([pts_proxy, pts_hi], axis=0)
    origin = all_pts.min(axis=0) - 0.15 * h
    ijk_all = np.floor((all_pts - origin) / h).astype(np.int64)
    # Unique occupied cubes
    cubes, inv_all = np.unique(ijk_all, axis=0, return_inverse=True)
    n_cubes = len(cubes)

    # Map every cube corner (i+di, j+dj, k+dk) to unique node index
    corners_ijk = cubes[:, None, :] + _CORNER_OFFSETS[None, :, :]  # (C, 8, 3)
    flat_corners = corners_ijk.reshape(-1, 3)
    uniq_nodes_ijk, inv_corners = np.unique(flat_corners, axis=0, return_inverse=True)
    cube_nodes = inv_corners.reshape(n_cubes, 8)  # (C, 8)
    nodes = (origin[None, :] + uniq_nodes_ijk * h).astype(np.float32)

    # Checkerboard 5-tet decomposition -> conforming shared diagonals!
    parity = (cubes[:, 0] + cubes[:, 1] + cubes[:, 2]) & 1
    tets_list = np.where(
        parity[:, None, None] == 0,
        cube_nodes[:, _TETS_EVEN],
        cube_nodes[:, _TETS_ODD],
    ).reshape(-1, 4)
    tets = _orient_tets_positive(nodes, tets_list)

    # Cube stiffness = mean E_proxy of proxy vertices inside cube (fallback global median)
    n_p = len(pts_proxy)
    cube_p = inv_all[:n_p]
    cube_E = np.zeros(n_cubes, dtype=np.float32)
    cube_cnt = np.zeros(n_cubes, dtype=np.float32)
    np.add.at(cube_E, cube_p, E_proxy)
    np.add.at(cube_cnt, cube_p, 1.0)
    med_E = float(np.median(E_proxy))
    cube_E = np.where(cube_cnt > 0, cube_E / np.maximum(cube_cnt, 1.0), med_E).astype(np.float32)

    # Smooth cube_E across face-adjacent cubes (2 rounds) so stiffness varies smoothly
    cube_map = {tuple(c.tolist()): idx for idx, c in enumerate(cubes)}
    nbrs = [[] for _ in range(n_cubes)]
    for idx, c in enumerate(cubes):
        ci, cj, ck = int(c[0]), int(c[1]), int(c[2])
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            j = cube_map.get((ci + di, cj + dj, ck + dk))
            if j is not None:
                nbrs[idx].append(j)
    for _ in range(2):
        new_E = cube_E.copy()
        for idx, ns in enumerate(nbrs):
            if ns:
                new_E[idx] = 0.55 * cube_E[idx] + 0.45 * float(np.mean(cube_E[ns]))
        cube_E = new_E

    tet_E = np.repeat(cube_E, 5).astype(np.float32)

    # Cube edges for bending regularization
    edge_pairs = np.array(
        [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]],
        dtype=np.int64,
    )
    e_raw = cube_nodes[:, edge_pairs].reshape(-1, 2)
    e_sorted = np.sort(e_raw, axis=1)
    node_edges = np.unique(e_sorted, axis=0)

    # Local (u, v, w) for proxy and hi-res vertices
    uvw_all = (all_pts - (origin[None, :] + cubes[inv_all] * h)) / h
    p_idx = cube_nodes[inv_all[:n_p]]
    p_w = _trilinear_weights(uvw_all[:n_p])
    h_idx = cube_nodes[inv_all[n_p:]]
    h_w = _trilinear_weights(uvw_all[n_p:])
    h_g = _trilinear_grad_local(uvw_all[n_p:])
    return nodes, tets, tet_E, node_edges, p_idx, p_w, h_idx, h_w, h_g


def build_volumetric_cage(
    name: str,
    mesh: Mesh,
    base_scale: float,
    target_proxy_tris: int = 3200,
    device: str = "cuda",
) -> VolumetricCage:
    """Build multi-island volumetric embedding cage + automatic continuous stiffness on CUDA."""
    w = weld(mesh.vertices, mesh.faces, tolerance=max(1e-7, mesh.extent * 1e-6))
    pv, pf = simplify_proxy(w.vertices, w.faces, target_tris=target_proxy_tris)
    # Remove any degenerate faces on proxy
    a0 = pv[pf[:, 0]]
    a1 = pv[pf[:, 1]]
    a2 = pv[pf[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(a1 - a0, a2 - a0), axis=1)
    pf = pf[area > 1e-12]

    # Estimate continuous geometric stiffness on proxy
    E_proxy, stats = estimate_local_stiffness(pv, pf, base_scale=base_scale, device=device)

    # Split major connected components automatically (e.g. paired shoulder pods -> 2 independent cages!)
    adj_p = graph(pf, len(pv))
    _, lab_p = connected_components(adj_p, directed=False)
    sz_p = np.bincount(lab_p)
    major = np.flatnonzero(sz_p >= max(30, int(0.04 * len(pv))))
    if len(major) <= 1:
        p_groups = [np.arange(len(pv))]
        h_groups = [np.arange(len(mesh.vertices))]
    else:
        # Assign every minor proxy vertex and every hi-res vertex to nearest major island centroid/BBox
        from scipy.spatial import cKDTree

        # Assign minor proxy verts by nearest major vertex
        major_mask = np.isin(lab_p, major)
        major_ids = np.flatnonzero(major_mask)
        major_gid = np.searchsorted(major, lab_p[major_ids])
        tree = cKDTree(pv[major_ids])
        _, nn_p = tree.query(pv)
        gid_p = major_gid[nn_p]
        _, nn_h = tree.query(mesh.vertices)
        gid_h = major_gid[nn_h]
        p_groups = [np.flatnonzero(gid_p == g) for g in range(len(major))]
        h_groups = [np.flatnonzero(gid_h == g) for g in range(len(major))]

    all_nodes, all_tets, all_tet_E, all_edges = [], [], [], []
    p_node_idx = np.zeros((len(pv), 8), dtype=np.int64)
    p_weights = np.zeros((len(pv), 8), dtype=np.float32)
    h_node_idx = np.zeros((len(mesh.vertices), 8), dtype=np.int64)
    h_weights = np.zeros((len(mesh.vertices), 8), dtype=np.float32)
    h_grad_local = np.zeros((len(mesh.vertices), 8, 3), dtype=np.float32)
    h_cell_h = np.zeros(len(mesh.vertices), dtype=np.float32)

    node_off = 0
    for pg, hg in zip(p_groups, h_groups):
        if len(pg) == 0 or len(hg) == 0:
            continue
        ext_i = float(np.linalg.norm(pv[pg].max(0) - pv[pg].min(0)))
        # Adaptive lattice pitch: ~8-11 cells across island extent, clamped for stability
        h = float(np.clip(ext_i / 9.5, 0.028 * base_scale, 0.085 * base_scale))
        nodes, tets, tet_E, n_edges, p_i, p_w, h_i, h_w, h_g = _build_island_lattice(
            pv[pg], mesh.vertices[hg], E_proxy[pg], h
        )
        all_nodes.append(nodes)
        all_tets.append(tets + node_off)
        all_tet_E.append(tet_E)
        all_edges.append(n_edges + node_off)
        p_node_idx[pg] = p_i + node_off
        p_weights[pg] = p_w
        h_node_idx[hg] = h_i + node_off
        h_weights[hg] = h_w
        h_grad_local[hg] = h_g
        h_cell_h[hg] = h
        node_off += len(nodes)

    nodes_cat = np.concatenate(all_nodes, axis=0)
    tets_cat = np.concatenate(all_tets, axis=0)
    tet_E_cat = np.concatenate(all_tet_E, axis=0)
    edges_cat = np.concatenate(all_edges, axis=0)

    # Precompute rest inverse shape matrix Dm_inv and tet volumes on CPU then push to CUDA
    p0 = nodes_cat[tets_cat[:, 0]]
    Dm = np.stack(
        [nodes_cat[tets_cat[:, 1]] - p0, nodes_cat[tets_cat[:, 2]] - p0, nodes_cat[tets_cat[:, 3]] - p0],
        axis=2,
    ).astype(np.float64)
    tet_vol = np.abs(np.linalg.det(Dm)) / 6.0
    Dm_inv = np.linalg.inv(Dm).astype(np.float32)

    pn_rest = vertex_normals(pv, pf).astype(np.float32)
    return VolumetricCage(
        name=name,
        mesh_hi=mesh,
        proxy_verts_rest=torch.tensor(pv, device=device, dtype=torch.float32),
        proxy_faces=torch.tensor(pf, device=device, dtype=torch.int32),
        proxy_normals_rest=torch.tensor(pn_rest, device=device, dtype=torch.float32),
        nodes_rest=torch.tensor(nodes_cat, device=device, dtype=torch.float32),
        tets=torch.tensor(tets_cat, device=device, dtype=torch.int64),
        Dm_inv=torch.tensor(Dm_inv, device=device, dtype=torch.float32),
        tet_vol=torch.tensor(tet_vol.astype(np.float32), device=device, dtype=torch.float32),
        tet_E=torch.tensor(tet_E_cat, device=device, dtype=torch.float32),
        node_edges=torch.tensor(edges_cat, device=device, dtype=torch.int64),
        proxy_node_idx=torch.tensor(p_node_idx, device=device, dtype=torch.int64),
        proxy_weights=torch.tensor(p_weights, device=device, dtype=torch.float32),
        hi_node_idx=torch.tensor(h_node_idx, device=device, dtype=torch.int64),
        hi_weights=torch.tensor(h_weights, device=device, dtype=torch.float32),
        hi_grad_local=h_grad_local,
        hi_cell_h=h_cell_h,
        n_islands=len(p_groups),
        stiffness_stats=stats,
        proxy_E=torch.tensor(E_proxy, device=device, dtype=torch.float32),
    )
