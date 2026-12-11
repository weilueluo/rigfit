"""Common GPU primitives for V5 Neural Multi-View 3D Assembly:
- Scene loading (GltfCodec) & env loading (environment variables / optional .env)
- Full-texture Z-buffered nvdiffrast CUDA renderer (single-part + joint multi-part)
- Fast per-vertex colored proxy builder + simplified WarpMeshBVH bidirectional SDF & ray crossings
- 6D continuous rotation & Sim(3) / 9-DoF differentiable transforms
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree

try:
    import nvdiffrast.torch as dr
except ImportError:  # pragma: no cover - optional CUDA renderer
    dr = None

from rigfit.codecs.gltf import GltfCodec
from rigfit.core.topology import join_meshes
from rigfit.core.types import Mesh
from rigfit.pipeline.warp_bvh import WarpMeshBVH


def unit(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.maximum(n, 1e-12)

_C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
_AX = {
    "+X": [1, 0, 0], "-X": [-1, 0, 0],
    "+Y": [0, 1, 0], "-Y": [0, -1, 0],
    "+Z": [0, 0, 1], "-Z": [0, 0, -1],
}
CARDINAL_VIEWS = ("front", "left", "back", "right")


def load_env(path: str | Path | None = None) -> dict[str, str]:
    env: dict[str, str] = dict(os.environ)
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    else:
        if env.get("RIGFIT_ENV_FILE"):
            candidates.append(Path(env["RIGFIT_ENV_FILE"]))
        candidates.append(Path.cwd() / ".env")
    for p in candidates:
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if "=" in s and not s.startswith("#"):
                    k, v = s.split("=", 1)
                    env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


def extract_mesh_base_texture(mesh: Mesh, max_res: int = 1024) -> tuple[np.ndarray | None, np.ndarray]:
    """Return (tex_rgb_float [H,W,3] or None, base_color_factor [3]) using the mesh's active material."""
    factor = np.array([0.78, 0.78, 0.78], dtype=np.float32)
    if not mesh.materials:
        return None, factor
    mat_idx = 0
    if mesh.material_ids is not None and len(mesh.material_ids) > 0:
        valid = mesh.material_ids[(mesh.material_ids >= 0) & (mesh.material_ids < len(mesh.materials))]
        if len(valid) > 0:
            mat_idx = int(np.bincount(valid.astype(np.int64)).argmax())
    mt = mesh.materials[mat_idx]
    pbr = mt.definition.get("pbrMetallicRoughness", {})
    bcf = pbr.get("baseColorFactor")
    if bcf is not None and len(bcf) >= 3:
        factor = np.array(bcf[:3], dtype=np.float32)
    bct = pbr.get("baseColorTexture")
    if bct is not None and mt.textures:
        idx = int(bct.get("index", 0))
        if 0 <= idx < len(mt.textures):
            raw = mt.textures[idx].data
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            if max(im.size) > max_res:
                im = im.resize((max_res, max_res), Image.Resampling.LANCZOS)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            arr = np.clip(arr * factor[None, None, :], 0.0, 1.0)
            return np.ascontiguousarray(arr), factor
    return None, factor


def bake_vertex_colors(mesh: Mesh, tex_rgb: np.ndarray | None, factor: np.ndarray) -> np.ndarray:
    """Sample per-vertex RGB [V, 3] float32 using TEXCOORD_0 or fallback factor."""
    n = len(mesh.vertices)
    if tex_rgb is None or "TEXCOORD_0" not in mesh.attributes:
        return np.broadcast_to(factor[None, :], (n, 3)).astype(np.float32).copy()
    uv = np.asarray(mesh.attributes["TEXCOORD_0"], dtype=np.float32)
    h, w, _ = tex_rgb.shape
    u = np.mod(uv[:, 0], 1.0) * (w - 1)
    v = np.mod(uv[:, 1], 1.0) * (h - 1)
    x0 = np.clip(np.floor(u).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(v).astype(np.int32), 0, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (u - x0)[:, None]
    fy = (v - y0)[:, None]
    c00 = tex_rgb[y0, x0]
    c10 = tex_rgb[y0, x1]
    c01 = tex_rgb[y1, x0]
    c11 = tex_rgb[y1, x1]
    c = (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy
    return np.ascontiguousarray(c.astype(np.float32))


def compute_vertex_normals_np(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(ln > 1e-12, vn / np.maximum(ln, 1e-12), np.array([0.0, 0.0, 1.0]))
    return vn.astype(np.float32)


def simplify_mesh_proxy(mesh: Mesh, target_faces: int = 10000) -> tuple[np.ndarray, np.ndarray]:
    """Fast QEM mesh decimation returning (V [N,3] float32, F [M,3] int32)."""
    if len(mesh.faces) <= target_faces:
        return (
            np.ascontiguousarray(mesh.vertices, dtype=np.float32),
            np.ascontiguousarray(mesh.faces, dtype=np.int32),
        )
    import fast_simplification
    red = float(np.clip(1.0 - float(target_faces) / max(len(mesh.faces), 1), 0.05, 0.99))
    vc, fc = fast_simplification.simplify(
        np.array(mesh.vertices, dtype=np.float64, copy=True, order="C"),
        np.array(mesh.faces, dtype=np.int32, copy=True, order="C"),
        target_reduction=red,
    )
    return np.ascontiguousarray(vc, dtype=np.float32), np.ascontiguousarray(fc, dtype=np.int32)


def extract_foreground_mask(rgb: np.ndarray) -> np.ndarray:
    """Clean border-flood-fill background removal for uniform neutral concept turnarounds."""
    import cv2
    h, w, _ = rgb.shape
    f = rgb.astype(np.float32)
    # Border pixels estimate the uniform background color
    border = np.concatenate([f[0], f[-1], f[:, 0], f[:, -1]], axis=0)
    bg_med = np.median(border, axis=0)
    bg_mad = np.median(np.abs(border - bg_med[None, :]), axis=0)
    tol = float(np.clip(np.linalg.norm(bg_mad) * 4.5 + 8.0, 10.0, 26.0))
    dist = np.linalg.norm(f - bg_med[None, None, :], axis=-1)
    near_bg = (dist < tol).astype(np.uint8)
    # Flood fill from all 4 corners + border pixels that match background
    mask = np.zeros((h + 2, w + 2), np.uint8)
    bg_conn = near_bg.copy()
    for y in range(0, h, max(1, h // 32)):
        for x in (0, w - 1):
            if bg_conn[y, x] == 1:
                cv2.floodFill(bg_conn, mask, (x, y), 2)
    for x in range(0, w, max(1, w // 32)):
        for y in (0, h - 1):
            if bg_conn[y, x] == 1:
                cv2.floodFill(bg_conn, mask, (x, y), 2)
    fg = bg_conn != 2
    # Clean 1px speckles while preserving fine horns/antennas/fingers
    fg_u8 = fg.astype(np.uint8)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num_l > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_thresh = max(16, int(0.002 * areas.max()))
        fg = np.zeros_like(fg)
        for i in range(1, num_l):
            if stats[i, cv2.CC_STAT_AREA] >= keep_thresh:
                fg |= labels == i
    return fg


@dataclass
class GpuMesh:
    """GPU-resident mesh asset for fast nvdiffrast rendering & Warp BVH queries."""
    name: str
    mesh: Mesh
    # Full-resolution buffers (centered around `mid` for parts, world coords for base)
    mid: np.ndarray                     # (3,) float32
    extent: float
    verts_full: torch.Tensor            # (V, 3) float32 centered (or world if centered=False)
    faces_full: torch.Tensor            # (F, 3) int32
    norms_full: torch.Tensor            # (V, 3) float32
    vcol_full: torch.Tensor             # (V, 3) float32
    uv_full: torch.Tensor | None        # (V, 2) float32
    tex_gpu: torch.Tensor | None        # (1, H, W, 3) float32
    # Fast proxy (~10-14k tris) for ultra-fast global sweeps & differentiable steps
    verts_proxy: torch.Tensor           # (Vp, 3) float32
    faces_proxy: torch.Tensor           # (Fp, 3) int32
    norms_proxy: torch.Tensor           # (Vp, 3) float32
    vcol_proxy: torch.Tensor            # (Vp, 3) float32
    # Simplified Warp BVH (~8k tris) in the SAME coordinate space as verts_full
    bvh_local: WarpMeshBVH
    # Pre-sampled surface points & edges for fast bidirectional SDF / crossing checks
    sample_pts: torch.Tensor            # (Ns, 3) float32
    sample_edges_a: torch.Tensor        # (Ne, 3) float32
    sample_edges_b: torch.Tensor        # (Ne, 3) float32
    is_watertight: bool
    sym_axes: dict[int, float]          # local axis -> bilateral mirror error


CANONICAL_BASE_DIAG: float = 2.0


@dataclass(frozen=True)
class SceneNormalization:
    """Exact reversible similarity transform mapping any scene to canonical unit diagonal."""

    center: np.ndarray
    scale: float
    target_diag: float = CANONICAL_BASE_DIAG

    def normalize_mesh(self, mesh: Mesh, recenter_scene: bool = True) -> Mesh:
        inv_s = 1.0 / max(float(self.scale), 1e-9)
        v = np.asarray(mesh.vertices, dtype=np.float64)
        v_new = (v - self.center[None, :]) * inv_s if recenter_scene else (v * inv_s)
        return replace(mesh, vertices=np.ascontiguousarray(v_new, dtype=np.float64))

    def denormalize_mesh(self, mesh: Mesh) -> Mesh:
        v = np.asarray(mesh.vertices, dtype=np.float64)
        v_new = v * float(self.scale) + self.center[None, :]
        return replace(mesh, vertices=np.ascontiguousarray(v_new, dtype=np.float64))

    def denormalize_point(self, pt: np.ndarray) -> np.ndarray:
        return np.asarray(pt, dtype=np.float64) * float(self.scale) + self.center


def compute_scene_normalization(
    base_mesh: Mesh, target_diag: float = CANONICAL_BASE_DIAG
) -> SceneNormalization:
    """Compute similarity normalization centering base AABB at origin with diagonal == target_diag."""
    v = np.asarray(base_mesh.vertices, dtype=np.float64)
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    center = 0.5 * (vmin + vmax)
    diag = max(float(np.linalg.norm(vmax - vmin)), 1e-6)
    return SceneNormalization(
        center=center, scale=diag / float(target_diag), target_diag=float(target_diag)
    )


def _mesh_open_edges(faces: np.ndarray) -> int:
    e01 = np.sort(faces[:, [0, 1]], axis=1)
    e12 = np.sort(faces[:, [1, 2]], axis=1)
    e20 = np.sort(faces[:, [2, 0]], axis=1)
    edges = np.concatenate([e01, e12, e20], axis=0)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts == 1).sum())


def _mesh_open_edge_fraction(verts: np.ndarray, faces: np.ndarray) -> float:
    """Resolution- and UV-seam-invariant topological open-edge fraction in [0, 1]."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return 1.0
    vmin = v.min(axis=0)
    ext = max(float(np.linalg.norm(v.max(axis=0) - vmin)), 1e-8)
    q = np.rint((v - vmin) / (1e-5 * ext)).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    fw = inv[f]
    valid = (fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 2] != fw[:, 0])
    fw = fw[valid]
    if len(fw) == 0:
        return 1.0
    e01 = np.sort(fw[:, [0, 1]], axis=1)
    e12 = np.sort(fw[:, [1, 2]], axis=1)
    e20 = np.sort(fw[:, [2, 0]], axis=1)
    edges = np.concatenate([e01, e12, e20], axis=0)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return float((counts == 1).sum()) / float(max(len(counts), 1))


def _measure_local_symmetry(verts_c: np.ndarray) -> dict[int, float]:
    n = len(verts_c)
    sub = verts_c[np.linspace(0, n - 1, min(n, 3000), dtype=int)]
    ext = float(np.linalg.norm(verts_c.max(0) - verts_c.min(0))) + 1e-6
    tree = cKDTree(sub)
    out = {}
    for ax in (0, 1, 2):
        mir = sub.copy()
        mir[:, ax] = -mir[:, ax]
        d, _ = tree.query(mir, k=1)
        out[ax] = float(np.median(d) / ext)
    return out


def split_disjoint_bilateral_pair(mesh: Mesh, gm: GpuMesh) -> Mesh | None:
    """If a raw asset contains TWO disjoint symmetric halves packed side-by-side (e.g. a pair of shoulder pods
    or twin gauntlets exported in one GLB with empty center gap), slice out the higher-detail single half so
    Stages 3-4 can solve each side's exact scale AND inter-part spacing independently via `mirror_pair=True`!
    """
    best_ax = min(gm.sym_axes, key=gm.sym_axes.get)
    if gm.sym_axes[best_ax] > 0.04:
        return None
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int32)
    mid_c = 0.5 * (v.min(axis=0) + v.max(axis=0))
    u = v[:, best_ax] - mid_c[best_ax]
    span = float(u.max() - u.min())
    if span < 1e-6:
        return None
    mid_frac = float((np.abs(u) < 0.02 * span).mean())
    left_frac = float((u < -0.05 * span).mean())
    right_frac = float((u > 0.05 * span).mean())
    if not ((mid_frac < 0.005) and (left_frac > 0.20) and (right_frac > 0.20)):
        return None

    fc = u[f].mean(axis=1)
    n_pos = int((fc > 0.0).sum())
    n_neg = int((fc < 0.0).sum())
    keep_f = (fc > 0.0) if n_pos >= n_neg else (fc < 0.0)
    f_sub = f[keep_f]
    if len(f_sub) < 16:
        return None

    used_v, inv_idx = np.unique(f_sub.ravel(), return_inverse=True)
    f_new = inv_idx.reshape(-1, 3).astype(np.int32)
    v_new = np.ascontiguousarray(v[used_v], dtype=np.float64)
    attrs_new = {k: np.ascontiguousarray(a[used_v]) for k, a in mesh.attributes.items()}
    mat_ids_new = np.ascontiguousarray(mesh.material_ids[keep_f], dtype=np.int32) if mesh.material_ids is not None else None
    skin_new = None
    if mesh.skin is not None:
        from rigfit.core.types import SkinWeights
        skin_new = SkinWeights(
            joints=np.ascontiguousarray(mesh.skin.joints[used_v]),
            weights=np.ascontiguousarray(mesh.skin.weights[used_v]),
        )
    return Mesh(
        vertices=v_new,
        faces=f_new,
        name=mesh.name,
        skin=skin_new,
        attributes=attrs_new,
        materials=mesh.materials,
        material_ids=mat_ids_new,
    )


def build_gpu_mesh(
    mesh: Mesh,
    name: str,
    center: bool = True,
    proxy_faces: int = 12000,
    bvh_faces: int = 8000,
    device: str = "cuda",
) -> GpuMesh:
    v_raw = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    f_raw = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    vmin, vmax = v_raw.min(0), v_raw.max(0)
    mid = (0.5 * (vmin + vmax)).astype(np.float32) if center else np.zeros(3, dtype=np.float32)
    ext = float(np.max(vmax - vmin))
    v_c = np.ascontiguousarray(v_raw - mid[None, :], dtype=np.float32)

    tex_np, factor = extract_mesh_base_texture(mesh, max_res=1024)
    vcol_full_np = bake_vertex_colors(mesh, tex_np, factor)
    nrm_full_np = compute_vertex_normals_np(v_c, f_raw)

    # Proxy mesh (~12k faces) with nearest-vertex baked colors from full mesh
    vp_raw, fp = simplify_mesh_proxy(mesh, target_faces=proxy_faces)
    vp = np.ascontiguousarray(vp_raw - mid[None, :], dtype=np.float32)
    nrm_p = compute_vertex_normals_np(vp, fp)
    tree_full = cKDTree(v_c)
    _, nn_idx = tree_full.query(vp, k=1)
    vcol_p = np.ascontiguousarray(vcol_full_np[nn_idx], dtype=np.float32)

    # BVH mesh (~8k faces)
    if bvh_faces == proxy_faces:
        vb, fb = vp, fp
    else:
        vb_raw, fb = simplify_mesh_proxy(mesh, target_faces=bvh_faces)
        vb = np.ascontiguousarray(vb_raw - mid[None, :], dtype=np.float32)
    bvh = WarpMeshBVH(vb, fb, device=device)

    # Dense uniform surface samples (4096 pts) + proxy edges (6000 edges) for exact ray-crossings
    rng = np.random.default_rng(42)
    areas = 0.5 * np.linalg.norm(np.cross(vp[fp[:, 1]] - vp[fp[:, 0]], vp[fp[:, 2]] - vp[fp[:, 0]]), axis=1)
    probs = areas / max(areas.sum(), 1e-12)
    f_pick = rng.choice(len(fp), size=4096, p=probs)
    r1 = np.sqrt(rng.random(4096, dtype=np.float32))[:, None]
    r2 = rng.random(4096, dtype=np.float32)[:, None]
    spts = (1 - r1) * vp[fp[f_pick, 0]] + r1 * (1 - r2) * vp[fp[f_pick, 1]] + r1 * r2 * vp[fp[f_pick, 2]]

    e_all = np.concatenate([fp[:, [0, 1]], fp[:, [1, 2]], fp[:, [2, 0]]], axis=0)
    e_all = np.unique(np.sort(e_all, axis=1), axis=0)
    if len(e_all) > 6000:
        e_pick = np.linspace(0, len(e_all) - 1, 6000, dtype=int)
        e_all = e_all[e_pick]
    ea = np.ascontiguousarray(vp[e_all[:, 0]], dtype=np.float32)
    eb = np.ascontiguousarray(vp[e_all[:, 1]], dtype=np.float32)

    uv_t = None
    tex_t = None
    if tex_np is not None and "TEXCOORD_0" in mesh.attributes:
        uv_np = np.ascontiguousarray(mesh.attributes["TEXCOORD_0"], dtype=np.float32)
        uv_t = torch.tensor(uv_np, device=device, dtype=torch.float32)
        tex_t = torch.tensor(tex_np[None, ...], device=device, dtype=torch.float32).contiguous()

    return GpuMesh(
        name=name,
        mesh=mesh,
        mid=mid,
        extent=ext,
        verts_full=torch.tensor(v_c, device=device, dtype=torch.float32),
        faces_full=torch.tensor(f_raw, device=device, dtype=torch.int32),
        norms_full=torch.tensor(nrm_full_np, device=device, dtype=torch.float32),
        vcol_full=torch.tensor(vcol_full_np, device=device, dtype=torch.float32),
        uv_full=uv_t,
        tex_gpu=tex_t,
        verts_proxy=torch.tensor(vp, device=device, dtype=torch.float32),
        faces_proxy=torch.tensor(fp, device=device, dtype=torch.int32),
        norms_proxy=torch.tensor(nrm_p, device=device, dtype=torch.float32),
        vcol_proxy=torch.tensor(vcol_p, device=device, dtype=torch.float32),
        bvh_local=bvh,
        sample_pts=torch.tensor(spts.astype(np.float32), device=device, dtype=torch.float32),
        sample_edges_a=torch.tensor(ea, device=device, dtype=torch.float32),
        sample_edges_b=torch.tensor(eb, device=device, dtype=torch.float32),
        is_watertight=(_mesh_open_edge_fraction(v_raw, f_raw) < 0.02),
        sym_axes=_measure_local_symmetry(v_c),
    )


def count_ray_edge_crossings(
    edges_a_world: torch.Tensor,  # (E, 3)
    edges_b_world: torch.Tensor,  # (E, 3)
    bvh_local: WarpMeshBVH,
    rot: torch.Tensor,            # (3, 3)
    scale: torch.Tensor,          # (3,)
    trans: torch.Tensor,          # (3,)
) -> int:
    """Count exact segment-triangle intersections between world edges and a transformed local BVH (~0.2 ms)."""
    inv_s = 1.0 / torch.clamp(scale, min=1e-4)
    a_loc = ((edges_a_world - trans[None, :]) @ rot) * inv_s[None, :]
    b_loc = ((edges_b_world - trans[None, :]) @ rot) * inv_s[None, :]
    d = b_loc - a_loc
    seg_len = torch.linalg.norm(d, dim=-1)
    valid = seg_len > 1e-6
    rd = d / torch.clamp(seg_len[:, None], min=1e-6)
    t_hit, face, _ = bvh_local.raycast(a_loc, rd, max_t=float(seg_len.max().item()) + 1e-3)
    hits = valid & (face >= 0) & (t_hit > 1e-5) & (t_hit < seg_len - 1e-5)
    return int(hits.sum().item())


def rot6d_to_matrix(r6: torch.Tensor) -> torch.Tensor:
    """Zhou et al. CVPR'19 continuous 6D rotation -> (3, 3) orthonormal matrix."""
    a1 = r6[..., :3]
    a2 = r6[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def generate_24_cube_rotations() -> list[np.ndarray]:
    """All 24 proper signed permutation matrices (SO(3) octahedral group)."""
    import itertools
    rots = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            M = np.zeros((3, 3), dtype=np.float32)
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            if np.linalg.det(M) > 0.5:
                rots.append(M)
    return rots


@dataclass
class OrthoCamera:
    name: str
    right: np.ndarray     # (3,) unit world vector (+u, image right)
    up: np.ndarray        # (3,) unit world vector (-v, image up)
    ray: np.ndarray       # (3,) unit world vector (+depth, away from camera)
    center_3d: np.ndarray # (3,) world point mapped to image center
    px_per_m: float       # pixels per meter at img_size
    img_size: int         # square image resolution (e.g. 512)
    z_half: float | None = None

    @property
    def effective_z_half(self) -> float:
        """Dynamic depth clip half-span scaling linearly with camera frustum width."""
        if self.z_half is not None and float(self.z_half) > 0.0:
            return float(self.z_half)
        view_span = float(self.img_size) / max(float(self.px_per_m), 1e-8)
        return max(2.5 * view_span, 1e-3)

    def world_to_clip(self, verts: torch.Tensor, z_half: float | None = None) -> torch.Tensor:
        """Transform world vertices [..., V, 3] -> nvdiffrast clip coords [..., V, 4].
        nvdiffrast convention: row 0 = TOP of image corresponds to y_ndc = -1,
        col 0 = LEFT corresponds to x_ndc = -1, closer to camera = smaller z_ndc.
        """
        dev, dt = verts.device, verts.dtype
        r = torch.tensor(self.right, device=dev, dtype=dt)
        u = torch.tensor(self.up, device=dev, dtype=dt)
        d = torch.tensor(self.ray, device=dev, dtype=dt)
        c = torch.tensor(self.center_3d, device=dev, dtype=dt)
        half_m = 0.5 * float(self.img_size) / float(self.px_per_m)
        zh = float(z_half) if z_half is not None else self.effective_z_half
        rel = verts - c
        x = (rel * r).sum(dim=-1) / half_m
        y = -(rel * u).sum(dim=-1) / half_m
        z = (rel * d).sum(dim=-1) / zh
        w = torch.ones_like(x)
        return torch.stack([x, y, z, w], dim=-1)

    def world_to_px(self, pts: np.ndarray) -> np.ndarray:
        """Project world points (N, 3) -> pixel coords (u, v) in [0, img_size]."""
        rel = pts - self.center_3d[None, :]
        half = 0.5 * self.img_size
        u = half + self.px_per_m * (rel @ self.right)
        v = half - self.px_per_m * (rel @ self.up)
        return np.stack([u, v], axis=-1)


def build_cardinal_axes(up: np.ndarray, fwd: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Right-handed turnaround camera bases (right x up = -ray) matching standard orthographic views."""
    u = unit(up)
    f = unit(fwd - u * float(np.dot(fwd, u)))
    s = unit(np.cross(u, f))  # character's anatomical left (viewer's right in front view)
    return {
        "front": (s, u, -f),
        "back":  (-s, u, f),
        "left":  (-f, u, -s),
        "right": (f, u, s),
    }


class NvDiffRenderer:
    """Persistent nvdiffrast CUDA renderer for fast single-view & multi-view Z-buffered rendering."""

    def __init__(self, device: str = "cuda"):
        if dr is None:
            raise ImportError(
                "nvdiffrast is required for GPU differentiable rendering. "
                "Install it separately: pip install --no-build-isolation "
                "git+https://github.com/NVlabs/nvdiffrast.git"
            )
        self.device = device
        self.ctx = dr.RasterizeCudaContext()

    def render_views_vcol(
        self,
        verts_world: torch.Tensor,     # (V, 3) or (B, V, 3)
        faces: torch.Tensor,           # (F, 3) int32
        vcol: torch.Tensor,            # (V, C) or (B, V, C)
        norms_world: torch.Tensor | None,  # (V, 3) or (B, V, 3)
        cams: Sequence[OrthoCamera],
        resolution: int = 512,
        shade: bool = True,
        antialias: bool = True,
        bg_color: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Render one mesh (or B poses) across V=len(cams) views.
        If verts_world is (V, 3): renders (len(cams), H, W, C).
        Returns (img [N, H, W, C], alpha [N, H, W, 1], depth [N, H, W, 1]).
        """
        batched = verts_world.ndim == 3
        if not batched:
            clips = torch.stack([cam.world_to_clip(verts_world) for cam in cams], dim=0).contiguous()
            B = len(cams)
            vcol_b = vcol.unsqueeze(0).expand(B, -1, -1).contiguous()
            if norms_world is not None and shade:
                rays = torch.stack(
                    [torch.tensor(cam.ray, device=verts_world.device, dtype=verts_world.dtype) for cam in cams], dim=0
                )
                ups = torch.stack(
                    [torch.tensor(cam.up, device=verts_world.device, dtype=verts_world.dtype) for cam in cams], dim=0
                )
                # Neutral turnaround lighting: soft headlight + top fill
                ldir = F.normalize(-rays * 0.85 + ups * 0.50, dim=-1)  # (B, 3)
                ndotl = (norms_world.unsqueeze(0) * ldir[:, None, :]).sum(dim=-1, keepdim=True).abs()
                sh = 0.55 + 0.45 * ndotl
                vcol_b = (vcol_b * sh).clamp(0.0, 1.0)
        else:
            # verts_world is (B, V, 3) rendered from single cam[0]
            assert len(cams) == 1
            cam = cams[0]
            clips = cam.world_to_clip(verts_world).contiguous()
            B = verts_world.shape[0]
            vcol_b = vcol if vcol.ndim == 3 else vcol.unsqueeze(0).expand(B, -1, -1).contiguous()
            if norms_world is not None and shade:
                ray = torch.tensor(cam.ray, device=verts_world.device, dtype=verts_world.dtype)
                upv = torch.tensor(cam.up, device=verts_world.device, dtype=verts_world.dtype)
                ldir = F.normalize(-ray * 0.85 + upv * 0.50, dim=-1)
                ndotl = (norms_world * ldir[None, None, :]).sum(dim=-1, keepdim=True).abs()
                vcol_b = (vcol_b * (0.55 + 0.45 * ndotl)).clamp(0.0, 1.0)

        rast, _ = dr.rasterize(self.ctx, clips, faces, resolution=[resolution, resolution])
        alpha = (rast[..., 3:4] > 0).float()
        depth = rast[..., 2:3]
        col, _ = dr.interpolate(vcol_b.contiguous(), rast, faces)
        col = col * alpha + bg_color * (1.0 - alpha)
        if antialias:
            col = dr.antialias(col, rast, clips, faces)
            alpha = dr.antialias(alpha, rast, clips, faces)
        return col, alpha, depth

    def render_poses_multiview_vcol(
        self,
        verts_poses: torch.Tensor,         # (P, Vm, 3)
        faces: torch.Tensor,               # (F, 3) int32
        vcol: torch.Tensor,                # (Vm, 3) float32
        norms_poses: torch.Tensor | None,  # (P, Vm, 3)
        cams: Sequence[OrthoCamera],
        resolution: int = 160,
        shade: bool = True,
        bg_color: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batch-render P poses of one mesh across V cameras in ONE nvdiffrast rasterization call.
        Returns (col [P, V, H, W, 3], alpha [P, V, H, W], depth [P, V, H, W]).
        """
        P, Vm, _ = verts_poses.shape
        V = len(cams)
        dev, dt = verts_poses.device, verts_poses.dtype
        rs = torch.stack([torch.tensor(c.right, device=dev, dtype=dt) for c in cams], dim=0)       # (V, 3)
        us = torch.stack([torch.tensor(c.up, device=dev, dtype=dt) for c in cams], dim=0)          # (V, 3)
        ds = torch.stack([torch.tensor(c.ray, device=dev, dtype=dt) for c in cams], dim=0)         # (V, 3)
        cs = torch.stack([torch.tensor(c.center_3d, device=dev, dtype=dt) for c in cams], dim=0)   # (V, 3)
        half_ms = torch.tensor(
            [0.5 * float(c.img_size) / float(c.px_per_m) for c in cams], device=dev, dtype=dt
        ).view(1, V, 1)
        z_halves = torch.tensor(
            [c.effective_z_half for c in cams], device=dev, dtype=dt
        ).view(1, V, 1)
        rel = verts_poses[:, None, :, :] - cs[None, :, None, :]  # (P, V, Vm, 3)
        x = (rel * rs[None, :, None, :]).sum(dim=-1) / half_ms
        y = -(rel * us[None, :, None, :]).sum(dim=-1) / half_ms
        z = (rel * ds[None, :, None, :]).sum(dim=-1) / z_halves
        w = torch.ones_like(x)
        clips = torch.stack([x, y, z, w], dim=-1).reshape(P * V, Vm, 4).contiguous()

        vcol_b = vcol.view(1, 1, Vm, 3).expand(P, V, Vm, 3)
        if norms_poses is not None and shade:
            ldir = F.normalize(-ds * 0.85 + us * 0.50, dim=-1)  # (V, 3)
            ndotl = (norms_poses[:, None, :, :] * ldir[None, :, None, :]).sum(dim=-1, keepdim=True).abs()
            vcol_b = (vcol_b * (0.55 + 0.45 * ndotl)).clamp(0.0, 1.0)
        vcol_flat = vcol_b.reshape(P * V, Vm, 3).contiguous()

        rast, _ = dr.rasterize(self.ctx, clips, faces, resolution=[resolution, resolution])
        alpha = (rast[..., 3:4] > 0).float()
        depth = rast[..., 2]
        col, _ = dr.interpolate(vcol_flat, rast, faces)
        col = col * alpha + bg_color * (1.0 - alpha)
        return (
            col.view(P, V, resolution, resolution, 3),
            alpha[..., 0].view(P, V, resolution, resolution),
            depth.view(P, V, resolution, resolution),
        )

    def render_views_textured_xyz(
        self,
        verts_local: torch.Tensor,         # (Vm, 3) centered local coords
        faces: torch.Tensor,               # (F, 3) int32
        uv: torch.Tensor | None,           # (Vm, 2) or None
        tex_gpu: torch.Tensor | None,      # (1, Ht, Wt, 3) or None
        vcol_fallback: torch.Tensor,       # (Vm, 3)
        norms_local: torch.Tensor | None,  # (Vm, 3)
        cams: Sequence[OrthoCamera],
        resolution: int = 256,
        shade: bool = True,
        bg_color: float = 0.94,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Render M template views returning (rgb [M,H,W,3], alpha [M,H,W], local_xyz [M,H,W,3])."""
        M = len(cams)
        clips = torch.stack([cam.world_to_clip(verts_local) for cam in cams], dim=0).contiguous()
        rast, _ = dr.rasterize(self.ctx, clips, faces, resolution=[resolution, resolution])
        alpha = (rast[..., 3:4] > 0).float()
        xyz_b = verts_local.unsqueeze(0).expand(M, -1, -1).contiguous()
        xyz_i, _ = dr.interpolate(xyz_b, rast, faces)
        xyz_i = xyz_i * alpha

        if uv is not None and tex_gpu is not None:
            uv_b = uv.unsqueeze(0).expand(M, -1, -1).contiguous()
            uv_i, _ = dr.interpolate(uv_b, rast, faces)
            tex_b = tex_gpu.expand(M, -1, -1, -1).contiguous()
            col = dr.texture(tex_b, uv_i.contiguous(), filter_mode="linear", boundary_mode="wrap")
            if norms_local is not None and shade:
                n_b = norms_local.unsqueeze(0).expand(M, -1, -1).contiguous()
                n_i, _ = dr.interpolate(n_b, rast, faces)
                rays = torch.stack(
                    [torch.tensor(c.ray, device=verts_local.device, dtype=verts_local.dtype) for c in cams], dim=0
                )
                ups = torch.stack(
                    [torch.tensor(c.up, device=verts_local.device, dtype=verts_local.dtype) for c in cams], dim=0
                )
                ldir = F.normalize(-rays * 0.85 + ups * 0.50, dim=-1).view(M, 1, 1, 3)
                ndotl = (F.normalize(n_i, dim=-1) * ldir).sum(dim=-1, keepdim=True).abs()
                col = (col * (0.55 + 0.45 * ndotl)).clamp(0.0, 1.0)
        else:
            vcol_b = vcol_fallback.unsqueeze(0).expand(M, -1, -1).contiguous()
            if norms_local is not None and shade:
                rays = torch.stack(
                    [torch.tensor(c.ray, device=verts_local.device, dtype=verts_local.dtype) for c in cams], dim=0
                )
                ups = torch.stack(
                    [torch.tensor(c.up, device=verts_local.device, dtype=verts_local.dtype) for c in cams], dim=0
                )
                ldir = F.normalize(-rays * 0.85 + ups * 0.50, dim=-1)
                ndotl = (norms_local.unsqueeze(0) * ldir[:, None, :]).sum(dim=-1, keepdim=True).abs()
                vcol_b = (vcol_b * (0.55 + 0.45 * ndotl)).clamp(0.0, 1.0)
            col, _ = dr.interpolate(vcol_b, rast, faces)

        col = col * alpha + bg_color * (1.0 - alpha)
        return col, alpha[..., 0], xyz_i

    def render_views_textured(
        self,
        verts_world: torch.Tensor,         # (V, 3)
        faces: torch.Tensor,               # (F, 3) int32
        uv: torch.Tensor | None,           # (V, 2) float32 or None
        tex_gpu: torch.Tensor | None,      # (1, Ht, Wt, 3) float32 or None
        vcol_fallback: torch.Tensor,       # (V, 3) float32
        norms_world: torch.Tensor | None,  # (V, 3) float32
        cams: Sequence[OrthoCamera],
        resolution: int = 512,
        shade: bool = True,
        antialias: bool = True,
        bg_color: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full-resolution UV-textured multi-view render via nvdiffrast (falls back to vcol if untextured)."""
        if uv is None or tex_gpu is None:
            return self.render_views_vcol(
                verts_world, faces, vcol_fallback, norms_world, cams,
                resolution=resolution, shade=shade, antialias=antialias, bg_color=bg_color,
            )
        B = len(cams)
        clips = torch.stack([cam.world_to_clip(verts_world) for cam in cams], dim=0).contiguous()
        rast, _ = dr.rasterize(self.ctx, clips, faces, resolution=[resolution, resolution])
        alpha = (rast[..., 3:4] > 0).float()
        depth = rast[..., 2:3]
        uv_b = uv.unsqueeze(0).expand(B, -1, -1).contiguous()
        uv_i, _ = dr.interpolate(uv_b, rast, faces)
        tex_b = tex_gpu.expand(B, -1, -1, -1).contiguous()
        col = dr.texture(tex_b, uv_i.contiguous(), filter_mode="linear", boundary_mode="wrap")
        if norms_world is not None and shade:
            n_b = norms_world.unsqueeze(0).expand(B, -1, -1).contiguous()
            n_i, _ = dr.interpolate(n_b, rast, faces)
            n_i = F.normalize(n_i, dim=-1)
            rays = torch.stack(
                [torch.tensor(cam.ray, device=verts_world.device, dtype=verts_world.dtype) for cam in cams], dim=0
            )
            ups = torch.stack(
                [torch.tensor(cam.up, device=verts_world.device, dtype=verts_world.dtype) for cam in cams], dim=0
            )
            ldir = F.normalize(-rays * 0.85 + ups * 0.50, dim=-1).view(B, 1, 1, 3)
            ndotl = (n_i * ldir).sum(dim=-1, keepdim=True).abs()
            col = (col * (0.55 + 0.45 * ndotl)).clamp(0.0, 1.0)
        col = col * alpha + bg_color * (1.0 - alpha)
        if antialias:
            col = dr.antialias(col, rast, clips, faces)
            alpha = dr.antialias(alpha, rast, clips, faces)
        return col, alpha, depth

    def render_joint_scene(
        self,
        verts_list: Sequence[torch.Tensor],   # list of (Vi, 3) world coords
        faces_list: Sequence[torch.Tensor],   # list of (Fi, 3) int32
        attrs_list: Sequence[torch.Tensor],   # list of (Vi, C) attributes (e.g. [RGB(3), onehot(K+1)])
        cams: Sequence[OrthoCamera],
        resolution: int = 512,
        antialias: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-pass Z-buffered multi-mesh differentiable rasterization across all views!
        Returns (out [V, H, W, C], alpha [V, H, W, 1], depth [V, H, W, 1]).
        """
        v_cat = torch.cat(verts_list, dim=0)
        a_cat = torch.cat(attrs_list, dim=0)
        f_parts = []
        off = 0
        for v_i, f_i in zip(verts_list, faces_list):
            f_parts.append(f_i + off)
            off += v_i.shape[0]
        f_cat = torch.cat(f_parts, dim=0).contiguous()

        clips = torch.stack([cam.world_to_clip(v_cat) for cam in cams], dim=0).contiguous()
        B = len(cams)
        a_b = a_cat.unsqueeze(0).expand(B, -1, -1).contiguous()
        rast, _ = dr.rasterize(self.ctx, clips, f_cat, resolution=[resolution, resolution])
        alpha = (rast[..., 3:4] > 0).float()
        depth = rast[..., 2:3]
        out, _ = dr.interpolate(a_b, rast, f_cat)
        out = out * alpha
        if antialias:
            out = dr.antialias(out, rast, clips, f_cat)
            alpha = dr.antialias(alpha, rast, clips, f_cat)
        return out, alpha, depth


def load_pair_scene(pair_dir: str | Path) -> tuple[Mesh, object, dict[str, Mesh], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Load base mesh, base_asset, raw parts dict, concept RGB views dict, and (up, fwd) axes."""
    pdir = Path(pair_dir)
    meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
    up = _C @ np.array(_AX[meta["up_axis"]], dtype=np.float64)
    fwd = _C @ np.array(_AX[meta["forward_axis"]], dtype=np.float64)

    concepts: dict[str, np.ndarray] = {}
    for vn in CARDINAL_VIEWS:
        fp = pdir / "views" / f"{vn}.png"
        if fp.exists():
            concepts[vn] = np.array(Image.open(fp).convert("RGB"))

    codec = GltfCodec()
    base_asset = codec.read(pdir / "base.glb")
    base_m = join_meshes(base_asset.meshes, "base") if len(base_asset.meshes) > 1 else base_asset.meshes[0]

    raw_parts: dict[str, Mesh] = {}
    for pglb in sorted((pdir / "parts_raw").glob("*.glb")):
        pa = codec.read(pglb)
        raw_parts[pglb.stem] = (
            join_meshes(pa.meshes, pglb.stem) if len(pa.meshes) > 1 else replace(pa.meshes[0], name=pglb.stem)
        )
    return base_m, base_asset, raw_parts, concepts, up, fwd


def transform_mesh_aniso(
    mesh: Mesh,
    rot: np.ndarray,          # (3, 3)
    scale: np.ndarray,        # (3,)
    center_old: np.ndarray,   # (3,)
    trans: np.ndarray,        # (3,)
) -> Mesh:
    """Apply anisotropic 9-DoF transform v' = ((v - c) * s) @ R^T + t preserving normals cleanly."""
    v_new = ((mesh.vertices - center_old[None, :]) * scale[None, :]) @ rot.T + trans[None, :]
    attrs = dict(mesh.attributes)
    inv_s = 1.0 / np.maximum(np.abs(scale), 1e-6) * np.where(scale < 0, -1.0, 1.0)
    det_j = float(np.linalg.det(rot)) * float(np.prod(scale))
    faces = mesh.faces[:, [0, 2, 1]].copy() if det_j < 0 else mesh.faces
    n_new: np.ndarray | None = None
    if "NORMAL" in attrs:
        old_n = attrs["NORMAL"]
        n_dir = (old_n[:, :3] * inv_s[None, :]) @ rot.T
        if det_j < 0:
            n_dir = -n_dir
        n_new = unit(n_dir)
        attrs["NORMAL"] = n_new
    if "TANGENT" in attrs:
        old_t = attrs["TANGENT"]
        # Tangents are contravariant surface vectors -> transform by forward Jacobian (R @ diag(s))
        t_dir = (old_t[:, :3] * scale[None, :]) @ rot.T
        if n_new is not None and len(n_new) == len(t_dir):
            t_dir = t_dir - np.sum(t_dir * n_new, axis=1, keepdims=True) * n_new
        t_dir = unit(t_dir)
        w_sign = old_t[:, 3] * (-1.0 if det_j < 0 else 1.0)
        attrs["TANGENT"] = np.column_stack((t_dir, w_sign))
    return replace(mesh, vertices=v_new, faces=faces, attributes=attrs)


def mirror_mesh_plane(mesh: Mesh, side_axis: np.ndarray, mid_side: float) -> Mesh:
    """Mirror mesh across sagittal plane dot(x, side_axis) = mid_side, flipping face winding."""
    v = mesh.vertices.copy()
    proj = v @ side_axis - mid_side
    v = v - 2.0 * proj[:, None] * side_axis[None, :]
    f = mesh.faces[:, [0, 2, 1]].copy()
    attrs = dict(mesh.attributes)
    if "NORMAL" in attrs:
        n = attrs["NORMAL"].copy()
        n = n - 2.0 * (n @ side_axis)[:, None] * side_axis[None, :]
        attrs["NORMAL"] = unit(n)
    if "TANGENT" in attrs:
        t = attrs["TANGENT"].copy()
        t[:, :3] = t[:, :3] - 2.0 * (t[:, :3] @ side_axis)[:, None] * side_axis[None, :]
        t[:, :3] = unit(t[:, :3])
        t[:, 3] = -t[:, 3]
        attrs["TANGENT"] = t
    return replace(mesh, vertices=v, faces=f, attributes=attrs)
