"""CUDA BVH signed-distance and raycast queries via NVIDIA Warp + PyTorch zero-copy interop."""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

_WP_INITIALIZED = False


def _ensure_wp() -> None:
    global _WP_INITIALIZED
    if not _WP_INITIALIZED:
        wp.init()
        _WP_INITIALIZED = True


@wp.kernel
def _bvh_sdf_kernel(
    mesh: wp.uint64,
    pts: wp.array(dtype=wp.vec3),
    max_dist: float,
    out_sd: wp.array(dtype=float),
    out_cp: wp.array(dtype=wp.vec3),
    out_nrm: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    p = pts[tid]
    q = wp.mesh_query_point_sign_winding_number(mesh, p, max_dist)
    if q.result:
        cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        fn = wp.mesh_eval_face_normal(mesh, q.face)
        diff = p - cp
        d = wp.length(diff)
        sd = q.sign * d
        out_sd[tid] = sd
        out_cp[tid] = cp
        if d > 1e-6:
            n = (diff / d) * q.sign
        else:
            n = fn
        out_nrm[tid] = n
    else:
        out_sd[tid] = max_dist
        out_cp[tid] = p
        out_nrm[tid] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _bvh_unsigned_kernel(
    mesh: wp.uint64,
    pts: wp.array(dtype=wp.vec3),
    max_dist: float,
    out_d: wp.array(dtype=float),
    out_cp: wp.array(dtype=wp.vec3),
    out_fn: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    p = pts[tid]
    q = wp.mesh_query_point_no_sign(mesh, p, max_dist)
    if q.result:
        cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        fn = wp.mesh_eval_face_normal(mesh, q.face)
        out_d[tid] = wp.length(p - cp)
        out_cp[tid] = cp
        out_fn[tid] = fn
    else:
        out_d[tid] = max_dist
        out_cp[tid] = p
        out_fn[tid] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _raycast_kernel(
    mesh: wp.uint64,
    ro: wp.array(dtype=wp.vec3),
    rd: wp.array(dtype=wp.vec3),
    max_t: float,
    out_t: wp.array(dtype=float),
    out_face: wp.array(dtype=int),
    out_nrm: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    q = wp.mesh_query_ray(mesh, ro[tid], rd[tid], max_t)
    if q.result:
        out_t[tid] = q.t
        out_face[tid] = q.face
        out_nrm[tid] = q.normal
    else:
        out_t[tid] = max_t
        out_face[tid] = -1
        out_nrm[tid] = wp.vec3(0.0, 0.0, 0.0)


class WarpMeshBVH:
    """Persistent CUDA BVH for fast signed distance, closest point, and ray queries."""

    def __init__(
        self,
        verts: np.ndarray | torch.Tensor,
        faces: np.ndarray | torch.Tensor,
        device: str = "cuda",
    ):
        _ensure_wp()
        self.device = device
        if isinstance(verts, np.ndarray):
            self.verts_t = torch.tensor(
                np.ascontiguousarray(verts, dtype=np.float32), device=device
            )
        else:
            self.verts_t = verts.detach().to(device=device, dtype=torch.float32).contiguous()
        if isinstance(faces, np.ndarray):
            self.faces_t = torch.tensor(
                np.ascontiguousarray(faces.reshape(-1), dtype=np.int32), device=device
            )
        else:
            self.faces_t = faces.detach().to(device=device, dtype=torch.int32).reshape(-1).contiguous()

        self._wp_pts = wp.from_torch(self.verts_t, dtype=wp.vec3)
        self._wp_idx = wp.from_torch(self.faces_t, dtype=wp.int32)
        self.mesh = wp.Mesh(points=self._wp_pts, indices=self._wp_idx, support_winding_number=True)
        self.diag = self._compute_diag()

    def _compute_diag(self) -> float:
        if self.verts_t.numel() == 0:
            return 1.0
        vmin = self.verts_t.min(dim=0).values
        vmax = self.verts_t.max(dim=0).values
        return max(float(torch.linalg.norm(vmax - vmin).item()), 1e-5)

    def _resolve_max_dist(self, max_dist: float | None) -> float:
        return float(max_dist) if max_dist is not None else max(2.5 * self.diag, 1e-3)

    def refit(self, new_verts: torch.Tensor) -> None:
        """Update vertex positions in-place on GPU and refit BVH."""
        self.verts_t.copy_(new_verts.detach().to(dtype=torch.float32))
        self.mesh.refit()
        self.diag = self._compute_diag()

    def query_sdf(
        self, pts: torch.Tensor, max_dist: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact winding-number signed distance, closest point, and outward normal on GPU."""
        p_c = pts.detach().to(device=self.device, dtype=torch.float32).contiguous()
        n = p_c.shape[0]
        md = self._resolve_max_dist(max_dist)
        sd = torch.empty(n, device=self.device, dtype=torch.float32)
        cp = torch.empty((n, 3), device=self.device, dtype=torch.float32)
        nrm = torch.empty((n, 3), device=self.device, dtype=torch.float32)
        wp.launch(
            _bvh_sdf_kernel,
            dim=n,
            inputs=[
                self.mesh.id,
                wp.from_torch(p_c, dtype=wp.vec3),
                md,
                wp.from_torch(sd, dtype=wp.float32),
                wp.from_torch(cp, dtype=wp.vec3),
                wp.from_torch(nrm, dtype=wp.vec3),
            ],
            device=self.device,
        )
        return sd, cp, nrm

    def query_unsigned(
        self, pts: torch.Tensor, max_dist: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_c = pts.detach().to(device=self.device, dtype=torch.float32).contiguous()
        n = p_c.shape[0]
        md = self._resolve_max_dist(max_dist)
        d = torch.empty(n, device=self.device, dtype=torch.float32)
        cp = torch.empty((n, 3), device=self.device, dtype=torch.float32)
        fn = torch.empty((n, 3), device=self.device, dtype=torch.float32)
        wp.launch(
            _bvh_unsigned_kernel,
            dim=n,
            inputs=[
                self.mesh.id,
                wp.from_torch(p_c, dtype=wp.vec3),
                md,
                wp.from_torch(d, dtype=wp.float32),
                wp.from_torch(cp, dtype=wp.vec3),
                wp.from_torch(fn, dtype=wp.vec3),
            ],
            device=self.device,
        )
        return d, cp, fn

    def raycast(
        self, ro: torch.Tensor, rd: torch.Tensor, max_t: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ro_c = ro.detach().to(device=self.device, dtype=torch.float32).contiguous()
        rd_c = rd.detach().to(device=self.device, dtype=torch.float32).contiguous()
        n = ro_c.shape[0]
        mt = float(max_t) if max_t is not None else max(6.0 * self.diag, 1e-2)
        t = torch.empty(n, device=self.device, dtype=torch.float32)
        face = torch.empty(n, device=self.device, dtype=torch.int32)
        nrm = torch.empty((n, 3), device=self.device, dtype=torch.float32)
        wp.launch(
            _raycast_kernel,
            dim=n,
            inputs=[
                self.mesh.id,
                wp.from_torch(ro_c, dtype=wp.vec3),
                wp.from_torch(rd_c, dtype=wp.vec3),
                mt,
                wp.from_torch(t, dtype=wp.float32),
                wp.from_torch(face, dtype=wp.int32),
                wp.from_torch(nrm, dtype=wp.vec3),
            ],
            device=self.device,
        )
        return t, face, nrm


class _WarpSDFFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pts: torch.Tensor, bvh: WarpMeshBVH, max_dist: float | None):
        sd, _, nrm = bvh.query_sdf(pts, max_dist=max_dist)
        ctx.save_for_backward(nrm)
        return sd

    @staticmethod
    def backward(ctx, grad_sd: torch.Tensor):
        (nrm,) = ctx.saved_tensors
        return grad_sd.unsqueeze(-1) * nrm, None, None


def warp_sdf(pts: torch.Tensor, bvh: WarpMeshBVH, max_dist: float | None = None) -> torch.Tensor:
    """Differentiable GPU signed distance with exact outward normal gradient."""
    return _WarpSDFFunc.apply(pts, bvh, max_dist)
