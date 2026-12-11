"""SAM-free dense visual calibration and 3D part alignment (ONNX + ModernGL + NumPy)."""

from __future__ import annotations

import glob
import hashlib
import io
import os
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt

from rigfit.core.bvh import Surface
from rigfit.core.topology import components, unit
from rigfit.core.transforms import apply
from rigfit.core.types import Mesh, View, VisionResult
from rigfit.ports.registry import PluginUnavailable

from ._placement_geometry import _cavity, _region, affine, upper_axial_cap

__all__ = [
    "DenseFeatureVision",
    "DenseSceneState",
    "OnnxDinoExtractor",
    "OrthoRenderer",
    "align_part_dense",
    "get_dense_scene",
]

_CARDINAL = ("front", "back", "left", "right")
_SCENE_CACHE: OrderedDict[str, DenseSceneState] = OrderedDict()
_MAX_CACHED_SCENES = 4
_CUDA_DLLS_INITIALIZED = False


def _cube_rotations_24() -> tuple[np.ndarray, ...]:
    rots = []
    eye = np.eye(3)
    for i in range(3):
        for si in (-1.0, 1.0):
            for j in range(3):
                if j == i:
                    continue
                for sj in (-1.0, 1.0):
                    r0 = si * eye[i]
                    r1 = sj * eye[j]
                    r2 = np.cross(r0, r1)
                    rot = np.stack((r0, r1, r2), axis=0)
                    if np.linalg.det(rot) > 0.5:
                        rots.append(rot)
    return tuple(rots)


_CUBE_ROTS = _cube_rotations_24()


def _init_cuda_dll_paths() -> None:
    global _CUDA_DLLS_INITIALIZED
    if _CUDA_DLLS_INITIALIZED or os.name != "nt":
        _CUDA_DLLS_INITIALIZED = True
        return
    _CUDA_DLLS_INITIALIZED = True
    candidates: list[str] = []
    # Check active site-packages first, then optional user pyenv CUDA DLLs if present.
    import sys

    for base in set(sys.path):
        if base and os.path.isdir(base):
            candidates.extend(glob.glob(os.path.join(base, "nvidia", "*", "bin")))
    pyenv_root = Path.home() / ".pyenv" / "pyenv-win" / "versions"
    if pyenv_root.is_dir():
        candidates.extend(
            glob.glob(str(pyenv_root / "*" / "Lib" / "site-packages" / "nvidia" / "*" / "bin"))
        )
        candidates.extend(
            glob.glob(str(pyenv_root / "*" / "Lib" / "site-packages" / "torch" / "lib"))
        )
    seen = set()
    for d in candidates:
        norm = os.path.normcase(os.path.abspath(d))
        if norm in seen or not os.path.isdir(d):
            continue
        seen.add(norm)
        try:
            os.add_dll_directory(d)
        except OSError:
            pass
        if d not in os.environ.get("PATH", ""):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


def _default_dino_model_path() -> Path:
    env = os.environ.get("RIGFIT_DINO_ONNX")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "rigfit" / "models" / "dinov2_vitb14_518.onnx"


def _make_view_axes(up: np.ndarray, fwd: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    up_u = unit(np.asarray(up, dtype=float))
    fwd_u = unit(np.asarray(fwd, dtype=float) - up_u * float(np.dot(fwd, up_u)))
    side = unit(np.cross(fwd_u, up_u))
    axes = {}
    for vn, ray in (("front", -fwd_u), ("back", fwd_u), ("left", side), ("right", -side)):
        right = unit(np.cross(ray, up_u))
        axes[vn] = (right, up_u, ray)
    return axes


def _char_basis(up: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    up_u = unit(np.asarray(up, dtype=float))
    fwd_u = unit(np.asarray(fwd, dtype=float) - up_u * float(np.dot(fwd, up_u)))
    right_char = unit(np.cross(-fwd_u, up_u))
    basis = np.stack((right_char, -fwd_u, up_u), axis=0)
    if np.linalg.det(basis) < 0:
        basis[1] = -basis[1]
    return basis


def _extract_foreground(image: np.ndarray, tol: float = 16.0) -> np.ndarray:
    im = np.asarray(image, dtype=np.uint8)
    if im.ndim == 3 and im.shape[2] == 4 and im[..., 3].min() < 128:
        return binary_fill_holes(im[..., 3] >= 128)
    rgb = im[..., :3].astype(np.float32)
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
    bg = np.median(border, axis=0)
    noise = np.linalg.norm(border - bg[None, :], axis=1)
    thresh = max(tol, float(4.0 * np.median(noise)))
    dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)
    fg = binary_fill_holes(dist > thresh)
    if not fg.any():
        fg = binary_fill_holes(dist > max(4.0, float(2.5 * np.median(noise))))
    return fg


def _rgb_to_ycc(rgb_01: np.ndarray) -> np.ndarray:
    """Chroma-emphasized YCbCr from float32 RGB in [0, 1] of shape (..., 3)."""
    r, g, b = rgb_01[..., 0], rgb_01[..., 1], rgb_01[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack((0.45 * y, 1.35 * cb, 1.35 * cr), axis=-1).astype(np.float32)


def _crop_square_fg(img_rgb: np.ndarray, fg: np.ndarray, pad_frac: float = 0.06):
    ys, xs = np.where(fg)
    h, w = fg.shape
    if not len(ys):
        side = max(h, w)
        return (
            np.asarray(Image.fromarray(img_rgb).resize((side, side), Image.Resampling.BILINEAR)),
            np.ones((side, side), dtype=bool),
            (0, 0, side),
        )
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    side = max(4, int(round(max(y1 - y0 + 1, x1 - x0 + 1) * (1.0 + 2.0 * pad_frac))))
    cy, cx = 0.5 * (y0 + y1), 0.5 * (x0 + x1)
    sy0, sx0 = int(round(cy - side * 0.5)), int(round(cx - side * 0.5))
    bg = np.median(img_rgb[0], axis=0).astype(np.uint8)
    canvas = np.broadcast_to(bg, (side, side, 3)).copy()
    mask_c = np.zeros((side, side), dtype=bool)
    iy0, iy1 = max(0, sy0), min(h, sy0 + side)
    ix0, ix1 = max(0, sx0), min(w, sx0 + side)
    if iy1 > iy0 and ix1 > ix0:
        cy0, cx0 = iy0 - sy0, ix0 - sx0
        canvas[cy0 : cy0 + (iy1 - iy0), cx0 : cx0 + (ix1 - ix0)] = img_rgb[iy0:iy1, ix0:ix1]
        mask_c[cy0 : cy0 + (iy1 - iy0), cx0 : cx0 + (ix1 - ix0)] = fg[iy0:iy1, ix0:ix1]
    return canvas, mask_c, (sx0, sy0, side)


def _mesh_base_color_rgb(mesh: Mesh) -> np.ndarray:
    if mesh.materials:
        mat = mesh.materials[0]
        pbr = mat.definition.get("pbrMetallicRoughness", {})
        bc = pbr.get("baseColorTexture")
        if bc is not None and mat.textures:
            idx = int(bc.get("index", 0))
            if 0 <= idx < len(mat.textures):
                im = Image.open(io.BytesIO(mat.textures[idx].data)).convert("RGB")
                if max(im.size) > 512:
                    im = im.resize((512, 512), Image.Resampling.BILINEAR)
                return np.asarray(im, dtype=np.uint8)
        factor = pbr.get("baseColorFactor")
        if factor is not None and len(factor) >= 3:
            rgb = np.clip(np.asarray(factor[:3], dtype=float) * 255.0, 0, 255).astype(np.uint8)
            return np.broadcast_to(rgb, (16, 16, 3)).copy()
    return np.full((16, 16, 3), 180, dtype=np.uint8)


def _resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    return (
        np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (size, size), Image.Resampling.NEAREST
            )
        )
        > 127
    )


def _grid_sample_2d(
    grid_hwc: np.ndarray,
    uv_ndc: np.ndarray,
    *,
    mode: str = "bilinear",
    padding: str = "border",
    need_grad: bool = False,
):
    """Pure-NumPy grid_sample matching PyTorch align_corners=False on [H, W, C] maps."""
    h, w = grid_hwc.shape[:2]
    squeeze = grid_hwc.ndim == 2
    arr = grid_hwc[..., None] if squeeze else grid_hwc
    gx = (uv_ndc[:, 0] + 1.0) * 0.5 * w - 0.5
    gy = (uv_ndc[:, 1] + 1.0) * 0.5 * h - 0.5

    if mode == "nearest":
        ix = np.rint(gx).astype(np.int64)
        iy = np.rint(gy).astype(np.int64)
        if padding == "border":
            ix = np.clip(ix, 0, w - 1)
            iy = np.clip(iy, 0, h - 1)
            val = arr[iy, ix]
        else:
            valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            val = np.zeros((len(uv_ndc), arr.shape[2]), dtype=arr.dtype)
            val[valid] = arr[iy[valid], ix[valid]]
        val = val[:, 0] if squeeze else val
        if need_grad:
            return val, np.zeros_like(val), np.zeros_like(val)
        return val

    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    wx = (gx - x0).astype(np.float32)
    wy = (gy - y0).astype(np.float32)
    x1 = x0 + 1
    y1 = y0 + 1

    def fetch(iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
        if padding == "border":
            return arr[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
        valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        out = np.zeros((len(ix), arr.shape[2]), dtype=arr.dtype)
        out[valid] = arr[iy[valid], ix[valid]]
        return out

    v00 = fetch(y0, x0)
    v01 = fetch(y0, x1)
    v10 = fetch(y1, x0)
    v11 = fetch(y1, x1)
    wx_ = wx[:, None]
    wy_ = wy[:, None]
    val = (1.0 - wy_) * ((1.0 - wx_) * v00 + wx_ * v01) + wy_ * ((1.0 - wx_) * v10 + wx_ * v11)
    if not need_grad:
        return val[:, 0] if squeeze else val
    # Chain rule d/d(ndc_x) = (w / 2) * d/d(gx)
    df_dx = ((1.0 - wy_) * (v01 - v00) + wy_ * (v11 - v10)) * (0.5 * w)
    df_dy = ((1.0 - wx_) * (v10 - v00) + wx_ * (v11 - v01)) * (0.5 * h)
    if padding == "border":
        inside_x = (gx >= 0.0) & (gx <= w - 1.0)
        inside_y = (gy >= 0.0) & (gy <= h - 1.0)
        df_dx = np.where(inside_x[:, None], df_dx, 0.0)
        df_dy = np.where(inside_y[:, None], df_dy, 0.0)
    if squeeze:
        return val[:, 0], df_dx[:, 0], df_dy[:, 0]
    return val, df_dx, df_dy


class OnnxDinoExtractor:
    """Apache-2.0 DINOv2 ViT-B/14 dense feature extractor running via MIT onnxruntime."""

    def __init__(self, model_path: str | Path | None = None, *, providers: list[str] | None = None):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise PluginUnavailable("dense vision requires rigfit[vision] (onnxruntime)") from exc
        _init_cuda_dll_paths()
        path = Path(model_path) if model_path is not None else _default_dino_model_path()
        if not path.exists():
            raise PluginUnavailable(
                f"dense vision ONNX model not found at {path}; set RIGFIT_DINO_ONNX or export dinov2_vitb14_518.onnx"
            )
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        avail = set(ort.get_available_providers())
        if providers is None:
            want = [
                p
                for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                if p in avail
            ]
        else:
            want = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=want)
        self.input_name = self.session.get_inputs()[0].name
        in_shape = self.session.get_inputs()[0].shape
        self.img_size = int(in_shape[2]) if len(in_shape) >= 3 and isinstance(in_shape[2], int) else 518
        self.grid = self.img_size // 14
        self.providers = list(self.session.get_providers())

    def extract(self, imgs_rgb: list[np.ndarray]) -> np.ndarray:
        """Return L2-normalized dense patch features [B, C, G, G] float32."""
        if not imgs_rgb:
            return np.zeros((0, 768, self.grid, self.grid), dtype=np.float32)
        resized = [
            np.asarray(
                Image.fromarray(np.asarray(im, dtype=np.uint8)[..., :3]).resize(
                    (self.img_size, self.img_size), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            for im in imgs_rgb
        ]
        batch = np.ascontiguousarray(
            np.stack(resized, axis=0).transpose(0, 3, 1, 2) * np.float32(1.0 / 255.0)
        )
        out = self.session.run(None, {self.input_name: batch})[0].astype(np.float32, copy=False)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-8)


class OrthoRenderer:
    """Hardware-accelerated ModernGL orthographic textured + XYZ + normal renderer."""

    _VERT = """
    #version 330
    in vec3 in_pos;
    in vec3 in_nrm;
    in vec2 in_uv;
    uniform vec3 u_center;
    uniform vec3 u_right;
    uniform vec3 u_up;
    uniform vec3 u_ray;
    uniform float u_half_w;
    uniform float u_half_h;
    uniform float u_half_d;
    out vec3 v_pos;
    out vec3 v_nrm;
    out vec2 v_uv;
    void main() {
        vec3 d = in_pos - u_center;
        float x = dot(d, u_right) / u_half_w;
        float y = dot(d, u_up) / u_half_h;
        float z = dot(d, u_ray) / u_half_d;
        gl_Position = vec4(x, y, z, 1.0);
        v_pos = in_pos;
        v_nrm = in_nrm;
        v_uv = in_uv;
    }
    """

    _FRAG = """
    #version 330
    uniform sampler2D u_tex;
    uniform vec3 u_ray;
    uniform vec3 u_up;
    in vec3 v_pos;
    in vec3 v_nrm;
    in vec2 v_uv;
    layout(location = 0) out vec4 out_rgb;
    layout(location = 1) out vec4 out_xyz;
    layout(location = 2) out vec4 out_nrm;
    void main() {
        vec3 n = normalize(v_nrm);
        if (dot(n, -u_ray) < 0.0) n = -n;
        vec3 albedo = texture(u_tex, v_uv).rgb;
        vec3 l1 = normalize(-u_ray * 0.85 + u_up * 0.52);
        vec3 l2 = normalize(-u_ray * 0.60 - u_up * 0.30);
        float diff = 0.42 + 0.48 * max(dot(n, l1), 0.0) + 0.14 * max(dot(n, l2), 0.0);
        out_rgb = vec4(clamp(albedo * diff, 0.0, 1.0), 1.0);
        out_xyz = vec4(v_pos, 1.0);
        out_nrm = vec4(n, 1.0);
    }
    """

    def __init__(self, size: int = 512):
        self.size = int(size)
        self._gl = False
        try:
            import moderngl

            self._mgl = moderngl
            self.ctx = moderngl.create_standalone_context()
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.prog = self.ctx.program(vertex_shader=self._VERT, fragment_shader=self._FRAG)
            self.t_rgb = self.ctx.texture((self.size, self.size), 4, dtype="f4")
            self.t_xyz = self.ctx.texture((self.size, self.size), 4, dtype="f4")
            self.t_nrm = self.ctx.texture((self.size, self.size), 4, dtype="f4")
            self.depth = self.ctx.depth_renderbuffer((self.size, self.size))
            self.fbo = self.ctx.framebuffer(
                color_attachments=[self.t_rgb, self.t_xyz, self.t_nrm],
                depth_attachment=self.depth,
            )
            self._zeros = np.zeros((self.size, self.size, 4), dtype=np.float32).tobytes()
            self._gl = True
        except Exception:
            self._gl = False

    def upload_mesh(self, mesh: Mesh) -> dict[str, Any]:
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        tex_rgb = _mesh_base_color_rgb(mesh)
        if not self._gl:
            return {
                "mesh": mesh,
                "verts": verts,
                "faces": faces,
                "color": tex_rgb.mean(axis=(0, 1)).astype(np.float32) / 255.0,
                "bounds": (verts.min(0), verts.max(0)),
            }
        nrm = mesh.attributes.get("NORMAL")
        if nrm is None or len(nrm) != len(verts):
            v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            vn = np.zeros_like(verts)
            for k in range(3):
                np.add.at(vn, faces[:, k], fn)
            ln = np.linalg.norm(vn, axis=1, keepdims=True)
            nrm = vn / np.where(ln > 1e-8, ln, 1.0)
        nrm = np.asarray(nrm, dtype=np.float32)
        uv = mesh.attributes.get("TEXCOORD_0")
        if uv is None or len(uv) != len(verts):
            uv = np.zeros((len(verts), 2), dtype=np.float32)
        uv = np.asarray(uv, dtype=np.float32)
        vdata = np.hstack((verts, nrm, uv)).astype(np.float32)
        vbo = self.ctx.buffer(vdata.tobytes())
        ibo = self.ctx.buffer(faces.astype(np.uint32).tobytes())
        vao = self.ctx.vertex_array(
            self.prog, [(vbo, "3f 3f 2f", "in_pos", "in_nrm", "in_uv")], ibo
        )
        tex = self.ctx.texture((tex_rgb.shape[1], tex_rgb.shape[0]), 3, tex_rgb.tobytes())
        tex.build_mipmaps()
        tex.filter = (self._mgl.LINEAR_MIPMAP_LINEAR, self._mgl.LINEAR)
        return {
            "vao": vao,
            "vbo": vbo,
            "ibo": ibo,
            "tex": tex,
            "bounds": (verts.min(0), verts.max(0)),
        }

    def release_mesh(self, handle: dict[str, Any]) -> None:
        if self._gl and "vao" in handle:
            for k in ("vao", "vbo", "ibo", "tex"):
                handle[k].release()

    def _render_cpu(self, handles, view_axes_triple, center, half_w, half_h, bg_gray):
        right, up, ray = view_axes_triple
        s = self.size
        rgb = np.full((s, s, 3), int(round(bg_gray * 255)), dtype=np.uint8)
        alpha = np.zeros((s, s), dtype=bool)
        xyz = np.zeros((s, s, 3), dtype=np.float32)
        nrm = np.zeros((s, s, 3), dtype=np.float32)
        zbuf = np.full((s, s), np.inf, dtype=np.float32)
        yy, xx = np.indices((s, s))
        u_grid = ((xx + 0.5) / s * 2.0 - 1.0) * half_w
        v_grid = (1.0 - (yy + 0.5) / s * 2.0) * half_h
        origins = (
            center[None, None, :]
            + u_grid[..., None] * right[None, None, :]
            + v_grid[..., None] * up[None, None, :]
            - (4.0 * max(half_w, half_h) + 1.0) * ray[None, None, :]
        ).reshape(-1, 3)
        for h in handles:
            surf = Surface.cached(h["mesh"])
            dists = surf.rays(origins, ray).reshape(s, s)
            hit = np.isfinite(dists) & (dists < zbuf)
            if not hit.any():
                continue
            pts = origins.reshape(s, s, 3)[hit] + dists[hit, None] * ray[None, :]
            cl = surf.closest(pts)
            n = cl.normals
            flip = (n @ (-ray)) < 0
            n = np.where(flip[:, None], -n, n)
            l1 = unit(-ray * 0.85 + up * 0.52)
            diff = np.clip(0.42 + 0.52 * np.maximum(n @ l1, 0.0), 0.0, 1.0)
            col = np.clip(h["color"][None, :] * diff[:, None] * 255.0, 0, 255).astype(np.uint8)
            rgb[hit] = col
            alpha[hit] = True
            xyz[hit] = pts.astype(np.float32)
            nrm[hit] = n.astype(np.float32)
            zbuf[hit] = dists[hit]
        return rgb, alpha, xyz, nrm

    def render_ortho(
        self,
        handles: list[dict[str, Any]],
        view_axes_triple: tuple[np.ndarray, np.ndarray, np.ndarray],
        center: np.ndarray,
        half_w: float,
        half_h: float,
        half_d: float,
        bg_gray: float = 0.5,
    ):
        if not self._gl:
            return self._render_cpu(handles, view_axes_triple, center, half_w, half_h, bg_gray)
        right, up, ray = view_axes_triple
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.size, self.size)
        self.fbo.clear(bg_gray, bg_gray, bg_gray, 0.0)
        self.t_xyz.write(self._zeros)
        self.t_nrm.write(self._zeros)
        self.prog["u_center"].value = tuple(map(float, center))
        self.prog["u_right"].value = tuple(map(float, right))
        self.prog["u_up"].value = tuple(map(float, up))
        self.prog["u_ray"].value = tuple(map(float, ray))
        self.prog["u_half_w"].value = float(half_w)
        self.prog["u_half_h"].value = float(half_h)
        self.prog["u_half_d"].value = float(half_d)
        for h in handles:
            h["tex"].use(0)
            self.prog["u_tex"].value = 0
            h["vao"].render()
        rgb = np.frombuffer(self.t_rgb.read(), dtype=np.float32).reshape(self.size, self.size, 4)[::-1].copy()
        xyz = np.frombuffer(self.t_xyz.read(), dtype=np.float32).reshape(self.size, self.size, 4)[::-1].copy()
        nrm = np.frombuffer(self.t_nrm.read(), dtype=np.float32).reshape(self.size, self.size, 4)[::-1].copy()
        alpha = rgb[:, :, 3] > 0.5
        rgb_u8 = np.clip(rgb[:, :, :3] * 255.0, 0, 255).astype(np.uint8)
        rgb_u8[~alpha] = int(round(bg_gray * 255))
        return rgb_u8, alpha, xyz[:, :, :3], nrm[:, :, :3]

    def render_calibrated(
        self,
        handles: list[dict[str, Any]],
        view_axes_triple: tuple[np.ndarray, np.ndarray, np.ndarray],
        proj: np.ndarray,
        img_w: int,
        img_h: int,
    ):
        right, up, ray = view_axes_triple
        scale = float(np.linalg.norm(proj[0, :3]))
        off = proj[:, 3]
        cx_w = (img_w * 0.5 - off[0]) / scale
        cz_w = -(img_h * 0.5 - off[1]) / scale
        bmin = np.min([h["bounds"][0] for h in handles], axis=0)
        bmax = np.max([h["bounds"][1] for h in handles], axis=0)
        cmid = 0.5 * (bmin + bmax)
        center = cx_w * right + cz_w * up + float(cmid @ ray) * ray
        half_w = (img_w * 0.5) / scale
        half_h = (img_h * 0.5) / scale
        half_d = float(np.linalg.norm(bmax - bmin)) + 1.0
        return self.render_ortho(handles, view_axes_triple, center, half_w, half_h, half_d)


def _mutual_nn_matches(
    f_src: np.ndarray,
    mask_src: np.ndarray,
    f_dst: np.ndarray,
    mask_dst: np.ndarray,
    min_cos: float = 0.38,
):
    g = f_src.shape[1]
    ms = _resize_mask(mask_src, g)
    md = _resize_mask(mask_dst, g)
    si = np.flatnonzero(ms.ravel())
    di = np.flatnonzero(md.ravel())
    if len(si) < 4 or len(di) < 4:
        return np.empty((0, 2), dtype=int), np.empty((0, 2), dtype=int), np.empty(0, dtype=np.float32)
    fs = f_src.reshape(f_src.shape[0], -1)[:, si].T
    fd = f_dst.reshape(f_dst.shape[0], -1)[:, di].T
    sim = fs @ fd.T
    best_d = sim.argmax(axis=1)
    best_s = sim.argmax(axis=0)
    ar = np.arange(len(si))
    mutual = (best_s[best_d] == ar) & (sim[ar, best_d] >= min_cos)
    mi = np.flatnonzero(mutual)
    if not len(mi):
        return np.empty((0, 2), dtype=int), np.empty((0, 2), dtype=int), np.empty(0, dtype=np.float32)
    scores = sim[mi, best_d[mi]]
    s_idx = si[mi]
    d_idx = di[best_d[mi]]
    return np.column_stack((s_idx // g, s_idx % g)), np.column_stack((d_idx // g, d_idx % g)), scores


def _concept_to_part_matches(
    f_src: np.ndarray,
    alpha_src: np.ndarray,
    f_dst: np.ndarray,
    alpha_dst: np.ndarray,
    min_cos: float = 0.36,
    top_k_oneway: int = 45,
):
    _, g_s, _ = f_src.shape
    _, g_d, _ = f_dst.shape
    m_s = _resize_mask(alpha_src, g_s)
    m_d = _resize_mask(alpha_dst, g_d)
    s_rc = np.argwhere(m_s)
    d_rc = np.argwhere(m_d)
    if len(s_rc) < 4 or len(d_rc) < 4:
        return np.zeros((0, 2), dtype=int), np.zeros((0, 2), dtype=int), np.zeros(0, dtype=np.float64)
    fs = f_src[:, m_s].T
    fd = f_dst[:, m_d].T
    sim = fs @ fd.T

    s2d_idx = sim.argmax(axis=1)
    s2d_val = sim[np.arange(len(s_rc)), s2d_idx]
    d2s_idx = sim.argmax(axis=0)
    d2s_val = sim[d2s_idx, np.arange(len(d_rc))]

    mutual = (d2s_idx[s2d_idx] == np.arange(len(s_rc))) & (s2d_val >= min_cos)
    pairs: dict[tuple[int, int], float] = {}
    for a, b, c in zip(np.flatnonzero(mutual), s2d_idx[mutual], s2d_val[mutual]):
        pairs[(int(a), int(b))] = float(c)

    good_d = np.flatnonzero(d2s_val >= max(min_cos + 0.04, 0.46))
    if len(good_d):
        vals = d2s_val[good_d]
        if len(good_d) > top_k_oneway:
            top = np.argpartition(vals, -top_k_oneway)[-top_k_oneway:]
            good_d = good_d[top]
            vals = vals[top]
        for a, b, c in zip(d2s_idx[good_d], good_d, vals):
            key = (int(a), int(b))
            if key not in pairs or float(c) > pairs[key]:
                pairs[key] = float(c)

    if not pairs:
        return np.zeros((0, 2), dtype=int), np.zeros((0, 2), dtype=int), np.zeros(0, dtype=np.float64)
    si_arr = np.fromiter((k[0] for k in pairs), dtype=np.int64, count=len(pairs))
    di_arr = np.fromiter((k[1] for k in pairs), dtype=np.int64, count=len(pairs))
    sc_arr = np.fromiter(pairs.values(), dtype=np.float64, count=len(pairs))
    return s_rc[si_arr], d_rc[di_arr], sc_arr


def _solve_v0_calibration(
    view_matches: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    view_axes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    fgs: dict[str, np.ndarray],
    body_verts: np.ndarray,
    concept_h: int,
    body_extent: float,
):
    """Joint multi-view RANSAC + IRLS solving ONE shared isotropic scale s (px/m)."""
    cand_scales = []
    rng = np.random.default_rng(42)
    for _, (w2d, u2d, _) in view_matches.items():
        n = len(w2d)
        if n < 2:
            continue
        k = min(600, n * (n - 1) // 2)
        i1 = rng.integers(0, n, size=k)
        i2 = rng.integers(0, n, size=k)
        dw = np.linalg.norm(w2d[i1] - w2d[i2], axis=1)
        du = np.linalg.norm(u2d[i1] - u2d[i2], axis=1)
        ok = (dw > 0.20 * body_extent) & (du > 10.0)
        if ok.any():
            cand_scales.append(du[ok] / dw[ok])

    # Compute clothed-bbox fallback scales in case a synthetic/abstract mesh has sparse DINO matches
    fallback_scales, fallback_offs = {}, {}
    for v, fg in fgs.items():
        right_v, up_v, _ = view_axes[v]
        rows = np.stack((right_v, -up_v))
        pixel = np.column_stack(np.where(fg))[:, ::-1]
        if len(pixel) < 2:
            continue
        world = body_verts @ rows.T
        ext = np.ptp(world, axis=0)
        if ext.any():
            sc_f = float(ext @ np.ptp(pixel, axis=0) / (ext @ ext))
            fallback_scales[v] = sc_f
            fallback_offs[v] = (
                pixel.max(0) + pixel.min(0) - sc_f * (world.max(0) + world.min(0))
            ) / 2.0

    if not cand_scales:
        s = float(np.median(list(fallback_scales.values()))) if fallback_scales else 1.0
        projections = {}
        stats = {}
        for v in view_matches:
            right_v, up_v, _ = view_axes[v]
            rows = np.stack((right_v, -up_v))
            off = fallback_offs.get(v, np.zeros(2))
            if v in fgs and fgs[v].any():
                pixel = np.column_stack(np.where(fgs[v]))[:, ::-1]
                world = body_verts @ rows.T
                off = (pixel.max(0) + pixel.min(0) - s * (world.max(0) + world.min(0))) / 2.0
            projections[v] = np.column_stack((s * rows, off))
            stats[v] = {"matches": len(view_matches[v][0]), "inliers": 0, "med_err_mm": None}
        return s, projections, stats

    scales = np.concatenate(cand_scales)
    lo, hi = np.quantile(scales, [0.05, 0.95])
    scales = scales[(scales >= lo) & (scales <= hi)]
    if not len(scales):
        scales = np.concatenate(cand_scales)
    grid = np.linspace(scales.min(), scales.max(), 240)
    cand = np.unique(np.concatenate((grid, scales[:400])))
    thresh = 0.025 * concept_h

    best_score = -1.0
    best_s = float(np.median(scales))
    best_offs: dict[str, np.ndarray] = {}
    for s in cand:
        total = 0.0
        offs = {}
        y_res_all = []
        for v, (w2d, u2d, sc) in view_matches.items():
            if not len(w2d):
                continue
            d = u2d - s * w2d
            off = np.median(d, axis=0)
            err = np.linalg.norm(d - off[None, :], axis=1)
            inl = err < thresh
            total += float(np.sum(sc[inl] * (1.0 - (err[inl] / thresh) ** 2)))
            offs[v] = off
            if inl.any():
                y_res_all.append(float(off[1]))
        if len(y_res_all) >= 2 and float(np.std(y_res_all)) > 0.03 * concept_h:
            total *= 0.85
        if total > best_score:
            best_score = total
            best_s = float(s)
            best_offs = offs

    s = best_s
    offs = dict(best_offs)
    for _ in range(8):
        num_s, den_s = 0.0, 0.0
        for v, (w2d, u2d, sc) in view_matches.items():
            if not len(w2d) or v not in offs:
                continue
            err = np.linalg.norm(u2d - (s * w2d + offs[v][None, :]), axis=1)
            inl = err < thresh * 1.15
            if int(inl.sum()) < 2:
                continue
            wt = sc[inl] / np.maximum(err[inl], thresh * 0.25)
            wm = np.average(w2d[inl], axis=0, weights=wt)
            um = np.average(u2d[inl], axis=0, weights=wt)
            offs[v] = um - s * wm
            dw = w2d[inl] - wm
            du = u2d[inl] - um
            num_s += float(np.sum(wt[:, None] * dw * du))
            den_s += float(np.sum(wt[:, None] * dw * dw))
        if den_s > 1e-8:
            s = num_s / den_s

    stats, projections = {}, {}
    for v, (w2d, u2d, sc) in view_matches.items():
        right_v, up_v, _ = view_axes[v]
        rows = np.stack((right_v, -up_v))
        if len(w2d) and v in offs:
            d = u2d - s * w2d
            err = np.linalg.norm(d - offs[v][None, :], axis=1)
            inl = err < thresh * 1.15
            if inl.any():
                offs[v] = np.average(d[inl], axis=0, weights=sc[inl])
                err = np.linalg.norm(d - offs[v][None, :], axis=1)
                inl = err < thresh * 1.15
            med_px = float(np.median(err[inl])) if inl.any() else float("nan")
            stats[v] = {
                "matches": int(len(w2d)),
                "inliers": int(inl.sum()),
                "med_err_px": round(med_px, 1) if np.isfinite(med_px) else None,
                "med_err_mm": round(med_px / s * 1000.0, 1) if np.isfinite(med_px) else None,
            }
        else:
            if v in fgs and fgs[v].any():
                pixel = np.column_stack(np.where(fgs[v]))[:, ::-1]
                world = body_verts @ rows.T
                offs[v] = (pixel.max(0) + pixel.min(0) - s * (world.max(0) + world.min(0))) / 2.0
            else:
                offs[v] = np.zeros(2)
            stats[v] = {"matches": 0, "inliers": 0, "med_err_px": None, "med_err_mm": None}
        projections[v] = np.column_stack((s * rows, offs[v]))
    return s, projections, stats


def _propose_sim3_hypotheses(
    ax_p: list[np.ndarray],
    ax_w: list[np.ndarray],
    ax_wt: list[np.ndarray],
    min_s: float,
    max_s: float,
    thresh_m: float,
    fallback_center: np.ndarray,
    max_hyps: int = 3,
):
    rng = np.random.default_rng(42)
    cand_scales = list(np.geomspace(min_s, max_s, 18))
    for k in range(3):
        p, w, wt = ax_p[k], ax_w[k], ax_wt[k]
        n = len(p)
        if n < 2:
            continue
        n_pairs = min(140, n * (n - 1) // 2)
        i1 = rng.integers(0, n, size=n_pairs)
        i2 = rng.integers(0, n, size=n_pairs)
        dp = p[i2] - p[i1]
        ok = np.abs(dp) > 0.10
        if ok.any():
            ss = (w[i2[ok]] - w[i1[ok]]) / dp[ok]
            valid = ss[(ss >= min_s) & (ss <= max_s)]
            cand_scales.extend(valid.tolist())

    cand_scales = np.sort(np.asarray(cand_scales, dtype=np.float64))
    uniq_s = []
    for s in cand_scales:
        if not uniq_s or s / uniq_s[-1] > 1.055:
            uniq_s.append(float(s))

    sigma = thresh_m * 0.85
    scored = []
    for s in uniq_s:
        trans = fallback_center.copy()
        tot_wt = 0.0
        for k in range(3):
            p, w, wt = ax_p[k], ax_w[k], ax_wt[k]
            if not len(p):
                continue
            r = w - s * p
            diff = r[:, None] - r[None, :]
            kern = np.exp(-0.5 * (diff / sigma) ** 2) * wt[None, :]
            scores_m = kern.sum(axis=1)
            best_m = int(np.argmax(scores_m))
            t0 = float(r[best_m])
            inl = np.abs(r - t0) < thresh_m * 1.4
            if int(inl.sum()) >= 2:
                w_in = wt[inl]
                trans[k] = float((w_in * r[inl]).sum() / (w_in.sum() + 1e-12))
            else:
                trans[k] = t0
            tot_wt += float(scores_m[best_m])
        scored.append((tot_wt, s, trans))

    scored.sort(key=lambda x: -x[0])
    chosen = []
    for wt_s, s, trans in scored:
        dup = any(
            abs(np.log(s / s2)) < 0.16 and np.linalg.norm(trans - t2) < thresh_m * 2.0
            for _, s2, t2 in chosen
        )
        if not dup:
            chosen.append((wt_s, s, trans))
            if len(chosen) >= max_hyps:
                break
    return chosen


@dataclass
class DenseSceneState:
    scene_id: str
    body_key: str
    body_extent: float
    body_center: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    char_B: np.ndarray
    view_axes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    view_names: tuple[str, ...]
    img_w: int
    img_h: int
    render_size: int
    grid_size: int
    scale_v0: float
    projs_v0: dict[str, np.ndarray]
    v0_stats: dict[str, dict[str, Any]]
    fgs: dict[str, np.ndarray]
    crop_fgs: dict[str, np.ndarray]
    crop_boxes: dict[str, tuple[int, int, int]]
    f_concepts_hwc: dict[str, np.ndarray]
    f_concepts_chw: dict[str, np.ndarray]
    pca_basis: np.ndarray | None
    f_concepts_hwc_pca: dict[str, np.ndarray]
    ycc_concepts: dict[str, np.ndarray]
    sdf_out: dict[str, np.ndarray]
    base_cal_alpha: dict[str, np.ndarray]
    base_cal_depth: dict[str, np.ndarray]
    overhang_masks: dict[str, np.ndarray]
    wearable_masks: dict[str, np.ndarray]
    wear_crop_fgs: dict[str, np.ndarray]
    cur_wear_grid: dict[str, np.ndarray]
    cur_wear_map: dict[str, np.ndarray]
    proj_full: dict[str, np.ndarray]
    proj_crop: dict[str, np.ndarray]
    calibrated_views: dict[str, View]
    extractor: Any
    renderer: OrthoRenderer
    placed_handles: list[dict[str, Any]] = field(default_factory=list)
    part_views: dict[str, tuple[View, ...]] = field(default_factory=dict)

    def register_fitted(self, part_name: str, fitted_mesh: Mesh) -> None:
        """Progressive explain-away: render fitted lower layer and update unexplained masks."""
        del part_name
        handle = self.renderer.upload_mesh(fitted_mesh)
        self.placed_handles.append(handle)
        g = self.grid_size
        s_ren = self.render_size
        for v in self.view_names:
            rgb_cur, a_cur, _, _ = self.renderer.render_calibrated(
                self.placed_handles, self.view_axes[v], self.projs_v0[v], self.img_w, self.img_h
            )
            fg_s = _resize_mask(self.fgs[v], s_ren)
            overhang_cur = fg_s & ~binary_dilation(a_cur, iterations=2)
            ycc_cur = _rgb_to_ycc(rgb_cur.astype(np.float32) / 255.0)
            cdiff = np.linalg.norm(self.ycc_concepts[v] - ycc_cur, axis=-1)
            unexp = fg_s & (overhang_cur | (~a_cur) | (cdiff > 0.14))
            self.cur_wear_map[v] = unexp.astype(np.float32)
            sx0, sy0, cside = self.crop_boxes[v]
            u_full = Image.fromarray(unexp.astype(np.uint8) * 255).resize(
                (self.img_w, self.img_h), Image.Resampling.NEAREST
            )
            u_crop = (
                np.asarray(
                    u_full.crop((sx0, sy0, sx0 + cside, sy0 + cside)).resize(
                        (g, g), Image.Resampling.NEAREST
                    )
                )
                > 127
            )
            cf_g = _resize_mask(self.crop_fgs[v], g)
            ug = cf_g & u_crop
            self.cur_wear_grid[v] = ug if int(ug.sum()) >= 6 else self.wear_crop_fgs[v]

    def release(self) -> None:
        for h in self.placed_handles:
            self.renderer.release_mesh(h)
        self.placed_handles.clear()


def _put_dense_scene(state: DenseSceneState) -> None:
    if state.scene_id in _SCENE_CACHE:
        _SCENE_CACHE.move_to_end(state.scene_id)
        return
    while len(_SCENE_CACHE) >= _MAX_CACHED_SCENES:
        _, old = _SCENE_CACHE.popitem(last=False)
        old.release()
    _SCENE_CACHE[state.scene_id] = state


def get_dense_scene(scene_id: str) -> DenseSceneState | None:
    state = _SCENE_CACHE.get(scene_id)
    if state is not None:
        _SCENE_CACHE.move_to_end(scene_id)
    return state


def _body_fingerprint(body: Mesh) -> str:
    h = hashlib.sha256()
    v = body.vertices
    f = body.faces
    h.update(f"{len(v)}:{len(f)}".encode())
    step_v = max(1, len(v) // 128)
    step_f = max(1, len(f) // 128)
    h.update(np.asarray(v[::step_v], np.float32).tobytes())
    h.update(np.asarray(f[::step_f], np.int32).tobytes())
    return h.hexdigest()[:20]


def _scene_fingerprint(body: Mesh, views: tuple[View, ...], up: np.ndarray, fwd: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(_body_fingerprint(body).encode())
    h.update(np.asarray(up, np.float32).tobytes())
    h.update(np.asarray(fwd, np.float32).tobytes())
    for v in sorted(views, key=lambda x: x.name):
        if v.image is not None:
            h.update(v.name.encode())
            im = np.asarray(v.image, dtype=np.uint8)
            h.update(str(im.shape).encode())
            h.update(im[::16, ::16].tobytes())
    return h.hexdigest()[:24]


class DenseFeatureVision:
    """SAM-free dense vision provider (V0 calibration + progressive scene state)."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        extractor: Any = None,
        renderer: OrthoRenderer | None = None,
        render_size: int = 384,
    ):
        self._model_path = model_path
        self._extractor = extractor
        self._renderer = renderer
        self._render_size = int(render_size)
        self._last_scene_by_body: dict[str, str] = {}

    def _get_extractor(self):
        if self._extractor is None:
            self._extractor = OnnxDinoExtractor(self._model_path)
        return self._extractor

    def _get_renderer(self) -> OrthoRenderer:
        if self._renderer is None:
            self._renderer = OrthoRenderer(size=self._render_size)
        return self._renderer

    def _build_scene(self, ctx, views: tuple[View, ...]) -> DenseSceneState:
        body_key = _body_fingerprint(ctx.body)
        scene_id = _scene_fingerprint(ctx.body, views, ctx.up, ctx.forward)
        cached = get_dense_scene(scene_id)
        if cached is not None:
            self._last_scene_by_body[body_key] = scene_id
            return cached

        extractor = self._get_extractor()
        renderer = self._get_renderer()
        s_ren = renderer.size
        view_axes = _make_view_axes(ctx.up, ctx.forward)
        char_B = _char_basis(ctx.up, ctx.forward)
        body = ctx.body
        body_extent = float(body.extent)
        body_center = 0.5 * (body.vertices.min(0) + body.vertices.max(0))
        half_ext = 0.56 * float(np.ptp(body.vertices, axis=0).max())

        v_list = tuple(
            v for v in sorted(views, key=lambda x: _CARDINAL.index(x.name) if x.name in _CARDINAL else 9)
            if v.name in _CARDINAL and v.image is not None
        )
        view_names = tuple(v.name for v in v_list)
        concepts, fgs, crops, crop_fgs, crop_boxes = {}, {}, {}, {}, {}
        for v in v_list:
            im_rgb = np.asarray(v.image, dtype=np.uint8)[..., :3]
            fg = v.foreground if v.foreground is not None else _extract_foreground(v.image)
            c_im, c_fg, box = _crop_square_fg(im_rgb, fg, pad_frac=0.06)
            concepts[v.name] = im_rgb
            fgs[v.name] = fg
            crops[v.name] = c_im
            crop_fgs[v.name] = c_fg
            crop_boxes[v.name] = box
        img_h, img_w = concepts[view_names[0]].shape[:2]

        # 1. Batched concept DINO features + fast 64-D scene PCA basis for V2 grid_sample
        f_con_batch = extractor.extract([crops[v] for v in view_names])
        g = int(f_con_batch.shape[2])
        c_dim = int(f_con_batch.shape[1])
        f_concepts_chw = {v: f_con_batch[i] for i, v in enumerate(view_names)}
        f_concepts_hwc = {
            v: np.ascontiguousarray(f_con_batch[i].transpose(1, 2, 0)) for i, v in enumerate(view_names)
        }
        pca_basis: np.ndarray | None = None
        if c_dim > 64:
            fg_feats = []
            for v in view_names:
                cf_g = _resize_mask(crop_fgs[v], g)
                pts_f = f_concepts_hwc[v][cf_g] if cf_g.any() else f_concepts_hwc[v].reshape(-1, c_dim)
                fg_feats.append(pts_f)
            mat_f = np.concatenate(fg_feats, axis=0)
            if len(mat_f) > 1024:
                mat_f = mat_f[np.linspace(0, len(mat_f) - 1, 1024, dtype=int)]
            _, _, vt = np.linalg.svd(mat_f, full_matrices=False)
            k_pca = min(64, vt.shape[0])
            pca_basis = np.ascontiguousarray(vt[:k_pca].T.astype(np.float32))
            f_concepts_hwc_pca = {
                v: np.ascontiguousarray(f_concepts_hwc[v] @ pca_basis) for v in view_names
            }
        else:
            f_concepts_hwc_pca = f_concepts_hwc

        # 2. Render textured naked body from cardinal views + batched DINO
        body_h = renderer.upload_mesh(body)
        body_renders = {
            v: renderer.render_ortho(
                [body_h], view_axes[v], body_center, half_ext, half_ext, half_ext * 1.5
            )
            for v in view_names
        }
        f_body_batch = extractor.extract([body_renders[v][0] for v in view_names])
        f_body = {v: f_body_batch[i] for i, v in enumerate(view_names)}

        # 3. V0 mask-free calibration
        view_matches = {}
        for v in view_names:
            _, alpha_b, xyz_b, _ = body_renders[v]
            src_rc, dst_rc, sc = _mutual_nn_matches(f_body[v], alpha_b, f_concepts_chw[v], crop_fgs[v], min_cos=0.38)
            sx0, sy0, cside = crop_boxes[v]
            right_v, up_v, _ = view_axes[v]
            rows = np.stack((right_v, -up_v))
            w2d_list, u2d_list, sc_list = [], [], []
            for (sr, sc_c), (dr, dc), score in zip(src_rc, dst_rc, sc):
                py = int(np.clip((sr + 0.5) / g * s_ren, 0, s_ren - 1))
                px = int(np.clip((sc_c + 0.5) / g * s_ren, 0, s_ren - 1))
                if not alpha_b[py, px]:
                    continue
                w2d_list.append(rows @ xyz_b[py, px])
                u2d_list.append([sx0 + (dc + 0.5) / g * cside, sy0 + (dr + 0.5) / g * cside])
                sc_list.append(float(score))
            view_matches[v] = (
                np.asarray(w2d_list, dtype=np.float64).reshape(-1, 2),
                np.asarray(u2d_list, dtype=np.float64).reshape(-1, 2),
                np.asarray(sc_list, dtype=np.float64),
            )
        s_v0, projs_v0, v0_stats = _solve_v0_calibration(
            view_matches, view_axes, fgs, body.vertices, img_h, body_extent
        )

        # 4. Calibrated naked base renders, overhang & base-subtracted wearable maps
        base_cal_alpha, base_cal_depth, overhang_masks, wearable_masks = {}, {}, {}, {}
        ycc_concepts, sdf_out, proj_full, proj_crop = {}, {}, {}, {}
        base_cal_crops = []
        calibrated_views: dict[str, View] = {}
        for v_obj in v_list:
            v = v_obj.name
            rgb_cal, a_cal, xyz_cal, _ = renderer.render_calibrated(
                [body_h], view_axes[v], projs_v0[v], img_w, img_h
            )
            c_sm = np.asarray(
                Image.fromarray(concepts[v]).resize((s_ren, s_ren), Image.Resampling.BILINEAR)
            )
            fg_s = _resize_mask(fgs[v], s_ren)
            base_cal_alpha[v] = a_cal
            _, _, ray_v = view_axes[v]
            d_cal = np.full((s_ren, s_ren), 1e4, dtype=np.float32)
            d_cal[a_cal] = (xyz_cal[a_cal] @ ray_v).astype(np.float32)
            base_cal_depth[v] = d_cal
            overhang = fg_s & ~binary_dilation(a_cal, iterations=3)
            overhang_masks[v] = overhang

            ycc_c = _rgb_to_ycc(c_sm.astype(np.float32) / 255.0)
            ycc_b = _rgb_to_ycc(rgb_cal.astype(np.float32) / 255.0)
            ycc_concepts[v] = ycc_c
            col_diff = np.linalg.norm(ycc_c - ycc_b, axis=-1)
            wearable_masks[v] = fg_s & (overhang | (~a_cal) | (col_diff > 0.14))
            sdf_out[v] = (distance_transform_edt(~fg_s) / s_ren).astype(np.float32)

            p_mat = projs_v0[v].astype(np.float32)
            pf = p_mat.copy()
            pf[0] = (pf[0] / max(img_w - 1.0, 1.0)) * 2.0
            pf[0, 3] -= 1.0
            pf[1] = (pf[1] / max(img_h - 1.0, 1.0)) * 2.0
            pf[1, 3] -= 1.0
            proj_full[v] = pf

            sx0, sy0, cside = crop_boxes[v]
            pc = p_mat.copy()
            pc[0, 3] -= sx0
            pc[1, 3] -= sy0
            pc[0] = (pc[0] / max(cside - 1.0, 1.0)) * 2.0
            pc[0, 3] -= 1.0
            pc[1] = (pc[1] / max(cside - 1.0, 1.0)) * 2.0
            pc[1, 3] -= 1.0
            proj_crop[v] = pc

            bc_full = Image.fromarray(rgb_cal).resize((img_w, img_h), Image.Resampling.BILINEAR)
            base_cal_crops.append(np.asarray(bc_full.crop((sx0, sy0, sx0 + cside, sy0 + cside))))

            base_fg_full = (
                np.asarray(
                    Image.fromarray(a_cal.astype(np.uint8) * 255).resize(
                        (img_w, img_h), Image.Resampling.NEAREST
                    )
                )
                > 127
            )
            calibrated_views[v] = replace(
                v_obj,
                projection=projs_v0[v],
                direction=ray_v,
                foreground=fgs[v],
                base_foreground=base_fg_full,
                visible_only=True,
            )

        f_base_batch = extractor.extract(base_cal_crops)
        f_base_cal = {v: f_base_batch[i] for i, v in enumerate(view_names)}
        wear_crop_fgs: dict[str, np.ndarray] = {}
        cur_wear_map: dict[str, np.ndarray] = {}
        for v in view_names:
            sx0, sy0, cside = crop_boxes[v]
            dino_diff = 1.0 - np.sum(f_concepts_chw[v] * f_base_cal[v], axis=0)
            w_full = Image.fromarray(wearable_masks[v].astype(np.uint8) * 255).resize(
                (img_w, img_h), Image.Resampling.NEAREST
            )
            w_crop = (
                np.asarray(
                    w_full.crop((sx0, sy0, sx0 + cside, sy0 + cside)).resize(
                        (g, g), Image.Resampling.NEAREST
                    )
                )
                > 127
            )
            cf_g = _resize_mask(crop_fgs[v], g)
            w_grid = cf_g & (w_crop | (dino_diff > 0.28))
            if int(w_grid.sum()) < 12:
                w_grid = cf_g
            wear_crop_fgs[v] = w_grid

            dd_im = np.asarray(
                Image.fromarray((np.clip(dino_diff, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
                    (cside, cside), Image.Resampling.BILINEAR
                )
            )
            dd_full = np.zeros((img_h, img_w), dtype=np.uint8)
            ix0, iy0 = max(0, sx0), max(0, sy0)
            ix1, iy1 = min(img_w, sx0 + cside), min(img_h, sy0 + cside)
            if ix1 > ix0 and iy1 > iy0:
                dd_full[iy0:iy1, ix0:ix1] = dd_im[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0]
            dd_s = (
                np.asarray(
                    Image.fromarray(dd_full).resize((s_ren, s_ren), Image.Resampling.BILINEAR)
                )
                > int(0.28 * 255)
            )
            fg_s = _resize_mask(fgs[v], s_ren)
            wearable_masks[v] = fg_s & (wearable_masks[v] | dd_s)
            cur_wear_map[v] = wearable_masks[v].astype(np.float32)

        state = DenseSceneState(
            scene_id=scene_id,
            body_key=body_key,
            body_extent=body_extent,
            body_center=body_center,
            up=unit(ctx.up),
            forward=unit(ctx.forward),
            char_B=char_B,
            view_axes=view_axes,
            view_names=view_names,
            img_w=img_w,
            img_h=img_h,
            render_size=s_ren,
            grid_size=g,
            scale_v0=float(s_v0),
            projs_v0=projs_v0,
            v0_stats=v0_stats,
            fgs=fgs,
            crop_fgs=crop_fgs,
            crop_boxes=crop_boxes,
            f_concepts_hwc=f_concepts_hwc,
            f_concepts_chw=f_concepts_chw,
            pca_basis=pca_basis,
            f_concepts_hwc_pca=f_concepts_hwc_pca,
            ycc_concepts=ycc_concepts,
            sdf_out=sdf_out,
            base_cal_alpha=base_cal_alpha,
            base_cal_depth=base_cal_depth,
            overhang_masks=overhang_masks,
            wearable_masks=wearable_masks,
            wear_crop_fgs=wear_crop_fgs,
            cur_wear_grid=dict(wear_crop_fgs),
            cur_wear_map=cur_wear_map,
            proj_full=proj_full,
            proj_crop=proj_crop,
            calibrated_views=calibrated_views,
            extractor=extractor,
            renderer=renderer,
            placed_handles=[body_h],
        )
        _put_dense_scene(state)
        self._last_scene_by_body[body_key] = scene_id
        return state

    def observe(self, context, part) -> VisionResult:
        usable = tuple(v for v in part.views if v.name in _CARDINAL and v.image is not None)
        if not usable:
            return VisionResult((), {"provider": "dense", "reason": "no cardinal RGB images"})
        state = self._build_scene(context, usable)
        views = tuple(state.calibrated_views[v.name] for v in usable if v.name in state.calibrated_views)
        return VisionResult(
            views,
            {
                "provider": "dense",
                "dense_scene_id": state.scene_id,
                "v0_scale_px_per_m": round(state.scale_v0, 2),
                "v0_stats": state.v0_stats,
            },
        )

    def register_fitted(self, body: Mesh, part_name: str, fitted_mesh: Mesh) -> None:
        scene_id = self._last_scene_by_body.get(_body_fingerprint(body))
        if scene_id is None:
            return
        state = get_dense_scene(scene_id)
        if state is not None:
            state.register_fitted(part_name, fitted_mesh)


def _small_rot_and_jac(euler: np.ndarray):
    """Bounded small rotation R(ang) with ang = 0.21 * tanh(euler) and dR/d(euler)."""
    th = np.tanh(euler)
    ang = 0.21 * th
    d_ang = 0.21 * (1.0 - th * th)
    cx, cy, cz = np.cos(ang)
    sx, sy, sz = np.sin(ang)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    dRx = np.array([[0.0, 0.0, 0.0], [0.0, -sx, -cx], [0.0, cx, -sx]]) * d_ang[0]
    dRy = np.array([[-sy, 0.0, cy], [0.0, 0.0, 0.0], [-cy, 0.0, -sy]]) * d_ang[1]
    dRz = np.array([[-sz, -cz, 0.0], [cz, -sz, 0.0], [0.0, 0.0, 0.0]]) * d_ang[2]
    R = Rz @ Ry @ Rx
    dR = (Rz @ Ry @ dRx, Rz @ dRy @ Rx, dRz @ Ry @ Rx)
    return R, ang, d_ang, dR


def _target_bone_box(ctx, part) -> tuple[np.ndarray, np.ndarray] | None:
    pts = ctx.target.points
    if pts is None or not len(pts):
        return None
    if len(pts) > 64:
        lo, hi = np.quantile(pts, [0.01, 0.99], axis=0)
        pts = pts[((pts >= lo) & (pts <= hi)).all(axis=1)]
    p = np.vstack((pts, ctx.target.center[None, :]))
    if part.mode in ("deformable", "drape", "wrap", "sleeved", "sleeveless"):
        side = unit(np.cross(ctx.up, ctx.forward))
        width = float(np.ptp(p @ side))
        drop = min(0.22 * ctx.scale, 0.65 * max(width, 0.1 * ctx.scale))
        p = np.vstack((p, p - drop * ctx.up))
    pad = max(0.16 * ctx.scale, 0.22)
    return p.min(axis=0) - pad, p.max(axis=0) + pad


def _split_paired_signs(mesh: Mesh, side_world: np.ndarray, mat_ref: np.ndarray) -> np.ndarray | None:
    """Return per-vertex {-1, +1} bilateral split along side_world if mesh has >=2 islands."""
    labels = components(mesh, tolerance=mesh.extent * 1e-6)
    counts = np.bincount(labels)
    if len(counts) < 2:
        return None
    centers = np.column_stack([np.bincount(labels, a) / counts for a in mesh.vertices.T])
    proj = (centers - centers[0]) @ (side_world @ mat_ref[:3, :3])
    if np.ptp(proj) <= 1e-8 * np.ptp(centers, axis=0).max():
        return None
    groups = proj > 0.5 * (proj.max() + proj.min())
    if not groups.any() or groups.all():
        return None
    return np.where(groups[labels], 1.0, -1.0)


def align_part_dense(
    ctx,
    part,
    mesh: Mesh,
    views: tuple[View, ...],
    state: DenseSceneState,
    mat_prior: np.ndarray,
    pivot: np.ndarray,
    floor_prior: float,
    prior_enclosed: bool,
    prior_surfaces: tuple[Surface, ...] = (),
):
    """SAM-free V1 (24-rot dense matching) + V2 (analytical-grad multi-view refinement)."""
    is_rigid = part.mode in ("rigid", "single_boot", "paired_rigid", "hinge", "socket", "cap")
    is_paired = part.mode == "paired_rigid"
    char_B = state.char_B
    body_extent = state.body_extent
    s_ren = state.render_size
    g = state.grid_size
    side_world = unit(np.cross(ctx.forward, ctx.up))

    # Filter contralateral side view for unilateral parts (e.g. single_boot)
    active_views = [v.name for v in views if v.name in state.view_names]
    if part.mode == "single_boot" or (ctx.target.points is not None and len(ctx.target.points)):
        b_side = ctx.body.vertices @ side_world
        r_side = ctx.target.points @ side_world - 0.5 * (b_side.min() + b_side.max())
        flank = "right" if r_side.min() > 0 else "left" if r_side.max() < 0 else None
        if flank is not None and len(active_views) >= 3:
            active_views = [vn for vn in active_views if vn not in ("left", "right") or vn == flank]
    if not active_views:
        active_views = list(state.view_names)

    # Normalize raw part around bbox midpoint
    rv0 = mesh.vertices
    r_mid = 0.5 * (rv0.min(0) + rv0.max(0))
    r_ext = max(float(np.ptp(rv0, axis=0).max()), 1e-8)
    rv_norm = (rv0 - r_mid) / r_ext
    part_norm = mesh.with_vertices(rv_norm)

    # Express anatomical prior in normalized character coordinates
    s_prior_raw = float(np.cbrt(max(np.linalg.det(mat_prior[:3, :3]), 1e-18)))
    R_prior_world = mat_prior[:3, :3] / s_prior_raw
    R_c_prior = char_B @ R_prior_world
    s_prior_norm = s_prior_raw * r_ext
    T_prior_char = char_B @ (mat_prior[:3, :3] @ r_mid + mat_prior[:3, 3])
    min_s = max(0.08 * body_extent, (0.62 if is_rigid else 0.52) * s_prior_norm)
    max_s = min(1.25 * body_extent, (1.25 if is_rigid else 1.40) * s_prior_norm)
    if min_s >= max_s:
        min_s, max_s = 0.08 * body_extent, 1.25 * body_extent

    paired_signs = _split_paired_signs(part_norm, side_world, mat_prior) if is_paired else None
    has_spread = paired_signs is not None
    side_char = (char_B @ side_world).astype(np.float64)
    t_mid_side = float(T_prior_char @ side_char)
    pair_axis_raw = None
    if has_spread and paired_signs is not None:
        pos_m = paired_signs > 0
        if pos_m.any() and (~pos_m).any():
            pa = part_norm.vertices[pos_m].mean(axis=0) - part_norm.vertices[~pos_m].mean(axis=0)
            if float(np.linalg.norm(pa)) > 1e-6:
                pair_axis_raw = unit(pa)

    # Build per-view bone ROI intersected with STILL-UNEXPLAINED wearable patches
    bone_box = _target_bone_box(ctx, part)
    part_wear_crop_fgs: dict[str, np.ndarray] = {}
    bone_center_char = None
    bone_half_char = None
    if bone_box is not None:
        b_lo, b_hi = bone_box
        corners = np.array(
            [[x, y, z] for x in (b_lo[0], b_hi[0]) for y in (b_lo[1], b_hi[1]) for z in (b_lo[2], b_hi[2])]
        )
        c_char = corners @ char_B.T
        bone_center_char = 0.5 * (c_char.min(0) + c_char.max(0))
        bone_half_char = 0.5 * (c_char.max(0) - c_char.min(0))
        for wv in active_views:
            p_v = state.projs_v0[wv]
            uv = corners @ p_v[:, :3].T + p_v[:, 3][None, :]
            u0, u1 = uv[:, 0].min(), uv[:, 0].max()
            v0, v1 = uv[:, 1].min(), uv[:, 1].max()
            sx0, sy0, cside = state.crop_boxes[wv]
            gc_x = sx0 + (np.arange(g) + 0.5) / g * cside
            gc_y = sy0 + (np.arange(g) + 0.5) / g * cside
            roi_g = (
                (gc_x[None, :] >= u0)
                & (gc_x[None, :] <= u1)
                & (gc_y[:, None] >= v0)
                & (gc_y[:, None] <= v1)
            )
            masked = state.cur_wear_grid[wv] & roi_g
            if int(masked.sum()) < 2:
                masked = state.wear_crop_fgs[wv] & roi_g
            part_wear_crop_fgs[wv] = masked if int(masked.sum()) >= 2 else state.cur_wear_grid[wv]
    else:
        for wv in active_views:
            part_wear_crop_fgs[wv] = state.cur_wear_grid[wv]

    # Decide orientation set: 4 prior-aligned cardinal views if source_forward is known, else all 24 cube rots
    det_view = np.linalg.det(np.stack(state.view_axes[active_views[0]], axis=0))
    sign_d = 1.0 if det_view > 0 else -1.0
    if part.source_forward is not None:
        # Render only the 4 cardinal views of the prior-oriented part (B=4 -> ~84 ms!)
        exact_cams = []
        vmap_single = {}
        for wv in active_views:
            rw, uw, dw = state.view_axes[wv]
            exact_cams.append((R_prior_world.T @ rw, R_prior_world.T @ uw, R_prior_world.T @ dw))
            vmap_single[wv] = len(exact_cams) - 1
        rot_vmaps = [(0, R_c_prior, vmap_single)]
    else:
        exact_cams = [(rc[0].copy(), rc[1].copy(), sign_d * rc[2].copy()) for rc in _CUBE_ROTS]
        exact_lookup = {
            (
                tuple(int(round(x)) for x in ra),
                tuple(int(round(x)) for x in ua),
                tuple(int(round(x)) for x in da),
            ): idx
            for idx, (ra, ua, da) in enumerate(exact_cams)
        }
        rot_vmaps = []
        for r_idx, rc in enumerate(_CUBE_ROTS):
            r_l2w = char_B.T @ rc
            vmap = {}
            ok = True
            for wv in active_views:
                rw, uw, dw = state.view_axes[wv]
                key = (
                    tuple(int(round(x)) for x in (r_l2w.T @ rw)),
                    tuple(int(round(x)) for x in (r_l2w.T @ uw)),
                    tuple(int(round(x)) for x in (r_l2w.T @ dw)),
                )
                ci = exact_lookup.get(key)
                if ci is None:
                    ok = False
                    break
                vmap[wv] = ci
            if ok:
                rot_vmaps.append((r_idx, rc, vmap))
        if pair_axis_raw is not None:
            bilateral_rots = [
                item
                for item in rot_vmaps
                if abs(float((char_B.T @ item[1] @ pair_axis_raw) @ side_world)) > 0.85
            ]
            if bilateral_rots:
                rot_vmaps = bilateral_rots

    # Render canonical part views + single batched ONNX DINOv2 forward pass
    ph = state.renderer.upload_mesh(part_norm)
    cam_renders = [
        state.renderer.render_ortho([ph], cam, np.zeros(3), 0.58, 0.58, 1.0) for cam in exact_cams
    ]
    state.renderer.release_mesh(ph)
    f_cams = state.extractor.extract([r[0] for r in cam_renders])

    # Pre-sample ~240 foreground points per canonical view
    cam_samples = []
    cam_ycc = []
    for ci in range(len(exact_cams)):
        rgb_p, alpha_p, xyz_p, _ = cam_renders[ci]
        ycc_p = _rgb_to_ycc(rgb_p.astype(np.float32) / 255.0)
        cam_ycc.append(ycc_p)
        ys_a, xs_a = np.where(alpha_p)
        if len(xs_a) < 8:
            cam_samples.append(None)
            continue
        step = max(1, len(xs_a) // 240)
        ys_s, xs_s = ys_a[::step], xs_a[::step]
        pts_loc = xyz_p[ys_s, xs_s].astype(np.float32)
        uv = np.column_stack(
            ((xs_s / (s_ren - 1.0)) * 2.0 - 1.0, (ys_s / (s_ren - 1.0)) * 2.0 - 1.0)
        ).astype(np.float32)
        fc_hwc = np.ascontiguousarray(f_cams[ci].transpose(1, 2, 0))
        pf = _grid_sample_2d(fc_hwc, uv, mode="bilinear", padding="border")
        pf /= np.maximum(np.linalg.norm(pf, axis=1, keepdims=True), 1e-8)
        pycc = ycc_p[ys_s, xs_s]
        cam_samples.append((pts_loc, pf, pycc))

    # Appearance bank from distinct faces -> M_part_soft anchor points inside bone-ROI M_wearable
    seen_rays = set()
    bank_f_list, bank_c_list = [], []
    for ci, (_, _, ray_c) in enumerate(exact_cams):
        rkey = tuple(int(round(x * 10)) for x in ray_c)
        if rkey in seen_rays or cam_samples[ci] is None:
            continue
        seen_rays.add(rkey)
        _, pf_b, pc_b = cam_samples[ci]
        bank_f_list.append(pf_b[::2])
        bank_c_list.append(pc_b[::2])
    if not bank_f_list:
        return mat_prior, 0.0, 0, prior_enclosed, floor_prior, {"fallback": "empty part renders"}, views
    bank_f = np.concatenate(bank_f_list, axis=0)
    bank_c = np.concatenate(bank_c_list, axis=0)

    part_anchors: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    raw_v_scores = {}
    global_max_js = -1e9
    for wv in active_views:
        w_mask = part_wear_crop_fgs[wv]
        rc = np.argwhere(w_mask)
        if len(rc) < 2:
            raw_v_scores[wv] = None
            continue
        sx0, sy0, cside = state.crop_boxes[wv]
        uc = sx0 + (rc[:, 1] + 0.5) / g * cside
        vc = sy0 + (rc[:, 0] + 0.5) / g * cside
        ndc = np.column_stack(
            ((uc / max(state.img_w - 1.0, 1.0)) * 2.0 - 1.0, (vc / max(state.img_h - 1.0, 1.0)) * 2.0 - 1.0)
        ).astype(np.float32)
        cf_w = state.f_concepts_chw[wv][:, w_mask].T
        cy_w = _grid_sample_2d(state.ycc_concepts[wv], ndc, mode="bilinear", padding="border")
        cos_mat = cf_w @ bank_f.T
        diff_c = cy_w[:, None, :] - bank_c[None, :, :]
        cd_mat = np.sqrt(np.sum(diff_c * diff_c, axis=-1) + 1e-8)
        joint_sim = np.max(cos_mat + 0.85 * np.exp(-cd_mat / 0.26), axis=1)
        global_max_js = max(global_max_js, float(joint_sim.max()))
        raw_v_scores[wv] = (ndc, joint_sim)

    js_thresh = max(0.85, global_max_js - 0.28)
    for wv in active_views:
        rv = raw_v_scores[wv]
        if rv is None:
            part_anchors[wv] = None
            continue
        ndc, js = rv
        keep = js >= js_thresh
        if int(keep.sum()) >= 2:
            pts_a = ndc[keep]
            wt_a = np.maximum(js[keep] - js_thresh + 0.05, 0.05)
            wt_a = (wt_a / wt_a.sum()).astype(np.float32)
            part_anchors[wv] = (pts_a, wt_a)
        else:
            part_anchors[wv] = None

    # Precompute view horizontal axis mapping in char_B
    view_h_info = {}
    for wv in active_views:
        rv = state.view_axes[wv][0]
        d0, d1 = float(rv @ char_B[0]), float(rv @ char_B[1])
        view_h_info[wv] = (0, 1.0 if d0 > 0 else -1.0) if abs(d0) > abs(d1) else (1, 1.0 if d1 > 0 else -1.0)

    # Precompute concept->part matches for each (cam, view)
    pair_cache = {}
    for ci in range(len(exact_cams)):
        _, alpha_p, _, _ = cam_renders[ci]
        for wv in active_views:
            pair_cache[(ci, wv)] = _concept_to_part_matches(
                f_cams[ci], alpha_p, state.f_concepts_chw[wv], part_wear_crop_fgs[wv], min_cos=0.36, top_k_oneway=45
            )

    char_BT = char_B.T.astype(np.float32)
    thresh_m = 0.045 * body_extent
    side_char32 = side_char.astype(np.float32)
    base_surf = Surface.cached(ctx.body)
    n_geo = min(192, len(part_norm.vertices))
    geo_step = max(1, len(part_norm.vertices) // max(n_geo, 1))
    v_geo = np.ascontiguousarray(part_norm.vertices[::geo_step][:n_geo], dtype=np.float32)
    pca_basis = state.pca_basis
    cam_pf_pca: list[np.ndarray | None] = []
    for samp in cam_samples:
        if samp is None:
            cam_pf_pca.append(None)
        elif pca_basis is not None:
            pf_p = samp[1] @ pca_basis
            pf_p /= np.maximum(np.linalg.norm(pf_p, axis=1, keepdims=True), 1e-8)
            cam_pf_pca.append(np.ascontiguousarray(pf_p, dtype=np.float32))
        else:
            cam_pf_pca.append(samp[1])

    def eval_candidate_3d(rc_np: np.ndarray, vmap: dict[str, int], s_val: float, t_np: np.ndarray):
        tot_dino = tot_col = tot_vis = tot_pts = tot_sdf = tot_out = tot_wear = 0.0
        tot_rec = 0.0
        n_rec = 0
        rc32 = rc_np.astype(np.float32)
        t32 = t_np.astype(np.float32)
        for wv in active_views:
            ci = vmap[wv]
            samp = cam_samples[ci]
            if samp is None:
                continue
            pts_loc, _, pycc = samp
            pf = cam_pf_pca[ci]
            p_c = (pts_loc @ rc32.T) * float(s_val) + t32[None, :]
            world = p_c @ char_BT.T
            pf_m, pc_m = state.proj_full[wv], state.proj_crop[wv]
            u_full = world @ pf_m[:, :3].T + pf_m[:, 3][None, :]
            u_crop = world @ pc_m[:, :3].T + pc_m[:, 3][None, :]

            in_img = (np.abs(u_full[:, 0]) <= 0.99) & (np.abs(u_full[:, 1]) <= 0.99)
            sdf_v = _grid_sample_2d(state.sdf_out[wv], u_full, mode="bilinear", padding="border")
            sdf_v = np.where(in_img, sdf_v, sdf_v + 0.15)
            out_m = (sdf_v > 0.010) | (~in_img)

            z_part = world @ state.view_axes[wv][2].astype(np.float32)
            z_base = _grid_sample_2d(state.base_cal_depth[wv], u_full, mode="nearest", padding="border")
            vis = ((z_part <= z_base + 0.025 * body_extent) & in_img & (~out_m)).astype(np.float32)

            cf = _grid_sample_2d(state.f_concepts_hwc_pca[wv], u_crop, mode="bilinear", padding="zeros")
            cf /= np.maximum(np.linalg.norm(cf, axis=1, keepdims=True), 1e-8)
            cos = np.sum(pf * cf, axis=1)

            cycc = _grid_sample_2d(state.ycc_concepts[wv], u_full, mode="bilinear", padding="border")
            col_sim = np.exp(-np.linalg.norm(pycc - cycc, axis=1) / 0.28)
            wear_v = _grid_sample_2d(state.cur_wear_map[wv], u_full, mode="nearest", padding="zeros")

            anc = part_anchors[wv]
            if anc is not None:
                pts_a, wt_a = anc
                diff_a = pts_a[:, None, :] - u_full[None, :, :]
                d_min = np.minimum(np.sqrt(np.sum(diff_a * diff_a, axis=-1) + 1e-10).min(axis=1), 0.35)
                tot_rec += float(np.sum(d_min * wt_a))
                n_rec += 1

            tot_pts += float(len(pts_loc))
            tot_vis += float(vis.sum())
            tot_dino += float(np.sum(cos * vis))
            tot_col += float(np.sum(col_sim * vis))
            tot_wear += float(np.sum(wear_v * vis))
            tot_sdf += float(sdf_v.sum())
            tot_out += float(out_m.sum())

        if tot_pts < 1.0:
            return -1e9, {}
        vis_frac = tot_vis / tot_pts
        vis_dino = tot_dino / (tot_vis + 1e-4)
        vis_col = tot_col / (tot_vis + 1e-4)
        wear_frac = tot_wear / (tot_vis + 1e-4)
        mean_sdf = tot_sdf / tot_pts
        out_frac = tot_out / tot_pts
        rec_err = tot_rec / max(n_rec, 1)
        vis_gate = min(vis_frac / 0.18, 1.0)
        bone_pen = 0.0
        if bone_center_char is not None:
            over = np.maximum(np.abs(t_np - bone_center_char) - bone_half_char, 0.0)
            bone_pen = float(np.linalg.norm(over) / body_extent)
        w_geo = ((v_geo @ rc32.T) * float(s_val) + t32[None, :]) @ char_BT.T
        sd_b = base_surf.signed_distance(w_geo.astype(np.float64))
        deep_pen = float(np.mean(np.maximum(0.0, -sd_b - 0.012 * body_extent)) / body_extent)
        pen_frac = float(np.mean(sd_b < -0.015 * body_extent))
        score = (
            vis_gate * (1.00 * vis_dino + 0.85 * vis_col + 0.45 * wear_frac)
            - 3.20 * rec_err
            - 14.0 * mean_sdf
            - 2.20 * out_frac
            - 4.00 * bone_pen
            - 6.00 * deep_pen
            - 0.45 * pen_frac
        )
        return float(score), {
            "dino": round(vis_dino, 2),
            "col": round(vis_col, 2),
            "wear": round(wear_frac, 2),
            "rec": round(rec_err, 3),
            "out": round(out_frac, 3),
            "vis": round(vis_frac, 2),
            "pen": round(pen_frac, 2),
        }

    # Anchor-bbox hypothesis from M_part_soft across views
    anc_w: list[list[float]] = [[], [], []]
    for wv in active_views:
        anc = part_anchors[wv]
        if anc is None:
            continue
        pts_a, _ = anc
        uc = (pts_a[:, 0] + 1.0) * 0.5 * (state.img_w - 1.0)
        vc = (pts_a[:, 1] + 1.0) * 0.5 * (state.img_h - 1.0)
        off = state.projs_v0[wv][:, 3]
        h_axis, h_sign = view_h_info[wv]
        anc_w[h_axis].extend((h_sign * (uc - off[0]) / state.scale_v0).tolist())
        anc_w[2].extend((-(vc - off[1]) / state.scale_v0).tolist())
    anc_hyp_T = T_prior_char.copy()
    anc_exts = []
    for k in range(3):
        if len(anc_w[k]) >= 2:
            arr = np.asarray(anc_w[k], dtype=np.float64)
            lo_a, hi_a = np.percentile(arr, [5, 95])
            anc_hyp_T[k] = 0.5 * (lo_a + hi_a)
            anc_exts.append(max(hi_a - lo_a, 0.08 * body_extent))
    anc_hyp_s = float(np.clip(max(anc_exts) if anc_exts else s_prior_norm, min_s, max_s))

    # V1: score all candidate orientations x (Sim(3) RANSAC + anchor-bbox + anatomical prior!)
    verified_cands = []
    for r_idx, rc, vmap in rot_vmaps:
        ax_p: list[list[float]] = [[], [], []]
        ax_w: list[list[float]] = [[], [], []]
        ax_wt: list[list[float]] = [[], [], []]
        for wv in active_views:
            ci = vmap[wv]
            _, alpha_p, xyz_p, _ = cam_renders[ci]
            src_rc, dst_rc, sc = pair_cache[(ci, wv)]
            if not len(sc):
                continue
            sx0, sy0, cside = state.crop_boxes[wv]
            off = state.projs_v0[wv][:, 3]
            h_axis, h_sign = view_h_info[wv]
            for (sr, sc_c), (dr, dc), score in zip(src_rc, dst_rc, sc):
                py = int(np.clip((sr + 0.5) / g * s_ren, 0, s_ren - 1))
                px = int(np.clip((sc_c + 0.5) / g * s_ren, 0, s_ren - 1))
                if not alpha_p[py, px]:
                    continue
                uc = sx0 + (dc + 0.5) / g * cside
                vc = sy0 + (dr + 0.5) / g * cside
                cy = int(np.clip(vc / state.img_h * s_ren, 0, s_ren - 1))
                cx = int(np.clip(uc / state.img_w * s_ren, 0, s_ren - 1))
                cdist = float(np.linalg.norm(cam_ycc[ci][py, px] - state.ycc_concepts[wv][cy, cx]))
                wt = float(score) * float(np.exp(-cdist / 0.30))
                p_char = rc @ xyz_p[py, px]
                wx_m = (uc - off[0]) / state.scale_v0
                wy_m = (vc - off[1]) / state.scale_v0
                ax_p[h_axis].append(float(p_char[h_axis]))
                ax_w[h_axis].append(float(h_sign * wx_m))
                ax_wt[h_axis].append(wt)
                ax_p[2].append(float(p_char[2]))
                ax_w[2].append(float(-wy_m))
                ax_wt[2].append(wt)

        hyps = _propose_sim3_hypotheses(
            [np.asarray(a, dtype=np.float64) for a in ax_p],
            [np.asarray(a, dtype=np.float64) for a in ax_w],
            [np.asarray(a, dtype=np.float64) for a in ax_wt],
            min_s,
            max_s,
            thresh_m,
            T_prior_char,
            max_hyps=3,
        )
        hyps.append((0.0, anc_hyp_s, anc_hyp_T))
        hyps.append((0.0, float(np.clip(s_prior_norm, min_s, max_s)), T_prior_char))
        best_for_rot = None
        for _, s_h, t_h in hyps:
            if has_spread:
                t_h = t_h + (t_mid_side - float(t_h @ side_char)) * side_char
            sc3d, st3d = eval_candidate_3d(rc, vmap, s_h, t_h)
            if best_for_rot is None or sc3d > best_for_rot[0]:
                best_for_rot = (sc3d, r_idx, rc, vmap, s_h, t_h, st3d)
        if best_for_rot is not None:
            verified_cands.append(best_for_rot)

    if not verified_cands:
        return mat_prior, 0.0, 0, prior_enclosed, floor_prior, {"fallback": "no dense candidates"}, views
    verified_cands.sort(key=lambda x: -x[0])

    # Evaluate the anatomical prior itself as a baseline guard
    prior_rot_entry = min(
        rot_vmaps, key=lambda item: float(np.linalg.norm(item[1] - R_c_prior))
    )
    prior_score, prior_st = eval_candidate_3d(
        prior_rot_entry[1], prior_rot_entry[2], float(np.clip(s_prior_norm, min_s, max_s)), T_prior_char
    )

    # Pure-NumPy analytical-gradient V2 refinement on top-2 distinct rotations
    def refine_v2(rc_np: np.ndarray, vmap: dict[str, int], s_init: float, t_init: np.ndarray):
        v2_samples = {}
        rc32 = rc_np.astype(np.float32)
        for wv in active_views:
            ci = vmap[wv]
            samp = cam_samples[ci]
            if samp is None:
                continue
            pts_loc, _, pycc = samp
            pf = cam_pf_pca[ci]
            pts_char = pts_loc @ rc32.T
            if has_spread:
                # Assign bilateral sign (+1/-1) to sampled points using char-frame side axis
                sgn = np.where((pts_char @ side_char32) >= 0.0, 1.0, -1.0).astype(np.float32)
            else:
                sgn = None
            v2_samples[wv] = (pts_char, pf, pycc, sgn)

        if not v2_samples:
            return 1e9, np.eye(3), np.full(3, s_init), t_init.copy(), 0.0

        log_s = np.full(3, np.log(max(s_init, 1e-4)), dtype=np.float64)
        trans = t_init.astype(np.float64).copy()
        if has_spread:
            trans = trans + (t_mid_side - float(trans @ side_char)) * side_char
        euler = np.zeros(3, dtype=np.float64)
        spread = 0.0

        # Adam state for clean, fast, PyTorch-equivalent optimization in pure NumPy
        n_params = 10 if has_spread else 9
        m_adam = np.zeros(n_params, dtype=np.float64)
        v_adam = np.zeros(n_params, dtype=np.float64)
        lr = 0.020
        b1, b2, eps = 0.9, 0.999, 1e-8
        lo_log_s = np.log(min_s)
        hi_log_s = np.log(max_s)

        best_loss = 1e9
        best_step = 0
        best_state = (log_s.copy(), trans.copy(), euler.copy(), spread)

        for step in range(1, 49):
            R_small, ang, _, dR_d = _small_rot_and_jac(euler)
            if is_rigid:
                ls_mean = float(log_s.mean())
                log_s[:] = np.clip(ls_mean, lo_log_s, hi_log_s)
            else:
                log_s = np.clip(log_s, lo_log_s, hi_log_s)
            scale_v = np.exp(log_s)
            R32 = R_small.astype(np.float32)
            sc32 = scale_v.astype(np.float32)
            tr32 = trans.astype(np.float32)

            g_ls = np.zeros(3, dtype=np.float64)
            g_tr = np.zeros(3, dtype=np.float64)
            g_eu = np.zeros(3, dtype=np.float64)
            g_sp = 0.0

            loss_feat = loss_col = loss_out = loss_rec = 0.0
            tot_vis = 0.0
            tot_pts = 0
            n_used = len(v2_samples)
            n_rec_v = sum(1 for wv in v2_samples if part_anchors.get(wv) is not None)

            for wv, (pts, pf, pycc, sgn) in v2_samples.items():
                scaled = pts * sc32[None, :]
                p_c = scaled @ R32.T + tr32[None, :]
                if has_spread and sgn is not None:
                    p_c = p_c + (spread * sgn)[:, None] * side_char32[None, :]
                world = p_c @ char_BT.T
                pf_m, pc_m = state.proj_full[wv], state.proj_crop[wv]
                u_full = world @ pf_m[:, :3].T + pf_m[:, 3][None, :]
                u_crop = world @ pc_m[:, :3].T + pc_m[:, 3][None, :]

                z_part = world @ state.view_axes[wv][2].astype(np.float32)
                z_base = _grid_sample_2d(state.base_cal_depth[wv], u_full, mode="nearest", padding="border")
                vis = (z_part <= z_base + 0.025 * body_extent).astype(np.float32)
                v_sum = float(vis.sum())
                tot_vis += v_sum
                tot_pts += len(pts)
                v_den = v_sum + 1e-4

                # 1. Silhouette outside SDF^2 loss
                sdf_val, dsdf_dx, dsdf_dy = _grid_sample_2d(
                    state.sdf_out[wv], u_full, mode="bilinear", padding="border", need_grad=True
                )
                w_out_s = 140.0 / (max(n_used, 1) * len(pts))
                loss_out += float(np.mean(sdf_val * sdf_val))
                gu_full = np.column_stack(
                    (w_out_s * 2.0 * sdf_val * dsdf_dx, w_out_s * 2.0 * sdf_val * dsdf_dy)
                ).astype(np.float64)

                # 2. Dense DINO cosine loss on visible points (64-D PCA subspace)
                cf_raw, dcf_dx, dcf_dy = _grid_sample_2d(
                    state.f_concepts_hwc_pca[wv], u_crop, mode="bilinear", padding="zeros", need_grad=True
                )
                cf_norm = np.maximum(np.linalg.norm(cf_raw, axis=1, keepdims=True), 1e-8)
                cf = cf_raw / cf_norm
                cos = np.sum(pf * cf, axis=1)
                raw_f = 1.0 - cos
                loss_feat += float(np.sum(np.minimum(raw_f, 0.65) * vis) / v_den)
                active_f = (raw_f < 0.65).astype(np.float32) * vis
                # d(1 - pf . (cf_raw / |cf_raw|)) / d(cf_raw) = -(pf - cos * cf) / |cf_raw|
                d_cf = -(pf - cos[:, None] * cf) / cf_norm
                wf = (1.0 / (max(n_used, 1) * v_den)) * active_f
                gu_crop = np.column_stack(
                    (wf * np.sum(d_cf * dcf_dx, axis=1), wf * np.sum(d_cf * dcf_dy, axis=1))
                ).astype(np.float64)

                # 3. YCbCr color loss on visible points
                cycc, dcy_dx, dcy_dy = _grid_sample_2d(
                    state.ycc_concepts[wv], u_full, mode="bilinear", padding="border", need_grad=True
                )
                cdiff = cycc - pycc
                cdist = np.sqrt(np.sum(cdiff * cdiff, axis=1) + 1e-6)
                loss_col += float(np.sum(np.minimum(cdist, 0.60) * vis) / v_den)
                active_c = (cdist < 0.60).astype(np.float32) * vis
                wc = (0.75 / (max(n_used, 1) * v_den)) * active_c / cdist
                gu_full[:, 0] += wc * np.sum(cdiff * dcy_dx, axis=1)
                gu_full[:, 1] += wc * np.sum(cdiff * dcy_dy, axis=1)

                # 4. Anchor recall loss (bidirectional Chamfer from M_part_soft -> projected part)
                anc = part_anchors.get(wv)
                if anc is not None and n_rec_v > 0:
                    pts_a, wt_a = anc
                    diff_a = u_full[None, :, :] - pts_a[:, None, :]  # (K, N, 2)
                    dist_a = np.sqrt(np.sum(diff_a * diff_a, axis=-1) + 1e-8)
                    nearest_j = dist_a.argmin(axis=1)
                    d_min = dist_a[np.arange(len(pts_a)), nearest_j]
                    loss_rec += float(np.sum(np.minimum(d_min, 0.28) * wt_a))
                    act_r = d_min < 0.28
                    if act_r.any():
                        idx_k = np.flatnonzero(act_r)
                        idx_j = nearest_j[idx_k]
                        g_dir = (
                            (3.0 / max(n_rec_v, 1))
                            * (wt_a[idx_k] / d_min[idx_k])[:, None]
                            * diff_a[idx_k, idx_j]
                        )
                        np.add.at(gu_full, idx_j, g_dir)

                # Backprop u_full & u_crop -> world -> p_c -> (log_s, trans, euler, spread)
                # p_c -> u_full linear matrix is M_f = pf_m[:, :3] @ char_BT (2x3)
                M_f = pf_m[:, :3].astype(np.float64) @ char_BT.astype(np.float64)
                M_c = pc_m[:, :3].astype(np.float64) @ char_BT.astype(np.float64)
                g_pc = gu_full @ M_f + gu_crop @ M_c  # (N, 3)

                g_tr += g_pc.sum(axis=0)
                if has_spread and sgn is not None:
                    g_sp += float(np.sum((g_pc @ side_char.astype(np.float64)) * sgn))
                g_scaled = g_pc @ R_small  # (N, 3)
                g_ls += np.sum(g_scaled * scaled.astype(np.float64), axis=0)
                for k_ax in range(3):
                    g_eu[k_ax] += float(np.sum(g_pc * (scaled.astype(np.float64) @ dR_d[k_ax].T)))

            # Regularizers: isotropy / mild aspect bound + small angle + soft bone ROI
            mean_ls = float(log_s.mean())
            w_aniso = 14.0 if is_rigid else 4.0
            aniso_pen = w_aniso * float(np.sum((log_s - mean_ls) ** 2))
            g_ls += 2.0 * w_aniso * (log_s - mean_ls)
            if is_rigid:
                g_ls[:] = g_ls.mean()
            ang_pen = 0.6 * float(np.sum(ang * ang))
            g_eu += 1.2 * ang * (0.21 * (1.0 - np.tanh(euler) ** 2))

            bone_pen = 0.0
            if bone_center_char is not None:
                diff_b = trans - bone_center_char
                over = np.maximum(np.abs(diff_b) - bone_half_char, 0.0)
                if np.any(over > 0):
                    bone_pen = 6.0 * float(np.sum((over / body_extent) ** 2))
                    g_tr += 12.0 * np.sign(diff_b) * over / (body_extent ** 2)

            spread_pen = 0.0
            if has_spread:
                spread_pen = 2.0 * (spread / body_extent) ** 2
                g_sp += 4.0 * spread / (body_extent ** 2)

            vis_frac = tot_vis / max(tot_pts, 1)
            vis_pen = 4.0 * max(0.0, 0.18 - vis_frac) ** 2
            total_loss = (
                loss_feat / max(n_used, 1)
                + 0.75 * loss_col / max(n_used, 1)
                + 3.0 * loss_rec / max(n_rec_v, 1)
                + 140.0 * loss_out / max(n_used, 1)
                + vis_pen
                + aniso_pen
                + ang_pen
                + bone_pen
                + spread_pen
            )
            if total_loss < best_loss - 2e-4:
                best_loss = total_loss
                best_step = step
                best_state = (log_s.copy(), trans.copy(), euler.copy(), spread)
            elif total_loss < best_loss:
                best_loss = total_loss
                best_state = (log_s.copy(), trans.copy(), euler.copy(), spread)
            if step >= 18 and step - best_step >= 7:
                break

            if has_spread:
                g_tr -= float(g_tr @ side_char) * side_char
            grad = (
                np.concatenate((g_ls, g_tr, g_eu, [g_sp]))
                if has_spread
                else np.concatenate((g_ls, g_tr, g_eu))
            )
            gnorm = float(np.linalg.norm(grad))
            if gnorm > 10.0:
                grad *= 10.0 / gnorm
            m_adam = b1 * m_adam + (1.0 - b1) * grad
            v_adam = b2 * v_adam + (1.0 - b2) * (grad * grad)
            m_hat = m_adam / (1.0 - b1 ** step)
            v_hat = v_adam / (1.0 - b2 ** step)
            delta = lr * m_hat / (np.sqrt(v_hat) + eps)
            log_s -= delta[:3]
            trans -= delta[3:6]
            if has_spread:
                trans = trans + (t_mid_side - float(trans @ side_char)) * side_char
            euler -= delta[6:9]
            if has_spread:
                spread = float(
                    np.clip(spread - delta[9], -0.015 * body_extent, 0.10 * body_extent)
                )
            if not is_rigid:
                # Bound aspect-ratio deviation within +/-20% of mean scale
                m_ls = float(log_s.mean())
                log_s = np.clip(log_s, m_ls - 0.20, m_ls + 0.20)

        b_ls, b_tr, b_eu, b_sp = best_state
        R_final, _, _, _ = _small_rot_and_jac(b_eu)
        sc_final = np.exp(b_ls)
        if is_rigid:
            sc_final[:] = float(sc_final.mean())
        return float(best_loss), R_final, sc_final, b_tr, float(b_sp)

    best_v2 = None
    for cand_sc, r_idx, rc, vmap, s_init, t_init, st3d in verified_cands[:2]:
        v2_loss, R_sm, sc_v, t_v, sp_v = refine_v2(rc, vmap, s_init, t_init)
        if best_v2 is None or v2_loss < best_v2[0]:
            best_v2 = (v2_loss, r_idx, rc, R_sm, sc_v, t_v, sp_v, cand_sc, st3d)

    v2_loss, r_idx, rc_best, R_sm, sc_v, t_v, sp_v, v1_sc, st3d = best_v2

    # Assemble 4x4 world matrix on raw mesh
    linear = char_B.T @ R_sm @ np.diag(sc_v) @ rc_best / r_ext
    offset = char_B.T @ t_v - linear @ r_mid
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = linear
    mat[:3, 3] = offset

    # Safety checks: cavity floor for enclosed shells, upper axial cap, and poor-visibility fallback
    scale_eff = float(np.cbrt(max(np.linalg.det(mat[:3, :3]), 1e-18)))
    rot_world = char_B.T @ R_sm @ rc_best
    _, region_center, spans = _region(ctx, part)
    enclosed, floor, _ = _cavity(
        ctx,
        part,
        Surface.cached(mesh),
        Surface.cached(ctx.body),
        pivot,
        rot_world,
        region_center,
        prior_surfaces,
        float(spans.max()),
    )

    diag: dict[str, Any] = {
        "registration": "dense_v2",
        "views": active_views,
        "v1_score": round(float(v1_sc), 3),
        "v2_loss": round(float(v2_loss), 4),
        "v1_stats": st3d,
        "prior_v1_score": round(float(prior_score), 3),
        "minimum_scale": float(floor),
        "relative_scale_vs_prior": round(scale_eff / max(s_prior_raw, 1e-8), 3),
    }
    if has_spread:
        diag["bilateral_spread_m"] = round(float(sp_v), 4)

    # Check visibility/silhouette sanity & dense feature confidence vs prior
    fallback_reason = None
    if (
        st3d.get("dino", 0.0) < 0.16
        or (st3d.get("wear", 0.0) < 0.14 and st3d.get("dino", 0.0) < 0.28)
        or float(v1_sc) < 0.35
        or float(v2_loss) > 0.80
    ):
        fallback_reason = "low dense feature support"
    elif st3d.get("vis", 0.0) < 0.06 and v1_sc < prior_score - 0.15:
        fallback_reason = "insufficient visible dense support"
    elif st3d.get("out", 0.0) > 0.35 and prior_st.get("out", 1.0) + 0.10 < st3d.get("out", 0.0):
        fallback_reason = "dense pose exceeds concept silhouette more than prior"
    elif enclosed and floor > 1.42 * s_prior_raw:
        fallback_reason = "registered aperture outside anatomical scale range"

    cap = upper_axial_cap(ctx, traverse_trunk=True)
    if fallback_reason is None and cap is not None:
        sample_v = rv0[np.linspace(0, len(rv0) - 1, min(2048, len(rv0)), dtype=int)]
        h_new = float(np.quantile(apply(mat, sample_v) @ ctx.up, 0.92))
        h_pri = float(np.quantile(apply(mat_prior, sample_v) @ ctx.up, 0.92))
        if h_new > cap + 0.02 * ctx.scale and h_pri <= cap + 0.02 * ctx.scale:
            fallback_reason = "dense upper envelope exceeds anatomical cap"

    if fallback_reason is not None:
        mat = mat_prior
        sp_v = 0.0
        enclosed = prior_enclosed
        floor = floor_prior
        diag["fallback"] = fallback_reason
    elif is_rigid and enclosed and scale_eff < floor:
        mat = affine(rot_world, floor, apply(mat, pivot), pivot)
        diag["cavity_floor_clamped"] = True

    # Build per-part calibrated View masks for S5 sparse side-view standoff preservation!
    placed_preview = mesh.with_vertices(apply(mat, mesh.vertices))
    if has_spread and abs(sp_v) > 1e-6:
        placed_preview = placed_preview.with_vertices(
            placed_preview.vertices + (sp_v * paired_signs)[:, None] * side_world[None, :]
        )
    ph_placed = state.renderer.upload_mesh(placed_preview)
    part_views: list[View] = []
    for vn in state.view_names:
        _, a_part, _, _ = state.renderer.render_calibrated(
            [ph_placed], state.view_axes[vn], state.projs_v0[vn], state.img_w, state.img_h
        )
        # Union rendered aligned part with nearby confirmed appearance anchors inside fg
        part_m_s = binary_dilation(a_part, iterations=4)
        anc = part_anchors.get(vn)
        if anc is not None:
            pts_a, _ = anc
            ax = np.clip(np.rint((pts_a[:, 0] + 1.0) * 0.5 * (s_ren - 1.0)).astype(int), 0, s_ren - 1)
            ay = np.clip(np.rint((pts_a[:, 1] + 1.0) * 0.5 * (s_ren - 1.0)).astype(int), 0, s_ren - 1)
            anc_m = np.zeros((s_ren, s_ren), dtype=bool)
            anc_m[ay, ax] = True
            anc_m = binary_dilation(anc_m, iterations=max(4, s_ren // (2 * g)))
            # Keep anchor blobs near the placed silhouette (prevents cross-part leakage)
            near_part = binary_dilation(a_part, iterations=max(12, s_ren // 14))
            part_m_s = part_m_s | (anc_m & near_part)
        part_m_full = (
            np.asarray(
                Image.fromarray(part_m_s.astype(np.uint8) * 255).resize(
                    (state.img_w, state.img_h), Image.Resampling.NEAREST
                )
            )
            > 127
        ) & state.fgs[vn]
        part_views.append(replace(state.calibrated_views[vn], mask=part_m_full))
    state.renderer.release_mesh(ph_placed)
    state.part_views[part.name] = tuple(part_views)

    # Approximate yaw angle relative to prior for diagnostics
    d_rot = rot_world @ R_prior_world.T
    yaw_rad = float(np.arctan2(np.dot(np.cross(ctx.forward, d_rot @ ctx.forward), ctx.up), np.dot(ctx.forward, d_rot @ ctx.forward)))
    yaw_deg = int(round(np.degrees(yaw_rad)))
    return mat, float(sp_v), yaw_deg, enclosed, float(floor), diag, tuple(part_views)
