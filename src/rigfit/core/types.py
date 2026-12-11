"""Values shared by solvers and codecs. Geometric arrays own read-only storage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Animation",
    "AssemblySpec",
    "Asset",
    "ContactReport",
    "CullResult",
    "FitConfig",
    "FitReport",
    "FitResult",
    "Material",
    "Mesh",
    "PartSpec",
    "PlacementResult",
    "Skeleton",
    "SkinResult",
    "SkinWeights",
    "StageContext",
    "Target",
    "Texture",
    "Track",
    "View",
    "VisionResult",
]


def _array(value, dtype=None, *, finite=True):
    a = np.array(value, dtype=dtype, order="C", copy=True)
    if finite and not np.isfinite(a).all():
        raise ValueError("array contains nonfinite values")
    a.setflags(write=False)
    return a


def _indices(value, width, n=None):
    a = np.asarray(value)
    if a.size == 0:
        return _array(np.empty((0, width)), np.int32)
    if a.ndim != 2 or a.shape[1] != width or a.dtype.kind not in "iu" or a.min() < 0:
        raise ValueError(f"expected nonnegative integer indices of shape (n, {width})")
    if a.max() > np.iinfo(np.int32).max or (n is not None and a.max() >= n):
        raise ValueError("index outside mesh")
    return _array(a, np.int32)


def _affines(value):
    a = _array(value, float)
    if a.ndim != 3 or a.shape[1:] != (4, 4) or not np.allclose(a[:, 3], [0, 0, 0, 1]):
        raise ValueError("expected affine matrices of shape (n, 4, 4)")
    return a


@dataclass(frozen=True, slots=True, eq=False)
class SkinWeights:
    """Joint palette indices and four or eight float or normalized integer influences."""

    joints: NDArray
    weights: NDArray

    def __post_init__(self):
        j, w = np.asarray(self.joints), np.asarray(self.weights)
        if j.ndim != 2 or j.shape != w.shape or j.shape[1] not in (4, 8):
            raise ValueError("joints and weights must share shape (n, 4) or (n, 8)")
        if j.dtype.kind not in "iu" or np.any(j < 0) or np.any(j > 65535):
            raise ValueError("joint index outside uint16 range")
        if w.dtype.kind != "f" and w.dtype not in (np.uint8, np.uint16):
            raise ValueError("weights must be floats, uint8 or uint16")
        object.__setattr__(self, "joints", _array(j, np.uint16))
        object.__setattr__(self, "weights", _array(w))
        if np.any(w < 0) or not np.allclose(self.values.sum(axis=1), 1, atol=1e-5):
            raise ValueError("skin weights must be nonnegative and sum to one per vertex")

    @property
    def values(self):
        w = self.weights
        return w.astype(float) / np.iinfo(w.dtype).max if w.dtype.kind == "u" else w

    def dense(self, joint_count: int):
        out = np.zeros((len(self.joints), joint_count))
        np.add.at(out, (np.arange(len(out))[:, None], self.joints), self.values)
        return out


@dataclass(frozen=True, slots=True, eq=False)
class Texture:
    data: bytes
    mime_type: str
    sampler: Mapping[str, Any] | None = None
    name: str = ""


@dataclass(frozen=True, slots=True, eq=False)
class Material:
    """PBR descriptor; texture indices refer to this material's local palette."""

    definition: Mapping[str, Any] = field(default_factory=dict)
    textures: tuple[Texture, ...] = ()

    @property
    def opaque(self) -> bool:
        extensions = self.definition.get("extensions", {})
        transmission = {"KHR_materials_transmission", "KHR_materials_diffuse_transmission"}
        return self.definition.get(
            "alphaMode", "OPAQUE"
        ) == "OPAQUE" and not transmission.intersection(extensions)

    @property
    def double_sided(self) -> bool:
        return bool(self.definition.get("doubleSided", False))


@dataclass(frozen=True, slots=True, eq=False)
class Mesh:
    vertices: NDArray
    faces: NDArray
    name: str = "mesh"
    skin: SkinWeights | None = None
    attributes: Mapping[str, NDArray] = field(default_factory=dict)
    materials: tuple[Material, ...] = ()
    material_ids: NDArray | None = None
    _extent: float | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        v = _array(self.vertices, float)
        if v.ndim != 2 or v.shape[1] != 3 or not len(v):
            raise ValueError("vertices must have shape (n, 3), n > 0")
        f = _indices(self.faces, 3, len(v))
        if self.skin is not None and len(self.skin.joints) != len(v):
            raise ValueError("skin and vertex counts differ")
        attrs = {k: _array(a) for k, a in self.attributes.items()}
        if any(len(a) != len(v) for a in attrs.values()):
            raise ValueError("attribute and vertex counts differ")
        ids = self.material_ids
        if ids is None:
            ids = np.full(len(f), 0 if self.materials else -1, dtype=int)
        ids = np.asarray(ids)
        if (
            ids.shape != (len(f),)
            or ids.dtype.kind not in "iu"
            or np.any(ids < -1)
            or np.any(ids >= len(self.materials))
        ):
            raise ValueError("invalid face material indices")
        for key, value in (
            ("vertices", v),
            ("faces", f),
            ("attributes", MappingProxyType(attrs)),
            ("materials", tuple(self.materials)),
            ("material_ids", _array(ids, np.int32)),
        ):
            object.__setattr__(self, key, value)

    def with_vertices(self, vertices, *, normals=None) -> Mesh:
        """Replace positions; omit stale lighting frames unless normals are supplied."""
        attrs = {k: a for k, a in self.attributes.items() if k not in ("NORMAL", "TANGENT")}
        if normals is not None:
            attrs["NORMAL"] = normals
        return replace(self, vertices=vertices, attributes=attrs)

    @property
    def extent(self) -> float:
        ext = self._extent
        if ext is None:
            ext = float(np.ptp(self.vertices, axis=0).max())
            object.__setattr__(self, "_extent", ext)
        return ext


@dataclass(frozen=True, slots=True, eq=False)
class Skeleton:
    """Palette order is stable. Parents index the palette; -1 denotes a root."""

    names: tuple[str, ...]
    parents: NDArray
    rest_local: NDArray
    inverse_bind_matrices: NDArray | None = None

    def __post_init__(self):
        names = tuple(self.names)
        n = len(names)
        p = np.asarray(self.parents)
        a = _affines(self.rest_local)
        if (
            not n
            or len(set(names)) != n
            or len(a) != n
            or p.shape != (n,)
            or p.dtype.kind not in "iu"
            or np.any(p < -1)
            or np.any(p >= n)
        ):
            raise ValueError("invalid joint names, parents or rest matrices")
        object.__setattr__(self, "parents", _array(p, np.int32))
        object.__setattr__(self, "rest_local", a)
        object.__setattr__(self, "names", names)
        g = self.globals()
        ibm = _affines(
            np.linalg.inv(g) if self.inverse_bind_matrices is None else self.inverse_bind_matrices
        )
        if len(ibm) != n:
            raise ValueError("one inverse bind matrix required per joint")
        object.__setattr__(self, "inverse_bind_matrices", ibm)

    def globals(self, local=None):
        mats = self.rest_local if local is None else _affines(local)
        if len(mats) != len(self.names):
            raise ValueError("pose palette differs from skeleton")
        out = np.empty_like(mats)
        done = set()
        for i in range(len(mats)):
            chain = []
            while i >= 0 and i not in done:
                if i in chain:
                    raise ValueError("joint parent cycle")
                chain.append(i)
                i = self.parents[i]
            for j in reversed(chain):
                p = self.parents[j]
                out[j] = mats[j] if p < 0 else out[p] @ mats[j]
                done.add(j)
        return out

    def palette(self, local=None):
        return self.globals(local) @ self.inverse_bind_matrices


@dataclass(frozen=True, slots=True, eq=False)
class Track:
    joint: int
    path: str
    times: NDArray
    values: NDArray
    interpolation: str = "LINEAR"

    def __post_init__(self):
        t, v = _array(self.times, float), _array(self.values, float)
        if self.path not in ("translation", "scale", "rotation"):
            raise ValueError(f"unsupported animation path: {self.path}")
        if self.interpolation not in ("LINEAR", "STEP", "CUBICSPLINE"):
            raise ValueError(f"unsupported interpolation: {self.interpolation}")
        n = len(t) * (3 if self.interpolation == "CUBICSPLINE" else 1)
        if (
            t.ndim != 1
            or not len(t)
            or t[0] < 0
            or np.any(np.diff(t) <= 0)
            or v.shape != (n, 4 if self.path == "rotation" else 3)
        ):
            raise ValueError("invalid animation keyframes")
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "values", v)


@dataclass(frozen=True, slots=True, eq=False)
class Animation:
    name: str
    tracks: tuple[Track, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Asset:
    meshes: tuple[Mesh, ...]
    skeleton: Skeleton | None = None
    animations: tuple[Animation, ...] = ()
    culled: bool = False
    base_mesh_count: int = 1

    def __post_init__(self):
        object.__setattr__(self, "meshes", tuple(self.meshes))
        if not self.meshes:
            raise ValueError("an asset needs a mesh")
        if not 1 <= self.base_mesh_count <= len(self.meshes):
            raise ValueError("invalid number of base meshes")
        n = len(self.skeleton.names) if self.skeleton else 0
        if any(m.skin is not None and (not n or np.any(m.skin.joints >= n)) for m in self.meshes):
            raise ValueError("mesh references a missing joint")
        if any(not 0 <= t.joint < n for clip in self.animations for t in clip.tracks):
            raise ValueError("animation references a missing joint")


@dataclass(frozen=True, slots=True, eq=False)
class View:
    """Orthographic world-to-pixel rows (x, y). The ray points towards the scene."""

    name: str
    projection: NDArray | None = None
    mask: NDArray | None = None
    foreground: NDArray | None = None
    image: NDArray | None = None
    direction: NDArray | None = None
    visible_only: bool = False
    base_foreground: NDArray | None = None
    occluder: NDArray | None = None

    def __post_init__(self):
        if self.projection is None:
            if self.name not in ("front", "back", "left", "right") or self.direction is not None:
                raise ValueError("uncalibrated views require a cardinal name and no direction")
        else:
            p = _array(self.projection, float)
            if p.shape != (2, 4) or np.linalg.matrix_rank(p[:, :3]) != 2:
                raise ValueError("view requires two independent affine projection rows")
            ray = np.cross(*p[:, :3]) if self.direction is None else _array(self.direction, float)
            length = np.linalg.norm(ray)
            if (
                ray.shape != (3,)
                or not length
                or not np.allclose(
                    p[:, :3] @ (ray / length), 0, atol=np.linalg.norm(p[:, :3]) * 1e-8
                )
            ):
                raise ValueError("view direction must lie in the projection null space")
            object.__setattr__(self, "projection", p)
            object.__setattr__(self, "direction", _array(ray / length))
        for key in ("mask", "foreground", "image", "base_foreground", "occluder"):
            value = getattr(self, key)
            if value is not None:
                object.__setattr__(self, key, _array(value, None if key == "image" else bool))
        sizes = set()
        for m in (self.mask, self.foreground, self.base_foreground, self.occluder):
            if m is not None:
                if m.ndim != 2 or not all(m.shape):
                    raise ValueError("observation masks must be nonempty pixel planes")
                sizes.add(m.shape)
        if self.image is not None:
            if self.image.ndim != 3 or self.image.shape[2] not in (3, 4):
                raise ValueError("expected an RGB or RGBA image")
            sizes.add(self.image.shape[:2])
        if len(sizes) > 1:
            raise ValueError("observation arrays must share pixel coordinates")


@dataclass(frozen=True, slots=True, eq=False)
class PartSpec:
    name: str
    mesh: Mesh | Asset | str | Path
    mode: str = "seat"
    bone: str | None = None
    anchor: str | tuple[float, float, float] | None = None
    bone_chain: tuple[str, ...] = ()
    over: tuple[str, ...] = ()
    region: str | None = None
    mirror_bone: str | None = None
    source_forward: tuple[float, float, float] | None = None
    preplaced: bool = False
    enclose: bool | None = None
    wall_pairs: tuple[tuple[int, int], ...] = ()
    views: tuple[View, ...] = ()
    exemplar: NDArray | None = None
    layer: int = 0
    bones: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.name or self.name == "base":
            raise ValueError("part needs a name other than 'base'")
        for key in ("bone_chain", "over", "wall_pairs", "views", "bones"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        if self.bones and self.bone_chain:
            raise ValueError("specify region bones or a directed bone_chain, not both")
        if not isinstance(self.layer, int) or self.layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        if self.exemplar is not None:
            image = _array(self.exemplar)
            if image.ndim != 3 or image.shape[-1] not in (3, 4) or not all(image.shape):
                raise ValueError("exemplar must be a nonempty RGB or RGBA image")
            object.__setattr__(self, "exemplar", image)
        if len(self.views) > 4 or len({v.name for v in self.views}) != len(self.views):
            raise ValueError("expected at most four distinctly named views")
        if self.wall_pairs:
            ids = _indices(
                self.wall_pairs, 2, len(self.mesh.vertices) if isinstance(self.mesh, Mesh) else None
            )
            if np.any(ids[:, 0] == ids[:, 1]) or len(np.unique(ids[:, 1])) != len(ids):
                raise ValueError("wall pairs require distinct inner vertices and nonself pairs")
            object.__setattr__(self, "wall_pairs", tuple(map(tuple, ids.tolist())))


@dataclass(frozen=True, slots=True, eq=False)
class AssemblySpec:
    base: Mesh | Asset | str | Path
    parts: tuple[PartSpec, ...]
    preset: object = "generic"
    sockets: Mapping[str, tuple[float, float, float]] = field(default_factory=dict)
    up: tuple[float, float, float] = (0, 0, 1)
    forward: tuple[float, float, float] = (0, -1, 0)

    def __post_init__(self):
        object.__setattr__(self, "parts", tuple(self.parts))
        if len({p.name for p in self.parts}) != len(self.parts):
            raise ValueError("duplicate part name")
        object.__setattr__(
            self, "sockets", MappingProxyType({k: tuple(v) for k, v in self.sockets.items()})
        )


@dataclass(frozen=True, slots=True, eq=False)
class FitConfig:
    """Solver names or instances. Distances are fractions of the base's longest extent."""

    placement: object = "P0"
    contact: object = "S5"
    weights: object = "W2"
    culling: object = "C2"
    vision: object = "masks"
    preset: object | None = None
    codec: object | None = None
    gap_ratio: float = 0.0015
    cull_distance_ratio: float = 0.04
    harmonize_ratio: float = 0.004
    contact_iterations: int = 20
    influences: int = 4
    sweep_degrees: float = 20.0
    fit_pose: NDArray | None = None
    poses: tuple[NDArray, ...] = ()
    qa: bool = True

    def __post_init__(self):
        for x in (
            self.gap_ratio,
            self.cull_distance_ratio,
            self.harmonize_ratio,
            self.sweep_degrees,
        ):
            if not np.isfinite(x) or x < 0:
                raise ValueError(
                    "relative distances and sweep angle must be finite and nonnegative"
                )
        if self.contact_iterations < 1 or self.influences not in (4, 8):
            raise ValueError("expected positive iteration count and four or eight influences")
        if self.fit_pose is not None:
            object.__setattr__(self, "fit_pose", _affines(self.fit_pose))
        object.__setattr__(self, "poses", tuple(_affines(p) for p in self.poses))


@dataclass(frozen=True, slots=True, eq=False)
class Target:
    center: NDArray
    points: NDArray
    axis: NDArray
    joint: int | None = None
    mirror_joint: int | None = None
    chain: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class StageContext:
    body: Mesh
    bind_body: Mesh
    skeleton: Skeleton | None
    palette: NDArray | None
    poses: tuple[NDArray, ...]
    colliders: tuple[Mesh, ...]
    posed_colliders: tuple[tuple[Mesh, ...], ...]
    target: Target
    up: NDArray
    forward: NDArray
    config: FitConfig
    yieldable: tuple[str, ...] = ()
    lined_supports: tuple[str, ...] = ()
    observations: VisionResult | None = None

    @property
    def scale(self):
        return self.body.extent

    @property
    def shell_gap_ratio(self):
        return self.config.gap_ratio * (1 + 1.5 * len(self.yieldable))


@dataclass(frozen=True, slots=True, eq=False)
class VisionResult:
    views: tuple[View, ...]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class PlacementResult:
    mesh: Mesh | None
    transform: NDArray | None
    status: str = "placed"
    instances: tuple[tuple[int, int, int], ...] = ()
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    vertex_joints: NDArray | None = None
    enclosed: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class ContactReport:
    """A clearance measurement. Set diagnostics['needs_hint'] to abstain before binding."""

    mesh: Mesh
    iterations: int
    max_violation_m: float
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class SkinResult:
    mesh: Mesh
    fitted: Mesh
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class CullResult:
    display: Mesh
    reference: Mesh
    removed: NDArray
    poses_sampled: int


@dataclass(frozen=True, slots=True, eq=False)
class FitReport:
    status: str
    parts: Mapping[str, Any]
    qa: Mapping[str, Any]
    culling: Mapping[str, Any]


@dataclass(frozen=True, slots=True, eq=False)
class FitResult:
    reference: Asset
    display: Asset
    placements: Mapping[str, PlacementResult]
    contacts: Mapping[str, ContactReport]
    skins: Mapping[str, SkinResult]
    report: FitReport
