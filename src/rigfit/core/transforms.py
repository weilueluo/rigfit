"""Rigid transforms, linear blend skinning and joint-local pose sampling."""

from dataclasses import replace

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation, Slerp

from .topology import unit, vertex_normals
from .types import Animation, Mesh, Skeleton

__all__ = [
    "animate",
    "apply",
    "decompose",
    "evaluate",
    "lbs",
    "mirror",
    "pose_samples",
    "se3_exp",
    "se3_log",
    "so3_exp",
    "so3_log",
    "transform_mesh",
    "trs",
]


def so3_exp(rotvec):
    return Rotation.from_rotvec(rotvec).as_matrix()


def so3_log(matrix):
    return Rotation.from_matrix(matrix).as_rotvec()


def _skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def se3_exp(twist):
    """Exponential of [translation velocity, angular velocity]."""
    t = np.asarray(twist, float)
    a = np.zeros((4, 4))
    a[:3, :3], a[:3, 3] = _skew(t[3:]), t[:3]
    return expm(a)


def se3_log(matrix):
    r = so3_log(matrix[:3, :3])
    theta = np.linalg.norm(r)
    a = _skew(r)
    c = 1 / 12 if theta < 1e-5 else (1 - theta / (2 * np.tan(theta / 2))) / theta**2
    return np.r_[(np.eye(3) - a / 2 + c * a @ a) @ matrix[:3, 3], r]


def apply(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def mirror(center, normal):
    n = unit(normal)
    if not np.any(n):
        raise ValueError("mirror plane needs a nonzero normal")
    a = np.eye(4)
    a[:3, :3] -= 2 * np.outer(n, n)
    a[:3, 3] = center - a[:3, :3] @ center
    return a


def transform_mesh(m: Mesh, matrix) -> Mesh:
    linear = matrix[:3, :3]
    attrs = dict(m.attributes)
    sign = np.sign(np.linalg.det(linear))
    if not sign:
        raise ValueError("singular mesh transform")
    if "NORMAL" in attrs:
        attrs["NORMAL"] = unit(attrs["NORMAL"] @ np.linalg.inv(linear))
    if "TANGENT" in attrs:
        t = attrs["TANGENT"]
        attrs["TANGENT"] = np.column_stack((unit(t[:, :3] @ linear.T), sign * t[:, 3]))
    return replace(
        m,
        vertices=apply(matrix, m.vertices),
        attributes=attrs,
        faces=m.faces[:, [0, 2, 1]] if sign < 0 else m.faces,
    )


def lbs(vertices, skin, palette):
    if skin is None:
        return np.asarray(vertices)
    if palette is None:
        raise ValueError("skinned mesh needs a joint palette")
    mats = np.einsum("nk,nkij->nij", skin.values, palette[skin.joints, :3])
    return np.einsum("nij,nj->ni", mats[:, :, :3], vertices) + mats[:, :, 3]


def evaluate(mesh: Mesh, palette) -> Mesh:
    if mesh.skin is None:
        return mesh
    xyz = lbs(mesh.vertices, mesh.skin, palette)
    return mesh.with_vertices(xyz, normals=vertex_normals(xyz, mesh.faces))


def trs(t, r, s):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(r).as_matrix() * s
    m[:3, 3] = t
    return m


def decompose(m):
    lin = m[:3, :3]
    scale = np.linalg.norm(lin, axis=0)
    scale[0] *= np.sign(np.linalg.det(lin))
    if np.any(scale == 0) or not np.allclose((lin / scale).T @ (lin / scale), np.eye(3), atol=1e-5):
        raise ValueError("joint transform cannot be decomposed into TRS")
    return m[:3, 3], Rotation.from_matrix(lin / scale).as_quat(), scale


def _sample(track, time):
    t, v = track.times, track.values
    cubic = track.interpolation == "CUBICSPLINE"
    values = v[1::3] if cubic else v
    i = max(0, t.searchsorted(time, side="right") - 1)
    if time <= t[0] or i == len(t) - 1 or track.interpolation == "STEP":
        return values[i]
    dt = t[i + 1] - t[i]
    u = (time - t[i]) / dt
    if cubic:
        a = (2 * u**3 - 3 * u * u + 1) * values[i] + (u**3 - 2 * u * u + u) * dt * v[3 * i + 2]
        b = (-2 * u**3 + 3 * u * u) * values[i + 1] + (u**3 - u * u) * dt * v[3 * i + 3]
        return unit(a + b) if track.path == "rotation" else a + b
    if track.path == "rotation":
        return Slerp(t[i : i + 2], Rotation.from_quat(v[i : i + 2]))(time).as_quat()
    return (1 - u) * v[i] + u * v[i + 1]


def animate(skeleton: Skeleton, clip: Animation, time: float):
    local = skeleton.rest_local.copy()
    updates = {}
    for track in clip.tracks:
        if track.joint not in updates:
            updates[track.joint] = list(decompose(local[track.joint]))
        updates[track.joint][("translation", "rotation", "scale").index(track.path)] = _sample(
            track, time
        )
    for j, parts in updates.items():
        local[j] = trs(*parts)
    return local


def pose_samples(asset, config):
    """Sample supplied poses, all clip key times, or a deterministic joint sweep."""
    sk = asset.skeleton
    if sk is None:
        if config.poses or config.fit_pose is not None:
            raise ValueError("static base cannot accept joint poses")
        return ()
    if config.poses:
        return tuple(sk.palette(loc) for loc in config.poses)
    if asset.animations:
        return tuple(
            sk.palette(animate(sk, clip, float(t)))
            for clip in asset.animations
            for t in np.unique(np.concatenate([tr.times for tr in clip.tracks]))
        )
    poses = []
    for j in np.flatnonzero(sk.parents >= 0):
        for sign in (-1, 1):
            loc = sk.rest_local.copy()
            axis = np.eye(3)[np.abs(unit(loc[j, :3, 3])).argmin()]
            loc[j, :3, :3] = loc[j, :3, :3] @ so3_exp(
                sign * np.deg2rad(config.sweep_degrees) * axis
            )
            poses.append(sk.palette(loc))
    return tuple(poses) if config.sweep_degrees else ()
