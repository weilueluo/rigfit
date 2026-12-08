import numpy as np
import pytest

from rigfit.core.topology import join_meshes
from rigfit.core.transforms import evaluate, pose_samples
from rigfit.core.types import (
    AssemblySpec,
    Asset,
    FitConfig,
    Mesh,
    Skeleton,
    SkinWeights,
    StageContext,
)
from rigfit.presets import GenericPreset


@pytest.fixture
def context():
    def make(base, part, *, config=None, preset=None):
        config = config or FitConfig()
        asset = Asset((base,)) if isinstance(base, Mesh) else base
        spec = AssemblySpec(asset, (part,))
        sk = asset.skeleton
        p = sk.palette(config.fit_pose) if sk else None
        bind = asset.meshes[0]
        body = evaluate(bind, p)
        poses = pose_samples(asset, config)
        target = (preset or GenericPreset()).target(spec, part, body, sk, p)
        return StageContext(
            body,
            bind,
            sk,
            p,
            poses,
            (body,),
            tuple((evaluate(bind, p),) for p in poses),
            target,
            np.array(spec.up, float),
            np.array(spec.forward, float),
            config,
        )

    return make


@pytest.fixture
def box():
    def make(center=(0, 0, 0), size=(1, 1, 1), name="box"):
        corners = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            float,
        )
        faces = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ]
        return Mesh(corners * np.array(size) / 2 + center, faces, name)

    return make


@pytest.fixture
def cylinder():
    def make(radius=1.0, height=2.0, n=36):
        angle = 2 * np.pi * np.arange(n) / n
        ring = radius * np.column_stack((np.cos(angle), np.sin(angle)))
        xyz = np.vstack(
            [np.column_stack((ring, np.full(n, z))) for z in (-height / 2, height / 2)]
            + [[[0, 0, -height / 2], [0, 0, height / 2]]]
        )
        faces = []
        for i in range(n):
            j = (i + 1) % n
            faces.extend(
                ((i, j, j + n), (i, j + n, i + n), (2 * n, j, i), (2 * n + 1, i + n, j + n))
            )
        return Mesh(xyz, faces)

    return make


def _rig(box, names, parents, heads):
    mats = np.repeat(np.eye(4)[None], len(names), axis=0)
    mats[:, :3, 3] = heads
    local = mats.copy()
    meshes = []
    for i, p in enumerate(parents):
        if p >= 0:
            local[i] = np.linalg.solve(mats[p], mats[i])
        m = box(heads[i], (0.24, 0.32, 0.28))
        j = np.zeros((len(m.vertices), 4), np.uint16)
        j[:, 0] = i
        w = np.zeros_like(j, dtype=np.uint8)
        w[:, 0] = 255
        meshes.append(Mesh(m.vertices, m.faces, skin=SkinWeights(j, w)))
    return Asset((join_meshes(meshes, "body"),), Skeleton(names, parents, local))


@pytest.fixture
def humanoid(box):
    return _rig(
        box,
        ("Hips", "Spine", "Head", "LeftFoot", "RightFoot"),
        [-1, 0, 1, 0, 0],
        [(0, 0, 0.8), (0, 0, 1.1), (0, 0, 1.6), (0.2, 0, 0.1), (-0.2, 0, 0.1)],
    )


@pytest.fixture
def quadruped(box):
    return _rig(
        box,
        ("spine", "neck", "head", "front_leg_l", "front_leg_r", "hind_leg_l", "hind_leg_r"),
        [-1, 0, 1, 0, 0, 0, 0],
        [
            (0, 0, 0.8),
            (0, -0.4, 1),
            (0, -0.7, 1.1),
            (0.2, -0.4, 0.4),
            (-0.2, -0.4, 0.4),
            (0.2, 0.4, 0.4),
            (-0.2, 0.4, 0.4),
        ],
    )


@pytest.fixture
def rigid_shell(box):
    return box(size=(1.03, 1.03, 1.03), name="shell")


@pytest.fixture
def seam():
    return Mesh(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [3, 4, 5]]
    )
