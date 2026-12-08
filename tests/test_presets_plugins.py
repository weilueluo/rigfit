from dataclasses import replace
from importlib.metadata import entry_points

import numpy as np
import pytest

from rigfit.core.types import AssemblySpec, PartSpec
from rigfit.ports import Registry
from rigfit.presets import GenericPreset, HumanoidPreset, QuadrupedPreset


def test_aliases_and_sockets(humanoid, quadruped, box):
    p = PartSpec("left", box(), mode="single_boot", bone="foot_l")
    a = AssemblySpec(humanoid, (p,))
    t = HumanoidPreset().target(
        a, p, humanoid.meshes[0], humanoid.skeleton, humanoid.skeleton.palette()
    )
    assert (t.joint, t.mirror_joint) == (3, 4)
    assert QuadrupedPreset().joint(quadruped.skeleton, "left_front_leg") == 3
    p = PartSpec("plug", box(), anchor="socket")
    t = GenericPreset().target(
        AssemblySpec(box(), (p,), sockets={"socket": (1, 2, 3)}), p, box(), None, None
    )
    np.testing.assert_array_equal(t.center, [1, 2, 3])


def test_smpl_ankle_role_preserves_opposite_joint_spelling(humanoid, box):
    sk = replace(
        humanoid.skeleton, names=("pelvis", "left_foot", "right_foot", "left_ankle", "right_ankle")
    )
    part = PartSpec("shell", box(), mode="single_boot", bone="left_ankle")
    target = HumanoidPreset().target(
        AssemblySpec(humanoid, (part,)), part, humanoid.meshes[0], sk, sk.palette()
    )
    assert (target.joint, target.mirror_joint) == (3, 4)


def test_registry_scope_and_entry_points(monkeypatch):
    monkeypatch.setenv("FAL_API_KEY", "offline-registry-fixture")
    r = Registry()
    custom = GenericPreset()
    r.register("presets", "fixture", custom)
    assert r.resolve("presets", "fixture") is custom
    assert r.resolve("presets", custom) is custom
    assert "fixture" not in Registry().names("presets")
    for group in r.groups:
        assert entry_points(group="rigfit." + group)
    with pytest.raises(TypeError):
        r.resolve("presets", object())
    for group in r.groups:
        for name in Registry().names(group):
            assert r.resolve(group, name) is not None
