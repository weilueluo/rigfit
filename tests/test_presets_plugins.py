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


def test_registry_scope_and_entry_points():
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
