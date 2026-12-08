"""Domain conventions; all fitting mathematics lives outside the presets."""

from .generic import GenericPreset
from .humanoid import HumanoidPreset
from .quadruped import QuadrupedPreset

__all__ = ["GenericPreset", "HumanoidPreset", "QuadrupedPreset"]
