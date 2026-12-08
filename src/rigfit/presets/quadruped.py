from .base import BasePreset

__all__ = ["QuadrupedPreset"]


class QuadrupedPreset(BasePreset):
    """Map dorsal, cranial and four limb regions to source joints."""

    static_regions = {
        "spine": (("height", 0.65, 1.0), ("length", 0.25, 0.75)),
        "head": (("height", 0.5, 1.0), ("length", 0.8, 1.0)),
        "neck": (("height", 0.6, 1.0), ("length", 0.65, 0.85)),
    }

    aliases = {
        "spine": ("back", "spine_01", "withers"),
        "neck": ("neck_01",),
        "head": ("skull",),
        "hips": ("pelvis", "rump"),
    }
    for side, short in (("left", "l"), ("right", "r")):
        for end, alt in (("front", "fore"), ("hind", "rear")):
            aliases[f"{side}_{end}_leg"] = (
                f"{end}_leg_{short}",
                f"{alt}leg.{short}",
                f"{side}{end}leg",
                f"{alt}_{short}",
            )
    regions = {"saddle": "spine", "caparison": "spine", "chamfron": "head", "withers": "spine"}
