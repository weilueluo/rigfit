from .base import BasePreset

__all__ = ["QuadrupedPreset"]


class QuadrupedPreset(BasePreset):
    """Map dorsal, cranial and four limb regions to source joints."""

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
