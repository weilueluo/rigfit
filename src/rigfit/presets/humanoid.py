from .base import BasePreset

__all__ = ["HumanoidPreset"]


class HumanoidPreset(BasePreset):
    """Map rig roles without changing the source A-pose or T-pose."""

    aliases = {
        "hips": ("pelvis", "root_hips", "J_Bip_C_Hips"),
        "spine": ("spine_01", "spine1", "J_Bip_C_Spine"),
        "chest": ("spine_03", "spine2", "upperChest", "J_Bip_C_Chest"),
        "head": ("J_Bip_C_Head",),
        "neck": ("neck_01", "J_Bip_C_Neck"),
    }
    for side, short in (("left", "l"), ("right", "r")):
        for role, mixamo, ue, vrm, smpl in (
            ("foot", "Foot", "foot", "Foot", "ankle"),
            ("toe", "ToeBase", "ball", "ToeBase", "foot"),
            ("thigh", "UpLeg", "thigh", "UpperLeg", "hip"),
            ("shin", "Leg", "calf", "LowerLeg", "knee"),
            ("arm", "Arm", "upperarm", "UpperArm", "shoulder"),
            ("forearm", "ForeArm", "lowerarm", "LowerArm", "elbow"),
            ("hand", "Hand", "hand", "Hand", "wrist"),
        ):
            aliases[f"{side}_{role}"] = (
                f"{side}{mixamo}",
                f"{ue}_{short}",
                f"J_Bip_{short.upper()}_{vrm}",
                f"{short}_{smpl}",
                f"{side}_{smpl}",
                f"{role}.{short}",
                f"{side}{vrm}",
            )
    regions = {
        "crown": "head",
        "torso": "chest",
        "waist": "hips",
        "left_ankle": "left_foot",
        "right_ankle": "right_foot",
    }
    opposites = {"left_foot": "right_foot", "right_foot": "left_foot"}
    static_regions = {
        "head": (("height", 0.85, 1.0),),
        "chest": (("height", 0.55, 0.8),),
        "hips": (("height", 0.4, 0.6),),
        "left_foot": (("height", 0.0, 0.15), ("side", 0.5, 1.0)),
        "right_foot": (("height", 0.0, 0.15), ("side", 0.0, 0.5)),
    }
