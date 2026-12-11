# SPDX-License-Identifier: GPL-3.0-or-later
"""RigFit Blender 4.2+ Extension and 3.6-4.x Add-on entry point."""

from __future__ import annotations

bl_info = {
    "name": "RigFit",
    "author": "RigFit Contributors",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > RigFit",
    "description": "Fit, bind, and assemble 3D parts onto rigged or static base meshes via RigFit",
    "category": "Rigging",
}

try:
    import bpy
except ImportError:  # pragma: no cover - allows importing runner/bl_info outside Blender
    bpy = None


def _poll_base_object(_self, obj) -> bool:
    return obj.type in {"MESH", "ARMATURE"}


if bpy is not None:

    class RigFitPreferences(bpy.types.AddonPreferences):
        bl_idname = __package__ or __name__

        python_executable: bpy.props.StringProperty(
            name="Python Executable",
            description=(
                "Path to the Python executable (or virtualenv directory) with rigfit "
                "(and optional rigfit-neural) installed"
            ),
            subtype="FILE_PATH",
            default="",
        )
        work_dir: bpy.props.StringProperty(
            name="Working Directory (Optional)",
            description=(
                "Optional folder for exported GLBs and reports; "
                "leave blank to use an auto-cleaned temporary directory"
            ),
            subtype="DIR_PATH",
            default="",
        )
        timeout_seconds: bpy.props.IntProperty(
            name="Subprocess Timeout (s)",
            description="Maximum seconds to wait for rigfit or rigfit-neural",
            default=600,
            min=30,
            max=7200,
        )

        def draw(self, _context):
            layout = self.layout
            layout.prop(self, "python_executable")
            layout.prop(self, "work_dir")
            layout.prop(self, "timeout_seconds")
            layout.operator("rigfit.check_env", text="Verify RigFit Environment", icon="CHECKMARK")

    class RigFitSceneProperties(bpy.types.PropertyGroup):
        base_object: bpy.props.PointerProperty(
            name="Base Object",
            description="Base mesh or armature to fit parts onto (defaults to active object)",
            type=bpy.types.Object,
            poll=_poll_base_object,
        )
        parts_collection: bpy.props.PointerProperty(
            name="Parts Collection",
            description="Collection of part meshes to assemble (or select meshes in 3D View)",
            type=bpy.types.Collection,
        )
        mode: bpy.props.EnumProperty(
            name="Mode",
            description="Choose CPU contact/skinning fit or GPU neural concept assembly",
            items=(
                (
                    "CPU_FIT",
                    "CPU Fit (rigfit)",
                    "Pure-CPU contact solving, skinning transfer, and occlusion culling",
                ),
                (
                    "NEURAL_CONCEPT",
                    "Neural Concept (rigfit-neural)",
                    "GPU concept-turnaround guided multi-part placement and contact fitting",
                ),
            ),
            default="CPU_FIT",
        )
        concept_views_dir: bpy.props.StringProperty(
            name="Concept Views Folder",
            description="Folder containing turnaround PNGs (front.png, left.png, back.png, right.png)",
            subtype="DIR_PATH",
            default="",
        )
        preset: bpy.props.EnumProperty(
            name="Preset",
            description="Rig convention preset",
            items=(
                ("generic", "Generic", "Static or arbitrary rig convention"),
                ("humanoid", "Humanoid", "Humanoid skeleton preset"),
                ("quadruped", "Quadruped", "Quadruped skeleton preset"),
            ),
            default="generic",
        )
        contact_solver: bpy.props.EnumProperty(
            name="Contact",
            description="Contact solver stage",
            items=(
                ("S5", "S5 (Default)", "Layered contact solver with rigid bypass"),
                ("S2", "S2 (AL-PD)", "Augmented Lagrangian projective dynamics contact solver"),
                ("S0", "S0 (None)", "Skip contact deformation"),
            ),
            default="S5",
        )
        weight_solver: bpy.props.EnumProperty(
            name="Weights",
            description="Skinning weight transfer solver",
            items=(
                ("W2", "W2 (RSWT-SPLU)", "Smooth sparse linear weight transfer"),
                ("W3", "W3 (Cholespy)", "Cholesky harmonic weight transfer"),
                ("W0", "W0 (Nearest)", "Nearest-surface weight copy"),
            ),
            default="W2",
        )
        culling_solver: bpy.props.EnumProperty(
            name="Culling",
            description="Hidden base-face culling stage",
            items=(
                ("C2", "C2 (Pose Sweep)", "Pose-swept occlusion ray culling"),
                ("C1", "C1 (Rest Ray)", "Rest-pose occlusion ray culling"),
                ("C0", "C0 (None)", "Disable base-mesh culling"),
            ),
            default="C2",
        )
        preplaced: bpy.props.BoolProperty(
            name="Keep Viewport Placement",
            description="Keep each part's current 3D Viewport placement instead of auto-placing",
            default=True,
        )
        neural_device: bpy.props.EnumProperty(
            name="Device",
            description="Compute device for rigfit-neural",
            items=(
                ("cuda", "CUDA", "Run rigfit-neural on GPU"),
                ("cpu", "CPU", "Run rigfit-neural on CPU"),
            ),
            default="cuda",
        )
        neural_critic: bpy.props.BoolProperty(
            name="Run VLM Critic",
            description="Run optional Stage 6 visual critic after neural assembly",
            default=False,
        )

        # Environment & run readout fields
        env_status: bpy.props.StringProperty(default="")
        rigfit_available: bpy.props.BoolProperty(default=False)
        rigfit_neural_available: bpy.props.BoolProperty(default=False)
        last_status: bpy.props.StringProperty(default="")
        last_summary: bpy.props.StringProperty(default="")
        last_crossings_before: bpy.props.IntProperty(default=-1)
        last_crossings_after: bpy.props.IntProperty(default=-1)
        last_p99_penetration_mm: bpy.props.FloatProperty(default=-1.0)
        last_removed_faces: bpy.props.IntProperty(default=-1)
        last_duration_s: bpy.props.FloatProperty(default=-1.0)
        last_output_path: bpy.props.StringProperty(default="")


def _all_classes() -> tuple:
    from . import operators, ui

    return (
        RigFitPreferences,
        RigFitSceneProperties,
        *operators.CLASSES,
        *ui.CLASSES,
    )


def register():
    if bpy is None:
        raise RuntimeError("RigFit Blender add-on can only be registered inside Blender")
    for cls in _all_classes():
        bpy.utils.register_class(cls)
    bpy.types.Scene.rigfit = bpy.props.PointerProperty(type=RigFitSceneProperties)


def unregister():
    if bpy is None:
        return
    if hasattr(bpy.types.Scene, "rigfit"):
        del bpy.types.Scene.rigfit
    for cls in reversed(_all_classes()):
        bpy.utils.unregister_class(cls)
