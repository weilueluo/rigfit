# SPDX-License-Identifier: GPL-3.0-or-later
"""3D Viewport Sidebar N-panel for RigFit."""

from __future__ import annotations

import bpy


class RIGFIT_PT_main_panel(bpy.types.Panel):
    """Minimal 3D Viewport N-panel under the RigFit tab."""

    bl_label = "RigFit"
    bl_idname = "RIGFIT_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RigFit"

    def draw(self, context):
        layout = self.layout
        props = context.scene.rigfit

        inputs = layout.box()
        inputs.label(text="Scene Inputs", icon="OUTLINER_OB_ARMATURE")
        inputs.prop(props, "base_object", text="Base")
        inputs.prop(props, "parts_collection", text="Parts")
        if props.parts_collection is None:
            inputs.label(text="Tip: or select part meshes in 3D View", icon="INFO")

        mode_box = layout.box()
        mode_box.label(text="Assembly Mode", icon="MODIFIER")
        mode_box.prop(props, "mode", text="")

        if props.mode == "CPU_FIT":
            col = mode_box.column(align=True)
            col.prop(props, "preset", text="Preset")
            col.prop(props, "contact_solver", text="Contact")
            col.prop(props, "weight_solver", text="Weights")
            col.prop(props, "culling_solver", text="Culling")
            col.prop(props, "preplaced", text="Keep Viewport Placement")
        else:
            col = mode_box.column(align=True)
            col.prop(props, "concept_views_dir", text="Concept Views")
            col.prop(props, "neural_device", text="Device")
            col.prop(props, "neural_critic", text="Run VLM Critic")

        actions = layout.column(align=True)
        run_row = actions.row()
        run_row.scale_y = 1.4
        run_row.operator("rigfit.assemble", text="Assemble", icon="PLAY")
        actions.operator("rigfit.check_env", text="Check Environment", icon="CHECKMARK")

        if props.env_status:
            env_box = layout.box()
            env_icon = "CHECKMARK" if props.rigfit_available else "ERROR"
            env_box.label(text=props.env_status, icon=env_icon)

        if props.last_status:
            status_box = layout.box()
            icon = (
                "CHECKMARK"
                if props.last_status in {"fitted", "completed"}
                else "ERROR"
                if props.last_status == "error"
                else "INFO"
            )
            status_box.label(text=f"Status: {props.last_status}", icon=icon)

            if props.last_crossings_before >= 0 and props.last_crossings_after >= 0:
                status_box.label(
                    text=(
                        f"Crossings: {props.last_crossings_before}"
                        f" -> {props.last_crossings_after}"
                    )
                )
            if props.last_p99_penetration_mm >= 0.0:
                status_box.label(
                    text=f"p99 Penetration: {props.last_p99_penetration_mm:.2f} mm"
                )
            if props.last_removed_faces >= 0:
                status_box.label(text=f"Culled Faces: {props.last_removed_faces}")
            if props.last_duration_s >= 0.0:
                status_box.label(text=f"Elapsed: {props.last_duration_s:.1f}s")
            if props.last_summary:
                status_box.label(text=props.last_summary)


CLASSES = (RIGFIT_PT_main_panel,)
