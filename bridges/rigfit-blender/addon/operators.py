# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender operators for RigFit environment verification and GLB round-trip assembly."""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path

import bpy
from mathutils import Matrix

from . import runner

OUTPUT_COLLECTION_NAME = "RigFit_Output"


def _addon_package() -> str:
    return __package__ or "rigfit_blender"


def _get_preferences(context):
    addon = context.preferences.addons.get(_addon_package())
    return addon.preferences if addon is not None else None


def _resolve_blender_path(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    return bpy.path.abspath(text) if text.startswith("//") else text


def _collect_base_objects(base_obj, excluded: set) -> list:
    objects = []

    def _add(obj) -> None:
        if obj is not None and obj not in objects and obj not in excluded:
            objects.append(obj)

    if base_obj.type == "ARMATURE":
        _add(base_obj)
        stack = list(base_obj.children)
        while stack:
            child = stack.pop(0)
            if child.type == "MESH":
                _add(child)
            stack.extend(child.children)
    elif base_obj.type == "MESH":
        _add(base_obj)
        if base_obj.parent is not None and base_obj.parent.type == "ARMATURE":
            _add(base_obj.parent)
        for mod in base_obj.modifiers:
            if mod.type == "ARMATURE" and mod.object is not None:
                _add(mod.object)
    return objects


def _resolve_inputs(context, props) -> tuple[list, list]:
    part_objects = []
    if props.parts_collection is not None:
        part_objects = [
            obj for obj in props.parts_collection.all_objects if obj.type == "MESH"
        ]

    base_obj = props.base_object
    if base_obj is None:
        active = context.active_object
        if active is not None and active.type in {"MESH", "ARMATURE"}:
            base_obj = active

    if base_obj is None:
        raise ValueError("Pick a Base object (Mesh or Armature) or make it active.")

    part_set = set(part_objects)
    base_objects = _collect_base_objects(base_obj, excluded=part_set)
    if not any(obj.type == "MESH" for obj in base_objects):
        raise ValueError(
            f"Base object '{base_obj.name}' has no mesh geometry to export."
        )

    base_set = set(base_objects)
    if not part_objects:
        part_objects = [
            obj
            for obj in context.selected_objects
            if obj.type == "MESH" and obj not in base_set
        ]
    else:
        part_objects = [obj for obj in part_objects if obj not in base_set]

    if not part_objects:
        raise ValueError(
            "Pick a Parts collection containing mesh objects, or select part meshes in the viewport."
        )

    return base_objects, part_objects


@contextlib.contextmanager
def _preserve_scene_selection(context):
    view_layer = context.view_layer
    prev_active = view_layer.objects.active
    prev_selected = [obj for obj in view_layer.objects if obj.select_get()]
    prev_mode = context.mode
    if prev_mode != "OBJECT" and prev_active is not None:
        bpy.ops.object.mode_set(mode="OBJECT")
    try:
        yield
    finally:
        for obj in view_layer.objects:
            obj.select_set(False)
        for obj in prev_selected:
            if obj.name in view_layer.objects:
                obj.select_set(True)
        if prev_active is not None and prev_active.name in view_layer.objects:
            view_layer.objects.active = prev_active


def _export_objects_glb(context, objects: list, filepath: Path, *, export_skins: bool) -> Path:
    view_layer = context.view_layer
    hidden_state = []
    try:
        for obj in view_layer.objects:
            obj.select_set(False)

        for obj in objects:
            if obj.name not in view_layer.objects:
                raise ValueError(
                    f"Object '{obj.name}' is not in the active View Layer and cannot be exported."
                )
            was_hidden_vp = obj.hide_viewport
            was_hidden = obj.hide_get()
            hidden_state.append((obj, was_hidden_vp, was_hidden))
            if was_hidden_vp:
                obj.hide_viewport = False
            if was_hidden:
                obj.hide_set(False)
            obj.select_set(True)

        view_layer.objects.active = objects[0]
        filepath.parent.mkdir(parents=True, exist_ok=True)
        result = bpy.ops.export_scene.gltf(
            filepath=str(filepath.resolve()),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_skins=export_skins,
            export_animations=export_skins,
        )
        if "FINISHED" not in result:
            raise RuntimeError(f"glTF export failed for {filepath.name}: {result}")
        return filepath.resolve()
    finally:
        for obj, was_hidden_vp, was_hidden in hidden_state:
            obj.hide_set(was_hidden)
            obj.hide_viewport = was_hidden_vp


def _get_or_create_output_collection(scene):
    collection = bpy.data.collections.get(OUTPUT_COLLECTION_NAME)
    if collection is None:
        collection = bpy.data.collections.new(OUTPUT_COLLECTION_NAME)
    if collection.name not in scene.collection.children:
        scene.collection.children.link(collection)
    return collection


def _import_glb_into_output_collection(context, glb_path: Path) -> list:
    output_col = _get_or_create_output_collection(context.scene)
    existing = set(bpy.data.objects)
    result = bpy.ops.import_scene.gltf(filepath=str(glb_path.resolve()))
    if "FINISHED" not in result:
        raise RuntimeError(f"glTF import failed for {glb_path.name}: {result}")

    imported = [obj for obj in bpy.data.objects if obj not in existing]
    for obj in imported:
        for col in list(obj.users_collection):
            if col != output_col:
                col.objects.unlink(obj)
        if obj.name not in output_col.objects:
            output_col.objects.link(obj)
    return imported


def _import_separated_assembly_into_output_collection(context, manifest_path: Path) -> list:
    manifest = runner.load_assembly_manifest(manifest_path)
    all_imported: list = []

    all_imported.extend(
        _import_glb_into_output_collection(context, manifest["base"]["resolved_file"])
    )

    for part in manifest["parts"]:
        imported = _import_glb_into_output_collection(context, part["resolved_file"])
        roots = [obj for obj in imported if obj.parent is None or obj.parent not in imported]
        mat_blender = Matrix(part["blender_matrix"])
        for root in roots:
            root.matrix_world = mat_blender @ root.matrix_world
            root["rigfit_part_name"] = str(part.get("name", root.name))
            root["rigfit_kinematic_class"] = str(part.get("kinematic_class", "rigid"))
            root["rigfit_attachment_mode"] = str(part.get("attachment_mode", "surface_contact"))
            root["rigfit_deformed"] = bool(part.get("deformed", False))
            root["rigfit_layer_index"] = int(part.get("layer_index", 0))
            if part.get("mirror_of"):
                root["rigfit_mirror_of"] = str(part["mirror_of"])
        if len(roots) == 1 and part.get("name"):
            roots[0].name = str(part["name"])
        all_imported.extend(imported)

    return all_imported


def _store_summary(props, summary: runner.AssemblySummary) -> None:
    props.last_status = summary.status
    props.last_summary = summary.summary_text
    props.last_crossings_before = (
        summary.crossings_before if summary.crossings_before is not None else -1
    )
    props.last_crossings_after = (
        summary.crossings_after if summary.crossings_after is not None else -1
    )
    props.last_duration_s = (
        summary.duration_s if summary.duration_s is not None else -1.0
    )
    primary_out = summary.assembly_manifest or summary.output_glb
    props.last_output_path = str(primary_out) if primary_out else ""


class RIGFIT_OT_check_env(bpy.types.Operator):
    """Verify the configured Python executable and RigFit GPU package availability."""

    bl_idname = "rigfit.check_env"
    bl_label = "Check Environment"
    bl_description = "Verify Python executable and rigfit / CUDA runtime availability"

    def execute(self, context):
        prefs = _get_preferences(context)
        configured = _resolve_blender_path(prefs.python_executable) if prefs else ""
        result = runner.check_environment(configured)

        props = getattr(context.scene, "rigfit", None)
        if props is not None:
            props.env_status = result.summary_text
            props.rigfit_available = result.rigfit_available
            props.gpu_ready = result.gpu_ready

        if result.error:
            self.report({"ERROR"}, result.summary_text)
            return {"CANCELLED"}
        if not result.rigfit_available:
            self.report({"WARNING"}, result.summary_text)
            return {"FINISHED"}
        self.report({"INFO"}, result.summary_text)
        return {"FINISHED"}


class RIGFIT_OT_assemble(bpy.types.Operator):
    """Export Base + Parts as GLBs, invoke `rigfit assemble` via subprocess, and import into RigFit_Output."""

    bl_idname = "rigfit.assemble"
    bl_label = "Assemble"
    bl_description = (
        "Export Base and Parts as GLB, run `rigfit assemble`, and import result into RigFit_Output"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.rigfit
        prefs = _get_preferences(context)
        configured_py = _resolve_blender_path(prefs.python_executable) if prefs else ""
        configured_work = _resolve_blender_path(prefs.work_dir) if prefs else ""
        timeout_s = float(prefs.timeout_seconds) if prefs else 1800.0

        try:
            python_exe = runner.resolve_python_executable(configured_py)
            base_objects, part_objects = _resolve_inputs(context, props)
            views_dir = _resolve_blender_path(props.concept_views_dir)
            if not views_dir:
                raise ValueError("Set Concept Views Folder before running RigFit Assemble.")
        except (FileNotFoundError, ValueError) as exc:
            props.last_status = "error"
            props.last_summary = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        if configured_work:
            work_ctx = contextlib.nullcontext(Path(configured_work).resolve())
        else:
            work_ctx = tempfile.TemporaryDirectory(prefix="rigfit_blender_")

        try:
            with work_ctx as work_raw:
                work_dir = Path(work_raw)
                work_dir.mkdir(parents=True, exist_ok=True)
                parts_dir = work_dir / "parts"
                parts_dir.mkdir(parents=True, exist_ok=True)

                part_names = runner.unique_part_names([obj.name for obj in part_objects])
                exported_parts: list[tuple[str, Path]] = []

                with _preserve_scene_selection(context):
                    base_glb = _export_objects_glb(
                        context,
                        base_objects,
                        work_dir / "base.glb",
                        export_skins=True,
                    )
                    for safe_name, obj in zip(part_names, part_objects, strict=True):
                        part_glb = _export_objects_glb(
                            context,
                            [obj],
                            parts_dir / f"{safe_name}.glb",
                            export_skins=False,
                        )
                        exported_parts.append((safe_name, part_glb))

                opts = runner.AssembleOptions(
                    device=props.device,
                    critic=props.run_critic,
                    output_mode=props.output_mode,
                    part_frame=props.part_frame,
                )
                scene_name = runner.sanitize_name(base_objects[0].name, fallback="scene")
                summary = runner.run_assemble(
                    python_exe,
                    work_dir,
                    base_glb,
                    exported_parts,
                    views_dir,
                    scene_name=scene_name,
                    options=opts,
                    timeout_s=timeout_s,
                )

                _store_summary(props, summary)

                imported: list = []
                if (
                    props.output_mode in ("parts", "both")
                    and summary.assembly_manifest is not None
                    and summary.assembly_manifest.is_file()
                ):
                    imported = _import_separated_assembly_into_output_collection(
                        context, summary.assembly_manifest
                    )
                elif summary.output_glb is not None and summary.output_glb.is_file():
                    imported = _import_glb_into_output_collection(context, summary.output_glb)
                else:
                    raise RuntimeError("RigFit finished without producing an importable output.")

                if imported:
                    for obj in context.view_layer.objects:
                        obj.select_set(False)
                    for obj in imported:
                        if obj.name in context.view_layer.objects:
                            obj.select_set(True)
                    if imported[0].name in context.view_layer.objects:
                        context.view_layer.objects.active = imported[0]
                self.report({"INFO"}, summary.summary_text)
                return {"FINISHED"}
        except Exception as exc:
            props.last_status = "error"
            props.last_summary = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


CLASSES = (
    RIGFIT_OT_check_env,
    RIGFIT_OT_assemble,
)
