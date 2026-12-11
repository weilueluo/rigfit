"""End-to-end concept-guided GPU multi-view 3D part placement & contact deformation pipeline."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from rigfit.pipeline.calibrate import calibrate_base_to_concepts
from rigfit.pipeline.common import (
    NvDiffRenderer,
    build_gpu_mesh,
    compute_scene_normalization,
    load_pair_scene,
    split_disjoint_bilateral_pair,
    unit,
)
from rigfit.pipeline.critic import critique_assembly_stage6
from rigfit.pipeline.deform import deform_contact_stage5
from rigfit.pipeline.dino import TorchDinoExtractor
from rigfit.pipeline.export import (
    VALID_OUTPUT_MODES,
    VALID_PART_FRAMES,
    OutputMode,
    PartExportInfo,
    PartFrame,
    export_assembled_glb,
    export_separated_parts,
    mirror_proper_rotation,
)
from rigfit.pipeline.grounding import ground_parts_multiview
from rigfit.pipeline.solve_pose import (
    _detect_tube_axis,
    _local_base_limb_axis,
    build_posed_meshes,
    mirror_map_from_poses,
    solve_poses_stages3_4,
)

__all__ = ["TorchDinoExtractor", "assemble_scene", "solve_stages3_4_with_quality_gate"]


def solve_stages3_4_with_quality_gate(
    base_gpu,
    parts_gpu: dict,
    cal: dict,
    gr,
    up: np.ndarray,
    fwd: np.ndarray,
    ren: NvDiffRenderer,
    extractor: TorchDinoExtractor | None = None,
    n_stage4_steps: int = 280,
    repair_overrides: dict[str, dict] | None = None,
    run_qg: bool = True,
    device: str = "cuda",
) -> dict:
    """Run Stages 3-4 with deterministic QualityGate re-seed check (shared by production & bench)."""
    b_v = base_gpu.mesh.vertices.astype(np.float32)
    b_n = base_gpu.norms_full.detach().cpu().numpy().astype(np.float32)
    b_ext_g = float(np.linalg.norm(b_v.max(0) - b_v.min(0)))

    def _quality_gate_overrides(poses_in: dict) -> dict[str, dict]:
        ov: dict[str, dict] = {}
        for pn in gr.part_order:
            p = poses_in[pn]
            gm = parts_gpu[pn]
            u_t = _detect_tube_axis(gm, device=device)
            if u_t is not None:
                u_t_eff = u_t.copy()
                if p.flip_raw_x:
                    u_t_eff[0] = -u_t_eff[0]
                ext_vec_p = (gm.mesh.vertices.max(0) - gm.mesh.vertices.min(0)) * p.scale
                ext_p = float(np.max(ext_vec_p))
                lumen_p = 0.5 * float(np.min(ext_vec_p))
                u_l = _local_base_limb_axis(
                    b_v,
                    p.trans,
                    max(0.60 * ext_p, 0.08 * b_ext_g),
                    base_norms_np=b_n,
                    base_bvh=base_gpu.bvh_local,
                    lumen_rad=lumen_p,
                    base_is_watertight=base_gpu.is_watertight,
                )
                if u_l is not None:
                    ang_deg = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(p.rot @ u_t_eff, u_l))), 0.0, 1.0))))
                    if ang_deg > 35.0:
                        ov[pn] = {"exclude_R": p.rot.copy()}
                        print(f"  [QualityGate] Flagged '{pn}': tube-limb angle={ang_deg:.1f} deg > 35 deg", flush=True)
                        continue
            n_vis_views = sum(1 for m in gr.parts[pn].masks_union.values() if int(m.sum()) >= 60)
            if n_vis_views >= 2 and p.stage4_iou < 0.18:
                ov[pn] = {"exclude_R": p.rot.copy()}
                print(f"  [QualityGate] Flagged '{pn}': collapsed Stage 4 IoU={p.stage4_iou:.3f} < 0.18", flush=True)
        return ov

    def _pose_quality_score(poses_in: dict) -> float:
        sc = 0.0
        for pn in gr.part_order:
            p = poses_in[pn]
            sc += float(p.stage4_iou) - 0.0015 * min(float(p.ray_crossings), 200.0)
            u_t = _detect_tube_axis(parts_gpu[pn], device=device)
            if u_t is not None:
                u_t_eff = u_t.copy()
                if p.flip_raw_x:
                    u_t_eff[0] = -u_t_eff[0]
                ext_vec_p = (parts_gpu[pn].mesh.vertices.max(0) - parts_gpu[pn].mesh.vertices.min(0)) * p.scale
                ext_p = float(np.max(ext_vec_p))
                lumen_p = 0.5 * float(np.min(ext_vec_p))
                u_l = _local_base_limb_axis(
                    b_v,
                    p.trans,
                    max(0.60 * ext_p, 0.08 * b_ext_g),
                    base_norms_np=b_n,
                    base_bvh=base_gpu.bvh_local,
                    lumen_rad=lumen_p,
                    base_is_watertight=base_gpu.is_watertight,
                )
                if u_l is not None:
                    sc += 0.45 * (abs(float(np.dot(p.rot @ u_t_eff, u_l))) ** 2)
        return sc

    poses_cur = solve_poses_stages3_4(
        base_gpu, parts_gpu, cal, gr, up, fwd, ren,
        extractor=extractor, n_steps=n_stage4_steps, repair_overrides=repair_overrides, device=device,
    )
    if run_qg and repair_overrides is None:
        qg_ov = _quality_gate_overrides(poses_cur)
        if qg_ov:
            poses_alt = solve_poses_stages3_4(
                base_gpu, parts_gpu, cal, gr, up, fwd, ren,
                extractor=extractor, n_steps=n_stage4_steps, repair_overrides=qg_ov, device=device,
            )
            q1, q2 = _pose_quality_score(poses_cur), _pose_quality_score(poses_alt)
            if q2 > q1 + 0.01:
                print(f"  [QualityGate] Re-seed ACCEPTED ({q1:.3f} -> {q2:.3f})", flush=True)
                poses_cur = poses_alt
            else:
                print(f"  [QualityGate] Re-seed rejected ({q2:.3f} <= {q1:.3f}); keeping original", flush=True)
    return poses_cur


def _assemble_scene_impl(
    scene_dir: str | Path,
    out_dir: str | Path,
    extractor: TorchDinoExtractor | None = None,
    ren: NvDiffRenderer | None = None,
    n_stage4_steps: int = 280,
    n_stage5_steps: int = 130,
    run_critic: bool = False,
    allow_repair: bool = False,
    device: str = "cuda",
    output_mode: OutputMode = "assembled",
    part_frame: PartFrame = "local",
) -> dict:
    """Run Stages 1-5 (+ deterministic Quality Gate & optional Stage 6 critic) on one scene directory."""
    if output_mode not in VALID_OUTPUT_MODES:
        raise ValueError(f"Invalid output_mode {output_mode!r}; expected one of {VALID_OUTPUT_MODES}")
    if part_frame not in VALID_PART_FRAMES:
        raise ValueError(f"Invalid part_frame {part_frame!r}; expected one of {VALID_PART_FRAMES}")

    t_total = time.perf_counter()
    pdir = Path(scene_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    cache_dir = odir / "cache"

    if extractor is None:
        extractor = TorchDinoExtractor(device=device)
    if ren is None:
        ren = NvDiffRenderer(device=device)

    print(f"\n==================== RIGFIT-NEURAL: {pdir.name} ====================", flush=True)
    base_m_orig, base_asset, raw_parts_orig, concepts, up, fwd = load_pair_scene(pdir)
    scene_norm = compute_scene_normalization(base_m_orig)
    base_m = scene_norm.normalize_mesh(base_m_orig, recenter_scene=True)
    raw_parts = {k: scene_norm.normalize_mesh(m, recenter_scene=False) for k, m in raw_parts_orig.items()}
    base_gpu = build_gpu_mesh(base_m, "base", center=False, device=device)
    parts_gpu = {k: build_gpu_mesh(m, k, center=True, device=device) for k, m in raw_parts.items()}

    # Stage 1: Multi-view camera calibration
    t0 = time.perf_counter()
    cal = calibrate_base_to_concepts(base_gpu, concepts, up, fwd, extractor, ren, img_size=512, device=device)
    t_s1 = time.perf_counter() - t0
    print(f"  [Stage 1] Calibrated 4 views in {t_s1:.2f}s", flush=True)

    # Stage 2: Visual part grounding + local SAM 2.1 segmentation + albedo/epipolar leak hygiene
    t0 = time.perf_counter()
    gr = ground_parts_multiview(cal, parts_gpu, ren, cache_dir=cache_dir, save_proof=odir / "stage2_masks.png")
    t_s2 = time.perf_counter() - t0
    print(f"  [Stage 2] Grounded {len(gr.part_order)} parts (layer_edges={gr.layer_edges}) in {t_s2:.2f}s", flush=True)

    # Disjoint bilateral-pair splitting when a single part GLB packs two mirrored halves
    split_bilateral_parts: set[str] = set()
    for pname in gr.part_order:
        if gr.parts[pname].instance_count == 2 and pname in parts_gpu:
            half_m = split_disjoint_bilateral_pair(parts_gpu[pname].mesh, parts_gpu[pname])
            if half_m is not None:
                parts_gpu[pname] = build_gpu_mesh(half_m, pname, center=True, device=device)
                split_bilateral_parts.add(pname)
                print(
                    f"  [Stage 2->3] Split disjoint bilateral pair '{pname}' -> single half "
                    f"({len(half_m.faces)} tris) for independent scale + mirror spacing",
                    flush=True,
                )

    up_u = unit(up).astype(np.float32)
    fwd_u = unit(fwd - up_u * float(np.dot(fwd, up_u))).astype(np.float32)
    side_u = unit(np.cross(up_u, fwd_u)).astype(np.float32)
    b_v = base_m.vertices.astype(np.float32)
    mid_side = float(np.dot(0.5 * (b_v.min(0) + b_v.max(0)), side_u))

    def _run_345(overrides: dict[str, dict] | None, tag: str, run_qg: bool = False):
        t34 = time.perf_counter()
        poses_cur = solve_stages3_4_with_quality_gate(
            base_gpu, parts_gpu, cal, gr, up, fwd, ren,
            extractor=extractor, n_stage4_steps=n_stage4_steps,
            repair_overrides=overrides, run_qg=run_qg, device=device,
        )
        dt34 = time.perf_counter() - t34
        placed = build_posed_meshes(parts_gpu, poses_cur, side_u, mid_side)
        def_cur = deform_contact_stage5(
            base_m, placed, cal, gr, ren,
            n_cage_steps=n_stage5_steps,
            run_ipctk_polish=True,
            save_proof=odir / f"stage5_{tag}.png",
            device=device,
            poses=poses_cur,
            mirror_of=mirror_map_from_poses(poses_cur),
        )
        return poses_cur, def_cur, dt34

    poses, def_res, t_s34 = _run_345(None, "final", run_qg=True)

    critic = None
    repaired = False
    if run_critic:
        critic = critique_assembly_stage6(
            base_m, def_res.meshes, gr.part_order, cal, ren,
            cache_path=cache_dir / "stage6_critic_pass1.json",
            device=device,
            mirror_of=mirror_map_from_poses(poses),
        )
        if allow_repair:
            overrides: dict[str, dict] = {}
            for pn, pc in critic.parts.items():
                if pc.score <= 6:
                    if pc.status == "flipped_chirality" and poses[pn].mirror_pair:
                        overrides[pn] = {"force_flip": not poses[pn].flip_raw_x}
                    elif pc.status == "wrong_rotation":
                        overrides[pn] = {"exclude_R": poses[pn].rot.copy()}
            if overrides:
                print(f"  [Stage 6] Auto-repair triggered for: {list(overrides.keys())}", flush=True)
                poses2, def_res2, _ = _run_345(overrides, "repair")
                critic2 = critique_assembly_stage6(
                    base_m, def_res2.meshes, gr.part_order, cal, ren,
                    cache_path=cache_dir / "stage6_critic_pass2.json",
                    device=device,
                    mirror_of=mirror_map_from_poses(poses2),
                )
                mean1 = sum(p.score for p in critic.parts.values()) / max(len(critic.parts), 1)
                mean2 = sum(p.score for p in critic2.parts.values()) / max(len(critic2.parts), 1)
                if (critic2.overall_score, mean2) > (critic.overall_score, mean1):
                    print(
                        f"  [Stage 6] Repair ACCEPTED ({critic.overall_score}->{critic2.overall_score}, "
                        f"mean {mean1:.2f}->{mean2:.2f})",
                        flush=True,
                    )
                    poses, def_res, critic = poses2, def_res2, critic2
                    repaired = True
                    (odir / "stage5_repair.png").replace(odir / "stage5_final.png")
                else:
                    print(
                        f"  [Stage 6] Repair REJECTED ({critic2.overall_score} <= {critic.overall_score}); "
                        "keeping pass 1",
                        flush=True,
                    )

    final_world_meshes = [scene_norm.denormalize_mesh(m) for m in def_res.meshes]
    glb_path: Path | None = None
    if output_mode in ("assembled", "both"):
        glb_path = export_assembled_glb(
            base_m_orig,
            final_world_meshes,
            odir / f"{pdir.name}_assembled.glb",
            skeleton=base_asset.skeleton,
            animations=base_asset.animations,
        )

    sep_out: dict | None = None
    if output_mode in ("parts", "both"):
        mirror_map = mirror_map_from_poses(poses)
        part_export_info: dict[str, PartExportInfo] = {}
        for m in final_world_meshes:
            src_name = mirror_map.get(m.name, m.name)
            pose = poses.get(src_name)
            dinfo = def_res.part_info.get(m.name)
            rot_sol = None
            if pose is not None:
                rot_sol = (
                    mirror_proper_rotation(pose.rot, side_u)
                    if m.name in mirror_map
                    else np.asarray(pose.rot, dtype=np.float64)
                )
            shift_norm = np.asarray(dinfo.rigid_fit_shift, dtype=np.float64) if dinfo else np.zeros(3)
            shift_world = shift_norm * float(scene_norm.scale)
            part_export_info[m.name] = PartExportInfo(
                source_part=f"{src_name}.glb",
                mirror_of=mirror_map.get(m.name),
                kinematic_class=dinfo.kinematic_class if dinfo else "rigid",
                attachment_mode=dinfo.attachment_mode if dinfo else "surface_contact",
                deformed=bool(dinfo.deformed) if dinfo else False,
                rotation_solver=rot_sol,
                stage4_scale=tuple(float(s) for s in pose.scale) if pose is not None else None,
                flip_raw_x=bool(pose.flip_raw_x) if pose is not None else False,
                split_bilateral=src_name in split_bilateral_parts,
                stage5r_scale=float(dinfo.rigid_fit_scale) if dinfo else 1.0,
                stage5r_shift_solver_m=(
                    float(shift_world[0]),
                    float(shift_world[1]),
                    float(shift_world[2]),
                ),
            )
        sep_out = export_separated_parts(
            base_m_orig,
            final_world_meshes,
            odir,
            scene_name=pdir.name,
            part_frame=part_frame,
            skeleton=base_asset.skeleton,
            animations=base_asset.animations,
            base_source_path=pdir / "base.glb",
            base_asset=base_asset,
            part_info=part_export_info,
            layer_edges=gr.layer_edges,
            side_axis=side_u,
        )

    total_s = time.perf_counter() - t_total

    report = {
        "pair": pdir.name,
        "output_mode": output_mode,
        "part_frame": part_frame if sep_out is not None else None,
        "glb": str(glb_path) if glb_path is not None else None,
        "assembly_manifest": str(sep_out["manifest_path"]) if sep_out is not None else None,
        "parts_dir": str(sep_out["parts_dir"]) if sep_out is not None else None,
        "part_files": (
            {k: str(v) for k, v in sep_out["part_files"].items()}
            if sep_out is not None
            else None
        ),
        "total_s": round(total_s, 2),
        "stage1_s": round(t_s1, 2),
        "stage2_s": round(t_s2, 2),
        "stage3_4_s": round(t_s34, 2),
        "stage5_s": round(def_res.timing_s.get("total_s", 0.0), 2),
        "crossings_before": def_res.total_before,
        "crossings_after": def_res.total_after,
        "crossings_by_pair": def_res.crossings_after,
        "layer_edges": gr.layer_edges,
        "repaired": repaired,
        "critic_overall": critic.overall_score if critic else None,
        "critic_parts": {
            k: {"score": v.score, "status": v.status, "issue": v.issue}
            for k, v in critic.parts.items()
        } if critic else None,
    }
    (odir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_label = (
        f"{glb_path.name} + {sep_out['manifest_path'].name}"
        if glb_path is not None and sep_out is not None
        else glb_path.name
        if glb_path is not None
        else sep_out["manifest_path"].name
    )
    print(
        f"  [DONE] {pdir.name}: crossings {def_res.total_before}->{def_res.total_after}, "
        f"total={total_s:.1f}s -> {out_label}",
        flush=True,
    )
    return report


def assemble_scene(
    scene_dir: str | Path,
    out_dir: str | Path,
    extractor: TorchDinoExtractor | None = None,
    ren: NvDiffRenderer | None = None,
    n_stage4_steps: int = 280,
    n_stage5_steps: int = 130,
    run_critic: bool = False,
    allow_repair: bool = False,
    device: str = "cuda",
    output_mode: OutputMode = "assembled",
    part_frame: PartFrame = "local",
) -> dict:
    """Run Stages 1-5 (+ deterministic Quality Gate & optional Stage 6 critic) with clean GPU teardown."""
    try:
        return _assemble_scene_impl(
            scene_dir, out_dir,
            extractor=extractor, ren=ren,
            n_stage4_steps=n_stage4_steps, n_stage5_steps=n_stage5_steps,
            run_critic=run_critic, allow_repair=allow_repair, device=device,
            output_mode=output_mode, part_frame=part_frame,
        )
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
