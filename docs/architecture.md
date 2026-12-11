# Architecture

`rigfit` is organized into four clean layers with strict import boundaries verified in CI by `import-linter`:

```text
src/rigfit/
├── core/        # Pure NumPy/SciPy mesh types, exact predicates, transforms, topology
├── codecs/      # Pure-Python glTF 2.0 / GLB (skinned + PBR) and OBJ/STL codecs
├── pipeline/    # 5-stage concept-guided neural assembly & contact fitting engine
└── cli.py       # Unified CLI: `rigfit assemble` and `rigfit inspect`
```

## Layer Boundaries

Three `import-linter` contracts in `.importlinter` enforce clean separation:

| Layer | Allowed | Forbidden |
|---|---|---|
| `rigfit.core` | Standard library, NumPy, SciPy | `codecs`, `pipeline`, `cli`, `torch`, `cv2`, `warp`, `nvdiffrast`, `bpy`, `unreal`, `bridges` |
| `rigfit.codecs` | `rigfit.core`, `pygltflib`, `trimesh`, `Pillow` | `pipeline`, `cli`, `torch`, `cv2`, `warp`, `nvdiffrast`, `bpy`, `unreal`, `bridges` |
| `rigfit` (wheel) | Declared Python + optional `[gpu]` deps | `bridges`, `bpy`, `unreal`, `igl`, `pymeshfix`, `ultralytics` |

Because `rigfit.__init__` lazily imports the GPU pipeline only when `assemble_scene`, `TorchDinoExtractor`, or `NvDiffRenderer` is accessed, importing `rigfit` or running `rigfit inspect` works on lightweight CPU-only environments without PyTorch or CUDA.

## The 5-Stage Neural Assembly Pipeline

### Stage 1 — Camera Calibration & Diffeomorphic Base Warp (`calibrate.py`)
Fits orthographic turnaround cameras (`front`, `left`, `back`, `right`) to the bare 3D base mesh via differentiable silhouette alignment (`nvdiffrast`). When concept art proportions differ slightly from the bare base mesh, a regularized 3D B-spline displacement field softly aligns the base silhouette to the concept before part grounding.

### Stage 2 — Multi-View 3D Grounding & Geometry Classification (`grounding.py`, `sam2_local.py`)
Segments each part across concept views (VLM semantic grounding + local SAM 2 mask refinement), enforces 3D visual-hull consistency across views, extracts front-to-back layer ordering edges and bilateral mirror pairs, and classifies each part purely from 3D/2D geometry:
- **Geometry class:** `rigid` vs. `draped_shell` (hollow open shells that wrap around the base).
- **Attachment topology:** `detached_floating`, `socket_cantilever`, `surface_contact`, or `enclosing_wrap`.

### Stage 3 — Dense DINOv2 Correspondences & Ortho PnP (`dino.py`, `pnp_init.py`)
Renders each unplaced 3D part from a uniform multi-view spherical grid, extracts dense DINOv2 patch descriptors, matches them against the grounded concept regions, and solves closed-form orthographic PnP + RANSAC to recover global 3D orientation (`SO(3)`) and scale without getting trapped in local rotational minima.

### Stage 4 — Joint Typed Pose Optimization (`solve_pose.py`, `kinematics.py`)
Jointly refines all part transforms via differentiable silhouette, depth, and layer-order rendering under an Augmented Lagrangian objective:
- Strict similarity (`Sim(3)`) on rigid and bilaterally mirrored parts (shared reflected transforms).
- Bounded anisotropic scaling on hollow draped shells.
- Deterministic Quality Gate checking tube-limb alignment and silhouette IoU, with automatic exclusion re-seeding and best-iterate rollback.

### Stage 5 — Rigid-Preserving Contact Fitting & Export (`deform.py`, `export.py`, `vol_cage.py`, `warp_bvh.py`, `crossings.py`)
Resolves mesh-to-mesh intersections without crushing hard-surface geometry:
- **Rigid parts:** Preserves exact rigid shape via symmetric `Sim(3)` micro-clearance against Warp GPU BVH signed distances.
- **Hollow draped shells:** Adapts only colliding regions via a rest-anchored volumetric B-spline cage (`vol_cage.py`) followed by localized C++ `ipctk` exact edge/triangle crossing polish (`crossings.py`).
- **Export (`export.py`, pure-Python CPU-safe):** Denormalizes every fitted part back to world space and writes either a single Khronos-validated modular `.glb` (`--output-mode assembled`), separated `base.glb` + `parts/<name>.glb` files with a glTF 2.0 `SE(3)` placement manifest `assembly.json` (`--output-mode parts`, supporting `--part-frame local|world`), or both (`--output-mode both`), preserving the original base skeleton, inverse-bind matrices, animations, and PBR materials.

### Optional Stage 6 — VLM Visual Critic (`critic.py`)
Enabled with `--critic`: renders the assembled turnaround and inspects per-part chirality and orientation, triggering targeted re-solve passes only when a repair strictly improves the critique score.

## Host Bridges

Editor integrations live outside `src/rigfit/` under `bridges/` and communicate strictly via GLB files or subprocess calls:
- `bridges/rigfit-blender/` — GPL-3.0-or-later Blender 4.2+ extension calling `python -m rigfit.cli assemble` in an isolated subprocess.
- `bridges/rigfit-comfyui/` — Apache-2.0 ComfyUI custom nodes (`RigFitAssemble`, `RigFitScanMeshFolder`).
- `bridges/rigfit-unreal/` — Apache-2.0 Unreal Editor Interchange glTF import helper.
