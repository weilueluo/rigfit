# rigfit-neural

Optional CUDA bridge for **concept-guided multi-part 3D assembly** from turnaround art + unplaced 3D part meshes.

`rigfit-neural` stays outside the pure-CPU `rigfit` core package (enforced by `.importlinter`) so `rigfit` remains free of PyTorch, CUDA, OpenCV, and cloud API dependencies.

## Pipeline (5 stages + deterministic Quality Gate)

1. **Stage 1 — Camera Calibration & Base Warp (`calibrate.py`):** DINOv2 mutual-nearest-neighbor RANSAC + differentiable `nvdiffrast` refinement aligns right-handed orthographic turnaround views (`front`, `left`, `back`, `right`) to the bare 3D base mesh, applying a diffeomorphic cubic B-spline warp (`det(J) >= 0.60`) whenever concept proportions differ from the bare mesh.
2. **Stage 2 — Multi-View Grounding & 3D Consensus (`grounding.py`):** Visual part localization (with RGB local-axis triads) + local CUDA SAM 2.1 segmentation, visibility-aware 3D visual-hull consistency carving, lighting-invariant bare-base leak pruning, true-enclosure layer ordering, positive-evidence bilateral pair detection, and filename-free geometric classification (`kinematic_class`: `rigid` vs. `draped_shell`; `attachment_mode`: `detached_floating`, `socket_cantilever`, `surface_contact`, `enclosing_wrap`).
3. **Stage 3 — Dense UV-Template Matching & Global Pose Init (`pnp_init.py`, `solve_pose.py`):** 18-view dense DINOv2 mutual-nearest-neighbor correspondences + closed-form orthographic PnP / RANSAC combined with 24 octahedral candidates and batched GPU visual-hull/silhouette screening + full-texture appearance & oriented-edge scoring.
4. **Stage 4 — Typed Kinematic Augmented Lagrangian Optimization (`kinematics.py`, `solve_pose.py`):** Single-pass Z-buffered differentiable multi-part rendering under a 4-term objective (`L_sil + L_photo + L_al + L_kin`) with Hestenes-Powell Augmented Lagrangian dual ascent, enforcing strict isotropic `Sim(3)` on rigid/mirrored parts, bounded anisotropy (`< 1.25x`) on draped shells, and zero inward seating pull on floating or cantilevered parts, followed by a deterministic Quality Gate (`critic.py`).
5. **Stage 5 — Rigid-Bypass Contact Fitting & Monotonic Rollback (`deform.py`):** Rigid parts and mirror pairs completely bypass `VolumetricCage` and welded vertex distortion (0% geometry distortion, with optional bounded 6-DoF rigid micro-seating only on deeply buried surface-contact parts), while acting as static collision walls for `draped_shell` garments adapted via rest-anchored Stable Neo-Hookean cages, C2-smooth welded layer clearance, exact `ipctk` crossing polish, and a per-part + global monotonic rollback guard.

## Licensing notice

This bridge's source code is licensed under [Apache-2.0](LICENSE). However, it depends on NVIDIA's `nvdiffrast` differentiable rasterizer, which is licensed separately under the **NVIDIA Source Code License (non-commercial research use only)**. The core `rigfit` package has zero dependency on `nvdiffrast` or `rigfit-neural`.

## Usage

Set `GEMINI_API_KEY` (for Stage 2 initial visual grounding; cached locally afterwards):

```console
pip install -e bridges/rigfit-neural
rigfit-neural path/to/scene_dir --out path/to/output_dir
```

Expected scene directory layout:

```text
scene_dir/
├── meta.json          # {"up_axis": "+Z", "forward_axis": "-Y"}
├── base.glb           # bare base mesh (character, creature, vehicle, furniture, etc.)
├── views/
│   ├── front.png
│   ├── left.png
│   ├── back.png
│   └── right.png
└── parts_raw/
    ├── part_a.glb
    └── part_b.glb
```
