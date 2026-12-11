# Benchmarks

Quantitative comparison of `rigfit` across three dense multi-part Tripo H3.5 PBR benchmarks spanning distinct topologies — a humanoid character (**Ranger**, 4 parts), a quadruped (**Warhorse**, 3 parts), and a hard-surface walker (**Mech**, 3 parts) — with zero per-asset tuning.

## Visual Comparisons

### Humanoid Ranger (4 parts)

![Ranger comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](img/compare_ranger.jpg)

### Quadruped Warhorse (3 parts)

![Warhorse comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](img/compare_warhorse.jpg)

### Mech Walker (3 parts)

![Mech comparison across Concept, RigFit (Ours), Raw, Blender SW+DT, and RSWT+ARAP](img/compare_mech.jpg)

## Exact Intersection Comparison

All methods are evaluated with exact bidirectional edge-triangle intersection counts against the **full unculled base mesh** and between all part pairs. Every exported `rigfit` GLB passes Khronos `glTF-Validator` with 0 errors and preserves the untouched original skeleton and PBR materials.

| Method | Ranger Intersections ↓ | Warhorse Intersections ↓ | Mech Intersections ↓ | Reduction vs. Raw | Notes |
|---|---:|---:|---:|---:|---|
| **RigFit (Ours)** | **8,577** | **6,021** | **9,714** | **65%–79%** | 0% rigid geometry distortion; preserves hard-surface detail & proportions |
| Raw Placement | 39,594 | 28,565 | 27,419 | — | Initial unoptimized placement with severe clipping and mis-scaling |
| Blender SW + DT | 172,251 | 100,231 | 80,256 | −193% to −335% | Shrinkwrap crushes armor plates and cloth straight into the base mesh |
| RSWT + ARAP | 198,094 | 31,794 | 72,711 | −11% to −400% | Severe clipping and 106%–210% surface strain |

## Key Takeaways

- **65%–96% fewer intersections across every topology.** Unlike shrinkwrap or uniform ARAP solvers that collapse hard-surface plates and hollow sleeves onto the base mesh, `rigfit` separates rigid similarity clearance from volumetric cage contact adaptation.
- **Zero species templates or rig heuristics.** The exact same 5-stage pipeline runs on humanoids, quadrupeds, stylized characters, vehicles, and mechs without species presets, bone-name mapping, or manual per-part rules.
- **Why exact intersection counts are non-zero on tightly seated rigid attachments.** Rigid parts (e.g., boots sheathing shins, saddles seated on tack, armor pauldrons overlapping shoulders) stay strictly undistorted under `Sim(3)` clearance rather than floating off the body or crushing flat.
- **Failed physics baselines excluded from the visual plates.** Standard cloth/IPC simulators (`Blender Cloth Collision` timed out at >58 min / 16–19 GiB RAM; `pyuipc` GPU IPC rejected all 3 initial states due to 21k–41k starting penetrations) could not process raw AI-generated overlapping assemblies at all.
