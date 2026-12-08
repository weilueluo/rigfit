# Benchmarks

Measured results for `rigfit` (`8d78409`, CPU only, zero per-subject tuning) across three dense multi-part Tripo H3.5 PBR assemblies and seven public CC0 multi-species rigs.

All rest and pose crossings are measured with exact closed-set bidirectional edge/triangle predicates against the **unculled** base mesh (`result.reference`). Every display GLB and unculled reference GLB (52 exports total) passed Khronos `glTF-Validator` with 0 errors and verified original skeleton, inverse-bind matrix, and animation-track equivalence (`<1e-6`).

## Tripo H3.5 visual comparisons

Each plate uses fixed orthographic cameras, calibrated three-point AgX studio lighting (`-1.793 EV`), and the source rig's maximum-displacement authored animation key for `Stress Pose`.

### Humanoid Ranger (`pair10`, 4 parts)

![Humanoid Ranger comparison across 2D concept, Tripo H3.5 whole, Blender SW+DT, RSWT+ARAP, and rigfit default](img/comparison_ranger.jpg)

### Quadruped Warhorse (`pair11`, 3 parts)

![Quadruped Warhorse comparison across 2D concept, Tripo H3.5 whole, Blender SW+DT, RSWT+ARAP, and rigfit default](img/comparison_warhorse.jpg)

### Mech Walker (`pair12`, 3 parts)

![Mech Walker comparison across 2D concept, Tripo H3.5 whole, Blender SW+DT, RSWT+ARAP, and rigfit default](img/comparison_mech.jpg)

## Tripo H3.5 measured results

External modular baselines (`Blender SW+DT`, `RSWT + ARAP`) start from a shared four-view placement (`raw_placed`) and report worker-only solve time after input load. Native `rigfit` rows start from raw unplaced meshes and report summed stage time (`place + contact + weights + cull`).

| Subject | Method | Rest total hits ↓ | Rest cloth hits ↓ | Inside p99 mm ↓ | Seam tear mm | Strain p95 % | Worst pose hits ↓ | Runtime s | Status / notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Ranger | `rigfit` Default (`P0+S5+W2+C2`) | **18,761** | **5,903** | **27.0** | 0.000 | 46.3 | **27,448** | 519.3 contact / 651.0 stages | 0 glTF errors; 0.85% base culled |
| Ranger | `rigfit` Vision (`P3+S5+W2+C2`) | 18,761 | 5,903 | 27.0 | 0.000 | 46.3 | 27,448 | 527.9 contact / 649.9 stages | Gated fallback matched `P0` |
| Ranger | `rigfit` Fast (`P0+S2+W2+C2`) | 48,700 | 25,149 | 21.6 | 0.000 | 86.4 | 57,319 | 112.5 contact / 247.7 stages | Vertex-only fallback (`S2`) |
| Ranger | `rigfit` Raw (`P0+S0+W0+C0`) | 39,594 | 21,963 | 88.7 | 0.000 | 0.0 | 46,055 | 10.7 stages | Placement + nearest weights |
| Ranger | Blender SW + DT | 172,251 | 123,487 | 72.4 | 0.000 | 225.7 | 178,081 | 19.0 worker | More hits than input |
| Ranger | RSWT + ARAP | 198,094 | 128,322 | 82.5 | 0.000 | 209.7 | 200,772 | 184.4 worker | Seed fallback on 11 islands |
| Ranger | Blender Cloth Collision | — | — | — | — | — | — | 3,484.0 aborted | Timed out at step 5/15 (16.4 GiB commit) |
| Ranger | pyuipc GPU IPC | — | — | — | — | — | — | 3.2 rejected | Rejected initial state (41,674 witnesses) |
| Ranger | Tripo H3.5 Whole | — | — | — | — | — | — | — | 4.97M tris, 1 mesh, 0 skins, non-swappable |
| Warhorse | `rigfit` Default (`P0+S5+W2+C2`) | **16,519** | **284** | **77.9** | 0.000 | **31.0** | **18,322** | 215.1 contact / 393.9 stages | 0 glTF errors; 3.24% base culled |
| Warhorse | `rigfit` Vision (`P3+S5+W2+C2`) | 22,021 | 5,544 | 188.1 | 0.000 | 13.7 | 24,761 | 175.3 contact / 320.2 stages | Caparison refined; higher hits |
| Warhorse | `rigfit` Fast (`P0+S2+W2+C2`) | 9,598 | 97 | 4.5 | 0.000 | 344.5 | 14,101 | 54.0 contact / 166.0 stages | Lower hits at 344.5% cloth strain |
| Warhorse | `rigfit` Raw (`P0+S0+W0+C0`) | 28,565 | 5,464 | 104.8 | 0.000 | 0.0 | 29,953 | 8.0 stages | Placement + nearest weights |
| Warhorse | Blender SW + DT | 100,231 | 12,727 | 81.3 | 0.000 | 206.6 | 106,176 | 9.2 worker | Crushed caparison/saddle into ribcage |
| Warhorse | RSWT + ARAP | 31,794 | 7,789 | 151.0 | 0.000 | 106.1 | 32,169 | 111.3 worker | Seed fallback on 2 islands |
| Warhorse | Blender Cloth Collision | — | — | — | — | — | — | 3,484.9 aborted | Timed out at step 5/15 (18.4 GiB commit) |
| Warhorse | pyuipc GPU IPC | — | — | — | — | — | — | 1.6 rejected | Rejected initial state (21,290 witnesses) |
| Warhorse | Tripo H3.5 Whole | — | — | — | — | — | — | — | 4.83M tris, 1 mesh, 0 skins, non-swappable |
| Mech | `rigfit` Default (`P0+S5+W2+C2`) | **18,008** | **7,192** | **66.3** | 0.000 | **22.2** | **19,295** | 451.8 contact / 487.3 stages | 0 glTF errors; 0.58% base culled |
| Mech | `rigfit` Vision (`P3+S5+W2+C2`) | 18,008 | 7,192 | 66.3 | 0.000 | 22.2 | 19,295 | 331.4 contact / 368.2 stages | Gated fallback matched `P0` |
| Mech | `rigfit` Fast (`P0+S2+W2+C2`) | 25,071 | 17,251 | 62.9 | 0.000 | 77.8 | 25,663 | 60.3 contact / 165.4 stages | Vertex-only fallback (`S2`) |
| Mech | `rigfit` Raw (`P0+S0+W0+C0`) | 27,419 | 13,204 | 55.1 | 0.000 | 0.0 | 29,524 | 7.3 stages | Placement + nearest weights |
| Mech | Blender SW + DT | 80,256 | 32,941 | 57.4 | 0.000 | 265.7 | 80,793 | 9.6 worker | Carapace collapsed onto head |
| Mech | RSWT + ARAP | 72,711 | 31,030 | 66.6 | 0.000 | 116.3 | 74,465 | 104.8 worker | Seed fallback on 1 island |
| Mech | Blender Cloth Collision | — | — | — | — | — | — | 3,708.0 aborted | Timed out at step 5/15 (19.1 GiB commit) |
| Mech | pyuipc GPU IPC | — | — | — | — | — | — | 1.5 rejected | Rejected initial state (28,016 witnesses) |
| Mech | Tripo H3.5 Whole | — | — | — | — | — | — | — | 4.83M tris, 1 mesh, 0 skins, non-swappable |

### Stage timing breakdown (`rigfit` Default, shared Windows host)

On 77k-vertex Tripo parts executed across 4 concurrent single-threaded Python batch workers (`OMP_NUM_THREADS=1`, `ipctk.set_num_threads(1)`), contact resolution (`S5`) and biharmonic weight transfer (`W2`, SciPy SuperLU) account for almost all stage time, while placement (`P0`) takes 3–5 s and culling (`C2`) takes 8–13 s.

| Subject | Place (`P0`) s | Contact (`S5`) s | Weights (`W2`) s | Cull (`C2`) s | Stage sum s |
|---|---:|---:|---:|---:|---:|
| Ranger (4 parts) | 5.0 | 519.3 | 115.6 | 11.1 | 651.0 |
| Warhorse (3 parts) | 3.7 | 215.1 | 161.9 | 13.2 | 393.9 |
| Mech (3 parts) | 3.4 | 451.8 | 24.4 | 7.8 | 487.3 |

## Multi-species CC0 benchmark (7 assemblies)

All seven public CC0 assemblies ran with the `generic` preset and identical default config (`P0 + S5 + W2 + C2`). `rigfit` reduced rest crossings versus raw placement on **7/7** assemblies (and **10/10** across both suites).

![Multi-species CC0 showcase comparing raw placement and rigfit default across winged dragon, quadruped warhorse, custom-rig mech, and static modular prop](img/multispecies.jpg)

| Assembly | Rig type | Parts | Raw hits | Default hits | Seam tear mm | glTF errors | Stage s (raw / default) |
|---|---|---:|---:|---:|---:|---:|---:|
| `pair01_humanoid_apose_layered` | Humanoid A-pose | 6 | 10,472 | 4,601 | 0.000 | 0 | 3.7 / 68.8 |
| `pair02_humanoid_tpose_armor` | Humanoid T-pose | 5 | 10,239 | 2,513 | 0.000 | 0 | 3.2 / 115.6 |
| `pair03_chibi_vrm_stylized` | Stylized chibi | 4 | 9,708 | 5,818 | 0.000 | 0 | 2.7 / 194.8 |
| `pair04_quadruped_warhorse` | Quadruped horse | 4 | 5,569 | 1,141 | 0.000 | 0 | 0.8 / 32.6 |
| `pair05_dragon_winged_harness` | Hexapodal winged drake | 4 | 3,436 | 1,459 | 0.000 | 0 | 1.6 / 71.7 |
| `pair06_mech_biped_customrig` | Custom utility mech | 5 | 6,741 | 4,062 | 0.000 | 0 | 0.8 / 14.9 |
| `pair07_static_prop_modular` | Static modular prop | 4 | 17,119 | 5,542 | 0.000 | 0 | 0.5 / 34.1 |

## What these numbers do and do not show

- **No fit is mathematically crossing-free at 0 hits across all rigid layers.** Tightly enclosed rigid pieces (boots around shins, saddle over blanket, shoulder pods on joints) stay anatomically attached under bounded similarity tolerances instead of ejecting into empty space; residual contacts are measured and reported.
- **Cloth clearance vs. strain tradeoff.** `S2` on Warhorse reached fewer total hits (`9,598`) than `S5` (`16,519`) by stretching cloth edges to `344.5%` p95 (`992.2%` p99). `S5` keeps Warhorse and Mech cloth p95 strain at `22.2–31.0%`, while tucking the Ranger tunic inside the rigid cuirass lining raises hidden tunic p95 strain to `46.3%` in exchange for cutting `cuirass↔tunic` crossings by 62% and restoring tailored armor proportions.
- **`C2` culling is display-only.** Removing hidden base faces improves rendered appearance under boots and torso armor, but every crossing count in these tables is computed against the full unculled base mesh.
- **Determinism.** Single-threaded BLAS/Open3D/IPC settings (`OMP_NUM_THREADS=1`, `ipctk.set_num_threads(1)`) keep repeated runs on the same machine identical (`rigfit_default` and `rigfit_vision` on Ranger and Mech produced identical GLB SHA-256 digests when `P3` fell back to `P0`). Cross-platform bitwise identity is not guaranteed across different CPU BLAS builds.
