# Benchmarks

Measured results for `rigfit` (`2a63da0`, CPU only, zero per-subject tuning) across three dense multi-part Tripo H3.5 PBR assemblies and seven public CC0 multi-species rigs.

All rest and pose crossings are measured with exact closed-set bidirectional edge/triangle predicates against the **unculled** base mesh (`result.reference`). Every display GLB and unculled reference GLB passed Khronos `glTF-Validator` with 0 errors.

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
| Ranger | `rigfit` Default (`P0+S5+W2+C2`) | **25,460** | **6,967** | **44.3** | 0.000 | **31.6** | **41,413** | 113.4 contact / 737.8 stages | 0 glTF errors; 1.11% base culled |
| Ranger | `rigfit` Vision (`P3+S5+W2+C2`) | 25,460 | 6,967 | 44.3 | 0.000 | 31.6 | 41,413 | 98.4 contact / 738.6 stages | Gated fallback matched `P0` |
| Ranger | `rigfit` Fast (`P0+S2+W2+C2`) | 231,769 | 206,875 | 24.5 | 0.000 | 585.0 | 232,140 | 188.9 contact / 557.2 stages | Vertex-only fallback (`S2`) |
| Ranger | `rigfit` Raw (`P0+S0+W0+C0`) | 39,834 | 21,141 | 84.5 | 0.000 | 0.0 | 44,282 | 12.5 stages | Placement + nearest weights |
| Ranger | Blender SW + DT | 172,251 | 123,487 | 72.4 | 0.000 | 225.7 | 178,081 | 19.0 worker | More hits than input |
| Ranger | RSWT + ARAP | 198,094 | 128,322 | 82.5 | 0.000 | 209.7 | 200,772 | 184.4 worker | Seed fallback on 11 islands |
| Ranger | Blender Cloth Collision | — | — | — | — | — | — | 3,484.0 aborted | Timed out at step 5/15 (16.4 GiB commit) |
| Ranger | pyuipc GPU IPC | — | — | — | — | — | — | 3.2 rejected | Rejected initial state (41,674 witnesses) |
| Ranger | Tripo H3.5 Whole | — | — | — | — | — | — | — | 4.97M tris, 1 mesh, 0 skins, non-swappable |
| Warhorse | `rigfit` Default (`P0+S5+W2+C2`) | **17,569** | **70** | **53.7** | 0.000 | **26.6** | **21,331** | 48.1 contact / 481.6 stages | 0 glTF errors; 3.51% base culled |
| Warhorse | `rigfit` Vision (`P3+S5+W2+C2`) | 30,661 | 12,211 | 53.6 | 0.000 | 53.2 | 32,304 | 52.9 contact / 552.1 stages | Caparison refined; higher hits |
| Warhorse | `rigfit` Fast (`P0+S2+W2+C2`) | 6,059 | 97 | 3.9 | 0.000 | 344.5 | 9,773 | 62.6 contact / 343.4 stages | Lower hits at 344.5% cloth strain |
| Warhorse | `rigfit` Raw (`P0+S0+W0+C0`) | 28,565 | 5,464 | 104.8 | 0.000 | 0.0 | 29,953 | 9.5 stages | Placement + nearest weights |
| Warhorse | Blender SW + DT | 100,231 | 12,727 | 81.3 | 0.000 | 206.6 | 106,176 | 9.2 worker | Crushed caparison/saddle into ribcage |
| Warhorse | RSWT + ARAP | 31,794 | 7,789 | 151.0 | 0.000 | 106.1 | 32,169 | 111.3 worker | Seed fallback on 2 islands |
| Warhorse | Blender Cloth Collision | — | — | — | — | — | — | 3,484.9 aborted | Timed out at step 5/15 (18.4 GiB commit) |
| Warhorse | pyuipc GPU IPC | — | — | — | — | — | — | 1.6 rejected | Rejected initial state (21,290 witnesses) |
| Warhorse | Tripo H3.5 Whole | — | — | — | — | — | — | — | 4.83M tris, 1 mesh, 0 skins, non-swappable |
| Mech | `rigfit` Default (`P0+S5+W2+C2`) | **14,607** | **2,442** | **50.6** | 0.000 | **24.9** | **17,227** | 56.2 contact / 586.9 stages | 0 glTF errors; 0.20% base culled |
| Mech | `rigfit` Vision (`P3+S5+W2+C2`) | 14,607 | 2,442 | 50.6 | 0.000 | 24.9 | 17,227 | 50.0 contact / 559.6 stages | Gated fallback matched `P0` |
| Mech | `rigfit` Fast (`P0+S2+W2+C2`) | 17,535 | 12,509 | 65.9 | 0.000 | 28.1 | 18,309 | 76.2 contact / 492.5 stages | Vertex-only fallback (`S2`) |
| Mech | `rigfit` Raw (`P0+S0+W0+C0`) | 19,354 | 5,993 | 63.4 | 0.000 | 0.0 | 20,403 | 8.7 stages | Placement + nearest weights |
| Mech | Blender SW + DT | 80,256 | 32,941 | 57.4 | 0.000 | 265.7 | 80,793 | 9.6 worker | Carapace collapsed onto head |
| Mech | RSWT + ARAP | 72,711 | 31,030 | 66.6 | 0.000 | 116.3 | 74,465 | 104.8 worker | Seed fallback on 1 island |
| Mech | Blender Cloth Collision | — | — | — | — | — | — | 3,708.0 aborted | Timed out at step 5/15 (19.1 GiB commit) |
| Mech | pyuipc GPU IPC | — | — | — | — | — | — | 1.5 rejected | Rejected initial state (28,016 witnesses) |
| Mech | Tripo H3.5 Whole | — | — | — | — | — | — | — | 4.83M tris, 1 mesh, 0 skins, non-swappable |

### Stage timing breakdown (`rigfit` Default, shared Windows host)

On 77k-vertex Tripo parts, biharmonic weight transfer (`W2`, SciPy SuperLU) dominates total stage time, while placement (`P0`) takes 2–4 s and culling (`C2`) takes 15–22 s.

| Subject | Place (`P0`) s | Contact (`S5`) s | Weights (`W2`) s | Cull (`C2`) s | Stage sum s |
|---|---:|---:|---:|---:|---:|
| Ranger (4 parts) | 3.0 | 113.4 | 604.7 | 16.7 | 737.8 |
| Warhorse (3 parts) | 2.3 | 48.1 | 409.5 | 21.8 | 481.6 |
| Mech (3 parts) | 3.7 | 56.2 | 512.1 | 14.8 | 586.9 |

Note: the 26 benchmark runs executed concurrently across seven Python batch slots on a shared Windows host. Isolated single-process `S5` solve times on the same meshes measure 25.2 s (Warhorse), 33.4 s (Mech), and 54.5 s (Ranger).

## Multi-species CC0 benchmark (7 assemblies)

All seven public CC0 assemblies ran with the `generic` preset and identical default config (`P0 + S5 + W2 + C2`). `rigfit` reduced crossings on 6/7 assemblies; the static prop (`pair07`) increased by 6 crossings (`15,711 → 15,717`).

![Multi-species CC0 showcase comparing raw placement and rigfit default across winged dragon, quadruped warhorse, custom-rig mech, and static modular prop](img/multispecies.jpg)

| Assembly | Rig type | Parts | Raw hits | Default hits | Seam tear mm | glTF errors | Stage s (raw / default) |
|---|---|---:|---:|---:|---:|---:|---:|
| `pair01_humanoid_apose_layered` | Humanoid A-pose | 6 | 9,932 | 5,383 | 0.000 | 0 | 6.0 / 132.8 |
| `pair02_humanoid_tpose_armor` | Humanoid T-pose | 5 | 9,366 | 7,615 | 0.000 | 0 | 2.7 / 165.2 |
| `pair03_chibi_vrm_stylized` | Stylized chibi | 4 | 13,854 | 8,915 | 0.000 | 0 | 2.4 / 163.5 |
| `pair04_quadruped_warhorse` | Quadruped horse | 4 | 4,775 | 3,388 | 0.000 | 0 | 0.5 / 18.2 |
| `pair05_dragon_winged_harness` | Hexapodal winged drake | 4 | 2,766 | 384 | 0.000 | 0 | 1.4 / 56.6 |
| `pair06_mech_biped_customrig` | Custom utility mech | 5 | 6,736 | 6,057 | 0.000 | 0 | 0.8 / 24.7 |
| `pair07_static_prop_modular` | Static modular prop | 4 | 15,711 | 15,717 | 0.000 | 0 | 0.5 / 19.3 |

## Determinism

Twenty independent serial replays across all parts and placement priors of the H3.5 trio matched every float64 solved vertex and every packed float32 GLB position with **0.000 mm** maximum difference on the same machine. Cross-platform bitwise identity is not guaranteed because BLAS/Open3D floating-point reductions can vary across CPU builds.

## What these numbers do and do not show

- **No fit is mathematically crossing-free at 0 hits across all rigid layers.** Tightly enclosed rigid pieces (boots around shins, saddle over blanket, shoulder pods on joints) stay anatomically attached under bounded similarity tolerances instead of ejecting into empty space; residual contacts are measured and reported.
- **Cloth clearance vs. strain tradeoff.** `S2` on Warhorse reached fewer total hits (`6,059`) than `S5` (`17,569`) by stretching cloth edges to `344.5%` p95 (`992%` p99). `S5` keeps cloth p95 strain under `32%` across all three H3.5 subjects.
- **`C2` culling is display-only.** Removing hidden base faces improves rendered appearance under boots and torso armor, but every crossing count in these tables is computed against the full unculled base mesh.
