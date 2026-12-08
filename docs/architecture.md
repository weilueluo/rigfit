# Architecture

`rigfit` separates numerical geometry, pipeline orchestration, species conventions, and file/host I/O into distinct layers checked in CI by `import-linter`.

![rigfit layered architecture](img/architecture.svg)

## Layer boundaries

Six forbidden-import contracts in `.importlinter` keep dependencies pointing inward:

| Module | Allowed dependencies | Forbidden |
|---|---|---|
| `rigfit.core` | Standard library, NumPy, SciPy, optional Open3D/IPC inside `bvh.py` | `ports`, `codecs`, `presets`, `stages`, `pipeline`, `cli`, host bridges, `bpy`, `torch`, `igl` |
| `rigfit.ports` | `rigfit.core` | `codecs`, `presets`, `stages`, `pipeline`, `cli` |
| `rigfit.stages` | `rigfit.core`, `rigfit.ports` | `presets`, `codecs`, `pipeline`, `cli` |
| `rigfit.presets` | `rigfit.core`, `rigfit.ports` | `stages`, `codecs`, `pipeline`, `cli` |
| `rigfit.codecs` | `rigfit.core`, `rigfit.ports` | `presets`, `stages`, `pipeline`, `cli` |
| `rigfit` (whole wheel) | Pure Python + declared extras | `bridges`, `bpy`, `unreal`, `igl`, `torch`, `cv2`, `pymeshfix`, `ultralytics`, `pyamg` |

Because `rigfit.stages` cannot import `rigfit.presets` or `rigfit.codecs`, every solver stage operates on species-agnostic `Mesh`, `Skeleton`, `TargetRegion`, and `Layer` values rather than humanoid bone names or glTF internals.

## Why welded solve, split export

Game-ready glTF meshes duplicate vertices along UV seams, hard normal splits, and material boundaries. Running contact or biharmonic skinning directly on split vertices tears seams apart.

Both `S5` (contact) and `W2`/`W3` (skinning) weld vertices by position tolerance (`1e-6` of part extent), solve on the welded manifold graph, and scatter positions or weights back through `w.inverse` to the exact original vertex indices. UVs, tangents, PBR textures, and primitive indices stay intact, keeping measured seam tear at `0.000 mm`.

## Why `S5` splits rigid and deformable modes

A single cloth solver behaves badly on hard-surface parts (crushing armor plates flat or stretching rivets). Conversely, unconstrained rigid optimization detaches boots off shins or floats saddles off a horse's back to escape minor overlap.

`S5` treats the two classes separately:

- **Rigid modes** (`rigid`, `paired_rigid`, `single_boot`, `hinge`, `socket`, `cap`) fit one bounded proper similarity per instance: rotation `<= 6°`, uniform scale in `[0.95, 1.15]`, translation `<= min(3.5% of instance extent, 35 mm)` (and `<= 2%` transversely for boots and enclosing shells), penalized against drift and hover separation. If an enclosing part cannot clear the lower body within those bounds, it stays attached and reports the remaining crossings.
- **Deformable modes** (`cloth`, `strap`, `chain`, `tube`, `tube_ik`) initialize coherent outward displacements using bounded forward exit rays (so an inner chest ray exits the torso rather than hitting a distant arm), solve local/global ARAP with adaptive anchors tied to the original rest geometry, and run up to four local polish sweeps. Meshes above 25,000 welded faces solve on a link-checked ~12,000-triangle proxy and lift offsets back to full resolution in local orthonormal frames.

## Display culling vs. unculled QA

`C2` removes base triangles whose center and near-corner rays hit opaque single-sided covering parts across rest and pose-sweep frames. Because culling changes the display mesh, `FitResult.reference` and `fitted.unculled.glb` keep the complete original base mesh, and all QA crossings and penetration depths are computed against that unculled reference.

## Extension points

`Registry` discovers plugins lazily from seven `importlib.metadata` entry-point groups (`rigfit.codecs`, `rigfit.presets`, `rigfit.vision_providers`, `rigfit.placement_solvers`, `rigfit.contact_solvers`, `rigfit.weight_solvers`, `rigfit.culling_solvers`). Local calls to `Registry.register(...)` override entry points for a single pipeline instance.

Host editor integrations (`bridges/rigfit-blender` under GPL-3.0-or-later and `bridges/rigfit-unreal` under Apache-2.0) stay outside the Python wheel and communicate through serialized manifests and GLB files.
