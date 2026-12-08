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

## Geometric attachment

`P0` tests the assembly's declared up direction as well as native +Y and +Z. Tall, wide cloth can hang from the target width; an enclosure no wider than it is deep uses ordinary region sizing instead. The cavity scale floor measures the local body ring and checks every previously fitted collider, whether or not it was declared as a support layer. Rays start at the ring center; a miss inside the local cutoff adds no width. For each hit, a return ray starts at most 12% of the region span farther out to measure the nearby outer wall rather than a distant cuff. If it finds no outer wall, the first hit stands. Opposite sides are combined separately so a unilateral plate does not enlarge both sides. This is a sectional sizing estimate, not a whole-garment clearance test. Open arches align their attachment at the scale actually used to seat them. Open strips on a directed chain inside the body follow the local surface and seat at each connected island's footprint; free-standing chains continue to follow their joint path.

On a near-vertical target, an upward child outside the entire target region can mark the start of a terminal axial column. A subtree that branches laterally is not a ceiling. A single offset joint can also qualify when its next edge rises back toward the column and the two-edge chord passes the same axial cone test. `P0` lowers an enclosing torso part until its 98th-percentile material rim is at or below this height, even if its pivot falls below the target points. Rigid `S5` measures the same rim using exported vertex multiplicities. When the part expands, the pivot may descend beyond the ordinary translation limit to pin the rim; fixed pivots and transverse limits still apply. If the tip still crosses this plane, `S5` can trade bounded downward travel for radial clearance with the entire tip below the ceiling. It audits exact crossings after constraining the similarity.

**Loose cloth under a rigid shell is the exception to the cavity floor.** For `S5`, an enclosing `rigid` part sizes against the body and non-yielding layers; each *declared* `drape`, `deformable`, `sleeved`, or `sleeveless` under-layer reserves additional clearance instead of setting the shell diameter. A lined shell with residual crossings above an anatomical ceiling can tilt or shift within its attachment bounds, without changing its size, to relieve protruding rim corners. Open seats, tight wraps, undeclared colliders, and cloth worn over rigid armor retain their previous support behavior. A hanging panel placed over a lined shell also accounts for the length needed to follow each exposed support face; this is a geometric score, not a prescribed front or back.

## Why `S5` splits rigid and deformable modes

A single cloth solver behaves badly on hard-surface parts (crushing armor plates flat or stretching rivets). Conversely, unconstrained rigid optimization detaches boots off shins or floats saddles off a horse's back to escape minor overlap.

`S5` treats the two classes separately:

- **Rigid modes** (`rigid`, `paired_rigid`, `single_boot`, `hinge`, `socket`, `cap`) fit attachment-bounded proper similarities, sharing reflected parameters for mirrored instances and preserving the symmetry plane of midline parts. Rotation is at most 6° and scale lies in `[0.95, 1.15]`. The ordinary translation limit is `min(3.5% of instance extent, 35 mm)`; an outward fallback may use `min(6%, 60 mm)` only when exact crossings decrease. Boots and enclosing shells retain a 2% transverse limit. Infeasible fits report remaining crossings.
- **Deformable modes** (`cloth`, `strap`, `chain`, `tube`, `tube_ik`) initialize coherent outward displacements separately on each connected material component using bounded exit rays. A clear island receives no warm-start displacement. They then solve local/global ARAP with anchors tied to rest geometry and backtrack newly inverted faces. Meshes above 25,000 welded faces solve on a link-checked ~12,000-triangle proxy. A continuous strain-limited material field is an alternative when the rotating-frame lift still crosses. At most eight smooth local polish sweeps retain non-regressing exact counts.

After binding a lined rigid shell, the pipeline tucks its under-layers in fit order against the **actual fitting-pose shell**. Slice-local rays bound the material corridor; displacement tapers along welded edges past hems and openings. If triangles still intersect, the fabric can slide against measured contact planes. Compared with the initial tuck, an accepted slide must reduce total exact crossings without worsening either side’s count, p95 material strain, or inverted-face count. Each changed layer is rebound before fitting the next attachment, so colliders, export and QA see the same cloth. Where the shell itself intersects the body, no positive-width corridor exists. Vertex clearance, triangle crossings and strain are reported separately; zero inside vertices does not certify intersection-free fabric.

## Display culling vs. unculled QA

`C2` removes base triangles whose center and near-corner rays hit opaque single-sided covering parts across rest and pose-sweep frames. Because culling changes the display mesh, `FitResult.reference` and `fitted.unculled.glb` keep the complete original base mesh, and all QA crossings and penetration depths are computed against that unculled reference.

## Extension points

`Registry` discovers plugins lazily from seven `importlib.metadata` entry-point groups (`rigfit.codecs`, `rigfit.presets`, `rigfit.vision_providers`, `rigfit.placement_solvers`, `rigfit.contact_solvers`, `rigfit.weight_solvers`, `rigfit.culling_solvers`). Local calls to `Registry.register(...)` override entry points for a single pipeline instance.

Host editor integrations (`bridges/rigfit-blender` under GPL-3.0-or-later and `bridges/rigfit-unreal` under Apache-2.0) stay outside the Python wheel and communicate through serialized manifests and GLB files.
