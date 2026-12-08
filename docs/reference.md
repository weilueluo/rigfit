# Assembly reference

## Frames and layers

`Mesh.vertices` is an `(n, 3)` array in metres. `Mesh.faces` contains triangle vertex indices. The default frame has +Z up and -Y forward; `AssemblySpec.up` and `forward` can change the fitting axes. The glTF codec converts the glTF Y-up frame on read and reverses the conversion on write. OBJ, PLY and STL have no unit contract: supply their coordinates in the solver frame.

`Skeleton.parents` indexes the same palette as `SkinWeights.joints`. A root parent is `-1`. Joint-local transforms include rest translations. `Skeleton.palette(local)` returns `world(local) @ inverse_bind_matrices`. `FitConfig.fit_pose` is a full joint-local palette, not a list of world rotations. Fitted clothing is exported in bind coordinates.

`PartSpec.over` names lower layers. Among ready parts, lower numeric `layer` wins, then manifest order. Contact queries include the unculled base and all preceding fitted layers. A missing lower layer, a cycle, an ambiguous joint alias or a `single_boot` without an opposite joint is an error. If a placement abstains, dependent parts abstain; the pipeline returns diagnostics and does not export a partial assembly.

`P0` compares proper rotations from native +Y/+Z-up frames and quarter turns about assembly up. It measures the part against the weighted target region and joint spans, not native file units. It scores bilateral symmetry, width/depth and lateral openings. Multiple radial slices must show a substantial cavity without a long contiguous opening; a long hem never turns a detected enclosure into an external seat. Local opposing rays size the cavity across its bone. Tall hanging parts use transverse width and align an upper attachment band. For open parts a central ray bundle measures the first material above the support (the inner ceiling of an arch, not its flaps). The arch can expand by at most 35% beyond its region-based scale to straddle that section. `enclose=False` disables aperture sizing; `enclose=True` still requires geometric evidence. Without asymmetric geometry or an observation, an object's intended front is not in general identifiable.

Sparse cages also qualify when separate inward-facing struts surround an empty center in multiple slices. A strong bilateral symmetry plane is not discarded for an accidental enclosure. Seated candidates score obstructions on the declared lower layers as well as the body; positive visual evidence can flip a seat to the opposite face without inferring an unobserved continuous depth shift.

`bones` designates a set of region joints; it does not invent an IK path between disjoint limbs. To bend a `tube`, `tube_ik` or `chain` along a directed parent-to-child path, provide `bone_chain`. Model separate branching paths as separate parts. `rigid` locks to one joint in `W2`; `paired_rigid` with two target joints groups separate components bilaterally, retaining source vertex/UV order. `single_boot` aligns the sole with the distal region floor and the upper shaft with the limb, then reflects the placed instance and reverses winding. Supply `mirror_bone` for asymmetric rigs; otherwise the adapter tries its opposite alias and then the reflected joint location. `wall_pairs` are `(outer_vertex, inner_vertex)` pairs. `preplaced=True` skips registration. Set `anchor` or `source_forward` when geometry alone does not determine position or yaw.

## Calibrated observations

An explicit `View.projection` is a `2 × 4` orthographic projection from solver coordinates to native pixels (x, y). `direction` points into the scene and must be in the projection null space. Alternatively omit the projection on a named `front/back/left/right` view. `calibrate_cardinal` fits one isotropic pixels/metre scale and image translation to the base projected bounds and foreground silhouette. Rays are `-forward/+forward/+side/-side`, with `side = forward × up`. In the left view the subject's forward direction points to image-left; in the right view it points to image-right. A perspective drawing cannot be calibrated exactly as an orthographic render.

`PartSpec.views` accepts up to four views. `mask`, `foreground`, `base_foreground` (optional undressed silhouette for calibration), `occluder` (optional higher-layer coverage) and `image` are local paths in a manifest; all must share pixel coordinates. A mask uses alpha if present, otherwise luminance. A precomputed mask with an explicit projection does not require a separate foreground. `visible_only: true` scores triangles visible in front of lower layers. In either visibility mode, predicted material behind `occluder` is not a false positive. The gate rejects masks covering more than 70% of foreground, retaining less than 55% within the projected region, or too small to resolve. Precomputed segmentations retain entire foreground-connected islands meeting the region; concept color evidence remains clipped to the region.

`--vision concept` accepts an optional isolated `PartSpec.exemplar` (RGB/RGBA, local image path in a manifest). It matches dressed foreground by CIE ΔE76 and contrasts the exemplar's color density with off-target foreground, so neutral highlights or shadows shared with the body are not sufficient evidence. The resulting proposal is gated before any clipping. Alpha or a contrasting border background supplies the matte. Without an exemplar it can use a supplied mask or changes against `base_foreground`; a dressed image alone is not a segmentation label.

`P1` searches within a regional depth interval along the ray. `P2` prefers the most orthogonal pair, front/left when tied; `P3` can use all four. Gated-out views are omitted. An open hanging drape seats its 92nd-percentile height at the highest target joint head (or upper region when no joint is available), rather than at an unrelated patch of higher skin. Drape regions extend down from that attachment. Exemplar colors and silhouette differences mark *positive evidence*, not the whole extent of the part: visible recall and IoU compare the four cardinal yaws around the prior. Visible support can refine translation within 22% of the smaller regional/part extent.

Complete masks use a 55:45 blend of occlusion-aware IoU and distance-tolerant F1 on pixel planes up to 96 pixels across. The solver compares the unchanged prior with box-fitted starts; a quarter-turn must improve the refined zero-yaw loss by at least 0.06, and `source_forward` locks the starting yaw. `paired_rigid` can also separate or draw together its rigid components symmetrically; `bilateral_spread_m` is the world-space outward shift **per side**, in addition to the reported similarity transform.

`P3` limits uniform scale to `[0.70, 1.38]` of the prior and respects the measured aperture floor. A measured lift is allowed unless the 92nd-percentile height exceeds the upper axial cap by 2% of base extent, or exceeds **both** the prior height and median observed mask top by 5%. An incompatible aperture or unsupported fit falls back to the geometric prior. Explicitly requesting an image solver with no observations supplied at all returns `needs_hint`.

`LocalModelVision` accepts `matting(image)` and `segmenter(image, prompt)` callables. `BiRefNetMatting` expects a local ONNX model returning foreground logits. `GroundingDinoBoxes` expects named `logits` and `pred_boxes` outputs; it intersects normalized detector boxes with the matte and region gate. For an application that already has a licensed SAM3 processor, pass `Sam3Masks(processor)` as the segmenter. No SAM3 runtime or weights are installed by a rigfit extra. The CLI accepts local ONNX model paths:

```console
rigfit fit assembly.json -o fit.glb --placement P1 --vision onnx --vision-options models.json
```

`models.json` has `matting_model`, `detector_model` and `tokenizer` path strings. Constructor paths are relative to the working directory. Callers supply their own model licenses. The `masks` provider does not import either inference runtime.

`--vision fal_sam3` is an optional **remote** provider: it sends concept images to fal.ai and requires `FAL_API_KEY` (or constructor option `fal_api_key`). No SDK or model weights are installed. By default it uses the part name as a text phrase. `--vision-options` can supply `{"prompts":{"part_id":["visual phrase"]},"cache_dir":".rigfit-masks"}`. The cache stores returned masks keyed by image and prompt; projected regions are evaluated anew on each fit. Unilateral target regions use one ROI-supported detection in front/back views and skip the opposite flank. Only when `generate_prompts: true` is selected, an available isolated exemplar without an explicit prompt is also sent to OpenAI to generate a phrase (`OPENAI_API_KEY` or `openai_api_key`). Use hosted providers only for images you may share.

## Contact, weights and visibility

Physical distances are fractions of the base extent (longest bounding-box side); `gap_ratio` defaults to 0.0015. `S5` welds at `1e-6` of the placed part extent and scatters positions back to the original split indices. Textures, UVs and exported triangles are not decimated. Each subsequent part sees the welded **fitted** lower layers, not their raw or display geometry.

* Rigid instances (`rigid`, `paired_rigid`, `single_boot`, `hinge`, `socket`, `cap`) get a proper rotation of at most 6°, a uniform scale in `[0.95, 1.15]`, and a translation normally bounded by 3.5% of the **instance** extent (at most 35 mm). A clearance trial may extend outward to 6% (at most 60 mm) only for strictly fewer exact crossings. Boots and enclosing parts additionally limit transverse motion to 2% of their extent. Socket and hinge pivots remain fixed. Centered bilateral shapes retain sagittal translation and pitch only; reflected instances share one similarity in mirrored coordinates. A full initial scan finds the deepest material, contained obstacle points, and exact bidirectional crossings. Gauss–Newton trials reuse a fixed material patch; translation, rotation and log scale are penalized relative to the attachment. An infeasible fit retains its attachment and reports residual contacts.
* Other modes use local/global ARAP with persistent unilateral multipliers, adaptive anchors to the **original** rest mesh, and soft edge-length limits. A graph-distance envelope initializes coherent displacements. Inside material, bounded forward rays find the first outward exit; a second limb across empty space is not a support. Restoring forces do not target the initializer. Local step lengths depend on initial penetration and edge spacing. Explicit `(outer, inner)` wall pairs share outer material degrees of freedom and transport their thickness vectors. Inference is conservative: only close, mutual, opposed, non-edge neighbors qualify. Declare pairs for differently tessellated walls. Beyond 25,000 welded faces the solver targets 12,000 proxy triangles using boundary-preserving, link-checked collapses per component. Protected features can prevent reaching the exact budget. Rest offsets from the nearest proxy triangles on the same material sheet are transported in interpolated orthonormal frames; collapse ancestry distinguishes overlapping folds.
* Warm starts are scored after projecting their material edges; the cost uses relative strain, not absolute edge-length error, so fine triangles do not make a stretched initializer artificially cheap. The same soft 85–125% rest-length band applies within elastic iterations and the moving polish patch. The solver reconciles per-edge projections with displacements relative to the **proposed** pose, not to the rest pose. Coherent motion and isometric folds have no edge error. Contact-stencil weights retain compatible support without making a deeply incompatible target a pin.
* Geometric depth bounds support rays independently of unilateral multipliers. New face inversions are locally unfolded or backtracked at initialization, elastic steps, proxy transport and polish. When a dense lifted shell still crosses, a continuous trilinear material field can carry the fine detail instead; its control displacement, displacement gradients and final strain are bounded, and it must improve the exact fine count. Up to eight neighbor-smoothed polish sweeps keep the best exact crossing count subject to inversion and strain guards. Remaining strips may receive coherent outward pressure; a global blend check includes the unchanged starting state. Incompatible contacts can remain. If IPC is present, at most 48 point/triangle trajectory tests audit a moving patch in the first sweep. This is not global CCD or a self-collision certificate.

For explicitly named `over` layers, a base-normal probe tests local outward-facing material within `max(4 × gap, min(4.5% of layer extent, 60 mm))`. A hit must agree with the distance to the nearest material on that layer. Ordering does not change the geometric signed distance used for QA.

`contact_iterations` bounds the elastic local/global iterations. The rigid iteration budget is `max(12, 2 × contact_iterations)` with early termination. `initial_crossings` and `rest_crossings` compare the same exported split indices against welded obstacles, before and after the solve. `welded_initial_crossings` records the separate welded-topology baseline. Neither topology may gain crossings. `max_violation_m` includes vertices, edge midpoints and face centroids. Infeasible contact can retain intersections or high material strain: inspect `converged`, shape QA and the exact stack audit. Without Open3D (or without the decimator on a dense deformable), `S5` guards the vertex-clearance proposal from `S2` against the same starting counts; it preserves articulated rigid placements rather than accepting unchecked independent shifts. IPC itself is optional.

`Surface.inside` tests positive oriented winding. Single closed outward manifold shells can use Open3D occupancy; closed compound or reversed chains sum oriented native ray crossings instead of assuming parity. An ambiguous hit retries another direction and, if needed, uses generalized winding. Open surfaces and the SciPy backend always use generalized winding. `signed_distance` zeros the numerical boundary band before assigning a sign.

The fit report retains each solver's JSON-compatible `contact_diagnostics`, iteration count and maximum clearance violation. Returning `ContactReport(..., diagnostics={"needs_hint": True, ...})` blocks binding of that part, skips dependent layers, and suppresses assembly export. Unresolved crossings and clearance residuals are measurements; they do not imply a certificate of feasibility.

`W2` welds source positions, interpolates barycentric body weights, and accepts nearby constraints with normal deviation at most 30 degrees. For region-constrained cloth, graph traversal stops at lateral limb boundaries; weak donors are requeried on eligible body faces before interpolation. Explicit limb pools remain eligible. Tubes, sleeves, chains and unconstrained parts keep their existing neighborhoods. A symmetric material field with matched skeletal branches can share reflected donor weights. The free system uses welded cotangent stiffness and lumped area mass. `_HANG=1` vertices stay fixed; declared inner walls copy outer weights. Rigid harmonization requires over 10% improvement in pose-induced excess penetration and preserves support and rest crossings. Its translation budget is the smaller of `harmonize_ratio`, 0.4% of base extent (both relative quantities), and an absolute 6 mm cap. `harmonize_ratio=0` disables it.

For `mode="strap"` with two or more named joints in `bone_chain`, `W2` and `W3` blend the first and last joint by projecting each vertex onto the segment between their origins. For a curved attachment, use `mode="chain"` and a parent-to-child path.

Weights are pruned to `influences=4` or `8` before unposing. Largest remainders produce integer weights summing to 255. Unposing transports a nearby body triangle frame and blends towards regularized inverse LBS. Check `roundtrip_p99_mm`; singular blends can prevent exact recovery.

`C2` removes a base face only when rays from its center and three near-corner samples hit coverage in all tested poses. It retains a fully buried material primitive instead of emitting an empty accessor. Blended, alpha-masked and transmissive materials do not hide base faces. Single-sided faces must face the viewer to count as coverage. Rays are samples, not a proof of continuous visibility. `cull_distance_ratio` bounds their range. The display and full reference have separate paths.

## Measurements

`FitResult.report.parts[name]["shape"]` compares the placed split vertices against the fitted vertices. Distances are millimetres; edge strains and displacement efficiency are ratios. `bbox_growth_pct` is a percentage. A zero reference span that grows into a new dimension has no percentage and is reported as `null`. Seam groups are derived from raw vertices. `rigid_edge_strain_p99` includes uniform scale; `rigid_shear_p99` and `intra_instance_residual_p99_mm` remove one best proper similarity per rigid instance. Rigid coherence compares component centers after one proper rotation; wall shear transports thickness vectors using local surface rotations.

`report.qa["fitted"]` covers every inner/outer pair. `raw_crossings` counts closed-set edge/opposite-face pairs in both directions. `perturbed_crossings` offsets the outer mesh by `1e-8` of the pair extent along a fixed oblique direction; it diagnoses coincident contacts and never replaces the raw count. Penetration p99 uses only positive inside-vertex depths; oriented generalized winding above 0.5 defines inside. A swallowed welded component can have zero crossings. `clear_at_sample` requires at least one pair, no raw crossings, no penetrating vertices and no swallowed components.

`FitConfig.poses` supplies explicit joint-local samples. Otherwise QA and culling use all embedded animation key times, or deterministic positive and negative joint sweeps (`sweep_degrees`). Rest and a distinct fitting pose are included. Pose QA reports the worst sample, not the motion between samples.

On the CLI, `fit --fit-pose pose.json` accepts one `(joints, 4, 4)` matrix palette. `fit --poses samples.json` and `qa --poses samples.json` accept a list of palettes in the same source joint order.

## Plugins

Pass a solver instance directly or register it on one `RigFitPipeline`. For example:

```python
from rigfit import ContactReport, FitConfig, Registry, RigFitPipeline

class ContactAudit:
    def solve(self, context, part, placement):
        from rigfit.stages.contact import S0
        measurement = S0().solve(context, part, placement)
        return ContactReport(placement.mesh, 0, measurement.max_violation_m)

plugins = Registry()
plugins.register("contact_solvers", "audit", ContactAudit)
pipeline = RigFitPipeline(FitConfig(contact="audit"), registry=plugins)
```

To publish a plugin, declare a class with a no-argument constructor, or an instance:

```toml
[project.entry-points."rigfit.contact_solvers"]
audit = "my_solver:ContactAudit"
```

`Registry` reads entry-point metadata without importing the plugins, then loads a selected implementation. Local registration takes precedence. An ambiguous installed name is an error. The seven groups are `rigfit.codecs`, `rigfit.presets`, `rigfit.vision_providers`, `rigfit.placement_solvers`, `rigfit.contact_solvers`, `rigfit.weight_solvers` and `rigfit.culling_solvers`. Both `S5` and `s5` select the in-tree solver. Register a local override under the spelling selected by your config.

## Format limits

The GLB/glTF codec handles indexed or non-indexed triangles, strided and sparse accessors, PBR materials, embedded or local PNG/JPEG textures, UV sets, colors, custom scalar/vector attributes, and four or eight skin influences. It preserves joint palette order and inverse bind matrices. Static node transforms are baked into solver positions. Joint TRS animation supports STEP, LINEAR and CUBICSPLINE interpolation. The codec rejects multiple active skins, morph targets, compressed primitives, non-joint animation and animated joints below transformed non-joint parents. It does not preserve cameras, lights or arbitrary scene extras. Use GLB for material and skin export; the static writer exports geometry.

## Module index

Each package below has an `__init__.py`. `rigfit/py.typed` is included in the wheel.

| Package | Modules |
| --- | --- |
| `rigfit` | Public data types, `fit`, `RigFitPipeline`, `Registry` |
| `rigfit.core` | `types`, `winding`, `predicates`, `bvh`, `topology`, `transforms` |
| `rigfit.ports` | `protocols`, `registry` |
| `rigfit.codecs` | `gltf`, `_gltf_buffers`, `obj_stl`, `spec_io`; `assembly.schema.json` |
| `rigfit.presets` | `base`, `generic`, `humanoid`, `quadruped` |
| `rigfit.stages` | `placement`, `contact`, `contact_s5`, `skinning`, `culling`, `vision`, `qa` |
| `rigfit.pipeline` | `engine` |
| `rigfit.cli` | `main` |

The separate host modules are `rigfit_blender.__init__`, `rigfit_blender.bridge` and `rigfit_unreal_import`. Neither bridge is part of the rigfit wheel.
