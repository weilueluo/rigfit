# Assembly reference

## Frames and layers

`Mesh.vertices` is an `(n, 3)` array in metres. `Mesh.faces` contains triangle vertex indices. The default frame has +Z up and -Y forward; `AssemblySpec.up` and `forward` can change the fitting axes. The glTF codec converts the glTF Y-up frame on read and reverses the conversion on write. OBJ, PLY and STL have no unit contract: supply their coordinates in the solver frame.

`Skeleton.parents` indexes the same palette as `SkinWeights.joints`. A root parent is `-1`. Joint-local transforms include rest translations. `Skeleton.palette(local)` returns `world(local) @ inverse_bind_matrices`. `FitConfig.fit_pose` is a full joint-local palette, not a list of world rotations. Fitted clothing is exported in bind coordinates.

`PartSpec.over` names lower layers. Stable topological order breaks ties using manifest order. Contact queries include the unculled base and all preceding fitted layers. A missing lower layer, a cycle, an ambiguous joint alias or a `single_boot` without an opposite joint is an error. If a placement abstains, dependent parts abstain; the pipeline returns diagnostics and does not export a partial assembly.

`mode="rigid"` locks a part to one joint. `single_boot` places a reflected instance and reverses its face winding. The humanoid preset resolves the opposite foot; other rigs can supply `mirror_bone`. `enclose=True` sizes a shell against the local body diameter; `wall_pairs` are `(outer_vertex, inner_vertex)` pairs. `tube` and `chain` accept a parent-to-child `bone_chain`. `preplaced=True` keeps the supplied transform and skips image registration. Set `anchor` or `source_forward` when geometry alone does not determine position or yaw. Presets resolve rig roles and region hints; part filenames do not select algorithms.

## Calibrated observations

Each `View` has a name and a `2 × 4` orthographic projection from solver coordinates to native pixels. The first row gives pixel x; the second gives pixel y. `direction` points into the scene and must be in the projection null space. Supply it when the two projection rows do not determine the intended ray sign.

`PartSpec.views` accepts up to four views. In a manifest, `mask`, `foreground` and `image` are local image paths. A mask uses alpha if present, otherwise luminance. Foreground defaults to the full canvas for a precomputed mask. `visible_only: true` scores the mask against triangles visible in front of lower layers; the default scores the entire projected silhouette. The mask gate rejects predictions covering more than 70% of foreground or retaining less than 24% within the projected 3D region. Its diagnostics distinguish an empty mask, empty foreground and rejected overlap.

`P1` searches along the camera ray after fitting image-plane translation and scale. Separate support minima with similar costs yield `needs_hint`. `P2` chooses the most orthogonal pair, preferring front/left when tied. `P2` and `P3` require an independent pair within 15 degrees of orthogonal. They do not silently downgrade when views are missing.

`LocalModelVision` accepts `matting(image)` and `segmenter(image, prompt)` callables. `BiRefNetMatting` expects a local ONNX model returning foreground logits. `GroundingDinoBoxes` expects named `logits` and `pred_boxes` outputs; it intersects normalized detector boxes with the matte and region gate. For an application that already has a licensed SAM3 processor, pass `Sam3Masks(processor)` as the segmenter. No SAM3 runtime or weights are installed by a rigfit extra. The CLI accepts local ONNX model paths:

```console
rigfit fit assembly.json -o fit.glb --placement P1 --vision onnx --vision-options models.json
```

`models.json` has `matting_model`, `detector_model` and `tokenizer` path strings. Constructor paths are relative to the working directory. Callers supply their own model licenses. The `masks` provider does not import either inference runtime.

## Contact, weights and visibility

Physical distances used by stages are fractions of the base extent, its longest axis-aligned bounding-box side. `gap_ratio` defaults to 0.0015. `contact_iterations` caps `S2` iterations. `S2` fits vertex clearance constraints; edge-only intersections can remain. Read the QA crossing and containment counts even when its vertex residual is zero.

The fit report retains each solver's JSON-compatible `contact_diagnostics`, iteration count and maximum clearance violation. Returning `ContactReport(..., diagnostics={"needs_hint": True, ...})` blocks binding of that part, skips dependent layers, and suppresses assembly export. Unresolved crossings and clearance residuals are measurements; they do not imply a certificate of feasibility.

`W2` welds source positions, interpolates barycentric body weights, and accepts nearby constraints with normal deviation at most 30 degrees. Unmatched regions extend constraints along the surface graph; disconnected regions use a bone-distance fallback. The free system uses welded cotangent stiffness and lumped area mass. This discretization is not an intrinsic remesher. `_HANG=1` vertices stay fixed; declared inner walls copy outer weights. Rigid seating searches a bounded translation per joint across the sampled poses. `harmonize_ratio=0` disables this step.

For `mode="strap"` with two or more named joints in `bone_chain`, `W2` and `W3` blend the first and last joint by projecting each vertex onto the segment between their origins. For a curved attachment, use `mode="chain"` and a parent-to-child path.

Weights are pruned to `influences=4` or `8` before unposing. Largest remainders produce integer weights summing to 255. Unposing transports a nearby body triangle frame and blends towards regularized inverse LBS. Check `roundtrip_p99_mm`; singular blends can prevent exact recovery.

`C2` removes a base face only when rays from its center and three near-corner samples hit coverage in all tested poses. It retains a fully buried material primitive instead of emitting an empty accessor. Blended, alpha-masked and transmissive materials do not hide base faces. Single-sided faces must face the viewer to count as coverage. Rays are samples, not a proof of continuous visibility. `cull_distance_ratio` bounds their range. The display and full reference have separate paths.

## Measurements

`FitResult.report.parts[name]["shape"]` compares the placed split vertices against the fitted vertices. Distances are millimetres; edge strains and displacement efficiency are ratios. `bbox_growth_pct` is a percentage. A zero reference span that grows into a new dimension has no percentage and is reported as `null`. Seam groups are derived from raw vertices. Rigid coherence compares component centers after one proper rotation; wall shear transports thickness vectors using local surface rotations.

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

`Registry` reads entry-point metadata without importing the plugins, then loads a selected implementation. Local registration takes precedence. An ambiguous installed name is an error. The seven groups are `rigfit.codecs`, `rigfit.presets`, `rigfit.vision_providers`, `rigfit.placement_solvers`, `rigfit.contact_solvers`, `rigfit.weight_solvers` and `rigfit.culling_solvers`. `S5` loads `rigfit.stages.contact_s5.S5` on demand, or accepts a local override registered as `"S5"`. Its absence raises `PluginUnavailable`.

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
| `rigfit.stages` | `placement`, `contact`, `skinning`, `culling`, `vision`, `qa` |
| `rigfit.pipeline` | `engine` |
| `rigfit.cli` | `main` |

The separate host modules are `rigfit_blender.__init__`, `rigfit_blender.bridge` and `rigfit_unreal_import`. Neither bridge is part of the rigfit wheel.
