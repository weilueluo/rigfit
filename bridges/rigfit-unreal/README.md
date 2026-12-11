# Unreal Editor import

Enable the Python Editor Script and Interchange glTF importer plugins. In the editor's Python console, add this directory to `sys.path`, then run:

```python
from rigfit_unreal_import import import_assembly

# Import a single assembled GLB
assets = import_assembly(r"C:\assets\fitted.glb", "/Game/Characters")

# Or import a separated assembly.json (imports base.glb + parts/*.glb with placement metadata)
separated = import_assembly(r"C:\assets\out\assembly.json", "/Game/Characters")
```

For single GLBs, the bridge returns imported Content Browser paths. For `assembly.json`, it imports `base.glb` into `destination` and each `parts/<name>.glb` into `<destination>/Parts`, returning a dict containing imported paths plus each part's glTF `SE(3)` transform and semantic metadata (tip: `--part-frame world` aligns all parts directly at origin in Unreal after Interchange import). It does not replace existing assets unless `replace_existing=True`. Configure skeletal mesh import in the editor's Interchange pipeline. This script does not compute hidden face maps or change skeleton assignments.
