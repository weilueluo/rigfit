# Unreal Editor import

Enable the Python Editor Script and Interchange glTF importer plugins. In the editor's Python console, add this directory to `sys.path`, then run:

```python
from rigfit_unreal_import import import_assembly

assets = import_assembly(r"C:\assets\fitted.glb", "/Game/Characters")
```

The bridge returns imported content-browser paths. It does not replace existing assets unless `replace_existing=True`. Configure skeletal mesh import in the editor's Interchange pipeline. This script does not compute hidden face maps or change skeleton assignments.
