# rigfit

Fit triangle meshes to a rigged or static base, transfer skin weights and measure contact before export. The solver uses metres, a right-handed frame and column-vector transforms.

```console
python -m pip install -e ".[dev]"
rigfit fit assembly.json --output fitted.glb
rigfit inspect fitted.glb
```

The Python package is Apache-2.0. Host bridges are distributed separately.
