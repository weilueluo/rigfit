"""Validate JSON or YAML recipes before resolving paths relative to the manifest."""

import json
import math
from importlib.resources import files
from pathlib import Path

import numpy as np
from PIL import Image

from rigfit.core.types import AssemblySpec, PartSpec, View

__all__ = ["assembly_schema", "load_spec", "validate_spec"]


def assembly_schema():
    return json.loads(files(__package__).joinpath("assembly.schema.json").read_bytes())


def validate_spec(document):
    """Validate the keywords used by the bundled Draft 2020-12 schema."""
    root = assembly_schema()
    types = {
        "object": dict,
        "array": list,
        "number": (float, int),
        "integer": int,
        "string": str,
        "boolean": bool,
    }

    def check(s, x, path):
        if "$ref" in s:
            return check(root["$defs"][s["$ref"].split("/")[-1]], x, path)
        if "anyOf" in s:
            for sub in s["anyOf"]:
                try:
                    check(sub, x, path)
                    return
                except ValueError:
                    pass
            raise ValueError(f"{path}: no matching schema")
        kind = s.get("type")
        if kind and (
            not isinstance(x, types[kind])
            or (kind in ("number", "integer") and (isinstance(x, bool) or not math.isfinite(x)))
        ):
            raise ValueError(f"{path}: expected {kind}")
        if "const" in s and (x != s["const"] or isinstance(x, bool)):
            raise ValueError(f"{path}: expected {s['const']}")
        if "minimum" in s and x < s["minimum"]:
            raise ValueError(f"{path}: below minimum")
        if kind == "object":
            missing = set(s.get("required", ())) - x.keys()
            if missing:
                raise ValueError(f"{path}: missing {sorted(missing)}")
            for k, v in x.items():
                sub = s.get("properties", {}).get(k, s.get("additionalProperties", {}))
                if sub is False:
                    raise ValueError(f"{path}: unknown property {k!r}")
                check(sub, v, f"{path}.{k}")
        if kind in ("array", "string"):
            if (
                not s.get("minItems", s.get("minLength", 0))
                <= len(x)
                <= s.get("maxItems", math.inf)
            ):
                raise ValueError(f"{path}: invalid length")
        if kind == "array":
            for i, v in enumerate(x):
                check(s["items"], v, f"{path}[{i}]")

    check(root, document, "assembly")


def load_spec(path) -> AssemblySpec:
    path = Path(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("YAML manifests require rigfit[yaml]") from exc
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    else:
        doc = json.loads(path.read_bytes())
    validate_spec(doc)
    doc.pop("version", None)
    parts = []
    for spec in doc.pop("parts"):
        views = []
        for v in spec.pop("views", []):
            for k in ("mask", "foreground", "image", "base_foreground", "occluder"):
                if k in v:
                    with Image.open(path.parent / v[k]) as im:
                        if k == "image":
                            v[k] = np.asarray(im.convert("RGBA" if "A" in im.getbands() else "RGB"))
                        elif "A" in im.getbands():
                            v[k] = np.asarray(im.getchannel("A")) >= 128
                        else:
                            v[k] = np.asarray(im.convert("L")) >= 128
            views.append(View(**v))
        if "exemplar" in spec:
            with Image.open(path.parent / spec["exemplar"]) as im:
                spec["exemplar"] = np.asarray(im.convert("RGBA" if "A" in im.getbands() else "RGB"))
        parts.append(
            PartSpec(**{**spec, "mesh": path.parent / spec["mesh"], "views": tuple(views)})
        )
    return AssemblySpec(**{**doc, "base": path.parent / doc["base"], "parts": tuple(parts)})
