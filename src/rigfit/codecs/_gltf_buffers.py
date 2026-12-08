"""glTF little-endian accessors, GLB chunks and embedded resources."""

import base64
import json
import struct
from pathlib import Path
from urllib.parse import unquote, unquote_to_bytes, urlsplit

import numpy as np

_DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_SHAPES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _resource(root, uri):
    if uri.startswith("data:"):
        header, data = uri.split(",", 1)
        return (
            base64.b64decode(data, validate=True)
            if header.endswith(";base64")
            else unquote_to_bytes(data)
        )
    parsed = urlsplit(uri)
    path = (root / unquote(parsed.path)).resolve()
    if parsed.scheme or parsed.netloc or not path.is_relative_to(root.resolve()):
        raise ValueError("glTF resource must be a local file beside the asset")
    return path.read_bytes()


class Reader:
    def __init__(self, path):
        path = Path(path)
        self.root = path.parent
        data = path.read_bytes()
        binary = None
        if data[:4] == b"glTF":
            magic, version, length = struct.unpack_from("<4sII", data)
            if version != 2 or length != len(data):
                raise ValueError("invalid GLB version or length")
            pos, chunks = 12, []
            while pos < length:
                n, tag = struct.unpack_from("<I4s", data, pos)
                pos += 8
                if n % 4 or pos + n > length:
                    raise ValueError("invalid GLB chunk length")
                chunks.append((tag, data[pos : pos + n]))
                pos += n
            if not chunks or chunks[0][0] != b"JSON":
                raise ValueError("GLB must start with a JSON chunk")
            data = chunks[0][1]
            binary = next((v for k, v in chunks[1:] if k == b"BIN\0"), None)
        self.doc = json.loads(data)
        if self.doc.get("asset", {}).get("version") != "2.0":
            raise ValueError("expected glTF 2.0")
        self.buffers = []
        for i, b in enumerate(self.doc.get("buffers", [])):
            raw = _resource(self.root, b["uri"]) if "uri" in b else binary if i == 0 else None
            if raw is None or len(raw) < b["byteLength"]:
                raise ValueError("missing or truncated glTF buffer")
            self.buffers.append(raw[: b["byteLength"]])

    def view(self, i):
        v = self.doc["bufferViews"][i]
        start, size = v.get("byteOffset", 0), v["byteLength"]
        buf = self.buffers[v["buffer"]]
        if start < 0 or size < 0 or start + size > len(buf):
            raise ValueError("buffer view out of bounds")
        return memoryview(buf)[start : start + size]

    def array(self, v, offset, n, width, component):
        data = self.view(v)
        dtype = np.dtype(_DTYPES[component])
        stride = self.doc["bufferViews"][v].get("byteStride", dtype.itemsize * width)
        if (
            stride < width * dtype.itemsize
            or offset < 0
            or n < 0
            or (n and offset + (n - 1) * stride + width * dtype.itemsize > len(data))
        ):
            raise ValueError("accessor out of bounds")
        return np.ndarray((n, width), dtype, data, offset, (stride, dtype.itemsize)).copy()

    def access(self, i, *, raw=False):
        a = self.doc["accessors"][i]
        n, width, typ = a["count"], _SHAPES[a["type"]], a["componentType"]
        x = (
            self.array(a["bufferView"], a.get("byteOffset", 0), n, width, typ)
            if "bufferView" in a
            else np.zeros((n, width), dtype=_DTYPES[typ])
        )
        if "sparse" in a:
            s = a["sparse"]
            ids, vals = s["indices"], s["values"]
            ix = self.array(
                ids["bufferView"], ids.get("byteOffset", 0), s["count"], 1, ids["componentType"]
            ).ravel()
            if np.any(ix >= n) or np.any(ix[1:] <= ix[:-1]):
                raise ValueError("invalid sparse accessor indices")
            x[ix] = self.array(
                vals["bufferView"], vals.get("byteOffset", 0), s["count"], width, typ
            )
        if not raw and a.get("normalized"):
            x = np.maximum(-1.0, x.astype(float) / np.iinfo(x.dtype).max)
        return x

    def image(self, i):
        img = self.doc["images"][i]
        return (
            bytes(self.view(img["bufferView"]))
            if "bufferView" in img
            else _resource(self.root, img["uri"])
        )


class Writer:
    def __init__(self):
        self.doc = {
            "asset": {"version": "2.0", "generator": "rigfit"},
            "scene": 0,
            "scenes": [{"nodes": []}],
            "nodes": [],
            "meshes": [],
            "bufferViews": [],
            "accessors": [],
        }
        self.binary = bytearray()

    def add(self, table, value):
        items = self.doc.setdefault(table, [])
        items.append(value)
        return len(items) - 1

    def view(self, raw, target=None):
        self.binary.extend(b"\0" * ((-len(self.binary)) % 4))
        desc = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(raw)}
        if target is not None:
            desc["target"] = target
        self.binary.extend(raw)
        return self.add("bufferViews", desc)

    def access(self, values, typ, component, *, target=None, normalized=False, bounds=False):
        a = np.ascontiguousarray(values, dtype=_DTYPES[component]).reshape(-1, _SHAPES[typ])
        if not len(a) or not np.isfinite(a).all():
            raise ValueError("glTF accessor must be finite and nonempty")
        desc = {
            "bufferView": self.view(a.tobytes(), target),
            "componentType": component,
            "count": len(a),
            "type": typ,
        }
        if normalized:
            desc["normalized"] = True
        if bounds:
            desc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        return self.add("accessors", desc)

    def write(self, path):
        path = Path(path)
        self.doc["buffers"] = [{"byteLength": len(self.binary)}]
        if path.suffix.lower() == ".gltf":
            self.doc["buffers"][0]["uri"] = (
                "data:application/octet-stream;base64," + base64.b64encode(self.binary).decode()
            )
            path.write_text(
                json.dumps(self.doc, ensure_ascii=False, allow_nan=False), encoding="utf-8"
            )
        elif path.suffix.lower() == ".glb":
            data = json.dumps(
                self.doc, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode()
            data += b" " * ((-len(data)) % 4)
            buf = bytes(self.binary) + b"\0" * ((-len(self.binary)) % 4)
            path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, 28 + len(data) + len(buf))
                + struct.pack("<I4s", len(data), b"JSON")
                + data
                + struct.pack("<I4s", len(buf), b"BIN\0")
                + buf
            )
        else:
            raise ValueError("expected .gltf or .glb output")
