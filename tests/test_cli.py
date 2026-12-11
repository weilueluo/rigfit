"""CLI and package-level surface tests (CPU-only, no GPU dependencies required)."""

from __future__ import annotations

import json

import pytest

from rigfit import Asset, GltfCodec, __version__
from rigfit.cli import build_parser, main


def test_cli_inspect_reads_glb(box, tmp_path, capsys) -> None:
    path = tmp_path / "cube.glb"
    GltfCodec().write(path, Asset((box(name="cube"),)))
    rc = main(["inspect", str(path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["meshes"][0]["name"] == "cube"
    assert payload["meshes"][0]["vertices"] == 8
    assert payload["meshes"][0]["faces"] == 12
    assert payload["joints"] == 0


def test_cli_assemble_argument_parsing(tmp_path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["assemble", str(tmp_path / "scene_a"), "--out", str(tmp_path / "out"), "--critic"]
    )
    assert args.command == "assemble"
    assert args.scene_dirs == [tmp_path / "scene_a"]
    assert args.out == tmp_path / "out"
    assert args.critic is True
    assert args.device == "cuda"


def test_cli_version(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
