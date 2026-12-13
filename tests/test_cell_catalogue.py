"""Check the generated cell pages without rendering hundreds of previews."""

import importlib
import inspect
import re
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

script = Path(__file__).parents[1] / ".github" / "write_cells.py"
spec = spec_from_file_location("write_cells", script)
catalogue = module_from_spec(spec)
spec.loader.exec_module(catalogue)


@pytest.mark.parametrize("flavour", sorted(catalogue.TITLES))
def test_cell_catalogue(flavour, tmp_path, monkeypatch):
    """List each registered cell once and keep bookmarks for empty groups."""
    module = importlib.import_module(f"cspdk.{flavour}")
    monkeypatch.setattr(module.config.PATH, "repo", tmp_path)
    monkeypatch.setattr(catalogue, "_setup_kwasm_viewer", lambda *_: None)
    monkeypatch.setattr(catalogue, "_write_gds", lambda *_: None)
    catalogue.main(flavour)

    text = (tmp_path / "docs" / f"cells_{flavour}.md").read_text()
    intro, cells = text.split("## Parametric cells\n")
    names = {name for name in module._cells if not name.startswith("_")}
    adjustable = {n for n in names if inspect.signature(module._cells[n]).parameters}
    parametric, heading, presets = cells.partition("## Presets\n")
    assert re.findall(r"^### (.+)$", parametric, re.MULTILINE) == sorted(adjustable)
    assert bool(heading) == bool(names - adjustable)
    assert re.findall(r"^### (.+)$", presets, re.MULTILINE) == sorted(
        names - adjustable
    )
    assert f"[Parametric cells ({len(adjustable)})](#parametric-cells)" in intro
    assert 'id="fixed-foundry-cells">Fixed foundry cells (0)' in intro
    assert "## Fixed foundry cells" not in cells
    assert f"models_{flavour}.md#sources-and-limits" in intro
    for name in catalogue.PROCESSES[flavour][1]:
        xs = module.PDK.get_cross_section(name)
        assert f"| `{name}` | {xs.width:g} | {xs.radius:g} |" in intro


def test_fixed_aliases():
    """Group partials with their original factory and omit private helpers."""

    def imported():
        pass

    imported.__module__ = "demo.cells.fixed"
    module = SimpleNamespace(
        cells=SimpleNamespace(__name__="demo.cells"),
        _cells={"original": imported, "alias": partial(imported), "_helper": imported},
    )
    assert catalogue._groups(module)["Fixed foundry cells"] == ["alias", "original"]


def test_layout_browser(tmp_path, monkeypatch):
    """Keep same-named projects, schematics, cells and plots distinct."""
    spec = spec_from_file_location(
        "write_browser", script.with_name("write_browser.py")
    )
    browser = module_from_spec(spec)
    spec.loader.exec_module(browser)
    monkeypatch.setattr(browser, "DOCS", tmp_path)

    def layout(folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "example.gds").touch()
        (folder / "example.png").touch()

    def export_samples(flavour, output):
        layout(output / "projects")
        layout(output / "schematics")
        (output / "schematics/example.gsch").touch()

    monkeypatch.setattr(browser, "export_samples", export_samples)
    cells = tmp_path / "kwasm/gds/si220"
    layout(cells)
    (tmp_path / "kwasm/viewer_si220.html").touch()
    models = tmp_path / "models/si220"
    models.mkdir(parents=True)
    (models / "example.png").touch()
    assert browser.catalogue("si220") == {
        "label": "Si220",
        "projects": ["example"],
        "schematics": ["example"],
        "cells": ["example"],
        "models": ["example"],
    }
    (cells / "broken.gds").touch()
    with pytest.raises(FileNotFoundError, match="broken.png"):
        browser.catalogue("si220")


@pytest.mark.parametrize("flavour", sorted(catalogue.TITLES))
def test_schematic_symbols(flavour):
    """Each public factory, including presets, has artwork or a native symbol."""
    from importlib.resources import files
    from xml.etree import ElementTree

    import kfactory as kf
    from gdsfactoryplus.factory_metadata import symbol_override

    module = importlib.import_module(f"cspdk.{flavour}")
    for name, cell in module._cells.items():
        if name.startswith("_"):
            continue
        base = cell.func if isinstance(cell, partial) else cell
        qualified = f"{base.__module__}.{name}"
        resource = symbol_override(qualified)
        if not resource:
            factory = kf.kcl.factories.get_by_qualified_name(qualified)
            info = factory.get_schematic().info
            if info["symbol"] != "ckt":
                assert info["symbol"] in {
                    "coupler",
                    "die",
                    "mzi-1x2",
                    "mzi-2x2",
                    "ring-single",
                    "ring-double",
                    "spiral",
                    "taper",
                }, qualified
                continue
            resource = info["display"]["symbol"]
        package, path = resource.split(":", 1)
        svg = ElementTree.fromstring(files(package).joinpath(path).read_bytes())
        assert svg.tag == "{http://www.w3.org/2000/svg}svg" and len(svg), qualified
