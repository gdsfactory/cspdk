"""Generate sample previews and index the assets built by the reference pages."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import klayout.lay as lay

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LABELS = {
    "si220": "Si220",
    "si340": "Si340",
    "si500": "Si500",
    "sin200": "SiN200",
    "sin300": "SiN300",
    "si_sus": "Suspended Si",
    "ge_on_si": "Ge-on-Si",
    "si220_ebeam_event": "E-beam event",
    "si220_student": "Student SOI",
}


def preview(path: Path) -> None:
    """Keep thin waveguides legible even at die scale."""
    view = lay.LayoutView()
    view.set_config("grid-visible", "false")
    view.set_config("background-color", "#071429")
    view.load_layout(str(path))
    view.max_hier()
    view.zoom_fit()
    colors = {
        5: 0x2B6477,  # slab
        6: 0xDC6AF9,  # gratings
        204: 0xDC6AF9,
        39: 0xFF5168,  # heaters
        41: 0xEFA241,  # metal
        99: 0x476795,  # floorplan
        100: 0xFFE784,  # labels
    }
    for layer in view.each_layer():
        number = layer.source_layer
        layer.dither_pattern = 1 if number == 99 else 0
        layer.width = 1 if number == 99 else 2
        layer.frame_color = layer.fill_color = colors.get(number, 0x83E8FB)
    view.save_image(str(path.with_suffix(".png")), 1600, 1000)


def export_samples(flavour: str, output: Path) -> None:
    """Isolate each project's mycspdk namespace, caches and generated files."""
    project = ROOT / "cspdk--sample-projects" / f"cspdk.{flavour}--public--project"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy(project / "pyproject.toml", work)
        shutil.copytree(
            project / "mycspdk",
            work / "mycspdk",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        env = dict(
            os.environ, MPLBACKEND="Agg", PYTHONPATH=os.pathsep.join([tmp, str(ROOT)])
        )
        for key in ("GFP_API_KEY", "GDSFACTORYPLUS_API_KEY", "SIMCLOUD_APIKEY"):
            env.pop(key, None)
        subprocess.run(
            [sys.executable, ROOT / ".github/export_project.py", flavour],
            cwd=work,
            env=env,
            check=True,
        )
        if output.exists():
            shutil.rmtree(output)
        for group, folder in (("projects", "build"), ("schematics", "schematics")):
            target = output / group
            target.mkdir(parents=True)
            for layout in (work / folder).glob("*.gds"):
                shutil.copy(layout, target)
                preview(target / layout.name)
                if group == "schematics":
                    shutil.copy(
                        work / "mycspdk" / layout.with_suffix(".gsch").name, target
                    )


def catalogue(flavour: str) -> dict:
    """List available previews and reject incomplete exports at build time."""
    result = {"label": LABELS[flavour]}
    assets = DOCS / "kwasm"
    viewer = assets / f"viewer_{flavour}.html"
    if not viewer.is_file():
        raise FileNotFoundError(viewer)
    samples = assets / "samples" / flavour
    export_samples(flavour, samples)
    groups = {
        "projects": samples / "projects",
        "schematics": samples / "schematics",
        "cells": assets / "gds" / flavour,
        "models": DOCS / "models" / flavour,
    }
    for group, folder in groups.items():
        files = sorted(folder.glob("*.png" if group == "models" else "*.gds"))
        if not files:
            raise ValueError(f"No {group} found for {flavour} in {folder}")
        for path in files:
            if not path.with_suffix(".png").is_file():
                raise FileNotFoundError(path.with_suffix(".png"))
        result[group] = [path.stem for path in files]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flavours", nargs="+", choices=LABELS)
    index = {flavour: catalogue(flavour) for flavour in parser.parse_args().flavours}
    (DOCS / "kwasm/browser.json").write_text(json.dumps(index), encoding="utf-8")
