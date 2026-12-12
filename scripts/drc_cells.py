"""Build a separate default-cell DRC layout for each CORNERSTONE process."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from importlib import import_module
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import klayout.rdb as rdb

PROCESSES = {
    "ge_on_si": "ge_on_si",
    "si220": "si220_passive",
    "si220_ebeam_event": "si220_ebeam_event",
    "si220_student": "si220_student",
    "si340": "si340",
    "si500": "si500",
    "si_sus": "suspended_si_foundry_bias",
    "sin200": "sin200",
    "sin300": "sin300",
}
# Only die outlines and general-purpose wrappers are excluded. Arrays and
# composites with a specific optical function are tested alongside primitives.
CONTAINERS = {
    "add_fiber_array",
    "add_fiber_single",
    "add_pads_top",
    "array",
    "pack_doe",
    "pack_doe_grid",
}
SPACING = 250.0  # µm between adjacent bounding boxes


def controls(flavour: str, layers) -> dict[str, gf.Component]:
    """Deliberate 50 nm violations prove the selected deck ran on this GDS."""
    core = layers.NITRIDE if flavour in {"sin200", "sin300"} else layers.WG
    narrow = gf.Component()
    narrow.shapes(core).insert(kdb.DBox(0, 0, 5, 0.05))
    gap = gf.Component()
    gap.shapes(core).insert(kdb.DBox(0, 0, 5, 1))
    gap.shapes(core).insert(kdb.DBox(0, 1.05, 5, 2.05))
    result = {"check_width": narrow, "check_gap": gap}
    if flavour in {"si220", "si340", "si500"}:
        # A grating on silicon needs 200 nm overhang.
        grating = gf.Component()
        grating.shapes(core).insert(kdb.DBox(0, 0, 5, 3))
        grating.shapes(layers.GRA).insert(kdb.DBox(1, 1, 4, 2))
        result["check_grating"] = grating
    return result


def build(flavour: str, directory: Path) -> None:
    """Place every eligible factory at default settings and save the marker map."""
    pdk = import_module(f"cspdk.{flavour}").PDK
    # Clear the previous layout before restoring this process's layer indices.
    gf.clear_cache()
    pdk.activate(force=True)
    excluded = sorted(
        name
        for name in pdk.cells
        if name in CONTAINERS or name == "die" or name.startswith("die_")
    )
    names = sorted(pdk.cells.keys() - set(excluded))
    probes = controls(flavour, pdk.layers)
    if not names or probes.keys() & pdk.cells.keys():
        raise ValueError(f"{flavour}: empty cell selection or duplicate control name")
    columns = math.ceil(math.sqrt(len(names) + len(probes)))
    top = gf.Component(f"check_{flavour}")
    boxes = {}
    x = y = row_height = 0.0
    for index, name in enumerate([*names, *probes]):
        if index and index % columns == 0:
            x = 0.0
            y += row_height + SPACING
            row_height = 0.0
        component = probes[name] if name in probes else pdk.cells[name]()
        ref = top.add_ref(component, name=name)
        if ref.dxsize <= 0 or ref.dysize <= 0:
            raise ValueError(f"{flavour}.{name} has no geometry")
        ref.dxmin, ref.dymin = x, y
        boxes[name] = [ref.dxmin, ref.dymin, ref.dxmax, ref.dymax]
        row_height = max(row_height, ref.dysize)
        x = ref.dxmax + SPACING

    top.flatten()
    if flavour == "si_sus":
        top.remove_layers([pdk.layers.WG_MARK])
    if not top.get_region(pdk.layers.routing_error_marker).is_empty():
        raise ValueError(f"{flavour} contains a failed route")
    directory.mkdir(parents=True, exist_ok=True)
    top.write_gds(directory / "cells.gds", with_metadata=False)
    manifest = dict(
        flavour=flavour, process=PROCESSES[flavour], excluded=excluded, boxes=boxes
    )
    (directory / "cells.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"{flavour}: {len(names)} cells, {len(probes)} controls, {len(excluded)} excluded"
    )


# One known Run 50 marker per cell and rule, never a blanket cell waiver.
RUN50_EXCEPTIONS = {
    ("laser_full", "Width_WG"),
    ("laser_full_or_gc", "Width_WG"),
    ("laser_full_with_gc", "Width_WG"),
    ("laser_half", "Width_WG"),
    ("laser_half_or_gc", "Width_WG"),
    ("laser_half_with_gc", "Width_WG"),
    ("ysplitter", "Space_WG"),
}


def expected_controls(flavour: str) -> set[tuple[str, str]]:
    """Return the markers that must appear in the deliberately invalid cells."""
    layer = {
        "ge_on_si": "GE",
        "si_sus": "SUSPENDED_ETCH",
        "sin200": "SIN",
        "sin300": "SIN",
    }.get(flavour, "WG")
    expected = {("check_width", f"Width_{layer}"), ("check_gap", f"Space_{layer}")}
    if flavour in {"si220", "si340", "si500"}:
        expected.add(("check_grating", "GRATING_WG_OVERLAP"))
    if flavour == "si340":
        expected.add(("check_grating", "GRATING_RIB_OVERLAP"))
    if flavour == "si220_ebeam_event":
        # The merged trench reverses the tone of the narrow core and gap.
        expected.add(("check_width", "Space_EXPOSURE_MERGED"))
        expected.add(("check_gap", "Width_EXPOSURE_MERGED"))
    return expected


def _marker_box(value: rdb.RdbItemValue) -> kdb.DBox | None:
    if value.is_polygon():
        return value.polygon().bbox()
    if value.is_edge_pair():
        return value.edge_pair().bbox()
    if value.is_box():
        return value.box()
    if value.is_edge():
        return value.edge().bbox()
    if value.is_path():
        return value.path().bbox()
    if value.is_text():
        return value.text().bbox()
    return None


def read_markers(
    report: Path, boxes: dict[str, list[float]]
) -> Counter[tuple[str, str]]:
    """Map flat KLayout markers, including edge pairs, back to their source cell."""
    db = rdb.ReportDatabase("DRC")
    db.load(str(report))
    # Some checks put their markers just outside the drawn shapes.
    bounds = {name: kdb.DBox(*box).enlarged(5) for name, box in boxes.items()}
    counts = Counter()
    for item in db.each_item():
        rule = db.category_by_id(item.category_id()).name()
        # A rule can attach several shapes to the same violation. All of them
        # must belong to the same cell before a control or exception can apply.
        extent = kdb.DBox()
        for value in item.each_value():
            if (marker := _marker_box(value)) is not None:
                extent += marker
        locations = {
            name
            for name, box in bounds.items()
            if not extent.empty()
            and box.contains(extent.p1)
            and box.contains(extent.p2)
        }
        name = locations.pop() if len(locations) == 1 else "unmapped"
        counts[name, rule] += 1
    return counts


def check(directory: Path) -> bool:
    """Fail on unexpected errors, missing controls and additional foundry markers."""
    manifest = json.loads((directory / "cells.json").read_text())
    flavour = manifest["flavour"]
    counts = read_markers(directory / "cells.lyrdb", manifest["boxes"])
    required = expected_controls(flavour)
    exceptions = RUN50_EXCEPTIONS if flavour == "si220" else set()
    n = len(manifest["boxes"]) - len({cell for cell, _ in required})
    print(f"### {flavour} · {n} default cells · {manifest['process']}\n")
    print("| Cell | Rule | Markers | Result |")
    print("| --- | --- | ---: | --- |")
    passed = True
    for key in sorted(counts.keys() | required):
        cell, rule = key
        count = counts[key]
        if key in required and count:
            status = "Control detected"
        elif key in exceptions and count == 1:
            status = "Run 50 exception"
        else:
            status = "Missing control" if count == 0 else "Unexpected"
            passed = False
        print(f"| `{cell}` | `{rule}` | {count} | {status} |")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("build")
    generate.add_argument("flavour", choices=PROCESSES)
    generate.add_argument("directory", type=Path)
    verify = commands.add_parser("check")
    verify.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.flavour, args.directory)
    elif not check(args.directory):
        raise SystemExit(1)
