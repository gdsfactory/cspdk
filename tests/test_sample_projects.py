"""Check first runs and editor discovery in standalone copies of the sample projects."""

import ast
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import klayout.db as kdb
import pytest

import cspdk

ROOT = Path(cspdk.__file__).parents[1]
# Each template has its own working band and at least one project-defined layout.
EXAMPLES = {
    "ge_on_si": (
        3.8,
        "waveguide_loop",
        "edge_coupler_die",
        "edge_mzi",
        "spectrometer",
        "coupler_die",
        "ysplitter_die",
    ),
    "si220": (
        1.55,
        "sample_route_python",
        "mzi_heater_with_pads",
        "switch_tree",
        "switch_test_die",
        "sample_lidar",
        "transceiver_mzi",
    ),
    "si220_student": (1.55, "mzi_die", "student_mzi", "lab_die"),
    "si220_ebeam_event": (1.55, "ring_die"),
    "si340": (1.55, "thermal_mzi_die", "optical_hybrid", "hybrid_die"),
    "si500": (
        1.55,
        "coupler_gap_sweep",
        "thermal_mzi_die",
        "lattice_filter",
        "filter_bank",
    ),
    "si_sus": (3.8, "loss_die", "absorption_sensor"),
    "sin200": (0.78, "visible_cutback", "splitter_tree", "phased_array", "visible_die"),
    "sin300": (1.55, "heater_die", "demux", "wdm_die"),
}

# Expect each heated export even if a regression drops both the GDS and its map.
HEATERS = {
    "si220": {
        "transceiver_mzi": 1,
        "switch_tree": 15,
        "sample_lidar": 4,
        "switch_test_die": 23,
    },
    "si340": {"thermal_mzi_die": 9},
    "si500": {"thermal_mzi_die": 3, "filter_bank": 4},
    "sin300": {"heater_die": 12},
}


def check_heater_pads(layout: kdb.Layout, path: Path, count: int) -> None:
    """Trace each filament through two separate metal leads to its mapped pads."""
    top = layout.top_cell()
    heaters = kdb.Region(top.begin_shapes_rec(layout.layer(39, 0))).merged()
    metal = kdb.Region(top.begin_shapes_rec(layout.layer(41, 0))).merged()
    assert heaters.count() == count, path
    pads = {}
    with path.with_suffix(".csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["type"] == "pad":
                name = row["port"]
                assert name and name not in pads, (path, name)
                pads[name] = kdb.DPoint(
                    float(row["x_um"]), float(row["y_um"])
                ).to_itype(layout.dbu)
    assert len(pads) == 2 * count, path

    # Si500 also has unused pads. Start at the heaters and follow only wired metal.
    used = set()
    probe = kdb.DBox(-40, -40, 40, 40).to_itype(layout.dbu)
    for heater in heaters.each():
        filament = kdb.Region(heater)
        contacts = metal.interacting(filament)
        assert contacts.count() == 2, (path, heater.bbox())
        for lead in contacts.each():
            assert (kdb.Region(lead) & filament).area() > 0, (path, lead.bbox())
            names = [name for name, point in pads.items() if lead.inside(point)]
            assert len(names) == 1, (path, lead.bbox(), names)
            name = names[0]
            assert name not in used, (path, name)
            used.add(name)
            point = pads[name]
            footprint = kdb.Region(probe.moved(point.x, point.y))
            assert (footprint - kdb.Region(lead)).is_empty(), (path, name)
    assert used == set(pads), path


@pytest.mark.parametrize("flavour", EXAMPLES)
def test_standalone_project(flavour: str, tmp_path: Path) -> None:
    """A fresh process per project prevents mycspdk and cell cache collisions."""
    source = ROOT / "cspdk--sample-projects" / f"cspdk.{flavour}--public--project"
    shutil.copy(source / "pyproject.toml", tmp_path)
    package = tmp_path / "mycspdk"
    shutil.copytree(
        source / "mycspdk", package, ignore=shutil.ignore_patterns("__pycache__")
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    command = [sys.executable, "-m", "mycspdk"]
    help_text = subprocess.run(
        [*command, "--help"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "--output" in help_text
    assert not (tmp_path / "build").exists()
    option = {
        "si220": "--all",
        "ge_on_si": "--spectrometer",
        "si340": "--hybrid-die",
        "sin200": "--visible-die",
        "si220_student": "--lab-die",
        "si500": "--filter-bank",
        "sin300": "--wdm-die",
    }.get(flavour)
    if option:
        command.append(option)
    subprocess.run(command, cwd=tmp_path, env=env, check=True)
    subprocess.run(
        [sys.executable, __file__, flavour],
        cwd=package,
        env=env,
        check=True,
    )
    layouts = list((tmp_path / "build").glob("*.gds"))
    assert layouts
    expected = HEATERS.get(flavour, {})
    assert expected.keys() <= {path.stem for path in layouts}
    for path in [*layouts, *tmp_path.glob("*.gds")]:
        layout = kdb.Layout()
        layout.read(str(path))
        top = layout.top_cell()
        assert not top.bbox().empty(), path
        # All PDKs mark failed routes on 1000/0.
        assert top.bbox(layout.layer(1000, 0)).empty(), path
        if path in layouts and path.stem in expected:
            check_heater_pads(layout, path, expected[path.stem])
        if path.stem.startswith("mzi_gratings_"):
            # A single MZI has one closed loop on its waveguide mask.
            layer = layout.layer(203 if flavour.startswith("sin") else 3, 0)
            (core,) = kdb.Region(top.begin_shapes_rec(layer)).merged().each()
            assert core.holes() == 1, path
            if flavour == "si340":
                # The rib fanout is built by the schematic router, separately
                # from the Python sample. Check the final mask at both splits.
                slab = kdb.Region(top.begin_shapes_rec(layout.layer(5, 0))).merged()
                assert not slab.is_empty()
                assert slab.space_check(
                    round(0.2 / layout.dbu), ignore_angle=45
                ).is_empty(), path


def check_wires(source: Path) -> None:
    """Mosaic draws wires on a grid. Compilation alone only checks the named nets."""
    import networkx as nx

    wires = nx.Graph()
    pins = {}
    positions = set()
    for symbol in json.loads(source.read_text()).values():
        kind = symbol["type"]
        if kind == "polyline":  # Livewire route in physical coordinates
            continue
        x, y = symbol["x"], symbol["y"]
        if kind == "wire":
            wires.add_edge((x, y), (x + symbol["rx"], y + symbol["ry"]))
            continue

        assert (x, y) not in positions, (source, x, y)
        positions.add((x, y))
        mirrored = symbol.get("transform", [1])[0] == -1
        if kind == "port":
            if symbol.get("variant") in {"emitter", "detector"}:
                x += 0 if mirrored else 2
                y += 1
            contacts = {"P": (x, y)}
        elif kind == "isource":  # Horizontal current source in the Si220 sweep
            contacts = {"P": (x, y + 1), "N": (x + 2, y + 1)}
        else:
            layout = symbol["mosaic_symbol_layout"]
            assert layout["model"] == symbol["model"]
            span = max(layout["dims"]) + 1
            if symbol["model"].endswith(".straight"):
                # Mosaic uses the registered waveguide SVG only for circuit symbols.
                assert kind == "ckt", (source, symbol["model"])
            if kind == "ckt":
                # A stale size makes Mosaic fall back to a blank circuit box.
                assert layout["size"] == span + 1, (source, symbol["model"])
            contacts = {
                p["name"]: (x + (span - p["x"] if mirrored else p["x"]), y + p["y"])
                for p in layout["ports"]
            }
        for name, net in symbol["nets"].items():
            point = contacts[name]
            assert point not in pins, (source, point)
            pins[point] = net

    assert pins.keys() <= wires.nodes, source
    assert all(point in pins or degree > 1 for point, degree in wires.degree), source
    connected = list(nx.connected_components(wires))
    assert len(connected) == len(set(pins.values())), source
    for group in connected:
        assert len({pins[p] for p in group if p in pins}) == 1, (source, group)


def check_livewire(source: Path, cells: dict, compiled: dict) -> None:
    """Compare saved local coordinates with the PDK and transformed pins with routes."""
    import gdsfactory as gf

    schematic = json.loads(source.read_text())
    pins = {}
    for name, symbol in schematic.items():
        if "model" not in symbol:
            continue
        factory = cells[symbol["model"].split(".")[-1]]
        cell = factory(**symbol.get("props", {}))
        bbox = cell.dbbox()
        centre = bbox.center()
        assert (bbox.left, bbox.bottom, bbox.width(), bbox.height()) == pytest.approx(
            tuple(symbol[f"bbox_{key}"] for key in ("xmin", "ymin", "width", "height"))
        ), (source, name)
        # Livewire stores positions in screen coordinates. The bounding box
        # lower left and the original port angles still use GDS coordinates.
        transform = kdb.DCplxTrans(
            1,
            symbol["irl_orientation"],
            symbol["irl_flip"],
            symbol["irl_x"],
            symbol["irl_y"],
        )
        assert {p.name for p in cell.ports} == {p["name"] for p in symbol["ports"]}, (
            name
        )
        for pin in symbol["ports"]:
            key = (name, pin["name"])
            port = cell.ports[pin["name"]]
            assert port.port_type == pin["port_type"], key
            assert port.layer == gf.get_layer(tuple(pin["layer"])), key
            assert port.width == pytest.approx(pin["width"]), key
            assert port.orientation == pytest.approx(pin["orientation"]), key
            offset = pin["irl_rx"], pin["irl_ry"]
            assert offset == pytest.approx((port.dx - centre.x, centre.y - port.dy)), (
                source,
                key,
            )
            endpoint = transform * kdb.DPoint(*offset)
            angle = transform.angle + (
                port.orientation if transform.is_mirror() else -port.orientation
            )
            pins[key] = (endpoint.x, endpoint.y), angle % 360

    for route in schematic.values():
        if route["type"] != "polyline":
            continue
        points = route["vertices"]
        for end, idx, adjacent in (("start", 0, 1), ("finish", -1, -2)):
            terminal = route["terminals"][end]
            device, pin = terminal["component_id"], terminal["port_name"]
            assert schematic[device]["nets"][pin] == route["net"]
            position, angle = pins[device, pin]
            x, y = points[idx]
            x1, y1 = points[adjacent]
            assert position == pytest.approx((x, y), abs=1e-6, rel=0), (
                source,
                device,
                pin,
            )
            assert angle == pytest.approx(
                math.degrees(math.atan2(y1 - y, x1 - x)) % 360
            ), (source, device, pin)

    # Simulation sources and grounds have no physical pin of their own.
    markers = {s["name"]: s for s in schematic.values() if s["type"] == "port"}
    assert markers.keys() == compiled.keys(), source
    for name, marker in markers.items():
        device, pin = compiled[name]["instance"], compiled[name]["port"]
        assert schematic[device]["nets"][pin] == marker["nets"]["P"], (source, name)
        if "attached_port" in marker:
            assert marker["attached_port"] == {"component_id": device, "port_name": pin}


def check_project(flavour: str) -> None:
    """Discover the project from a nested folder, as when editing a sample."""
    import gdsfactory as gf
    from gdsfactoryplus.cli.common import find_project_dir, load_cells
    from gdsfactoryplus.compile import build_nyancir_gds
    from gdsfactoryplus.pdk import project_config
    from gdsfactoryplus.schematic_netlist import model_key

    project = find_project_dir()
    assert project == Path.cwd().parent
    config = project_config()
    name = config["pdk"]["name"]
    assert name == f"cspdk.{flavour}"
    assert name in config["pdk"]["options"]
    wavelength, *examples = EXAMPLES[flavour]
    sweep = config["sim"]["x"]
    assert sweep["name"] == "wl"
    assert sweep["min"] < wavelength < sweep["max"]
    assert sweep["num"] > 1

    cells = load_cells(project, name)
    pdk = gf.get_active_pdk()
    assert "straight" in pdk.cells.keys() & pdk.models.keys()
    # The v2 sidebar indexes module-level decorated functions without importing them.
    indexed = {
        node.name
        for path in Path.cwd().rglob("*.py")
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.decorator_list
    }
    for example in examples:
        assert example in indexed, example
        assert example in cells.keys() - pdk.cells.keys()
        assert not cells[example]().bbox().empty()

    routing = config["livewire"]
    xs = pdk.get_cross_section(routing["default_cross_section"])
    radius = routing["default_bend_radius"]
    assert radius == xs.radius
    bend = cells[routing["default_bend"]](radius=radius)
    for port in bend.ports:
        assert port.width == xs.width
        assert port.layer == gf.get_layer(xs.layer)

    sources = sorted(Path.cwd().glob("*.gsch"))
    assert sources
    # The editor indexes factories by their full module paths.
    library = {
        model_key(s["model"]): {"name": s["model"].split(".")[-1]}
        for source in sources
        for s in json.loads(source.read_text()).values()
        if "model" in s
    }
    # Like the editor worker, expose project-local subcircuits to the SAX solver.
    for entry in library.values():
        factory = entry["name"]
        if factory not in pdk.cells:
            pdk.register_cells(**{factory: cells[factory]})
    (project / "build" / "models.nyanlib").write_text(json.dumps(library))
    for source in sources:
        check_wires(source)
        layout = project / source.with_suffix(".gds").name
        result = build_nyancir_gds(
            str(source), str(layout), name, str(layout.with_suffix(".dschematic"))
        )
        assert layout.is_file()
        compiled = json.loads(layout.with_suffix(".dschematic").read_text())
        check_livewire(source, cells, compiled["ports"])
        assert not result["warnings"], result["warnings"]
        if source.stem in {
            "demux",
            "lattice_filter",
            "optical_hybrid",
            "absorption_sensor",
            "phased_array",
            "spectrometer",
        }:
            # The editable circuit and Python export must draw the same mask.
            device = cells[source.stem]()
            drawn = kdb.Layout()
            drawn.read(str(layout))
            assert drawn.dbu == device.kcl.dbu
            # The spectrometer schematic omits the outline and row labels.
            layers = (
                [tuple(pdk.layers.WG)]
                if source.stem == "spectrometer"
                else device.layers
            )
            for layer in layers:
                shapes = drawn.top_cell().begin_shapes_rec(drawn.layer(*layer))
                assert (kdb.Region(shapes) ^ device.get_region(layer)).is_empty(), (
                    source,
                    layer,
                )
        if flavour == "si220":
            check_heater_sweep(source, project)
        elif source.stem != "ring_die":
            # The complete event die routes every port internally.
            check_passive_sweep(source, project, name, sweep)


def check_passive_sweep(source: Path, project: Path, name: str, sweep: dict) -> None:
    """Check transmission in both the schematic and the routed layout."""
    import numpy as np
    from gdsfactoryplus.sim.sax import simulate_layout_sax, simulate_mosaic_sax

    # Compare interferometers to the independently built Python layouts.
    references = {
        "delay": ("transmission.csv", "D50"),
        "edge_mzi": ("edge_mzi.csv", "through_power"),
        "spectrometer": ("spectrometer_calibration.csv", "row_{}"),
    }
    if source.stem in references:
        filename, column = references[source.stem]
        data = np.genfromtxt(project / "build" / filename, delimiter=",", names=True)
        wl = data["wavelength_nm"] / 1000
        args = (str(source), f"{name}.PDK", float(wl[0]), float(wl[-1]), len(wl))
    elif source.stem == "phased_array":
        args = (str(source), f"{name}.PDK", 0.62, 0.656, 73)
    elif source.stem == "demux":
        args = (str(source), f"{name}.PDK", 1.302, 1.318, 81)
    else:
        args = (str(source), f"{name}.PDK", sweep["min"], sweep["max"], 101)
    default = ("in,out1", "in,out2") if source.stem.startswith("mzi_") else ("o1,o2",)
    traces = {
        "demux": ("in,out1", "in,out2", "in,out3", "in,out4"),
        "lattice_filter": ("W1,E1", "W1,E2"),
        "optical_hybrid": ("signal,i_plus", "lo,q_minus"),
        "absorption_sensor": ("short_in,short_out", "long_in,long_out"),
        "phased_array": tuple(f"in,emit_{i}" for i in range(1, 9)),
        "spectrometer": tuple(f"west_{i},east_{i}" for i in range(18)),
    }.get(source.stem, default)
    for routed, response in (
        (False, simulate_mosaic_sax(*args, project_root=str(project))),
        (True, simulate_layout_sax(*args)),
    ):
        assert not response["invalid_samples"]["invalid"]
        for i, key in enumerate(traces):
            field = response["sdict"][key]
            power = np.square(field["real"]) + np.square(field["imag"])
            assert 0 < power.max() <= 1 + 1e-6
            if source.stem in references:
                # The Ge schematic omits the same 250 µm of leads on each path.
                if source.stem == "edge_mzi" and not routed:
                    power *= 10 ** (-5 * 0.025 / 10)
                np.testing.assert_allclose(power, data[column.format(i)], atol=1e-6)
                # The balanced reference has no fringes.
                if source.stem == "spectrometer" and i == 0:
                    continue
            if (
                len(traces) > 1
                or source.stem == "ring_through"
                or source.stem in references
            ):
                assert np.ptp(power) > 0.1 * power.max(), key


def check_heater_sweep(source: Path, project: Path) -> None:
    """With separate heater terminals, both detector powers must vary during the sweep."""
    from gdsfactoryplus.sim.circulax import (
        simulate_layout_circulax,
        simulate_mosaic_circulax,
    )

    for simulate in (simulate_mosaic_circulax, simulate_layout_circulax):
        result = simulate(
            nyancir_path=str(source),
            pdk_qn="cspdk.si220.PDK",
            analysis_type="dc",
            is_complex=True,
            g_leak=1e-12,
            project_root=str(project),
        )
        sweep = json.loads(result["result_json"])
        assert not sweep["invalid_samples"]["invalid"]
        ports = sweep["ports"]
        drive = ports["H.l_e2"]["power_mw"]
        assert drive[0] == pytest.approx(0) and drive[-1] > 0
        for terminal in ("I.N", "H.r_e2", "R.l_e2", "R.r_e2", "load_dark.p1"):
            assert all(abs(p) < 1e-9 for p in ports[terminal]["power_mw"]), terminal
        bar = ports["load_bar.p1"]["power_mw"]
        cross = ports["load_cross.p1"]["power_mw"]
        assert max(bar) - min(bar) > 0.5
        assert cross[bar.index(min(bar))] - cross[bar.index(max(bar))] > 0.5


if __name__ == "__main__":
    check_project(sys.argv[1])
