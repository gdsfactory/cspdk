"""Check first runs and editor discovery in standalone copies of the sample projects."""

import json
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
    "ge_on_si": (3.8, "edge_coupler_die", "coupler_die", "ysplitter_die"),
    "si220": (
        1.55,
        "mzi_heater_with_pads",
        "switch_tree",
        "sample_lidar",
        "transceiver_mzi",
    ),
    "si220_student": (1.55, "mzi_die"),
    "si220_ebeam_event": (1.55, "ring_die"),
    "si340": (1.55, "thermal_mzi_die"),
    "si500": (1.55, "coupler_gap_sweep", "thermal_mzi_die"),
    "si_sus": (3.8, "loss_die"),
    "sin200": (0.78, "visible_cutback"),
    "sin300": (1.55, "heater_die"),
}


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
    subprocess.run([sys.executable, "-m", "mycspdk"], cwd=tmp_path, env=env, check=True)
    subprocess.run(
        [sys.executable, __file__, flavour],
        cwd=package,
        env=env,
        check=True,
    )
    layouts = list((tmp_path / "build").glob("*.gds"))
    assert layouts
    for path in [*layouts, tmp_path / "schematic.gds"]:
        layout = kdb.Layout()
        layout.read(str(path))
        top = layout.top_cell()
        assert not top.bbox().empty(), path
        # All PDKs mark failed routes on 1000/0.
        assert top.bbox(layout.layer(1000, 0)).empty(), path


def check_project(flavour: str) -> None:
    """Discover the project from a nested folder, as when editing a sample."""
    import gdsfactory as gf
    from gdsfactoryplus.cli.common import find_project_dir, load_cells
    from gdsfactoryplus.compile import build_nyancir_gds
    from gdsfactoryplus.pdk import project_config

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
    for example in examples:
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

    (source,) = Path.cwd().glob("*.gsch")
    result = build_nyancir_gds(
        str(source),
        str(project / "schematic.gds"),
        name,
        str(project / "schematic.dschematic"),
    )
    assert not result["warnings"], result["warnings"]
    if flavour == "si220":
        check_heater_sweep(source, project)


def check_heater_sweep(source: Path, project: Path) -> None:
    """With separate heater terminals, both detector powers must vary during the sweep."""
    from gdsfactoryplus.sim.circulax import simulate_layout_circulax

    result = simulate_layout_circulax(
        nyancir_path=str(source),
        pdk_qn="cspdk.si220.PDK",
        analysis_type="dc",
        is_complex=True,
        g_leak=1e-12,
        project_root=str(project),
    )
    sweep = json.loads(result["result_json"])
    assert not sweep["invalid_samples"]["invalid"]
    for detector in ("load_bar.p1", "load_cross.p1"):
        power = sweep["ports"][detector]["power_mw"]
        assert max(power) - min(power) > 0.5


if __name__ == "__main__":
    check_project(sys.argv[1])
