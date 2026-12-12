"""Compare Si220 GDS hierarchy with independently specified connections.

Elvis collapses the two-port routing cells. Name the interfaces explicitly
so the comparison also checks each external fibre and each probe terminal.
"""

import elvis
import pytest
from cspdk.si220 import LAYER, PDK

from mycspdk.samples.sample_lidar import sample_lidar
from mycspdk.samples.switch_tree import switch_tree
from mycspdk.samples.transceiver_mzi import transceiver_mzi


@pytest.fixture(autouse=True)
def activate_pdk():
    PDK.activate()


def _schematic(devices, links, *, fibres=None, pads=None, ports=None):
    """Attach gratings and probe pads to a logical netlist."""
    instances = {name: {"component": kind} for name, kind in devices.items()}
    nets = [{"p1": src, "p2": dst} for src, dst in links]
    ports = dict(ports or {})
    for name, terminal in (fibres or {}).items():
        instances[f"G_{name}"] = {"component": "grating_coupler_rectangular"}
        nets.append({"p1": terminal, "p2": f"G_{name},o1"})
        ports[name] = f"G_{name},o2"
    for name, terminal in (pads or {}).items():
        instances[f"P_{name}"] = {"component": "pad"}
        nets.append({"p1": terminal, "p2": f"P_{name},e1"})
        ports[name] = f"P_{name},pad"
    return {"instances": instances, "nets": nets, "ports": ports}


def _check(path, expected):
    report = elvis.lvs(str(path), expected, short_layers=[tuple(LAYER.PAD)])
    assert report["ok"], report


def _tree(stages):
    """Binary addressing in fibre order, with south-facing switches mirrored."""
    size = 2**stages
    devices = {f"S{i}": "mzi" for i in range(1, size)}
    links = []
    fibres = {"in": "S1,o1"}
    pads = {}
    for level in range(stages):
        first = 2**level
        for i in range(first, 2 * first):
            pads[f"S{i}_L"] = f"S{i},e1"
            pads[f"S{i}_R"] = f"S{i},e2"
            south = level > 0 and i < first + first // 2
            for bit, pin in enumerate(("o2", "o3") if south else ("o3", "o2")):
                child = 2 * i + bit
                if child < size:
                    links.append((f"S{i},{pin}", f"S{child},o1"))
                else:
                    fibres[f"out_{child - size + 1}"] = f"S{i},{pin}"
    return _schematic(devices, links, fibres=fibres, pads=pads)


@pytest.mark.parametrize(
    "stages,pitch", [(1, 127), (2, 127), (3, 250), (4, 127), (5, 127)]
)
def test_tree_lvs(tmp_path, stages, pitch):
    """Compare every branch of the switch tree, including all heater pads."""
    path = switch_tree(stages=stages, output_pitch=pitch).write_gds(
        tmp_path / "tree.gds"
    )
    _check(path, _tree(stages))


def test_reversed_branches_fail(tmp_path):
    """A connectivity error can survive DRC even if both waveguides are intact."""
    path = switch_tree(stages=2).write_gds(tmp_path / "tree.gds")
    expected = _tree(2)
    left, right = expected["nets"][:2]
    left["p2"], right["p2"] = right["p2"], left["p2"]
    report = elvis.lvs(str(path), expected)
    assert not report["ok"] and report["net_errors"]


def test_switch_unit_lvs(tmp_path):
    """Check the balanced MZI used at every node, down to its two MMIs."""
    path = tmp_path / "switch.gds"
    switch_tree().insts["S1"].cell.write(str(path))
    expected = _schematic(
        {"cp1": "mmi1x2", "cp2": "mmi2x2", "sxt": "straight_heater_metal"},
        [("cp1,o2", "sxt,o1"), ("sxt,o2", "cp2,o3"), ("cp1,o3", "cp2,o4")],
        ports={
            "o1": "cp1,o1",
            "o2": "cp2,o2",
            "o3": "cp2,o1",
            "e1": "sxt,l_e2",
            "e2": "sxt,r_e2",
        },
    )
    _check(path, expected)


def test_lidar_lvs(tmp_path):
    """Check both splitting stages and the one-to-one drive map."""
    devices = dict.fromkeys(("root", "south", "north"), "mmi1x2")
    links = [("root,o3", "south,o1"), ("root,o2", "north,o1")]
    fibres = {"in": "root,o1"}
    pads = {}
    for i, branch in enumerate(("south,o3", "south,o2", "north,o3", "north,o2"), 1):
        devices[f"heater_{i}"] = "straight_heater_metal"
        links.append((branch, f"heater_{i},o1"))
        fibres[f"out_{i}"] = f"heater_{i},o2"
        for side in ("l", "r"):
            pads[f"e{i}_{side}"] = f"heater_{i},{side}_e2"
    path = sample_lidar().write_gds(tmp_path / "lidar.gds")
    _check(path, _schematic(devices, links, fibres=fibres, pads=pads))


@pytest.mark.parametrize("length_heater", [100, 320])
def test_transceiver_lvs(tmp_path, length_heater):
    """Check the MZI core and the connections to the fibre-array block separately."""
    core = _schematic(
        {"splitter": "mmi2x2", "combiner": "mmi2x2", "heater": "straight_heater_metal"},
        [
            ("splitter,o3", "heater,o1"),
            ("heater,o2", "combiner,o2"),
            ("splitter,o4", "combiner,o1"),
        ],
        ports={
            "o1": "splitter,o1",
            "o2": "splitter,o2",
            "o3": "combiner,o3",
            "o4": "combiner,o4",
            "l_e2": "heater,l_e2",
            "r_e2": "heater,r_e2",
        },
    )
    chip = transceiver_mzi(length_heater=length_heater)
    fanout = chip.insts["fanout"].cell
    (mzi,) = (
        ref.cell
        for ref in fanout.insts
        if ref.cell.function_name == "mzi_heater_python"
    )
    assert mzi.insts["heater"].cell.settings.length == length_heater
    core_path = tmp_path / "core.gds"
    mzi.write(str(core_path))
    _check(core_path, core)

    expected = _schematic(
        {"fanout": "add_fiber_array"},
        [],
        ports={f"o{i}": f"fanout,o{i}" for i in range(1, 5)},
        pads={"e1": "fanout,l_e2", "e2": "fanout,r_e2"},
    )
    _check(chip.write_gds(tmp_path / "transceiver.gds"), expected)

    # The fanout routes each numbered fibre to the same-numbered MZI port.
    path = str(tmp_path / "fanout.gds")
    fanout.write(path)
    routed = elvis.simplify(elvis.extract_netlist(path), output_format="elvis")
    (device,) = routed["instances"]
    assert routed["instances"][device] == "mzi_heater_python"
    assert routed["ports"] == {
        name: f"{device},{name}" for name in ("o1", "o2", "o3", "o4", "l_e2", "r_e2")
    }
