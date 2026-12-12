"""Verify the phased-array optical feed and each independent heater circuit."""

import klayout.db as kdb
import networkx as nx
import pytest
from cspdk.si220 import LAYER, PDK

from mycspdk.samples.sample_lidar import sample_lidar


@pytest.mark.parametrize("pitch", [20, 40, 80])
def test_balanced_feed(pitch):
    """Each emitter sees its own heater and the same optical path length."""
    PDK.activate()
    chip = sample_lidar(output_pitch=pitch)
    chip.get_netlist(recursive=True, on_dangling_port="error")
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    assert chip.get_region(LAYER.WG, merge=True).count() == 1
    outputs = [chip.ports[f"out_{i}"] for i in range(1, 5)]
    assert all(p.port_type == "vertical_te" for p in outputs)
    assert len({p.dx for p in outputs}) == 1
    assert [p.dy for p in outputs] == [(i - 1.5) * pitch for i in range(4)]

    netlist = chip.get_netlist()
    graph = nx.Graph()
    for net in netlist["nets"]:
        a, port = net["p1"].split(",")
        b, _ = net["p2"].split(",")
        if port.startswith("o"):
            graph.add_edge(a, b)
    assert nx.is_tree(graph)
    ports = netlist["ports"]
    lengths = []
    for channel, emitter in enumerate(outputs, start=1):
        start = ports["in"].split(",")[0]
        end = ports[emitter.name].split(",")[0]
        path = nx.shortest_path(graph, start, end)
        assert f"heater_{channel}" in path
        devices = [netlist["instances"][name] for name in path]
        assert sum(d["component"] == "mmi1x2" for d in devices) == 2
        assert sum(d["component"] == "straight_heater_metal" for d in devices) == 1
        # The two MMIs and both gratings are identical on each path.
        lengths.append(sum(d["info"].get("length", 0) for d in devices))
    assert lengths == pytest.approx([lengths[0]] * 4)


@pytest.mark.parametrize("pitch", [20, 40, 80])
def test_heater_pad_pairs(pitch):
    """Trace the actual metal islands from each probe pad to its heater."""
    PDK.activate()
    chip = sample_lidar(output_pitch=pitch)
    metal = chip.get_region(LAYER.PAD, merge=True)
    filaments = chip.get_region(LAYER.HEATER, merge=True)
    assert metal.count() == 8
    assert filaments.count() == 4
    assert metal.space_check(chip.kcl.to_dbu(10.0)).is_empty()
    pads = chip.ports.filter(port_type="pad")
    for bank in (1, -1):
        xs = sorted(p.dx for p in pads if bank * p.dy > 0)
        assert [x - xs[0] for x in xs] == pytest.approx([0, 127, 254, 381])

    ordered = sorted(filaments.each(), key=lambda p: p.bbox().bottom)
    for channel, heater in enumerate(ordered, start=1):
        contacts = metal.interacting(kdb.Region(heater))
        assert contacts.count() == 2
        names = {
            pad.name
            for island in contacts.each()
            for pad in pads
            if island.inside(pad.icenter)
        }
        assert names == {f"e{channel}_l", f"e{channel}_r"}


def test_lidar_heater_clearance():
    """Reject pitches that would close the gap between the two inner contacts."""
    PDK.activate()
    with pytest.raises(ValueError, match="output_pitch"):
        sample_lidar(output_pitch=19.9)
