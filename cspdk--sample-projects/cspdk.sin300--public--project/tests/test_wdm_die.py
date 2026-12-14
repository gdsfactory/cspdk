"""Check O-band test-site connectivity, optical references and channel isolation."""

import csv
from collections import Counter

import numpy as np
import pytest
from cspdk.sin300 import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.demux import HAS_MMI_MODEL
from mycspdk.samples.wdm_die import DELAYS, wdm_die


def test_wdm_layout():
    """Each site has an isolated core and every MZI contributes exactly one loop."""
    PDK.activate()
    die = wdm_die()
    assert (die.dxsize, die.dysize) == (11470, 15450)
    die.get_netlist(recursive=True, on_dangling_port="error")
    core = die.get_region(LAYER.NITRIDE, merge=True)
    assert Counter(p.holes() for p in core.each()) == {0: 10, 3: 15, 6: 30}
    assert (core & die.get_region(LAYER.LBL)).is_empty()
    for spacing in DELAYS:
        for length in (500, 2000):
            link = die.insts[f"D{spacing}_B{length}_Z"]
            reference = die.insts[f"D{spacing}_REF{length}"]
            for prefix, end in (("tx", "in"), ("rx", "out")):
                ports = [link.ports[f"{prefix}{i}"] for i in range(1, 5)]
                assert all(p.dx == reference.ports[end].dx for p in ports)
                np.testing.assert_allclose(np.diff([p.dy for p in ports]), 127)


def test_wdm_export(tmp_path):
    """Check each launch against the map and quantify the intentional mismatch."""
    main(tmp_path, wdm_die=True)
    assert (tmp_path / "heater_die.gds").is_file()
    assert (tmp_path / "wdm_die.gds").is_file()
    with (tmp_path / "wdm_die.csv").open(encoding="utf-8") as stream:
        ports = {r["port"] for r in csv.DictReader(stream)}
    assert len(ports) == 335
    path = tmp_path / "wdm_channels.csv"
    if not HAS_MMI_MODEL:
        assert not path.exists()
        return
    with path.open(encoding="utf-8") as stream:
        channels = list(csv.DictReader(stream))
    assert len({r["input_port"] for r in channels}) == len(channels) == 120
    for row in channels:
        source, target = row["input_port"], row["target_port"]
        assert source in ports and target in ports
        assert target == source.replace("_tx", "_rx")
        spacing = int(source[1])
        index = int(source[-1])
        delta = (0.5, -1.5, 1.5, -0.5)[index - 1]
        assert float(row["wavelength_nm"]) == 1310 + spacing * delta
        levels = [float(row[f"rx{i}_dB"]) for i in range(1, 5)]
        selected = levels.pop(index - 1)
        assert -28 < selected < -23
        isolation = float(row["isolation_dB"])
        assert isolation == pytest.approx(selected - max(levels), abs=0.0002)
        if "_Z_" in source:
            assert isolation > 30
        else:
            assert 8 < isolation < 14
