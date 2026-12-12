"""Check fibre registration and trace both interferometers in the drawn silicon."""

import klayout.db as kdb
import numpy as np
import pytest
from cspdk.si220_student import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.mzi_die import mzi_die


def test_mzi_die() -> None:
    """Each row connects its own grating pair through zero or one MZI loop."""
    PDK.activate()
    chip = mzi_die()
    chip.get_netlist(recursive=True, on_dangling_port="error")
    assert (chip.dxsize, chip.dysize) == pytest.approx((6000, 3000))
    assert set(chip.layers) == {(3, 0), (99, 0), (100, 0)}
    assert (chip.get_region(LAYER.WG) & chip.get_region(LAYER.LBL)).is_empty()

    # Exclude the detached grating teeth and probe inside each taper.
    probe = chip.kcl.to_dbu(100)
    guides = [
        g
        for g in chip.get_region(LAYER.WG, merge=True).each()
        if g.bbox().width() > probe
    ]
    assert len(guides) == 3
    for name, y, delay in (("REF", -250, 0), ("D50", 0, 50), ("D100", 250, 100)):
        left, right = (chip.ports[f"{name}_{side}"] for side in ("in", "out"))
        assert left.dy == right.dy == y
        assert left.dx == chip.ports["REF_in"].dx < 0
        assert right.dx == chip.ports["REF_out"].dx > 0
        guide = next(g for g in guides if g.inside(kdb.Point(left.ix + probe, left.iy)))
        assert guide.inside(kdb.Point(right.ix - probe, right.iy))
        assert guide.holes() == (1 if delay else 0)
        if delay:
            # The lower arm travels the additional vertical distance twice.
            axis = chip.insts[name].ports["o1"].iy
            upper = guide.bbox().top - axis
            lower = axis - guide.bbox().bottom
            assert 2 * (lower - upper) == chip.kcl.to_dbu(delay)


def test_simulated_fringe_spacing(tmp_path) -> None:
    """The model predicts a local FSR of wavelength² / (group index × delay)."""
    main(tmp_path)
    traces = np.genfromtxt(tmp_path / "transmission.csv", delimiter=",", names=True)
    assert np.all((0 < traces["REF"]) & (traces["REF"] < 1))
    for name, expected_nm in (("D50", 12.4), ("D100", 6.2)):
        power = traces[name] / traces["REF"]
        peaks = (power[1:-1] > power[:-2]) & (power[1:-1] > power[2:])
        wavelengths = traces["wavelength_nm"][1:-1][peaks]
        assert len(wavelengths) >= 3
        assert np.diff(wavelengths) == pytest.approx(expected_nm, abs=0.2)
