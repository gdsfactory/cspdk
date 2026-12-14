"""Check the Ge-on-Si interferometer geometry and spectral response."""

import numpy as np
import pytest
from cspdk.ge_on_si import LAYER, PDK, cells

from mycspdk.samples import edge_mzi


@pytest.mark.skipif(not edge_mzi.AVAILABLE, reason="Requires the Ge-on-Si Y model")
def test_edge_mzi_fits_die():
    """The upper edge of the rib, including its half-width, must fit the die."""
    PDK.activate()
    chip = edge_mzi.edge_mzi(upper_rise=7715.4)
    assert chip.dymax == cells.die().dymax
    with pytest.raises(ValueError, match="fit the die"):
        edge_mzi.edge_mzi(upper_rise=7715.401)


@pytest.mark.skipif(not edge_mzi.AVAILABLE, reason="Requires the Ge-on-Si Y model")
def test_edge_mzi(tmp_path):
    """The facets stay fixed when changing from unequal to equal arm lengths."""
    PDK.activate()
    for rise in (800, 400):
        chip = edge_mzi.edge_mzi(upper_rise=rise)
        assert [p.dcenter for p in chip.ports] == [(-5735, 0), (5735, 0)]
        (core,) = chip.get_region(LAYER.WG, merge=True).each()
        assert core.holes() == 1
        path = tmp_path / "spectrum.csv"
        edge_mzi.write_spectrum(chip, path)
        wl, power = np.loadtxt(path, skiprows=1, delimiter=",").T
        assert np.all((power >= 0) & (power <= 1))
        if rise == 400:
            assert power.min() > 0.9 * power.max()
        else:
            peaks = wl[1:-1][(power[1:-1] > power[:-2]) & (power[1:-1] > power[2:])]
            assert power.min() < 0.001 * power.max()
            assert len(peaks) == 7
            np.testing.assert_allclose(np.diff(peaks), 25.5, atol=1.5)
