"""Verify the drawn delay network, emitted fields and transverse array factor."""

import csv

import klayout.db as kdb
import numpy as np
import pytest
from cspdk.sin200 import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.phased_array import array_factor, emitter_fields, phased_array


@pytest.mark.parametrize("nm,pitch,step", [(638, 10, 90), (780, 12, -90), (780, 8, 0)])
def test_routed_phase(nm, pitch, step):
    """Changing the drawn path delays moves the peak and its grating lobes."""
    PDK.activate()
    device = phased_array(wavelength_nm=nm, pitch=pitch, phase_step_deg=step)
    (tree,) = device.get_region(LAYER.NITRIDE, merge=True).each()
    assert tree.holes() == 0
    emitters = [device.ports[f"emit_{i}"] for i in range(1, 9)]
    assert len({(p.dx, p.orientation) for p in emitters}) == 1
    np.testing.assert_allclose(np.diff([p.dy for p in emitters]), pitch)
    fields = emitter_fields(device)
    assert 0 < np.sum(np.abs(fields) ** 2) < 1
    np.testing.assert_allclose(
        np.angle(fields[1:] / fields[:-1], deg=True), step, atol=2
    )
    orders = np.array([-1, 0, 1])
    angles = np.rad2deg(np.arcsin((orders + step / 360) * nm / (1000 * pitch)))
    np.testing.assert_allclose(array_factor(device, fields, angles), 1, atol=0.002)


@pytest.mark.parametrize(
    "settings", [{"wavelength_nm": 520}, {"pitch": 6}, {"phase_step_deg": 200}]
)
def test_invalid_array(settings):
    """Reject unsupported guides, overlapping emitters and ambiguous phase steps."""
    PDK.activate()
    with pytest.raises(ValueError):
        phased_array(**settings)


def test_array_export(tmp_path):
    """The map marks the etched gratings and the zero-delay reference peaks at zero."""
    main(tmp_path, array=638)
    layout = kdb.Layout()
    layout.read(str(tmp_path / "phased_array.gds"))
    layer = layout.find_layer(*tuple(LAYER.NITRIDE_ETCH))
    teeth = kdb.Region(layout.top_cell().begin_shapes_rec(layer))
    gratings = teeth.sized(round(0.2 / layout.dbu)).merged()
    centres = sorted(
        (p.bbox().center().x, p.bbox().center().y) for p in gratings.each()
    )
    with (tmp_path / "phased_array.csv").open(encoding="utf-8") as stream:
        ports = list(csv.DictReader(stream))
    assert [p["port"] for p in ports] == ["in", *(f"emit_{i}" for i in range(1, 9))]
    for port, (x, y) in zip(ports, centres, strict=True):
        assert float(port["x_um"]) == pytest.approx(x * layout.dbu, abs=layout.dbu)
        assert float(port["y_um"]) == pytest.approx(y * layout.dbu, abs=layout.dbu)

    with (tmp_path / "array_fields.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["port"] for row in rows] == [p["port"] for p in ports[1:]]
    np.testing.assert_allclose(
        [float(row["relative_phase_deg"]) for row in rows], 90 * np.arange(8), atol=2
    )
    angle, power, control = np.loadtxt(
        tmp_path / "array_factor.csv", delimiter=",", skiprows=1, unpack=True
    )
    assert control[angle == 0].item() > 0.999
    assert power[angle == 0].item() < 0.001
    assert power[angle == 0.915].item() > 0.999
    assert (tmp_path / "array_factor.png").stat().st_size > 0
