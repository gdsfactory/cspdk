"""Compare the crossing paths in extracted layouts and schematic symbols."""

import gdsfactory as gf
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sax
from _schematic_checks import schematic_driven_cells

from cspdk import si220, sin300


@pytest.mark.parametrize(
    "pdk,name,xs,wl,loss_db",
    [
        (si220.PDK, "crossing_rib", "strip_cband", 1.55, 0.1195),
        (si220.PDK, "crossing_rib", "strip_oband", 1.31, 0.24359),
        (si220.PDK, "crossing", "rib_cband", 1.55, 0.12467),
        (si220.PDK, "crossing", "rib_oband", 1.31, 0.2123),
        (sin300.PDK, "crossing_nc", "xs_nc", 1.55, 0.0),
        (sin300.PDK, "crossing_no", "xs_no", 1.31, 0.0),
    ],
)
def test_crossing_paths(pdk, name, xs, wl, loss_db):
    """Each path traverses the selected profile and two straight extensions."""
    pdk.activate()
    kwargs = {"cross_section": xs} if pdk is si220.PDK else {}
    cell = pdk.cells[name](length_straight=2, **kwargs)
    assert cell.settings.cross_section == xs
    if pdk is si220.PDK:
        assert cell.get_region("SLAB").is_empty() == xs.startswith("strip")

    top = gf.Component()
    ref = top << cell
    top.add_ports(ref.ports)
    simulate, _ = sax.circuit(
        top.get_netlist(), models=pdk.models, backend="filipsson_gunnar"
    )
    symbol = name if pdk is si220.PDK else "crossing"
    (binding,) = dict(schematic_driven_cells(pdk))[symbol].get_metadata().models
    params = {param: cell.settings[key] for key, param in binding["params"].items()}
    model = pdk.models[binding["name"]]
    leads = pdk.models["straight"](wl=wl, cross_section=xs, length=4)
    expected = 10 ** (-loss_db / 20) * leads["o1", "o2"]
    for result in (simulate(wl=wl), model(wl=wl, **params)):
        for a, b in (("o1", "o3"), ("o2", "o4")):
            np.testing.assert_allclose(result[a, b], expected)
            np.testing.assert_allclose(result[b, a], expected)
        assert result.get(("o1", "o2"), 0) == 0


@pytest.mark.parametrize(
    "model", [si220.models.crossing, si220.models.crossing_rib, sin300.models.crossing]
)
def test_crossing_extension_sweep(model):
    """A negative extension cannot be drawn and must not produce a reverse delay."""
    result = jax.jit(model)(length_straight=jnp.array([-0.1, 0.0, 2.0]))
    for pair, values in result.items():
        assert np.isnan(values[0])
        np.testing.assert_allclose(values[1], model()[pair])
        assert np.isfinite(values[2])
