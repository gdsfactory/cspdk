"""Check the four passive links from the layout and extracted circuit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sax
from cspdk.si220 import LAYER, PDK

from mycspdk.sample_route_python import sample_route_python


@pytest.mark.parametrize("xs,wl", [("strip_cband", 1.565), ("strip_oband", 1.315)])
def test_fibre_links(xs, wl):
    """Each grating pair has its own continuous path and the same insertion loss."""
    PDK.activate()
    chip = sample_route_python(cross_section=xs)
    assert chip.get_region(LAYER.WG, merge=True).count() == 4
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    for side in ("W", "E"):
        bank = [chip.ports[f"{side}{i}"] for i in range(4)]
        assert all(port.port_type == "vertical_te" for port in bank)
        np.testing.assert_allclose(np.diff([port.dy for port in bank]), 127)

    netlist = chip.get_netlist(on_dangling_port="error")
    circuit, _ = sax.circuit(netlist, models=PDK.models)
    response = jax.block_until_ready(circuit(wl=jnp.array([wl])))
    power = np.array(
        [
            [abs(response.get((f"W{i}", f"E{j}"), jnp.zeros(1))) ** 2 for j in range(4)]
            for i in range(4)
        ]
    ).reshape(4, 4)
    assert 0 < power[0, 0] < 1
    np.testing.assert_allclose(power, power[0, 0] * np.eye(4))
