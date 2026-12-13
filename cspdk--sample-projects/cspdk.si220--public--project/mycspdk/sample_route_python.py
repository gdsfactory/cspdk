"""Route two banks of four Si220 gratings on 127 µm fibre pitch."""

import gdsfactory as gf
from cspdk.si220 import PDK, cells


@gf.cell
def sample_route_python(cross_section: str = "strip_cband") -> gf.Component:
    """Connect each west fibre to its east counterpart, numbered south to north.

    Args:
        cross_section: C- or O-band strip waveguide.
    """
    if cross_section not in ("strip_cband", "strip_oband"):
        raise ValueError("Choose strip_cband or strip_oband.")
    c = gf.Component()
    grating = cells.grating_coupler_rectangular(cross_section=cross_section)
    west, east = [], []
    for row in range(4):
        left = c.add_ref(grating, name=f"west_{row}")
        left.drotate(180)
        left.dmove((0, row * 127))
        right = c.add_ref(grating, name=f"east_{row}")
        right.dmove((320, row * 127 + 80))
        west.append(left.ports["o1"])
        east.append(right.ports["o1"])
        c.add_port(f"W{row}", port=left.ports["o2"])
        c.add_port(f"E{row}", port=right.ports["o2"])

    gf.routing.route_bundle(
        c,
        ports1=west,
        ports2=east,
        cross_section=cross_section,
        straight=cells.straight,
        bend=cells.bend_euler,
    )
    return c


if __name__ == "__main__":
    from pathlib import Path

    import jax
    import jax.numpy as jnp
    import sax

    PDK.activate()
    chip = sample_route_python()
    Path("build").mkdir(exist_ok=True)
    chip.write_gds("build/fibre_links.gds")
    circuit, _ = sax.circuit(chip.get_netlist(), models=PDK.models)
    response = jax.block_until_ready(circuit(wl=jnp.array([1.565])))
    for row in range(4):
        t = response[f"W{row}", f"E{row}"][0]
        print(f"W{row} to E{row} at 1565 nm   {-20 * jnp.log10(abs(t)):.2f} dB loss")
