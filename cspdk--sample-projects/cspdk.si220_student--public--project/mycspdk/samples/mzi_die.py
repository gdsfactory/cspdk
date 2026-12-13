"""Compare fringe spacings at two path imbalances against a straight reference."""

import gdsfactory as gf
import numpy as np
import sax
from cspdk.si220_student import LAYER, PDK, cells
from gdsfactoryplus import symbol_for


@gf.cell
def student_mzi(delay: float = 50.0) -> gf.Component:
    """Add half the path difference to each vertical leg of the lower arm.

    Args:
        delay: Extra waveguide length in the lower arm, in µm.
    """
    return gf.c.mzi(
        splitter=cells.mmi1x2,
        straight=cells.straight,
        bend=cells.bend_circular,
        cross_section="rib",
        delta_length=delay,
        length_y=25,
        length_x=400,
    )


symbol_for(f"{__name__}.student_mzi", "cspdk:symbols/interferometer.svg")


@gf.cell
def mzi_die() -> gf.Component:
    """Place matching grating pairs on a 250 µm pitch in the 6 × 3 mm outline."""
    chip = gf.Component()
    chip << cells.die()
    grating = cells.grating_coupler()
    short = student_mzi(delay=50)
    span = short.ports["o2"].dx - short.ports["o1"].dx
    rows = (
        ("REF", -250, cells.straight(length=span)),
        ("D50", 0, short),
        ("D100", 250, student_mzi(delay=100)),
    )
    for name, y, device in rows:
        row = chip.add_ref(device, name=name)
        # Mirror the input so both fibre centres share the same taper offset.
        row.dmove(row.ports["o1"].center, (-span / 2, y - grating.ports["o2"].dy))
        for side, port in (("in", "o1"), ("out", "o2")):
            fibre = chip << grating
            fibre.connect("o1", row.ports[port], mirror=side == "in")
            chip.add_port(f"{name}_{side}", port=fibre.ports["o2"])

        label = chip << gf.c.text_rectangular(text=name, size=20, layer=LAYER.LBL)
        label.dx = -550
        label.dy = y + 75
    return chip


def transmission(
    chip: gf.Component, wavelength_nm: np.ndarray
) -> dict[str, np.ndarray]:
    """Simulate fibre-to-fibre power fractions, including both gratings per row."""
    netlist = chip.get_netlist(recursive=True, on_dangling_port="error")
    circuit, _ = sax.circuit(netlist, models=PDK.models, backend="filipsson_gunnar")
    scattering = circuit(wl=wavelength_nm / 1000)
    return {
        name: np.abs(np.asarray(scattering[f"{name}_out", f"{name}_in"])) ** 2
        for name in ("REF", "D50", "D100")
    }
