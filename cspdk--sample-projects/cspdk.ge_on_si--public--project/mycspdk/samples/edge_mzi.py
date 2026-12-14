"""An unbalanced Ge-on-Si interferometer between the two cleaved facets."""

from pathlib import Path

import gdsfactory as gf
import numpy as np
import sax
from cspdk.ge_on_si import PDK, cells

from mycspdk.samples.ysplitter_die import AVAILABLE


@gf.cell
def edge_mzi(upper_rise: float = 800.0, lower_drop: float = 400.0) -> gf.Component:
    """Set the upper rise and lower drop in µm without moving the Y junctions.

    Equal rise and drop balance the arms. The two facets span one 11.47 mm die.
    """
    if not np.isfinite(upper_rise) or upper_rise <= 0:
        raise ValueError("The upper arm rise must be positive and finite.")

    if not np.isfinite(lower_drop) or lower_drop <= 0:
        raise ValueError("The lower arm drop must be positive and finite.")

    c = gf.Component()
    facet = cells.edge_coupler()
    junction = cells.ysplitter()
    # The right-hand Y combines the two arms. Mirror it to keep o2 on top.
    die = cells.die()
    half_width = die.dxsize / 2
    upper = junction.ports["o2"]
    max_rise = die.dymax - upper.dy - upper.dwidth / 2
    if max(upper_rise, lower_drop) > max_rise:
        raise ValueError(
            f"The rise and drop must be at most {max_rise:g} µm to fit the die."
        )
    ends = []
    for side, x in (("o1", -half_width), ("o2", half_width)):
        tip = c << facet
        if x < 0:
            tip.dmirror_x()
        tip.dmovex(x - tip.ports["o2"].dx)
        c.add_port(side, port=tip.ports["o2"])
        lead = c << cells.straight(length=25)
        lead.connect("o1", tip.ports["o1"])
        branch = c << junction
        branch.connect("o1", lead.ports["o2"], mirror=x > 0)
        ends.append(branch)

    left, right = ends
    # Reserve a 50 µm lead at each Y and a 100 µm straight between bends.
    run = (right.ports["o2"].dx - left.ports["o2"].dx - 200) / 2
    lengths = {}
    for port, rise in (("o2", upper_rise), ("o3", -lower_drop)):
        lengths[port] = 0.0
        last = left.ports[port]
        for part in (
            cells.straight(length=50),
            cells.bend_s(size=(run, rise), allow_min_radius_violation=False),
            cells.straight(length=100),
            cells.bend_s(size=(run, -rise), allow_min_radius_violation=False),
            cells.straight(length=50),
        ):
            lengths[port] += part.info["length"]
            ref = c << part
            ref.connect("o1", last)
            last = ref.ports["o2"]
        if last.icenter != right.ports[port].icenter:
            raise ValueError(f"Arm missed the combiner at {port}")
    c.info["delay_um"] = round(lengths["o2"] - lengths["o3"], 3)
    return c


# Keep unavailable cells out of the Python catalogue on the pinned 2.2.0 wheel.
if AVAILABLE:
    from gdsfactoryplus import symbol_for

    symbol_for(f"{__name__}.edge_mzi", "cspdk:symbols/interferometer.svg")
else:
    del edge_mzi


def write_spectrum(chip: gf.Component, path: Path) -> None:
    """Include both facets and the drawn arm lengths in the SAX sweep."""
    circuit, _ = sax.circuit(
        chip.get_netlist(on_dangling_port="error"), models=PDK.models
    )
    wavelength_nm = np.arange(3700, 3901)
    power = abs(circuit(wl=wavelength_nm / 1000)["o1", "o2"]) ** 2
    np.savetxt(
        path,
        np.column_stack((wavelength_nm, power)),
        delimiter=",",
        header="wavelength_nm,through_power",
        comments="",
        fmt=("%d", "%.9g"),
    )
