"""Experimental Ge-on-Si directional couplers for four-fibre measurements."""

import csv
from itertools import product
from pathlib import Path

import gdsfactory as gf
import numpy as np
import sax
from cspdk.ge_on_si import LAYER, PDK, cells

# Within each four-row block, increase the straight coupling length south to north.
SWEEP = tuple(product((0.7, 0.8, 0.9, 1.0), (60, 110, 155, 210)))
AVAILABLE = {"coupler", "edge_coupler"} <= PDK.cells.keys() and "coupler" in PDK.models


def _add_facet(
    chip: gf.Component,
    port: gf.Port,
    name: str,
    y: float,
    half_width: float,
) -> None:
    """Fan out one rib to a 250 µm fibre array on either edge of the die."""
    direction = 1 if port.orientation == 0 else -1
    rise = direction * (y - port.dy)
    bend = chip << cells.bend_s(size=(600, rise), allow_min_radius_violation=False)
    bend.connect("o1", port)
    facet = chip << cells.edge_coupler()
    length = half_width - abs(bend.ports["o2"].dx) - facet.dxsize
    link = chip << cells.straight(length=length)
    link.connect("o1", bend.ports["o2"])
    facet.connect("o1", link.ports["o2"])
    chip.add_port(name, port=facet.ports["o2"])


if AVAILABLE:

    @gf.cell
    def coupler_die() -> gf.Component:
        """Compare 16 symmetric couplers with two matched through paths in row 0."""
        chip = gf.Component()
        frame = chip << cells.die()
        half_width = frame.dxsize / 2
        nominal = cells.coupler()
        for row in range(len(SWEEP) + 1):
            y = (row - len(SWEEP) / 2) * 500
            if row:
                gap, length = SWEEP[row - 1]
                pair = chip << cells.coupler(length=length, gap=gap)
                pair.dcenter = (0, y)
                lower = pair.ports["o1"], pair.ports["o4"]
                upper = pair.ports["o2"], pair.ports["o3"]
                text = f"DC{row}  G{gap * 1000:g} nm  L{length:g} um"
            else:
                # Preserve the facet pitch, bend offsets and total horizontal span.
                rib = cells.straight(length=nominal.dxsize)
                bottom, top = chip << rib, chip << rib
                bottom.dcenter = (0, y + nominal.ports["o1"].dy)
                top.dcenter = (0, y + nominal.ports["o2"].dy)
                lower = bottom.ports["o1"], bottom.ports["o2"]
                upper = top.ports["o1"], top.ports["o2"]
                text = "REF"

            for side, ports, offset in (("lower", lower, -125), ("upper", upper, 125)):
                for edge, port in zip(("west", "east"), ports, strict=True):
                    _add_facet(
                        chip, port, f"{edge}_{row}_{side}", y + offset, half_width
                    )
            label = chip << gf.c.text_rectangular(text, size=4, layer=LAYER.LBL)
            label.dcenter = (-1000, y + 185)
        return chip


def write_spectra(path: Path) -> None:
    """Sweep all 16 couplers with the matched access paths divided out."""
    wavelength_nm = np.arange(3700, 3901, 2)
    with path.open("w", newline="", encoding="utf-8") as stream:
        stream.write(
            "row,wavelength_nm,simulated_cross_fraction,simulated_total_over_ref\n"
        )
        for row, (gap, length) in enumerate(SWEEP, start=1):
            # The straight reference has the same propagation loss as each row.
            s = PDK.models["coupler"](
                wl=wavelength_nm / 1000, gap=gap, length=length, loss=0
            )
            through = np.abs(s["o1", "o4"]) ** 2
            cross = np.abs(s["o1", "o3"]) ** 2
            total = through + cross
            np.savetxt(
                stream,
                np.column_stack((wavelength_nm, cross / total, total)),
                fmt=f"{row},%d,%.6f,%.6f",
            )


def write_measurements(chip: gf.Component, path: Path) -> None:
    """Predict the fraction at the opposite output for a lower west launch.

    The launch and both detection paths have matched facets and bends. Their
    common loss cancels in cross / (through + cross).
    """
    circuit, _ = sax.circuit(
        chip.get_netlist(on_dangling_port="error"), models=PDK.models
    )
    s = circuit(wl=3.8)
    reference = abs(s["west_0_lower", "east_0_lower"]) ** 2
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "row",
                "gap_nm",
                "length_um",
                "input_y_um",
                "through_y_um",
                "cross_y_um",
                "simulated_cross_fraction",
                "simulated_total_over_ref",
            )
        )
        for row, (gap, length) in enumerate(((0, 0), *SWEEP)):
            west = f"west_{row}_lower"
            bar = f"east_{row}_lower"
            opposite = f"east_{row}_upper"
            through = abs(s[west, bar]) ** 2
            cross = abs(s[west, opposite]) ** 2 if row else 0
            total = through + cross
            writer.writerow(
                (
                    row,
                    round(gap * 1000) or "",
                    length or "",
                    chip.ports[west].dy,
                    chip.ports[bar].dy,
                    chip.ports[opposite].dy,
                    f"{float(cross / total):.6f}",
                    f"{float(total / reference):.6f}",
                )
            )
