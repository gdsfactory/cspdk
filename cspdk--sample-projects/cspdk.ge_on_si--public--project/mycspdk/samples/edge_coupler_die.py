"""Experimental Ge-on-Si facet and taper sweep. Not foundry verified."""

import csv
from itertools import product
from pathlib import Path

import gdsfactory as gf
import sax
from cspdk.ge_on_si import LAYER, PDK, cells

SWEEP = tuple(product((10.0, 10.5, 11.0), (250, 500, 1000)))
# Squared field overlap at one bare 3.2 µm rib end, from ge_on_si_facet_modes.py.
BARE_OVERLAP = 0.325049


def _facet(width: float, length: float) -> gf.Component:
    """Use the PDK cell when available, with the same layout on CSPDK 2.2.0."""
    if "edge_coupler" in PDK.cells:
        return cells.edge_coupler(facet_width=width, taper_length=length)

    c = gf.Component()
    transition = c << cells.taper(length=length, width2=width)
    tip = c << cells.straight(length=50, width=width)
    tip.connect("o1", transition.ports["o2"])
    c.add_port("o1", port=transition.ports["o1"])
    c.add_port("o2", port=tip.ports["o2"])
    return c


@gf.cell
def edge_coupler_die() -> gf.Component:
    """Place a bare rib reference and nine pairs of experimental facets.

    Read from south to north. Within each width group the linear taper
    lengths are 250, 500 and 1000 um. All rows run from west to east.
    """
    c = gf.Component()
    die = c << cells.die()
    pitch = 250
    y0 = -len(SWEEP) * pitch / 2

    def add_label(row: int, text: str) -> None:
        label = c << gf.c.text_rectangular(text, size=4, layer=LAYER.LBL)
        label.dcenter = (-1000, c.ports[f"west_{row}"].dy + 100)

    reference = c << cells.straight(length=die.dxsize)
    reference.dmove((die.dxmin, y0))
    c.add_port("west_0", port=reference.ports["o1"])
    c.add_port("east_0", port=reference.ports["o2"])
    add_label(0, "REF")

    for row, (width, length) in enumerate(SWEEP, start=1):
        facet = _facet(width, length)
        rib = c << cells.straight(length=die.dxsize - 2 * facet.dxsize)
        rib.dmove((die.dxmin + facet.dxsize, y0 + row * pitch))
        for side, port in (("west", "o1"), ("east", "o2")):
            edge = c << facet
            edge.connect("o1", rib.ports[port])
            c.add_port(f"{side}_{row}", port=edge.ports["o2"])
        add_label(row, f"EC{row}  W{width:g} um  L{length} um")
    return c


def write_measurements(chip: gf.Component, path: Path) -> None:
    """Normalise the ten fibre-to-fibre powers to the untapered rib at 3.8 µm."""
    circuit, _ = sax.circuit(
        chip.get_netlist(on_dangling_port="error"), models=PDK.models
    )
    s = circuit(wl=3.8)
    # Only the straight reference lacks a facet model at both ends.
    reference = abs(s["west_0", "east_0"]) ** 2 * BARE_OVERLAP**2
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "row",
                "width_um",
                "taper_um",
                "west_y_um",
                "east_y_um",
                "simulated_power_over_ref",
            )
        )
        for row in range(len(SWEEP) + 1):
            west, east = f"west_{row}", f"east_{row}"
            length = SWEEP[row - 1][1] if row else 0
            ratio = abs(s[west, east]) ** 2 / reference if row else 1.0
            writer.writerow(
                (
                    row,
                    chip.ports[west].dwidth,
                    length,
                    chip.ports[west].dy,
                    chip.ports[east].dy,
                    f"{ratio:.6f}",
                )
            )


if __name__ == "__main__":
    PDK.activate()
    edge_coupler_die().show()
