"""Experimental Ge-on-Si splitter sweep at 3.8 um. Not foundry verified."""

from itertools import product
from typing import Never

import gdsfactory as gf
import sax
from cspdk.ge_on_si import LAYER, PDK, cells

SWEEP = tuple(product((30, 40, 50), (0.7, 0.8, 0.9, 1.0)))
REQUIRED = {"ysplitter", "edge_coupler"}
AVAILABLE = REQUIRED <= PDK.cells.keys() and REQUIRED <= PDK.models.keys()
UNAVAILABLE = (
    "Skipping the splitter die. Install a CSPDK build with the Ge-on-Si "
    "ysplitter and edge_coupler cells and SAX models. CSPDK 2.2.0 lacks them."
)


if AVAILABLE:

    @gf.cell
    def ysplitter_die() -> gf.Component:
        """Measure a matched through reference and all twelve simulated Y geometries.

        From south to north, row 0 is the reference and rows 1–12 follow SWEEP.
        Each pair of east outputs is 250 um apart. The reference uses the same
        input and output facets and S-bend as the upper arm of a splitter row.
        """
        c = gf.Component()
        frame = c << cells.die()
        facet = cells.edge_coupler()
        half_span = frame.dxsize / 2 - facet.dxsize
        # The upper arm and its matched reference start at the same offset.
        half_pitch = cells.ysplitter().ports["o2"].dy
        offset = 125 - half_pitch

        for row in range(len(SWEEP) + 1):
            y = (row - len(SWEEP) / 2) * 500
            lead = c << cells.straight(length=half_span)
            lead.dmove((-half_span, y if row else y + half_pitch))
            west = c << facet
            west.connect("o1", lead.ports["o1"])
            c.add_port(f"west_{row}", port=west.ports["o2"])

            if row:
                length, gap = SWEEP[row - 1]
                splitter = c << cells.ysplitter(taper_length=length, gap=gap)
                splitter.connect("o1", lead.ports["o2"])
                outputs = [
                    (splitter.ports["o2"], offset, f"east_{row}_upper"),
                    (splitter.ports["o3"], -offset, f"east_{row}_lower"),
                ]
                text = f"Y{row}  L{length:g} um  G{gap * 1000:g} nm"
            else:
                outputs = [(lead.ports["o2"], offset, "east_0")]
                text = "REF"

            label = c << gf.c.text_rectangular(text, size=4, layer=LAYER.LBL)
            label.dcenter = (-1000, y + 100)
            for output, rise, name in outputs:
                arm = c << cells.bend_s(
                    size=(600, rise), allow_min_radius_violation=False
                )
                arm.connect("o1", output)
                link = c << cells.straight(length=half_span - arm.ports["o2"].dx)
                link.connect("o1", arm.ports["o2"])
                east = c << facet
                east.connect("o1", link.ports["o2"])
                c.add_port(name, port=east.ports["o2"])
        return c


else:

    def ysplitter_die() -> Never:
        """Explain the missing factories without registering an unusable cell."""
        raise RuntimeError(UNAVAILABLE)


def normalized_powers() -> dict[int, tuple[float, float]]:
    """Return simulated upper and lower power relative to row 0 at 3.8 um."""
    PDK.activate()
    circuit, _ = sax.circuit(
        ysplitter_die().get_netlist(on_dangling_port="error"), models=PDK.models
    )
    s = circuit(wl=3.8)
    reference = abs(s["west_0", "east_0"]) ** 2
    return {
        row: (
            float(abs(s[f"west_{row}", f"east_{row}_upper"]) ** 2 / reference),
            float(abs(s[f"west_{row}", f"east_{row}_lower"]) ** 2 / reference),
        )
        for row in range(1, len(SWEEP) + 1)
    }


if __name__ == "__main__":
    if not AVAILABLE:
        print(UNAVAILABLE)
        raise SystemExit(0)
    PDK.activate()
    for row, powers in normalized_powers().items():
        print(row, SWEEP[row - 1], powers)
    ysplitter_die().show()
