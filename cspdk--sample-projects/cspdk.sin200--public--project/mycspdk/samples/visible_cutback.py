"""Measure visible waveguide loss with pairs of gratings at 250 um pitch."""

from itertools import pairwise
from statistics import linear_regression

import gdsfactory as gf
from cspdk.sin200 import LAYER, PDK, cells, tech


@gf.cell
def visible_cutback(
    arm_lengths_mm: tuple[float, ...] = (1, 3, 5, 7, 9),
) -> gf.Component:
    """Group equal-bend cutbacks by wavelength, with the shortest as reference.

    Args:
        arm_lengths_mm: distances to the U-turn in mm, in increasing order.
    """
    if not 2 <= len(arm_lengths_mm) <= 8 or any(
        b <= a for a, b in pairwise(arm_lengths_mm)
    ):
        raise ValueError("Choose two to eight increasing arm lengths.")
    if arm_lengths_mm[0] < 0.2 or arm_lengths_mm[-1] > 10.5:
        raise ValueError("Arm lengths must fit the die and bends (0.2 to 10.5 mm).")

    c = gf.Component()
    frame = c << cells.die_frame()
    x = frame.dxmin + 500
    for band, wavelength in enumerate((520, 638, 780)):
        grating = gf.get_component(f"grating_coupler_rectangular_n{wavelength}")
        # MPW #4 limits runs narrower than 350 nm to 20 um on layer 203.
        xs = tech.xs_n520(width=0.36) if wavelength == 520 else f"xs_n{wavelength}"
        for row, arm in enumerate(arm_lengths_mm):
            y = (band - 1) * 5000 + (row - (len(arm_lengths_mm) - 1) / 2) * 500
            ports = []
            for side, offset in (("in", -125), ("out", 125)):
                gc = c << grating
                gc.drotate(180)
                gc.dmove(gc.ports["o1"].dcenter, (x, y + offset))
                c.add_port(f"n{wavelength}_{row}_{side}", port=gc.ports["o2"])
                port = gc.ports["o1"]
                if wavelength == 520:
                    taper = c << cells.taper_n520(length=10, width2=0.36)
                    taper.connect("o1", port)
                    port = taper.ports["o2"]
                ports.append(port)

            turn = x + arm * 1000
            gf.routing.route_single(
                c,
                ports[0],
                ports[1],
                waypoints=[(turn, port.dy) for port in ports],
                radius=100,
                cross_section=xs,
            )
            label = c << gf.c.text_rectangular(
                f"{wavelength} nm  {arm:g} mm", size=4, layer=LAYER.LBL
            )
            label.dcenter = (x - 100, y)
    return c


def propagation_loss_db_cm(
    arm_lengths_mm: tuple[float, ...], insertion_loss_db: tuple[float, ...]
) -> float:
    """Fit positive insertion losses from one wavelength group in dB/cm."""
    # Both arms lengthen together. Common grating and bend losses enter the intercept.
    lengths_cm = [2 * arm / 10 for arm in arm_lengths_mm]
    return linear_regression(lengths_cm, insertion_loss_db).slope


if __name__ == "__main__":
    PDK.activate()
    visible_cutback().show()
