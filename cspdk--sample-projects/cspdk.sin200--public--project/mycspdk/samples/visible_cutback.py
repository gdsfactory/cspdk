"""Measure visible waveguide loss with pairs of gratings at 250 um pitch."""

from itertools import pairwise
from statistics import linear_regression

import gdsfactory as gf
from cspdk.sin200 import LAYER, PDK, cells, tech


@gf.cell
def visible_cutback(
    arm_lengths_mm: tuple[float, ...] = (1, 3, 5, 7, 9),
    with_frame: bool = True,
) -> gf.Component:
    """Group equal-bend cutbacks by wavelength, with the shortest as reference.

    Args:
        arm_lengths_mm: distances to the U-turn in mm, in increasing order.
        with_frame: Include the die outline for a standalone coupon.
    """
    if not 2 <= len(arm_lengths_mm) <= 8 or any(
        b <= a for a, b in pairwise(arm_lengths_mm)
    ):
        raise ValueError("Choose two to eight increasing arm lengths.")
    if arm_lengths_mm[0] < 0.2 or arm_lengths_mm[-1] > 10.5:
        raise ValueError("Arm lengths must fit the die and bends (0.2 to 10.5 mm).")

    c = gf.Component()
    paths = []
    frame = cells.die_frame()
    if with_frame:
        c.add_ref(frame)
    x = frame.dxmin + 500
    for band, wavelength in enumerate((520, 638, 780)):
        grating = gf.get_component(f"grating_coupler_rectangular_n{wavelength}")
        # MPW #4 limits runs narrower than 350 nm to 20 um on layer 203.
        xs = tech.xs_n520(width=0.36) if wavelength == 520 else f"xs_n{wavelength}"
        reference = None
        for row, arm in enumerate(arm_lengths_mm):
            pair = f"n{wavelength}_{row}"
            y = (band - 1) * 5000 + (row - (len(arm_lengths_mm) - 1) / 2) * 500
            ports = []
            taper_length = 0.0
            for side, offset in (("in", -125), ("out", 125)):
                gc = c << grating
                gc.drotate(180)
                gc.dmove(gc.ports["o1"].dcenter, (x, y + offset))
                c.add_port(f"{pair}_{side}", port=gc.ports["o2"])
                port = gc.ports["o1"]
                if wavelength == 520:
                    taper = c << cells.taper_n520(length=10, width2=0.36)
                    taper.connect("o1", port)
                    port = taper.ports["o2"]
                    taper_length += taper.cell.info["length"]
                ports.append(port)

            turn = x + arm * 1000
            route = gf.routing.route_single(
                c,
                ports[0],
                ports[1],
                waypoints=[(turn, port.dy) for port in ports],
                radius=100,
                cross_section=xs,
            )
            # Sum the centreline lengths of the placed straights and Euler bends.
            route_length = sum(ref.cell.info["length"] for ref in route.instances)
            path_length = route_length + taper_length
            if reference is None:
                reference = path_length
            paths.append(
                {
                    "input_port": f"{pair}_in",
                    "output_port": f"{pair}_out",
                    "wavelength_nm": wavelength,
                    "fiber_angle_deg": grating.info["fiber_angle"],
                    "width_nm": round(ports[0].dwidth * 1000),
                    "arm_mm": arm,
                    "route_length_um": round(route_length, 3),
                    "path_length_um": round(path_length, 3),
                    "extra_length_um": round(path_length - reference, 3),
                }
            )
            label = c << gf.c.text_rectangular(
                f"{wavelength} nm  {arm:g} mm", size=4, layer=LAYER.LBL
            )
            label.dcenter = (x - 100, y)
    c.info["paths"] = paths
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
