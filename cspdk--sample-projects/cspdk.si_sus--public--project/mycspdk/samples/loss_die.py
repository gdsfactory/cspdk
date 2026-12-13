"""Suspended Si propagation and bend-loss test structures for 3.8 µm TE."""

import re
from pathlib import Path

import gdsfactory as gf
from cspdk.si_sus import LAYER, PDK, cells


@gf.cell
def loss_path(length: float = 3000, turns: int = 3) -> gf.Component:
    """Fold a path of the requested length between two west-facing gratings.

    Args:
        length: Target waveguide centreline length in µm, excluding gratings.
        turns: Number of U-turns. Each uses two 90° circular bends.
    """
    if turns not in (1, 3, 5):
        raise ValueError("Use 1, 3 or 5 turns to keep the gratings 762 µm apart.")

    bend = cells.bend_circular()
    # Six fibre pitches stay fixed as we add lanes. A vertical straight
    # completes each U-turn between two quarter circles.
    link = cells.straight(length=762 / turns - 2 * bend.info["radius"])
    turn_length = 2 * bend.info["length"] + link.info["length"]
    lead = 150  # extend the two outer lanes clear of the inner bends
    lane_length = gf.snap.snap_to_grid(
        (length - turns * turn_length - 2 * lead) / (turns + 1)
    )
    if lane_length < 100:
        raise ValueError("Increase length to leave at least 100 µm per lane.")

    c = gf.Component()
    gc = cells.grating_coupler_rectangular()
    source = c << gc
    source.drotate(180)
    port = source.ports["o1"]
    for lane in range(turns + 1):
        extension = lead if lane in (0, turns) else 0
        arm = c << cells.straight(length=lane_length + extension)
        arm.connect("o1", port)
        port = arm.ports["o2"]
        if lane == turns:
            break

        # Turn north at alternating ends of the meander.
        entry, exit_ = ("o1", "o2") if lane % 2 == 0 else ("o2", "o1")
        first, second = c << bend, c << bend
        first.connect(entry, port)
        vertical = c << link
        vertical.connect("o1", first.ports[exit_])
        second.connect(entry, vertical.ports["o2"])
        port = second.ports[exit_]

    output = c << gc
    output.connect("o1", port)
    c.add_port("in", port=source.ports["o2"])
    c.add_port("out", port=output.ports["o2"])
    c.info["path_length"] = (turns + 1) * lane_length + 2 * lead + turns * turn_length
    c.info["bend_count"] = 2 * turns
    return c


@gf.cell
def loss_die() -> gf.Component:
    """One row per path length and one column per number of quarter turns."""
    c = gf.Component()
    c << cells.rectangle(size=(11470, 4900), centered=True, port_type=None)
    for row, length_mm in enumerate((3, 5, 7, 9)):
        for turns, x in ((1, -5100), (3, 0), (5, 3000)):
            name = f"L{length_mm}_B{2 * turns}"
            path = c.add_ref(loss_path(length=length_mm * 1000, turns=turns), name=name)
            path.dmove(path.ports["in"].dcenter, (x, 1350 - row * 1200))
            c.add_ports(path.ports, prefix=f"{name}_")

            label = c << gf.c.text_rectangular(
                text=f"L{length_mm} B{2 * turns}", size=25, layer=LAYER.LBL
            )
            label.dxmin = x
            label.dymin = path.dymax + 100
    return c


def write_loss_die(path: str | Path, institution: str) -> Path:
    """Write the mask layers and name the top cell for the institution."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", institution):
        raise ValueError("Use letters A-Z, a-z, digits or underscores for institution.")
    die = loss_die().dup(new_name=f"Cell0_{institution}")
    return die.write_gds(
        gdspath=path, exclude_layers=[LAYER.WG_MARK], with_metadata=False
    )


if __name__ == "__main__":
    PDK.activate()
    loss_die().show()
