"""Measure directional couplers on the Si500 grating-coupled packaging die."""

import csv
from math import isfinite, sqrt
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
from cspdk.si500 import LAYER, PDK, cells


def _references(count: int) -> tuple[int, ...]:
    """Row zero and the rows above the last coupler are straight references."""
    return (0, *range(2 * count + 1, 14))


@gf.cell
def coupler_gap_sweep(
    gaps: tuple[float, ...] = (0.236, 0.25, 0.275, 0.30, 0.35, 0.40),
    length: float = 20.0,
    cross_section: str = "xs_rc500",
) -> gf.Component:
    """Use adjacent pairs of grating rows for each gap and straight references elsewhere.

    Args:
        gaps: one to six coupling gaps in um, ordered from south to north.
        length: straight interaction length in um.
        cross_section: C-band rib or experimental O-band rib.
    """
    if not 1 <= len(gaps) <= 6:
        raise ValueError("Choose one to six gaps to leave room for references.")
    if cross_section not in ("xs_rc500", "xs_ro500"):
        raise ValueError("Choose xs_rc500 or xs_ro500.")

    c = cells.die(cross_section=cross_section).dup()
    # The die exposes the inner waveguide ends. Once routed, expose each
    # grating's fibre port at the same row name instead.
    rows = {p.name: p for p in c.ports if p.port_type == "optical"}
    c.ports.clear()
    fibres = {
        ref.ports["o1"].dcenter: ref.ports["o2"]
        for ref in c.insts
        if ref.ports.filter(port_type="vertical_te")
    }
    for name, port in rows.items():
        c.add_port(name, port=fibres.pop(port.dcenter))
    for port in fibres.values():
        side = "W" if port.dx < 0 else "E"
        end = "south" if port.dy < 0 else "north"
        c.add_port(f"{side}_loop_{end}", port=port)

    def route(start: gf.Port, end: gf.Port) -> None:
        gf.routing.route_single(
            c, start, end, cross_section=cross_section, bend="bend_circular"
        )

    for index, gap in enumerate(gaps):
        row = 2 * index + 1
        y = (rows[f"W{row}"].dy + rows[f"W{row + 1}"].dy) / 2
        device = c << cells.coupler(gap=gap, length=length, cross_section=cross_section)
        device.dcenter = (0, y)
        route(device.ports["o1"], rows[f"W{row}"])
        route(device.ports["o2"], rows[f"W{row + 1}"])
        route(device.ports["o3"], rows[f"E{row + 1}"])
        route(device.ports["o4"], rows[f"E{row}"])
        label = c << gf.c.text_rectangular(
            f"{gap * 1000:g} nm", size=4, layer=LAYER.LBL
        )
        label.dxmin = device.dxmax + 100
        label.dy = y + 60

    for row in _references(len(gaps)):
        route(rows[f"W{row}"], rows[f"E{row}"])
    return c


def write_measurements(chip: gf.Component, path: Path) -> None:
    """Map both launches of each coupler to the measured gap at the die centre."""
    # Cut through the parallel sections to read the grid-rounded gaps.
    wg = chip.get_region(LAYER.WG)
    centre = wg & kdb.Region(kdb.Box(-1, wg.bbox().bottom, 1, wg.bbox().top))
    rows = sorted((p.bbox() for p in centre.each()), key=lambda box: box.bottom)
    if len(rows) != 14:
        raise ValueError("Expected 14 separate waveguides at the centre of the die")

    settings = chip.settings
    fields = (
        "kind",
        "input",
        "through",
        "cross",
        "gap_nm",
        "length_um",
        "cross_section",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        xs = settings.cross_section
        for side in "WE":
            ports = (f"{side}_loop_south", f"{side}_loop_north")
            writer.writerow(("loopback", *ports, "", "", "", xs))
        for row in _references(len(settings.gaps)):
            writer.writerow(("reference", f"W{row}", f"E{row}", "", "", "", xs))
        for lower in range(1, 2 * len(settings.gaps), 2):
            upper = lower + 1
            gap = rows[upper].bottom - rows[lower].top
            gap_nm = round(chip.kcl.to_um(gap) * 1000)
            for launch, other in ((lower, upper), (upper, lower)):
                ports = (f"W{launch}", f"E{launch}", f"E{other}")
                writer.writerow(("coupler", *ports, gap_nm, settings.length, xs))


def cross_fraction(
    through_1: float, cross_1: float, through_2: float, cross_2: float
) -> float:
    """Estimate a symmetric coupler's split from two launches in linear power."""
    powers = (through_1, cross_1, through_2, cross_2)
    if not all(isfinite(p) and p > 0 for p in powers):
        raise ValueError("Use finite, positive dark-subtracted powers.")
    # Each geometric mean includes both launch gains and both collection gains.
    through = sqrt(through_1) * sqrt(through_2)
    cross = sqrt(cross_1) * sqrt(cross_2)
    return cross / (through + cross)


if __name__ == "__main__":
    PDK.activate()
    coupler_gap_sweep().show()
