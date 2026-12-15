"""Si340 optical hybrid phase and wavelength characterisation die."""

import csv
from pathlib import Path

import gdsfactory as gf
import numpy as np
from cspdk.si340 import LAYER, PDK, cells
from cspdk.si340.models import WAVEGUIDES

from mycspdk.samples.optical_hybrid import optical_hybrid

ORDERS = (0, 1, 2, 4, 8, 16)
TRIMS_NM = (-15, -10, -5, 0, 5, 10, 15)
COLUMNS = ("REF", "ZERO", *TRIMS_NM, "REF")


@gf.cell
def reference_bank() -> gf.Component:
    """Three nested strip loopbacks on the hybrid's six fibre positions."""
    c = gf.Component()
    ports = []
    for index in range(6):
        gc = c << cells.grating_coupler_elliptical_sc()
        gc.drotate(-90)
        gc.dmove(gc.ports["o2"].dcenter, ((index - 2.5) * 127, 0))
        c.add_port(f"f{index + 1}", port=gc.ports["o2"])
        ports.append(gc.ports["o1"])
    for index, lead in enumerate((280, 180, 80)):
        gf.routing.route_single(
            c,
            ports[index],
            ports[5 - index],
            cross_section="xs_sc340",
            bend=cells.bend_circular_sc,
            straight=cells.straight_sc,
            start_straight_length=lead,
            on_placer_error="error",
        )
    return c


def _sites():
    """Yield the die address, phase order, column setting and physical offset."""
    neff = WAVEGUIDES["xs_sc340"]["neff"]
    for row, order in enumerate(ORDERS):
        # Mixer motion changes the difference of the two paths by twice as much.
        nominal_nm = round((order + 0.25) * 1550 / (2 * neff))
        for column, trim in enumerate(COLUMNS):
            name = f"{'ABCDEF'[row]}{column + 1:02}"
            offset = nominal_nm + trim if isinstance(trim, int) else 0
            yield name, row, column, offset


@gf.cell
def hybrid_die() -> gf.Component:
    """Sixty six-fibre sites on the 11.47 × 4.9 mm Si340 template."""
    c = gf.Component()
    # Use the PDK frame dimensions without the electrical probe pads.
    c.absorb(c << gf.c.die_frame(size=(11470, 4900), layer_floorplan=LAYER.FLOORPLAN))

    def label(text: str, x: float, y: float, size: float = 7) -> None:
        mark = c << gf.c.text_rectangular(text=text, size=size, layer=LAYER.LBL)
        mark.dcenter = (x, y)
        c.absorb(mark)

    label("SI340   IQ   1550 NM", 0, 2100, 14)
    for name, row, column, offset in _sites():
        trim = COLUMNS[column]
        x, y = (column - 4.5) * 1016, 1400 - row * 650
        if row == 0:
            text = str(trim) if isinstance(trim, str) else f"{trim:+d} NM"
            label(text, x, 1860, 9)
        device = (
            reference_bank() if trim == "REF" else optical_hybrid(offset=offset / 1000)
        )
        ref = c.add_ref(device, name=name)
        ref.dmove((0, ref.ports[0].dy), (x, y))
        c.add_ports(ref.ports, prefix=f"{name}_")
        detail = trim if isinstance(trim, str) else f"M{ORDERS[row]}   {offset} NM"
        label(f"{name}   {detail}", x, y - 85)

    for x in (-5200, 5200):
        for y in (-2110, 2070):
            cross = c << gf.c.cross(length=120, width=12, layer=LAYER.LBL)
            cross.dcenter = (x, y)
            c.absorb(cross)
    return c


def write_hybrid_die(output: Path) -> None:
    """Export the GDS, fibre map and differential phase from the placed mixers."""
    chip = hybrid_die()
    layout = chip.write_gds(output / "hybrid_die.gds")
    wavelength = np.arange(1525, 1576)
    with (
        layout.with_suffix(".csv").open("w", newline="") as ports,
        (output / "hybrid_dispersion.csv").open("w", newline="") as phases,
    ):
        mapping = csv.writer(ports)
        mapping.writerow(
            (
                "site",
                "kind",
                "order",
                "trim_nm",
                "offset_nm",
                "fibre",
                "port",
                "x_um",
                "y_um",
            )
        )
        dispersion = csv.writer(phases)
        dispersion.writerow(("site", "wavelength_nm", "delta_length_nm", "phase_deg"))
        for name, row, column, _ in _sites():
            site = chip.insts[name]
            trim = COLUMNS[column]
            kind = "hybrid" if isinstance(trim, int) else trim.lower()
            order = ORDERS[row] if kind == "hybrid" else ""
            offset = ""
            if kind != "ref":
                core = site.cell.insts["hybrid"].cell
                offset = round(1000 * (core.insts["mix_i"].dx - core.insts["mix_q"].dx))
                # Equal bends and common paths cancel, leaving just this delay.
                s = PDK.models["straight_sc"](
                    wl=wavelength / 1000, length=2 * offset / 1000
                )
                phase = np.angle(s["o1", "o2"], deg=True)
                for wl, angle in zip(wavelength, phase, strict=True):
                    dispersion.writerow((name, wl, 2 * offset, f"{angle:.5f}"))
            for fibre, port in enumerate(
                sorted(site.ports, key=lambda p: p.dx), start=1
            ):
                mapping.writerow(
                    (
                        name,
                        kind,
                        order,
                        trim if kind == "hybrid" else "",
                        offset,
                        fibre,
                        f"{name}_{port.name}",
                        f"{port.dx:.3f}",
                        f"{port.dy:.3f}",
                    )
                )
    print(
        f"{layout}, hybrid_die.csv and hybrid_dispersion.csv ({len(chip.ports)} ports)"
    )
