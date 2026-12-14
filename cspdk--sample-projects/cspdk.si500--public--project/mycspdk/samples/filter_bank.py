"""Measure four thermally tunable MZIs beside two passive lattice filters."""

import csv
from pathlib import Path

import gdsfactory as gf
from cspdk.si500 import LAYER
from cspdk.si500.models import WAVEGUIDES

from mycspdk.samples import lattice_filter
from mycspdk.samples.thermal_mzi_die import FilterRow, _mzi, _package

# Lattice stages add two vertical legs to the fixed four-bend detour.
# The pair of 3.86 µm legs gives 64.8 µm of excess length.
LATTICES = (("L1", 1, 3.86), ("L2", 3, 36.26))
# Device, lower fibre row, lower-arm excess length in µm, west pad of pair.
HEATERS = (
    ("H1", 5, 32.4, 4),
    ("H2", 7, 64.8, 11),
    ("H3", 9, 129.6, 18),
    ("H4", 11, 259.2, 25),
)


@gf.cell
def filter_bank() -> gf.Component:
    """Route two passive lattices and four independent heated MZIs on the Si500 die."""
    devices = [
        FilterRow(
            row,
            name,
            lattice_filter.lattice_filter(leg_length=leg, with_gratings=False),
        )
        for name, row, leg in LATTICES
    ]
    devices.extend(
        FilterRow(row, name, _mzi(delay, heated=True), pad)
        for name, row, delay, pad in HEATERS
    )
    c = _package(devices)
    for row in (0, 13):
        label = c << gf.c.text_rectangular(f"REF {row}", size=8, layer=LAYER.LBL)
        label.dcenter = (0, c.ports[f"W{row}"].dy + 50)
    return c


def write_filter_paths(chip: gf.Component, path: Path) -> None:
    """Map both launches, pad pairs and expected fringe spacing at 1550 nm."""
    xs = WAVEGUIDES["xs_rc500"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "device",
                "kind",
                "input",
                "through",
                "cross",
                "pad_left",
                "pad_right",
                "stage_delay_um",
                "estimated_fsr_nm",
            ),
        )
        writer.writeheader()
        for side in "WE":
            writer.writerow(
                dict(
                    device=side,
                    kind="loopback",
                    input=f"{side}_loop_south",
                    through=f"{side}_loop_north",
                )
            )
        for row in (0, 13):
            writer.writerow(
                dict(
                    device=f"REF {row}",
                    kind="reference",
                    input=f"W{row}",
                    through=f"E{row}",
                )
            )

        def write_pair(
            name: str, row: int, delay: float, pad: int | None = None
        ) -> None:
            fsr_nm = 1000 * xs["wl0"] ** 2 / (xs["ng"] * delay)
            for launch, other in ((row, row + 1), (row + 1, row)):
                writer.writerow(
                    dict(
                        device=name,
                        kind="heated_mzi" if pad is not None else "lattice",
                        input=f"W{launch}",
                        through=f"E{launch}",
                        cross=f"E{other}",
                        pad_left=f"N{pad}" if pad is not None else "",
                        pad_right=f"N{pad + 1}" if pad is not None else "",
                        stage_delay_um=f"{delay:.3f}",
                        estimated_fsr_nm=f"{fsr_nm:.3f}",
                    )
                )

        for name, row, _ in LATTICES:
            # Each lattice repeats the same pair of arms twice.
            arms = chip.insts[name].cell.insts
            upper = sum(ref.cell.info["length"] for ref in arms["delay1"].cell.insts)
            write_pair(name, row, upper - arms["short1"].cell.info["length"])
        for name, row, _, pad in HEATERS:
            write_pair(name, row, chip.insts[name].cell.settings.delta_length, pad)
