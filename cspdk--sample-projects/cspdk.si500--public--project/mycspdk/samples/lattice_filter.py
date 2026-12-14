"""A two-stage passive Si500 lattice filter with paired TE fibre ports."""

import csv
from inspect import signature
from pathlib import Path

import gdsfactory as gf
import numpy as np
import sax
from cspdk.si500 import PDK, cells
from gdsfactoryplus import symbol_for

HAS_GAP_MODEL = "gap" in signature(PDK.models["coupler"]).parameters


@gf.cell
def lattice_delay(leg_length: float = 3.860) -> gf.Component:
    """Return a 120 µm span with two vertical legs of leg_length µm."""
    if not np.isfinite(leg_length) or leg_length < 0.001:
        raise ValueError("leg_length must be at least 1 nm")

    leg_length = gf.snap.snap_to_grid(leg_length)
    c = gf.Component()
    bend = cells.bend_circular(radius=25)
    first = c << bend
    c.add_port("o1", port=first.ports["o1"])
    end = first.ports["o2"]
    # Turn left, right, right, left to return to the original centreline.
    for length, turn_right in ((leg_length, True), (20, True), (leg_length, False)):
        guide = c << cells.straight(length=length)
        guide.connect("o1", end)
        turn = c << bend
        turn.connect("o1", guide.ports["o2"], mirror=turn_right)
        end = turn.ports["o2"]
    c.add_port("o2", port=end)
    return c


symbol_for(f"{__name__}.lattice_delay", "cspdk:symbols/delay.svg")


@gf.cell
def lattice_filter(
    gap: float = 0.350,
    outer_length: float = 2.134,
    middle_length: float = 9.673,
    leg_length: float = 3.860,
    with_gratings: bool = True,
) -> gf.Component:
    """Connect three directional couplers through two identical delay stages.

    Args:
        gap: Common coupling gap in µm, within the C-band model range.
        outer_length: Parallel length in µm of the first and last coupler.
        middle_length: Parallel length in µm of the shared coupler.
        leg_length: Length in µm of each vertical straight in the upper arms.
        with_gratings: Set false to expose o1–o4 for routing on a packaging die.
    """
    if not 0.200 <= gap <= 0.400:
        raise ValueError("Use a gap between 0.200 and 0.400 µm")
    if not all(np.isfinite(x) and x >= 0.001 for x in (outer_length, middle_length)):
        raise ValueError("Coupling lengths must be at least 1 nm")

    c = gf.Component()
    delay = lattice_delay(leg_length=leg_length)
    short = cells.straight(length=delay.ports["o2"].dx - delay.ports["o1"].dx)
    # Pass grid-rounded dimensions to both the geometry and the SAX models.
    gap = gf.snap.snap_to_grid(gap)
    outer = cells.coupler(gap=gap, length=gf.snap.snap_to_grid(outer_length))
    middle = cells.coupler(gap=gap, length=gf.snap.snap_to_grid(middle_length))
    first = previous = c.add_ref(outer, name="dc1")
    for stage, coupler in enumerate((middle, outer), start=1):
        lower = c.add_ref(short, name=f"short{stage}")
        upper = c.add_ref(delay, name=f"delay{stage}")
        lower.connect("o1", previous.ports["o4"])
        upper.connect("o1", previous.ports["o3"])
        previous = c.add_ref(coupler, name=f"dc{stage + 1}")
        previous.connect("o1", lower.ports["o2"])

    if not with_gratings:
        for name in ("o1", "o2"):
            c.add_port(name, port=first.ports[name])
        for name in ("o3", "o4"):
            c.add_port(name, port=previous.ports[name])
        return c

    # Spread 4 µm coupler pitch to two 127 µm fibre arrays.
    for name, port, offset in (
        ("W1", first.ports["o1"], 61.5),
        ("W2", first.ports["o2"], -61.5),
        ("E1", previous.ports["o4"], -61.5),
        ("E2", previous.ports["o3"], 61.5),
    ):
        fanout = c.add_ref(
            cells.bend_s(size=(180, offset), allow_min_radius_violation=False),
            name=f"fanout_{name}",
        )
        fanout.connect("o1", port)
        gc = c.add_ref(cells.grating_coupler_rectangular(), name=f"gc_{name}")
        gc.connect("o1", fanout.ports["o2"])
        c.add_port(name, port=gc.ports["o2"])
    return c


def transmission(
    chip: gf.Component, wavelength_nm: np.ndarray
) -> dict[str, np.ndarray]:
    """Return W1 to E1 and E2 power fractions from the routed layout, including gratings."""
    if not HAS_GAP_MODEL:
        raise RuntimeError(
            "The lattice sweep requires a geometry-dependent coupler model. "
            "Run this sample with the CSPDK checkout."
        )
    netlist = chip.get_netlist(recursive=True, on_dangling_port="error")
    circuit, _ = sax.circuit(netlist, models=PDK.models, backend="filipsson_gunnar")
    scattering = circuit(wl=wavelength_nm / 1000)
    return {
        name: np.abs(np.asarray(scattering[name, "W1"])) ** 2 for name in ("E1", "E2")
    }


def write_spectra(output: Path) -> None:
    """Compare the nominal layout with two variants at fixed coupling lengths."""
    from matplotlib.figure import Figure

    wavelengths = np.linspace(1535, 1565, 601)
    spectra = {
        gap_nm: transmission(lattice_filter(gap=gap_nm / 1000), wavelengths)
        for gap_nm in (330, 350, 370)
    }
    with (output / "lattice_spectra.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("gap_nm", "wavelength_nm", "W1_E1_power", "W1_E2_power"))
        for gap, power in spectra.items():
            writer.writerows(
                (gap, wl, e1, e2)
                for wl, e1, e2 in zip(wavelengths, power["E1"], power["E2"])
            )

    fig = Figure(figsize=(9, 5.8), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    top.set_title(
        "Si500 lattice filter   /   W1 launch, 350 nm gap", loc="left", weight="bold"
    )
    for port, label, color in (
        ("E1", "E1  through", "#175697"),
        ("E2", "E2  cross", "#bc501c"),
    ):
        top.plot(wavelengths, 100 * spectra[350][port], color=color, lw=2, label=label)
    top.set_ylabel("Fibre transmission (%)")
    top.set_ylim(0, 7)
    bottom.set_title(
        "Through port   /   Varying all three gaps", loc="left", weight="bold"
    )
    for gap, color, style in (
        (330, "#00806d", "--"),
        (350, "#175697", "-"),
        (370, "#934477", ":"),
    ):
        bottom.plot(
            wavelengths,
            10 * np.log10(spectra[gap]["E1"]),
            style,
            color=color,
            lw=2,
            label=f"{gap} nm",
        )
    bottom.set_xlabel("Wavelength (nm)")
    bottom.set_ylabel("W1 to E1 (dB)")
    for ax in (top, bottom):
        ax.set_xlim(wavelengths[0], wavelengths[-1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", bbox_to_anchor=(1, 1.19), ncols=3, frameon=False)
    fig.savefig(output / "lattice_spectra.png", dpi=170)
