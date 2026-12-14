"""O-band WDM transmission, receiver mismatch and bus length experiment."""

import csv
from pathlib import Path

import gdsfactory as gf
import numpy as np
import sax
from cspdk.sin300 import LAYER, PDK, cells

from mycspdk.samples.demux import HAS_MMI_MODEL, demux

# Lower-arm excess lengths in µm, in first, upper, lower stage order.
# At 1310 nm the first stage spans 528 / spacing guided wavelengths.
# Offset the half-length stages by ±1/8 guided wavelength, then snap to 2 nm.
DELAYS = {
    1: (423.382, 211.792, 211.592),
    2: (211.692, 105.946, 105.746),
    3: (141.128, 70.664, 70.464),
    4: (105.846, 53.024, 52.822),
    6: (70.564, 35.382, 35.182),
}


def _bank(spacing_nm: int, offset_nm: int = 0, *, folded: bool = False) -> gf.Component:
    first, upper, lower = DELAYS[spacing_nm]
    return demux(
        delta_length=round(first + offset_nm / 1000, 3),
        upper_delta_length=upper,
        lower_delta_length=lower,
        fold_input=folded,
    )


@gf.cell
def mux_demux(
    spacing_nm: int = 4, bus_length: float = 500, offset_nm: int = 0
) -> gf.Component:
    """Connect a reciprocal 4×1 transmitter to a 1×4 receiver by one strip bus.

    Args:
        spacing_nm: Nominal channel separation in nm near 1310 nm.
        bus_length: Distance in µm between the west and east tree inputs.
        offset_nm: Extra first-stage receiver imbalance in nm.
    """
    if spacing_nm not in DELAYS:
        raise ValueError(f"Choose spacing_nm from {tuple(DELAYS)}")
    if not np.isfinite(bus_length) or bus_length <= 0:
        raise ValueError("bus_length must be positive")
    c = gf.Component()
    bus = c.add_ref(cells.straight_no(length=bus_length), name="bus")
    tx = c.add_ref(_bank(spacing_nm), name="mux")
    rx = c.add_ref(_bank(spacing_nm, offset_nm), name="demux")
    tx.connect("in", bus.ports["o1"], mirror=True)
    rx.connect("in", bus.ports["o2"])
    for i in range(1, 5):
        c.add_port(f"tx{i}", port=tx.ports[f"out{i}"])
        c.add_port(f"rx{i}", port=rx.ports[f"out{i}"])
    return c


@gf.cell
def through(length: float) -> gf.Component:
    """Place gratings at the same horizontal separation as a mux–demux pair."""
    c = gf.Component()
    guide = c << cells.straight_no(length=length)
    for name, port in (("in", "o1"), ("out", "o2")):
        gc = c << cells.grating_coupler_rectangular_no()
        gc.connect("o1", guide.ports[port])
        c.add_port(name, port=gc.ports["o2"])
    return c


@gf.cell
def wdm_die() -> gf.Component:
    """Compare five channel spacings and three receiver delays at two bus lengths."""
    c = gf.Component()
    frame = cells.rectangle(size=(11470, 15450), centered=True, port_type=None)
    c.absorb(c << frame)
    for x in (-5400, 5400):
        for y in (-7400, 7400):
            mark = c << gf.c.cross(
                length=160, width=16, layer=LAYER.LBL, port_type=None
            )
            mark.dcenter = (x, y)
            c.absorb(mark)

    def label(name: str, x: float, y: float, size: int = 10) -> None:
        text = c << gf.c.text_rectangular(name, size=size, layer=LAYER.LBL)
        text.dcenter = (x, y)
        c.absorb(text)

    def place(device: gf.Component, name: str, x: float, y: float, dy: float) -> None:
        ref = c.add_ref(device, name=name)
        ref.dx = x
        ref.dmovey(y)
        c.add_ports(ref.ports, prefix=name + "_")
        label(name, x, y + dy)

    for row, spacing in enumerate(DELAYS):
        centre = (row - 2) * 2850
        group = f"D{spacing}"
        label(f"{spacing} NM", -4600, centre + 1250, 22)
        for index, (offset, code) in enumerate(
            ((-100, "M100"), (0, "Z"), (100, "P100"))
        ):
            y = centre - 980 + index * 780
            single = _bank(spacing, offset, folded=True)
            place(single, f"{group}_RX_{code}", -4600, y, 400)
            for length, x in ((500, -1800), (2000, 2710)):
                pair = mux_demux(spacing, length, offset)
                place(pair, f"{group}_B{length}_{code}", x, y, 400)
                if offset == 0:
                    # Match the span between the two outer grating waveguide ports.
                    half = _bank(spacing)
                    span = half.insts["gc_out1"].ports["o1"].dx - half.ports["in"].dx
                    ref = through(length + 2 * span)
                    place(ref, f"{group}_REF{length}", x, centre + 1220, 120)
    return c


def write_wdm_channels(die: gf.Component, path: Path) -> None:
    """Simulate all four receivers for each launch at its nominal wavelength."""
    if not HAS_MMI_MODEL:
        raise RuntimeError("Use the CSPDK checkout for O-band WDM simulation.")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "input_port",
                "target_port",
                "wavelength_nm",
                "rx1_dB",
                "rx2_dB",
                "rx3_dB",
                "rx4_dB",
                "isolation_dB",
            )
        )
        for ref in die.insts:
            if ref.cell.function_name != "mux_demux":
                continue
            pair = mux_demux(**ref.cell.settings.model_dump())
            netlist = pair.get_netlist(recursive=True, on_dangling_port="error")
            circuit, _ = sax.circuit(netlist, models=PDK.models)
            # Physical order is bottom to top, as on the standalone receiver.
            wavelengths = 1310 + pair.settings.spacing_nm * np.array(
                [0.5, -1.5, 1.5, -0.5]
            )
            response = circuit(wl=wavelengths / 1000)
            for index, wl in enumerate(wavelengths):
                tx = f"tx{index + 1}"
                fields = [response[tx, f"rx{i}"][index] for i in range(1, 5)]
                levels = 20 * np.log10(np.abs(fields))
                isolation = levels[index] - max(np.delete(levels, index))
                writer.writerow(
                    (
                        f"{ref.name}_{tx}",
                        f"{ref.name}_rx{index + 1}",
                        wl,
                        *np.round(levels, 4),
                        round(isolation, 4),
                    )
                )
