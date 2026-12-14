"""Passive SiN300 O-band demultiplexer for a five-fibre array."""

from inspect import signature
from pathlib import Path

import gdsfactory as gf
import numpy as np
import sax
from cspdk.sin300 import PDK, cells
from gdsfactory.snap import snap_to_grid2x

HAS_MMI_MODEL = "loss_dB_cross" in signature(PDK.models["mmi2x2"]).parameters


@gf.cell
def demux(
    grating_pitch: float = 127.0,
    delta_length: float = 105.846,
    upper_delta_length: float = 53.024,
    lower_delta_length: float = 52.822,
    fold_input: bool = True,
) -> gf.Component:
    """Interleave two channel pairs and separate each pair with another MZI.

    Args:
        grating_pitch: Centre spacing of all five TE gratings in µm.
        delta_length: First-stage lower-arm excess length in µm.
        upper_delta_length: Upper second-stage imbalance in µm.
        lower_delta_length: Lower second-stage imbalance in µm.
        fold_input: Route the input to the fifth grating. False exposes the west bus.
    """
    # Each excess length is divided between two straights on a 1 nm grid.
    grating_pitch = snap_to_grid2x(grating_pitch)
    delta_length = snap_to_grid2x(delta_length)
    upper_delta_length = snap_to_grid2x(upper_delta_length)
    lower_delta_length = snap_to_grid2x(lower_delta_length)
    c = gf.Component()
    split = c.add_ref(cells.mzi_no(delta_length=delta_length), name="split")
    grating = cells.grating_coupler_rectangular_no()
    if grating_pitch <= grating.dysize:
        raise ValueError("Increase grating_pitch to separate the gratings")

    def fanout(name: str, port: gf.Port, span: float, y: float) -> gf.Port:
        bend = cells.bend_s(
            size=(span, round(y - port.dy, 3)),
            cross_section="xs_no",
            allow_min_radius_violation=False,
        )
        link = c.add_ref(bend, name=name)
        link.connect("o1", port)
        return link.ports["o2"]

    def add_grating(name: str, port: gf.Port) -> None:
        gc = c.add_ref(grating, name=f"gc_{name}")
        gc.connect("o1", port)
        c.add_port(name, port=gc.ports["o2"])

    branches = (
        ("lower", "o3", -grating_pitch, lower_delta_length, 1),
        ("upper", "o2", grating_pitch, upper_delta_length, 3),
    )
    for name, source, y, delay, first in branches:
        stage = c.add_ref(cells.mzi_no(delta_length=delay), name=name)
        stage.connect("o1", fanout(f"to_{name}", split.ports[source], 200, y))
        for index, (port, sign) in enumerate((("o3", -1), ("o2", 1)), start=first):
            target = y + sign * grating_pitch / 2
            end = fanout(f"to_out{index}", stage.ports[port], 150, target)
            add_grating(f"out{index}", end)

    if (
        c.insts["lower"].dymax >= c.insts["upper"].dymin
        or c.dymax >= 2.5 * grating_pitch - grating.dysize / 2
    ):
        raise ValueError("Increase grating_pitch to clear the MZIs")

    if not fold_input:
        c.add_port("in", port=split.ports["o1"])
        return c

    # Double back above the MZIs so the input has the same tilt as the outputs.
    bend = cells.bend_euler_no()
    turn = c.add_ref(bend, name="turn_up")
    turn.connect("o2", split.ports["o1"])
    rise = 2.5 * grating_pitch - 2 * bend.ports["o2"].dy
    vertical = c.add_ref(cells.straight_no(length=rise), name="rise")
    vertical.connect("o2", turn.ports["o1"])
    back = c.add_ref(bend, name="turn_right")
    back.connect("o2", vertical.ports["o1"])
    span = c.insts["gc_out4"].ports["o1"].dx - back.ports["o1"].dx
    lead = c.add_ref(cells.straight_no(length=span), name="lead")
    lead.connect("o2", back.ports["o1"])
    add_grating("in", lead.ports["o1"])
    return c


def demux_spectrum(
    component: gf.Component, wavelength_nm: np.ndarray
) -> dict[str, np.ndarray]:
    """Return fibre-to-fibre transmission in dB for the routed component."""
    if not HAS_MMI_MODEL:
        raise RuntimeError(
            "The demultiplexer requires the updated O-band MMI and grating models. "
            "Run this sample with the CSPDK checkout."
        )
    netlist = component.get_netlist(recursive=True, on_dangling_port="error")
    circuit, _ = sax.circuit(netlist, models=PDK.models)
    response = circuit(wl=wavelength_nm / 1000)
    return {
        port: 20 * np.log10(np.abs(response["in", port]))
        for port in ("out1", "out2", "out3", "out4")
    }


def write_demux_spectrum(component: gf.Component, output: Path) -> None:
    """Export one nominal free spectral range of the complete demultiplexer."""
    from matplotlib.figure import Figure

    wavelength = np.linspace(1302, 1318, 801)
    traces = demux_spectrum(component, wavelength)
    np.savetxt(
        output / "demux_spectra.csv",
        np.column_stack([wavelength, *traces.values()]),
        delimiter=",",
        header="wavelength_nm," + ",".join(f"{port}_dB" for port in traces),
        comments="",
        fmt=["%.2f"] + ["%.6f"] * len(traces),
    )

    fig = Figure(figsize=(9, 4.4), layout="constrained")
    ax = fig.subplots()
    colors = ("#00846A", "#006CA9", "#874796", "#C94D13")
    for (port, levels), color in zip(traces.items(), colors, strict=True):
        ax.plot(wavelength, levels, color=color, linewidth=2)
        peak = levels.argmax()
        ax.annotate(
            port,
            (wavelength[peak], levels[peak]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=color,
            weight="bold",
        )
    ax.set(
        xlabel="Wavelength (nm)",
        ylabel="Fibre-to-fibre transmission (dB)",
        xlim=(1302, 1318),
        ylim=(-62, -19),
    )
    ax.set_title("SiN300  •  Simulated O-band demultiplexer", loc="left", pad=12)
    ax.grid(color="#DEE4EA")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "demux.png", dpi=180)
