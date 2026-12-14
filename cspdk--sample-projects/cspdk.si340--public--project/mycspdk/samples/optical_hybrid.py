"""A passive Si340 90° hybrid for coherent I/Q reception at 1550 nm."""

import gdsfactory as gf
import numpy as np
import sax
from cspdk.si340 import PDK, cells
from gdsfactoryplus import symbol_for
from matplotlib.figure import Figure

FIBRES = ("i_minus", "signal", "q_minus", "q_plus", "lo", "i_plus")


def _route(c: gf.Component, start: gf.Port, end: gf.Port) -> None:
    gf.routing.route_single(
        c,
        start,
        end,
        cross_section="xs_sc340",
        bend=cells.bend_circular_sc,
        straight=cells.straight_sc,
        on_placer_error="error",
        on_collision="error",
    )


@gf.cell
def hybrid_core(offset: float = 0.073) -> gf.Component:
    """Mix signal and LO. Shift the north mixer by offset µm to set I phase."""
    if not -19 <= offset <= 19:
        raise ValueError("offset must leave at least 1 µm of straight in each arm")

    c = gf.Component()
    splitter = cells.mmi1x2_sc()
    mixer = cells.mmi2x2_sc()
    signal = c.add_ref(splitter, name="split_signal")
    lo = c.add_ref(splitter, name="split_lo")
    i = c.add_ref(mixer, name="mix_i")
    q = c.add_ref(mixer, name="mix_q")

    # Each arm has one 10 µm quarter circle and two 20 µm straights
    # before the I mixer moves. Its two horizontal leads change oppositely.
    x = 30 + splitter.ports["o2"].dx + mixer.ports["o2"].dy
    y = 30 + splitter.ports["o2"].dy - mixer.ports["o2"].dx
    signal.dmovex(-x)
    lo.drotate(180).dmovex(x)
    i.drotate(90).dmove((offset, y))
    q.drotate(-90).dmovey(-y)

    _route(c, signal.ports["o2"], i.ports["o2"])
    _route(c, lo.ports["o3"], i.ports["o1"])
    _route(c, signal.ports["o3"], q.ports["o1"])
    _route(c, lo.ports["o2"], q.ports["o2"])

    c.add_port("signal", port=signal.ports["o1"])
    c.add_port("lo", port=lo.ports["o1"])
    c.add_port("i_plus", port=i.ports["o4"])
    c.add_port("i_minus", port=i.ports["o3"])
    c.add_port("q_plus", port=q.ports["o3"])
    c.add_port("q_minus", port=q.ports["o4"])
    return c


symbol_for(f"{__name__}.hybrid_core", "cspdk:symbols/hybrid.svg")


@gf.cell
def optical_hybrid(grating_pitch: float = 127.0, offset: float = 0.073) -> gf.Component:
    """Route all six ports to one south-facing TE fibre array. Units are µm."""
    if grating_pitch < 80:
        raise ValueError("grating_pitch must be at least 80 µm to clear the splitters")

    c = gf.Component()
    core = c.add_ref(hybrid_core(offset=offset), name="hybrid")
    for index, name in enumerate(FIBRES):
        gc = c.add_ref(cells.grating_coupler_elliptical_sc(), name=f"gc_{name}")
        gc.drotate(-90)
        gc.dmove(gc.ports["o1"].dcenter, ((index - 2.5) * grating_pitch, -170))
        _route(c, core.ports[name], gc.ports["o1"])
        c.add_port(name, port=gc.ports["o2"])
    return c


def phase_sweep(device: gf.Component) -> dict[str, np.ndarray]:
    """Sweep signal phase relative to a coherent LO at 1550 nm, 1 mW per input."""
    circuit, _ = sax.circuit(
        device.get_netlist(recursive=True, on_dangling_port="error"),
        models=PDK.models,
        backend="filipsson_gunnar",
    )
    s = circuit(wl=1.55)
    phase = np.arange(361)
    signal = np.exp(1j * np.deg2rad(phase))
    sweep = {"phase_deg": phase}
    for output in ("i_plus", "i_minus", "q_plus", "q_minus"):
        # Add fields before square-law detection. Each field has unit
        # amplitude in sqrt(mW) at its respective input fibre.
        field = signal * complex(s[output, "signal"]) + complex(s[output, "lo"])
        sweep[output + "_uW"] = 1000 * np.abs(field) ** 2
    for channel in ("i", "q"):
        sweep[channel + "_uW"] = (
            sweep[channel + "_plus_uW"] - sweep[channel + "_minus_uW"]
        )
    return sweep


def plot_phase(sweep: dict[str, np.ndarray]) -> Figure:
    """Show balanced powers and the four QPSK symbol locations."""
    phase, i, q = sweep["phase_deg"], sweep["i_uW"], sweep["q_uW"]
    fig = Figure(figsize=(10, 4), layout="constrained")
    trace, iq = fig.subplots(1, 2, width_ratios=(1.85, 1))
    for ax in (trace, iq):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#e1e7ec")
        ax.axhline(0, color="#8c99a6", lw=1)

    trace.set_title("Balanced outputs at 1550 nm", loc="left", weight="bold")
    trace.plot(phase, i, color="#0b639c", lw=2.5, label="I+ − I−")
    trace.plot(phase, q, color="#c45513", lw=2.5, ls="--", label="Q+ − Q−")
    trace.set(
        xlim=(0, 360),
        xticks=phase[::45],
        ylim=(-55, 55),
        ylabel="Power difference (µW)",
        xlabel="Signal phase relative to LO (°)",
    )
    trace.legend(
        frameon=False,
        loc="lower right",
        ncols=2,
        bbox_to_anchor=(1, 1),
        borderaxespad=0,
        fontsize=9,
    )

    iq.set_title("QPSK symbols", loc="left", weight="bold")
    iq.set(
        aspect="equal", xlabel="I (µW)", ylabel="Q (µW)", xlim=(-60, 60), ylim=(-60, 60)
    )
    iq.axvline(0, color="#8c99a6", lw=1)
    iq.plot(i, q, color="#267367", lw=2)
    for k in range(45, 360, 90):
        iq.plot(i[k], q[k], "o", ms=9, color="#154d47", mec="white")
        iq.annotate(
            f"{phase[k]}°",
            (i[k], q[k]),
            xytext=(0, 12 if q[k] > 0 else -18),
            textcoords="offset points",
            ha="center",
        )
    return fig
