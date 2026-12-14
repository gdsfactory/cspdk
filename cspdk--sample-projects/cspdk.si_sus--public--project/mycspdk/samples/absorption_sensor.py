"""Differential absorption in matched suspended silicon paths at 3.8 µm."""

import gdsfactory as gf
import numpy as np
import sax
from cspdk.si_sus import PDK, cells
from cspdk.si_sus.models import LOSS_DB_CM
from gdsfactoryplus import symbol_for
from matplotlib.figure import Figure


@gf.cell
def sensing_path(lane_length: float = 3000.0) -> gf.Component:
    """Fold four equal lanes between west-facing ports three fibre pitches apart."""
    if lane_length < 100:
        raise ValueError("Use lane lengths of at least 100 µm.")
    c = gf.Component()
    lane = cells.straight(length=gf.snap.snap_to_grid(lane_length))
    bend = cells.bend_circular()
    link = cells.straight(length=127 - 2 * bend.info["radius"])

    arm = c << lane
    c.add_port("o1", port=arm.ports["o1"])
    # Identical circular bends in both paths. Reverse the middle U-turn
    # to step north again while travelling west.
    for start, end in (("o1", "o2"), ("o2", "o1"), ("o1", "o2")):
        first, vertical, second = c << bend, c << link, c << bend
        first.connect(start, arm.ports["o2"])
        vertical.connect("o1", first.ports[end])
        second.connect(start, vertical.ports["o2"])
        arm = c << lane
        arm.connect("o1", second.ports[end])
    c.add_port("o2", port=arm.ports["o2"])
    c.info["length_um"] = sum(ref.cell.info["length"] for ref in c.insts)
    c.info["bends_90"] = sum(
        ref.cell.info.get("route_info_n_bend_90", 0) for ref in c.insts
    )
    return c


symbol_for(f"{__name__}.sensing_path", "cspdk:symbols/meander.svg")


@gf.cell
def absorption_sensor(
    long_lane: float = 3000.0, short_lane: float = 500.0
) -> gf.Component:
    """Connect two matched meanders to fibres 1, 4, 5 and 8 of a 127 µm array."""
    if gf.snap.snap_to_grid(long_lane) <= gf.snap.snap_to_grid(short_lane):
        raise ValueError("long_lane must exceed short_lane on the layout grid.")
    c = gf.Component()
    grating = cells.grating_coupler_rectangular()
    for name, length, y in (("long", long_lane, 0), ("short", short_lane, 508)):
        path = c.add_ref(sensing_path(lane_length=length), name=f"{name}_path")
        path.dmovey(y)
        for end, port in (("in", "o1"), ("out", "o2")):
            label = f"{name}_{end}"
            gc = c.add_ref(grating, name=f"gc_{label}")
            gc.connect("o1", path.ports[port])
            c.add_port(label, port=gc.ports["o2"])
    return c


def recover_absorption(
    blank_long: np.ndarray,
    blank_short: np.ndarray,
    sample_long: np.ndarray,
    sample_short: np.ndarray,
    delta_length_um: float,
) -> np.ndarray:
    """Recover added modal loss in dB/cm from four linear power transmissions."""
    if not np.isfinite(delta_length_um) or delta_length_um <= 0:
        raise ValueError("The length difference must be positive and finite.")
    values = np.asarray([blank_long, blank_short, sample_long, sample_short])
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(
            "Use finite, positive power ratios on a common wavelength grid."
        )
    blank_long, blank_short, sample_long, sample_short = values
    relative = (sample_long / sample_short) / (blank_long / blank_short)
    return -10 * np.log10(relative) / (delta_length_um / 10_000)


def sensor_spectrum(
    device: gf.Component, peak_db_cm: float = 2.0
) -> dict[str, np.ndarray]:
    """Simulate a blank and an illustrative 12 nm FWHM absorption feature."""
    if not np.isfinite(peak_db_cm) or peak_db_cm < 0:
        raise ValueError(
            "The assumed added absorption must be finite and non-negative."
        )
    wavelength = np.linspace(3730, 3870, 281)
    added = peak_db_cm * np.exp2(-4 * ((wavelength - 3810) / 12) ** 2)
    netlist = device.get_netlist(recursive=True, on_dangling_port="error")
    circuit, _ = sax.circuit(netlist, models=PDK.models, backend="filipsson_gunnar")
    # Only waveguide segments see the extra distributed loss. A global
    # loss override would change the grating insertion loss too.
    settings = {}
    for path in ("long_path", "short_path"):
        component = netlist["absorption_sensor"]["instances"][path]["component"]
        settings[path] = {
            segment: {"loss": LOSS_DB_CM + added}
            for segment in netlist[component]["instances"]
        }
    blank = circuit(wl=wavelength / 1000)
    sample = circuit(wl=wavelength / 1000, **settings)
    powers = {
        f"{state}_{path}": np.abs(s[f"{path}_out", f"{path}_in"]) ** 2
        for state, s in (("blank", blank), ("sample", sample))
        for path in ("long", "short")
    }
    delta = (
        device.insts["long_path"].cell.info["length_um"]
        - device.insts["short_path"].cell.info["length_um"]
    )
    return {
        "wavelength_nm": wavelength,
        **powers,
        "assumed_db_cm": added,
        "recovered_db_cm": recover_absorption(**powers, delta_length_um=delta),
    }


def plot_sensor(sweep: dict[str, np.ndarray]) -> Figure:
    """Compare fibre-to-fibre spectra with the normalised absorption profile."""
    wavelength = sweep["wavelength_nm"]
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    raw, recovered = fig.subplots(1, 2)
    for ax in (raw, recovered):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#e1e7ec")
        ax.set(
            xlabel="Wavelength (nm)",
            xlim=(3730, 3870),
            xticks=[3740, 3770, 3800, 3830, 3860],
        )

    raw.set_title("Simulated transmission", loc="left", weight="bold")
    raw.set_ylabel("Output / input power (dB)")
    for path, color in (("short", "#0b639c"), ("long", "#bd5210")):
        raw.plot(
            wavelength,
            10 * np.log10(sweep["sample_" + path]),
            lw=2.5,
            color=color,
            label=f"{path.title()} path",
        )
        raw.plot(
            wavelength,
            10 * np.log10(sweep["blank_" + path]),
            lw=1.7,
            color="#525e6b",
            ls="--",
            label="Blank" if path == "short" else None,
        )
    raw.legend(loc="lower center", frameon=False, ncols=3, fontsize=9, columnspacing=1)
    raw.margins(y=0.18)

    recovered.set_title(
        "After blank and reference correction", loc="left", weight="bold"
    )
    recovered.set_ylabel("Added modal loss (dB/cm)")
    recovered.plot(
        wavelength, sweep["recovered_db_cm"], lw=2.5, color="#146c62", label="Recovered"
    )
    recovered.plot(
        wavelength[::8],
        sweep["assumed_db_cm"][::8],
        "o",
        ms=5,
        mfc="white",
        mec="#15384a",
        label="Assumed",
    )
    recovered.legend(frameon=False, loc="upper left")
    return fig
