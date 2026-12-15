"""Passively phase-stepped SiN200 array with eight grating emitters."""

import csv
from pathlib import Path

import gdsfactory as gf
import numpy as np
import sax
from cspdk.sin200 import PDK, cells, models
from gdsfactory.components.bends.bend_s import bezier_curve
from scipy.optimize import brentq


def _bias(span: float, height: float, extra: float) -> float:
    """Shift both endpoints equally to set the difference in S-bend lengths."""
    # Match the 99-point cubic in the PDK's bend_s and in its SAX model.
    points = bezier_curve(
        np.linspace(0, 1, 99),
        [(0, 0), (span / 2, 0), (span / 2, 1), (span, 1)],
    )
    dx, dy = np.diff(points, axis=0).T

    def length(offset: float) -> float:
        return np.hypot(dx, dy * offset).sum()

    shift = brentq(
        lambda b: length(height + b) - length(height - b) - extra,
        -height,
        height,
    )
    return round(shift, 3)


@gf.cell
def phased_array(
    wavelength_nm: int = 638, pitch: float = 10.0, phase_step_deg: float = 90.0
) -> gf.Component:
    """Feed eight emitters with a fixed phase step set by the drawn paths.

    Args:
        wavelength_nm: Nominal TE wavelength, 638 or 780 nm.
        pitch: Emitter spacing in µm, at least 8 µm.
        phase_step_deg: Phase increase per emitter from south to north at design
            wavelength, from -180 to 180 degrees. Zero gives equal paths.
    """
    if wavelength_nm not in (638, 780):
        raise ValueError("Choose 638 or 780 nm for wavelength_nm")
    if not np.isfinite(pitch) or pitch < 8:
        raise ValueError("Choose an emitter pitch of at least 8 µm")
    if not -180 <= phase_step_deg <= 180:
        raise ValueError("Choose phase_step_deg between -180 and 180")
    wavelength_nm = int(wavelength_nm)
    pitch = gf.snap.snap_to_grid2x(pitch)
    xs = f"xs_n{wavelength_nm}"
    band = models.BANDS[xs]
    step = (phase_step_deg / 360) * band.wl0 / band.neff
    splitter = gf.get_component(f"mmi1x2_n{wavelength_nm}")
    grating = gf.get_component(f"grating_coupler_rectangular_n{wavelength_nm}")
    c = gf.Component()
    launch = c.add_ref(grating, name="input")
    launch.drotate(180)
    c.add_port("in", port=launch.ports["o2"])

    # As in splitter_tree, each stage halves the spacing. A common vertical
    # translation preserves it while adding a binary-weighted path difference.
    feeds = [launch.ports["o1"]]
    number = 0
    for weight, span in ((4, 120), (2, 100), (1, 80)):
        height = weight * pitch / 2 - splitter.ports["o2"].dy
        span = max(span, 2 * height)
        bias = _bias(span, height, weight * step)
        outputs = []
        for feed in feeds:
            number += 1
            mmi = c.add_ref(splitter, name=f"split_{number}")
            mmi.connect("o1", feed)
            for branch, port, sign in (("lower", "o3", -1), ("upper", "o2", 1)):
                bend = cells.bend_s(
                    size=(span, round(sign * height + bias, 3)),
                    cross_section=xs,
                    allow_min_radius_violation=False,
                )
                link = c.add_ref(bend, name=f"{branch}_{number}")
                link.connect("o1", mmi.ports[port])
                outputs.append(link.ports["o2"])
        feeds = outputs
    for i, feed in enumerate(feeds, start=1):
        emitter = c.add_ref(grating, name=f"grating_{i}")
        emitter.connect("o1", feed)
        c.add_port(f"emit_{i}", port=emitter.ports["o2"])
    return c


def emitter_fields(component: gf.Component) -> np.ndarray:
    """Extract complex in-to-emitter transmissions at the design wavelength."""
    netlist = component.get_netlist(recursive=True, on_dangling_port="error")
    circuit, _ = sax.circuit(netlist, models=PDK.models)
    response = circuit(wl=component.settings.wavelength_nm / 1000)
    return np.array([complex(response["in", f"emit_{i}"]) for i in range(1, 9)])


def array_factor(
    component: gf.Component, fields: np.ndarray, angle_deg: np.ndarray
) -> np.ndarray:
    """Coherently sum the eight fields along the array axis in air.

    The transverse direction cosine is sin(angle_deg), positive to the north.
    Normalise to the power for perfect alignment of these same fields.
    """
    y = np.array([component.ports[f"emit_{i}"].dy for i in range(1, 9)])
    wavelength = component.settings.wavelength_nm / 1000
    phase = (2 * np.pi / wavelength) * np.outer(np.sin(np.deg2rad(angle_deg)), y)
    return np.abs(np.exp(-1j * phase) @ fields / np.abs(fields).sum()) ** 2


def write_array_response(component: gf.Component, output: Path) -> None:
    """Compare the routed device with an equal-path reference of the same pitch."""
    from matplotlib.figure import Figure

    nm = component.settings.wavelength_nm
    reference = phased_array(
        wavelength_nm=nm, pitch=component.settings.pitch, phase_step_deg=0
    )
    fields = emitter_fields(component)
    phase = np.rad2deg(np.unwrap(np.angle(fields / fields[0])))
    with (output / "array_fields.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("port", "field_real", "field_imag", "relative_phase_deg"))
        for i, (field, degrees) in enumerate(zip(fields, phase, strict=True), start=1):
            writer.writerow((f"emit_{i}", field.real, field.imag, degrees))

    angles = np.linspace(-6, 6, 2401)
    power = array_factor(component, fields, angles)
    control = array_factor(reference, emitter_fields(reference), angles)
    np.savetxt(
        output / "array_factor.csv",
        np.column_stack((angles, power, control)),
        header="angle_deg,normalised_power,equal_path_power",
        delimiter=",",
        comments="",
        fmt=("%.3f", "%.9f", "%.9f"),
    )

    fig = Figure(figsize=(10, 4), layout="constrained")
    ax, pattern = fig.subplots(1, 2, width_ratios=(1, 2.4))
    fig.suptitle(f"SiN200   •   Eight grating emitters at {nm} nm", weight="bold")
    color = "#AA3723"
    ax.plot(range(1, 9), phase, "o-", color=color)
    ax.set(
        xlabel="Emitter (south to north)",
        ylabel="Phase relative to emitter 1 (°)",
        xticks=range(1, 9),
    )
    if component.settings.phase_step_deg:
        ax.set_yticks(np.arange(8) * component.settings.phase_step_deg)
    pattern.plot(angles, power, color=color, label="Routed phase delays", linewidth=2)
    pattern.plot(angles, control, color="#386688", label="Equal paths", linestyle="--")
    pattern.set(
        xlabel="Transverse angle in air (°)",
        ylabel="Normalised array factor (power)",
        xlim=(-6, 6),
        ylim=(0, 1.22),
        yticks=np.linspace(0, 1, 6),
    )
    pattern.legend(frameon=False, ncols=2, loc="upper center")
    for axis in (ax, pattern):
        axis.grid(color="#DEE4EA")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "array_factor.png", dpi=180)
