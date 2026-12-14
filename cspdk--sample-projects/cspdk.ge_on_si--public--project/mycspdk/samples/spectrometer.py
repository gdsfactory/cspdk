"""A spatial Fourier transform spectrometer with independent Ge-on-Si MZIs."""

import csv
from pathlib import Path

import gdsfactory as gf
import numpy as np
import sax
from cspdk.ge_on_si import LAYER, PDK, cells
from scipy.optimize import nnls

from mycspdk.samples import edge_mzi

# Solve twice the Bézier length difference for an 8.4 µm step, using
# 99 points on each 4900 µm S-bend. The mask grid is 1 nm.
RISES = (
    50.0,
    177.258,
    245.741,
    299.007,
    344.194,
    384.164,
    420.407,
    453.818,
    484.981,
    514.306,
    542.091,
    568.562,
    593.894,
    618.227,
    641.675,
    664.332,
    686.276,
    707.574,
)
DROP = 50.0
PITCH = 840.0


@gf.cell
def spectrometer() -> gf.Component:
    """Place the balanced reference at the south end and the longest delay at the north."""
    chip = gf.Component()
    # Keep the outline and labels as artwork, outside the LVS netlist.
    chip.absorb(chip << cells.die())
    for row, rise in enumerate(RISES):
        mzi = edge_mzi.edge_mzi(upper_rise=rise, lower_drop=DROP)
        ref = chip.add_ref(mzi, name=f"row_{row}")
        y = -7440 + row * PITCH
        ref.dmovey(y)
        chip.add_port(f"west_{row}", port=ref.ports["o1"])
        chip.add_port(f"east_{row}", port=ref.ports["o2"])
        label = chip << gf.c.text_rectangular(
            text=f"MZI {row}", size=12, layer=LAYER.LBL
        )
        label.dcenter = (-4800, y + 100)
        chip.absorb(label)
    return chip


if not edge_mzi.AVAILABLE:
    del spectrometer


def calibration(chip: gf.Component, wavelength_nm: np.ndarray) -> np.ndarray:
    """Return the facet-to-facet power transfer per row and wavelength."""
    netlist = chip.get_netlist(recursive=True, on_dangling_port="error")
    circuit, _ = sax.circuit(netlist, models=PDK.models, backend="filipsson_gunnar")
    s = circuit(wl=wavelength_nm / 1000)
    return np.array(
        [
            np.abs(np.asarray(s[f"east_{row}", f"west_{row}"])) ** 2
            for row in range(len(RISES))
        ]
    )


# Midpoints of 0.5 nm calibration intervals across a band-limited input.
WAVELENGTH_NM = np.linspace(3700.25, 3899.75, 400)
BIN_EDGES_NM = np.linspace(3700, 3900, 17)


def reconstruct(response: np.ndarray, readout: np.ndarray) -> np.ndarray:
    """Fit nonnegative incident powers assuming flat power density within each bin.

    Args:
        response: Rows by wavelengths, sampled at WAVELENGTH_NM in increasing order.
        readout: Power collected in each row for the same incident spectrum.
    """
    if response.shape != (len(RISES), len(WAVELENGTH_NM)):
        raise ValueError("Expected one calibration curve per row on WAVELENGTH_NM")
    matrix = response.reshape(len(RISES), len(BIN_EDGES_NM) - 1, -1).mean(axis=2)
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < matrix.shape[1]:
        raise ValueError("Calibration must have independent, finite spectral bins")
    return nnls(matrix, readout)[0]


def write_spectrometer(output: Path) -> None:
    """Export the mask, measurement map and a synthetic two-peak reconstruction."""
    if not edge_mzi.AVAILABLE:
        raise RuntimeError(
            "The spectrometer needs the Ge-on-Si splitter and facet models."
        )
    chip = spectrometer()
    print(chip.write_gds(output / "spectrometer.gds"))
    with (output / "spectrometer_ports.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "row",
                "input",
                "output",
                "west_x_um",
                "east_x_um",
                "y_um",
                "rise_um",
                "delay_um",
            )
        )
        for row, rise in enumerate(RISES):
            west, east = chip.ports[f"west_{row}"], chip.ports[f"east_{row}"]
            delay = chip.insts[f"row_{row}"].cell.info["delay_um"]
            writer.writerow(
                (row, west.name, east.name, west.dx, east.dx, west.dy, rise, delay)
            )

    wl = WAVELENGTH_NM
    response = calibration(chip, wl)
    # The forward problem uses a continuous spectrum sampled much more
    # finely than the inverse model. No peak locations enter the fit.
    source = np.exp(-0.5 * ((wl - 3754) / 10) ** 2) + 0.67 * np.exp(
        -0.5 * ((wl - 3842) / 15) ** 2
    )
    source /= source.sum()
    ideal = response @ source
    noisy = ideal + np.random.default_rng(42).normal(
        0, 0.002 * ideal[0], size=ideal.shape
    )
    estimate = reconstruct(response, noisy)
    truth = source.reshape(len(estimate), -1).sum(axis=1)

    rows = np.arange(len(RISES))
    np.savetxt(
        output / "spectrometer_calibration.csv",
        np.column_stack((wl, response.T)),
        delimiter=",",
        comments="",
        fmt="%.10g",
        header="wavelength_nm," + ",".join(f"row_{i}" for i in rows),
    )
    np.savetxt(
        output / "spectrometer_readout.csv",
        np.column_stack((rows, ideal, noisy)),
        delimiter=",",
        comments="",
        fmt="%.10g",
        header="row,ideal_power,noisy_power",
    )
    np.savetxt(
        output / "spectrometer_reconstruction.csv",
        np.column_stack((BIN_EDGES_NM[:-1], BIN_EDGES_NM[1:], truth, estimate)),
        delimiter=",",
        comments="",
        fmt="%.10g",
        header="start_nm,stop_nm,input_power,recovered_power",
    )
    _plot(output / "spectrometer.png", response, noisy, truth, estimate)


def _plot(
    path: Path,
    response: np.ndarray,
    noisy: np.ndarray,
    truth: np.ndarray,
    estimate: np.ndarray,
) -> None:
    """Show the calibration and corresponding readout beside the recovered spectrum."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[3, 1])
    calibration_ax = fig.add_subplot(grid[0, 0])
    signal = fig.add_subplot(grid[0, 1], sharey=calibration_ax)
    spectrum = fig.add_subplot(grid[1, :])
    start, stop = BIN_EDGES_NM[[0, -1]]
    image = calibration_ax.imshow(
        response * 100,
        extent=(start, stop, -0.5, len(RISES) - 0.5),
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="viridis",
        vmin=0,
    )
    calibration_ax.set_title("Ge-on-Si transfer matrix", loc="left", weight="bold")
    calibration_ax.set_ylabel("Interferometer row")
    calibration_ax.set_yticks([0, 3, 6, 9, 12, 15, 17])
    calibration_ax.set_xlabel("Calibration wavelength (nm)")
    fig.colorbar(image, ax=calibration_ax, label="Transmission (%)")
    signal.plot(noisy * 100, np.arange(len(RISES)), "o-", color="#166a79", markersize=4)
    signal.set_title("Synthetic readout", loc="left", weight="bold")
    signal.set_xlabel("Collected power (%)")
    signal.set_xlim(0, 8)
    signal.grid(alpha=0.2)
    spectrum.set_title("Reconstruction in 12.5 nm bins", loc="left", weight="bold")
    spectrum.stairs(
        truth * 100, BIN_EDGES_NM, fill=True, color="#b9dcdf", label="Input"
    )
    spectrum.stairs(
        estimate * 100, BIN_EDGES_NM, color="#a03823", linewidth=2, label="Recovered"
    )
    spectrum.set_xlim(start, stop)
    spectrum.set_ylabel("Input power per bin (%)")
    spectrum.set_xlabel("Wavelength (nm)")
    spectrum.legend(frameon=False)
    spectrum.grid(axis="y", alpha=0.2)
    for ax in (signal, spectrum):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
