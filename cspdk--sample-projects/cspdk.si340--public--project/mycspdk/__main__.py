"""Export the Si340 thermal MZI die and optional coherent receiver."""

import argparse
import csv
from pathlib import Path

import gdsfactory as gf
from cspdk.si340 import PDK

from mycspdk.samples.thermal_mzi_die import DELAYS_UM, thermal_mzi, thermal_mzi_die


def _write_spectra(path: Path) -> None:
    """Simulate the three passive references including their grating transitions."""
    import numpy as np
    import sax

    wavelengths = np.linspace(1525, 1575, 501)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("device", "wavelength_nm", "o3_fraction"))
        for delay in DELAYS_UM:
            reference = thermal_mzi(heater_length=0, delta_length=delay)
            circuit, _ = sax.circuit(
                reference.get_netlist(recursive=True),
                models=PDK.models,
                backend="filipsson_gunnar",
            )
            s = circuit(wl=wavelengths / 1000)
            p2 = np.abs(s["o1", "o2"]) ** 2
            p3 = np.abs(s["o1", "o3"]) ** 2
            for wl, share in zip(wavelengths, p3 / (p2 + p3), strict=True):
                writer.writerow((f"H0_D{delay}", f"{wl:.1f}", f"{share:.8f}"))


def _write_layout(chip: gf.Component, path: Path) -> None:
    """Write a layout and a port map in µm relative to its origin."""
    layout = chip.write_gds(path)
    path = layout.with_suffix(".csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("port", "type", "x_um", "y_um"))
        for port in sorted(chip.ports, key=lambda p: (p.dy, p.dx)):
            writer.writerow(
                (port.name, port.port_type, f"{port.dx:.3f}", f"{port.dy:.3f}")
            )
    print(f"{layout} and {path} ({len(chip.ports)} ports)")


def main(
    output: Path = Path("build"),
    *,
    spectra: bool = False,
    hybrid: bool = False,
    hybrid_die: bool = False,
) -> None:
    """Export the die and any requested simulations and additional layouts."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    _write_layout(thermal_mzi_die(), output / "thermal_mzi_die.gds")
    if spectra:
        curves = output / "passive_spectra.csv"
        _write_spectra(curves)
        print(curves)
    if hybrid_die:
        from mycspdk.samples.hybrid_die import write_hybrid_die

        write_hybrid_die(output)
    if hybrid:
        import numpy as np

        from mycspdk.samples.optical_hybrid import (
            optical_hybrid,
            phase_sweep,
            plot_phase,
        )

        device = optical_hybrid()
        _write_layout(device, output / "optical_hybrid.gds")
        sweep = phase_sweep(device)
        data = output / "hybrid_phase.csv"
        np.savetxt(
            data,
            np.column_stack(tuple(sweep.values())),
            delimiter=",",
            header=",".join(sweep),
            comments="",
            fmt="%.9g",
        )
        plot = data.with_suffix(".png")
        plot_phase(sweep).savefig(plot, dpi=180)
        print(f"{data} and {plot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    parser.add_argument(
        "--spectra",
        action="store_true",
        help="Simulate the three passive H0 references.",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Also export the passive 90° hybrid and simulate coherent reception.",
    )
    parser.add_argument(
        "--hybrid-die",
        action="store_true",
        help="Also export the coherent hybrid die, fibre map and phase dispersion.",
    )
    args = parser.parse_args()
    main(
        args.output,
        spectra=args.spectra,
        hybrid=args.hybrid,
        hybrid_die=args.hybrid_die,
    )
