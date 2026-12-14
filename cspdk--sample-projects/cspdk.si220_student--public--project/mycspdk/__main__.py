"""Export the Student MZI die, fibre coordinates and simulated spectra."""

import argparse
import csv
from pathlib import Path

import numpy as np

try:
    from cspdk.si220_student import PDK
except ModuleNotFoundError as error:
    if error.name != "cspdk.si220_student":
        raise
    raise SystemExit(
        "Student MPW 9 requires the CSPDK checkout. From this project inside "
        "the repository, use uv run --project ../.. python -m mycspdk."
    ) from error

from mycspdk.samples.mzi_die import mzi_die, transmission


def _export_lab(output: Path) -> None:
    """Write all four experiments, using the placed die for optical analysis."""
    from mycspdk.samples.lab_die import analyse_lab, lab_die, lab_spectra

    die = lab_die()
    layout = die.write_gds(output / "lab_die.gds")
    path = layout.with_suffix(".csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("port", "type", "x_um", "y_um", "straight_um"))
        for port in sorted(die.ports, key=lambda p: p.name):
            site = port.name.split("_")[0]
            length = die.insts[site].cell.info.get("straight_um")
            writer.writerow(
                (
                    port.name,
                    port.port_type,
                    f"{port.dx:.3f}",
                    f"{port.dy:.3f}",
                    "" if length is None else f"{length:.3f}",
                )
            )
    wavelength_nm = np.linspace(1530, 1570, 1601)
    powers = lab_spectra(die, wavelength_nm)
    columns = {"wavelength_nm": wavelength_nm, **powers, **analyse_lab(die, powers)}
    spectra = output / "lab_spectra.csv"
    np.savetxt(
        spectra,
        np.column_stack(tuple(columns.values())),
        delimiter=",",
        header=",".join(columns),
        comments="",
        fmt="%.10g",
    )
    print(f"{layout}, {path} and {spectra}")


def main(output: Path = Path("build"), *, lab_die: bool = False) -> None:
    """Export the same layout used for the optical simulation."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    chip = mzi_die()
    layout = chip.write_gds(output / "mzi_die.gds")
    path = layout.with_suffix(".csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("port", "type", "x_um", "y_um"))
        for port in sorted(chip.ports, key=lambda p: (p.dy, p.dx)):
            writer.writerow(
                (port.name, port.port_type, f"{port.dx:.3f}", f"{port.dy:.3f}")
            )
    wavelength_nm = np.linspace(1530, 1570, 401)
    powers = transmission(chip, wavelength_nm)
    spectra = output / "transmission.csv"
    np.savetxt(
        spectra,
        np.column_stack((wavelength_nm, *powers.values())),
        delimiter=",",
        header="wavelength_nm," + ",".join(powers),
        comments="",
        fmt="%.8g",
    )
    print(f"{layout}, {path} and {spectra}")
    if lab_die:
        _export_lab(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    parser.add_argument(
        "--lab-die",
        action="store_true",
        help="Also export all four Student experiments and their simulated spectra.",
    )
    args = parser.parse_args()
    main(args.output, lab_die=args.lab_die)
