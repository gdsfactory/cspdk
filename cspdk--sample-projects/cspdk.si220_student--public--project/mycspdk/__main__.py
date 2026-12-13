"""Export the Student MZI die, fibre coordinates and simulated spectra."""

import argparse
import csv
from pathlib import Path

import numpy as np
from cspdk.si220_student import PDK

from mycspdk.samples.mzi_die import mzi_die, transmission


def main(output: Path = Path("build")) -> None:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    main(parser.parse_args().output)
