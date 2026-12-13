"""Export the SiN300 heater die and its measurement coordinates."""

import argparse
import csv
from pathlib import Path

from cspdk.sin300 import PDK

from mycspdk.samples.heater_die import heater_die, heater_mzi


def _write_spectra(path: Path) -> None:
    """Simulate the passive first row of each band, including all three gratings."""
    import numpy as np
    import sax

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("device", "wavelength_nm", "o3_fraction"))
        for band, centre in (("C", 1550), ("O", 1310)):
            reference = heater_mzi(band, heater_length=200, heater_width=0)
            circuit, _ = sax.circuit(
                reference.get_netlist(recursive=True), models=PDK.models
            )
            wavelength = np.linspace(centre - 25, centre + 25, 1001)
            s = circuit(wl=wavelength / 1000)
            p2 = np.abs(s["o1", "o2"]) ** 2
            p3 = np.abs(s["o1", "o3"]) ** 2
            for wl, share in zip(wavelength, p3 / (p2 + p3), strict=True):
                writer.writerow((f"{band}200_W0", f"{wl:.2f}", f"{share:.8f}"))


def main(output: Path = Path("build"), *, spectra: bool = False) -> None:
    """Write the GDS and a port map in µm relative to the die centre."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    chip = heater_die()
    layout = chip.write_gds(output / "heater_die.gds")
    path = layout.with_suffix(".csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("port", "type", "x_um", "y_um"))
        for port in sorted(chip.ports, key=lambda p: (p.dy, p.dx)):
            kind, y = port.port_type, port.dy
            if kind == "electrical":
                # The heater ports are on the north edges of the square pads.
                kind, y = "pad", y - port.width / 2
            writer.writerow((port.name, kind, f"{port.dx:.3f}", f"{y:.3f}"))
    print(f"{layout} and {path} ({len(chip.ports)} ports)")
    if spectra:
        curves = output / "passive_spectra.csv"
        _write_spectra(curves)
        print(curves)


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
        help="Simulate the C200_W0 and O200_W0 references.",
    )
    args = parser.parse_args()
    main(args.output, spectra=args.spectra)
