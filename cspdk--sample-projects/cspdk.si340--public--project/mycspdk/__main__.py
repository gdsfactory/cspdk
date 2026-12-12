"""Export the Si340 thermal MZI die and its measurement coordinates."""

import csv
from pathlib import Path

from cspdk.si340 import PDK

from mycspdk.samples.thermal_mzi_die import thermal_mzi_die


def main(output: Path = Path("build")) -> None:
    """Write the GDS and a port map in µm relative to the die centre."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    chip = thermal_mzi_die()
    layout = chip.write_gds(output / "thermal_mzi_die.gds")
    path = layout.with_suffix(".csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("port", "type", "x_um", "y_um"))
        for port in sorted(chip.ports, key=lambda p: (p.dy, p.dx)):
            writer.writerow(
                (port.name, port.port_type, f"{port.dx:.3f}", f"{port.dy:.3f}")
            )
    print(f"{layout} and {path} ({len(chip.ports)} ports)")


if __name__ == "__main__":
    main()
