"""Export the SiN200 visible cutback die and its measurement coordinates."""

import csv
from pathlib import Path

from cspdk.sin200 import PDK

from mycspdk.samples.visible_cutback import visible_cutback


def main(output: Path = Path("build")) -> None:
    """Write the GDS and a port map in µm relative to the die centre."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    chip = visible_cutback()
    layout = chip.write_gds(output / "visible_cutback.gds")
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
