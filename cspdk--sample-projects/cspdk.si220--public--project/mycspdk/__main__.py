"""Export the Si220 system examples with fibre, probe and switch maps."""

import argparse
import csv
from math import isfinite
from pathlib import Path

import gdsfactory as gf
from cspdk.si220 import PDK

from mycspdk.samples.sample_lidar import sample_lidar
from mycspdk.samples.switch_test_die import switch_test_die
from mycspdk.samples.switch_tree import switch_tree
from mycspdk.samples.transceiver_mzi import (
    DEFAULT_HEATER_LENGTH,
    transceiver_mzi,
    write_sweep,
)


def switch_path(output: int, stages: int) -> list[str]:
    """Read a one-based fibre number as a sequence of south/north branches."""
    if not 1 <= output <= 2**stages:
        raise ValueError("Output is outside the switch tree.")
    path = []
    node = 1
    for bit in format(output - 1, f"0{stages}b"):
        direction = "north" if bit == "1" else "south"
        path.append(f"S{node} {direction}")
        node = 2 * node + int(bit)
    return path


def _export(chip: gf.Component, path: Path) -> None:
    """Keep the map next to the GDS, in the same coordinate system."""
    layout = chip.write_gds(path)
    with layout.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("port", "type", "x_um", "y_um"))
        for port in sorted(chip.ports, key=lambda p: (p.dy, p.dx)):
            writer.writerow(
                (port.name, port.port_type, f"{port.dx:.3f}", f"{port.dy:.3f}")
            )
    print(f"{layout} and {layout.with_suffix('.csv')} ({len(chip.ports)} ports)")


def main(
    output: Path = Path("build"),
    *,
    length_heater: float = DEFAULT_HEATER_LENGTH,
    all_examples: bool = False,
) -> None:
    """Export the heated MZI, optionally adding the other chips and a DC sweep."""
    if not isfinite(length_heater) or length_heater <= 0:
        raise ValueError("Heater length must be positive and finite.")
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    _export(
        transceiver_mzi(length_heater=length_heater), output / "transceiver_mzi.gds"
    )
    if not all_examples:
        return

    _export(switch_tree(), output / "switch_tree.gds")
    _export(sample_lidar(), output / "sample_lidar.gds")
    die = switch_test_die().dup(new_name="Cell0_Example")
    _export(die, output / "switch_test_die.gds")
    with (output / "switch_paths.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("fibre", "stage_1", "stage_2", "stage_3", "stage_4"))
        for i in range(1, 17):
            writer.writerow((f"out_{i}", *switch_path(i, stages=4)))
    write_sweep(output, length_heater=length_heater)
    print(f"Switch paths and simulated MZI transfer curves saved in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also build the switch tree, phased array, test die and MZI simulation.",
    )
    parser.add_argument(
        "--heater-length",
        type=float,
        default=DEFAULT_HEATER_LENGTH,
        help="Length of the transceiver heater in µm (default %(default)g).",
    )
    args = parser.parse_args()
    main(args.output, length_heater=args.heater_length, all_examples=args.all)
