"""Export the suspended silicon cutback die and its fibre measurement map."""

import argparse
import csv
from pathlib import Path

from cspdk.si_sus import PDK

from mycspdk.samples.loss_die import loss_die, write_loss_die


def main(output: Path = Path("build")) -> None:
    """Write mask geometry and the actual lengths and positions after placement."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    layout = write_loss_die(output / "loss_die.gds", institution="Example")
    path = output / "loss_die.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "device",
                "length_um",
                "bends_90",
                "in_x_um",
                "in_y_um",
                "out_x_um",
                "out_y_um",
            )
        )
        for ref in loss_die().insts:
            info = ref.cell.info
            if "path_length" in info:
                writer.writerow(
                    (
                        ref.name,
                        round(info["path_length"], 3),
                        info["bend_count"],
                        *ref.ports["in"].dcenter,
                        *ref.ports["out"].dcenter,
                    )
                )
    print(f"Wrote {layout} and {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    main(parser.parse_args().output)
