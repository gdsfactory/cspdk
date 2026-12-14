"""Export the suspended silicon cutback die and optional absorption sensor."""

import argparse
import csv
from pathlib import Path

from cspdk.si_sus import PDK

from mycspdk.samples.loss_die import loss_die, write_loss_die

MAP_COLUMNS = (
    "device",
    "length_um",
    "bends_90",
    "in_x_um",
    "in_y_um",
    "out_x_um",
    "out_y_um",
)


def _write_sensor(output: Path) -> None:
    """Export a standalone sensor, mask geometry and two transmission scans."""
    import numpy as np
    from cspdk.si_sus import LAYER

    from mycspdk.samples.absorption_sensor import (
        absorption_sensor,
        plot_sensor,
        sensor_spectrum,
    )

    device = absorption_sensor()
    layout = device.write_gds(output / "absorption_sensor.gds")
    mask = device.write_gds(
        output / "absorption_sensor_mask.gds",
        exclude_layers=[LAYER.WG_MARK],
        with_metadata=False,
    )
    path = layout.with_suffix(".csv")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(MAP_COLUMNS)
        for name in ("long", "short"):
            info = device.insts[f"{name}_path"].cell.info
            writer.writerow(
                (
                    name,
                    round(info["length_um"], 3),
                    info["bends_90"],
                    *device.ports[f"{name}_in"].dcenter,
                    *device.ports[f"{name}_out"].dcenter,
                )
            )
    print(f"Wrote {layout}, {mask} and {path}")

    sweep = sensor_spectrum(device)
    data = output / "sensor_spectrum.csv"
    np.savetxt(
        data,
        np.column_stack(tuple(sweep.values())),
        delimiter=",",
        header=",".join(sweep),
        comments="",
        fmt="%.10g",
    )
    plot = data.with_suffix(".png")
    plot_sensor(sweep).savefig(plot, dpi=180)
    print(f"Wrote {data} and {plot}")


def main(output: Path = Path("build"), *, sensor: bool = False) -> None:
    """Write mask geometry and the actual lengths and positions after placement."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    layout = write_loss_die(output / "loss_die.gds", institution="Example")
    path = output / "loss_die.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(MAP_COLUMNS)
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
    if sensor:
        _write_sensor(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    parser.add_argument(
        "--sensor",
        action="store_true",
        help="Also export the matched-path absorption sensor and its simulated spectra.",
    )
    args = parser.parse_args()
    main(args.output, sensor=args.sensor)
