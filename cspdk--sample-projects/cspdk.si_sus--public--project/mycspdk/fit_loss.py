"""Fit suspended silicon propagation and bend loss from a measured cutback CSV."""

import argparse
import csv
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np


class LossFit(NamedTuple):
    """Least-squares coefficients for the measured fibre-to-fibre loss."""

    propagation_db_cm: float
    bend_db: float
    offset_db: float


def fit_loss(path: str | Path) -> LossFit:
    """Fit positive insertion loss at a single wavelength, including a common offset."""
    columns = ("length_um", "bends_90", "insertion_loss_db")
    design, losses = [], []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected CSV columns {', '.join(columns)}")
        for row in reader:
            try:
                length, bends, loss = (float(row[key]) for key in columns)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Row {reader.line_num} needs numeric values"
                ) from error
            if not all(map(math.isfinite, (length, bends, loss))):
                raise ValueError(f"Row {reader.line_num} needs finite values")
            if length <= 0 or loss <= 0 or bends < 0 or not bends.is_integer():
                raise ValueError(
                    f"Row {reader.line_num} needs positive length and insertion loss "
                    "and a non-negative integer bend count"
                )
            design.append((length / 10_000, bends, 1.0))
            losses.append(loss)

    if len(losses) < 3:
        raise ValueError("Measure at least three paths")
    # Ignore nanometre-scale grid variation within one nominal die row.
    fit, _, rank, _ = np.linalg.lstsq(design, losses, rcond=1e-7)
    if rank < 3:
        raise ValueError("Vary path length and bend count independently")
    return LossFit(*fit)


def main() -> None:
    """Print the fitted losses without modifying the measurement file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Measurement map with insertion_loss_db")
    args = parser.parse_args()
    try:
        fit = fit_loss(args.csv)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Propagation loss {fit.propagation_db_cm:.6g} dB/cm")
    print(f"Excess loss per 90° bend {fit.bend_db:.6g} dB")
    print(f"Common offset {fit.offset_db:.6g} dB")


if __name__ == "__main__":
    main()
