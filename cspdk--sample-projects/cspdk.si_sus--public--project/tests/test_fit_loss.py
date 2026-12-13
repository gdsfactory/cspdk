"""Check joint propagation and bend-loss extraction on the exported map."""

import csv
from pathlib import Path

import pytest

from mycspdk.__main__ import main
from mycspdk.fit_loss import fit_loss


def test_fit_exported_lengths(tmp_path: Path) -> None:
    """Synthetic coefficients exercise the units and common offset on all 12 paths."""
    main(tmp_path)
    exported = tmp_path / "loss_die.csv"
    with pytest.raises(ValueError, match="insertion_loss_db"):
        fit_loss(exported)
    with exported.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        length_cm = float(row["length_um"]) / 10_000
        row["insertion_loss_db"] = 8 + 4.2 * length_cm + 0.07 * int(row["bends_90"])
    path = tmp_path / "measured.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fit = fit_loss(path)
    assert fit.propagation_db_cm == pytest.approx(4.2, abs=1e-10)
    assert fit.bend_db == pytest.approx(0.07, abs=1e-10)
    assert fit.offset_db == pytest.approx(8, abs=1e-10)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("3000,2,8\n5000,2,9", "at least three"),
        ("3000,2,8\n5000,6,9\n7000,10,10", "independently"),
        ("3000,2,8\n3000,6,9\n2999.998,10,10", "independently"),
        ("3000,2,", "numeric"),
        ("3000,2,nan", "finite"),
        ("3000,2,-8", "positive"),
        ("0,2,8", "positive"),
        ("3000,2.5,8", "integer"),
    ],
)
def test_invalid_measurements(tmp_path: Path, rows: str, message: str) -> None:
    """Reject incomplete values and experiments that cannot separate the losses."""
    path = tmp_path / "measured.csv"
    path.write_text(f"length_um,bends_90,insertion_loss_db\n{rows}\n")
    with pytest.raises(ValueError, match=message):
        fit_loss(path)
