"""Check the workshop layout and export the ring's simulated transmission."""

import argparse
from pathlib import Path

import numpy as np
from cspdk.si220_ebeam_event import PDK, TECH, check, exposure_region

from mycspdk.samples.ring_die import ring_die, ring_transmission


def main(output: Path = Path("build")) -> None:
    """Check the merged exposure with the installed PDK before exporting the design."""
    if TECH.trench_width != 3.0 or TECH.max_exposure_area != 1_500_000:
        raise RuntimeError(
            "The December dry run requires 3 µm bias and a 1.5 mm² exposure limit. "
            "Run 'uv run --project ../.. python -m mycspdk' in the repository sample."
        )
    PDK.activate()
    chip = ring_die()
    exposure = exposure_region(chip)
    area = exposure.area() * chip.kcl.dbu**2 / 1e6
    print(TECH.design_rules)
    print(
        f"Bias {TECH.trench_width:g} µm, merged exposure "
        f"{area:.4f} mm² of {TECH.max_exposure_area / 1e6:g} mm²"
    )
    violations = check(chip, exposure)
    if violations:
        raise RuntimeError("\n".join(map(str, violations)))

    output.mkdir(parents=True, exist_ok=True)
    layout = chip.write_gds(output / "ring_die.gds", with_metadata=False)
    wl, power = ring_transmission()
    spectrum = output / "ring_transmission.csv"
    np.savetxt(
        spectrum,
        np.column_stack((wl * 1000, power)),
        header="wavelength_nm,through_power",
        comments="",
        delimiter=",",
        fmt=("%.6f", "%.9g"),
    )
    print(f"Wrote {layout} and {spectrum}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    main(parser.parse_args().output)
