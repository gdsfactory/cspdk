"""Write the Ge-on-Si measurement layouts and run SAX without a viewer."""

import argparse
import csv
from math import log10
from pathlib import Path

from cspdk.ge_on_si import PDK
from kfactory import save_layout_options

from mycspdk.samples import (
    coupler_die,
    edge_coupler_die,
    edge_mzi,
    waveguide_loop,
    ysplitter_die,
)


def main(output: Path = Path("build"), *, spectrometer: bool = False) -> None:
    """Export the layouts supported by this PDK and report model predictions."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    # Bound the Euler bend records for GDS readers with signed 16-bit lengths.
    options = save_layout_options()
    options.gds2_max_vertex_count = 4000
    loop = waveguide_loop.waveguide_loop()
    print(loop.write_gds(output / "waveguide_loop.gds", save_options=options))
    facets = edge_coupler_die.edge_coupler_die()
    print(facets.write_gds(output / "edge_coupler_die.gds"))
    if "edge_coupler" in PDK.models:
        path = output / "edge_coupler.csv"
        edge_coupler_die.write_measurements(facets, path)
        print(f"{path} — simulated facet pair powers relative to the bare rib")

    # Only the straight length changes. The two bends cancel in the ratio.
    short, long = 1000, 4000
    powers = [
        float(waveguide_loop.loop_transmission(length, span=0, points=1)[1][0])
        for length in (short, long)
    ]
    loss = 10 * log10(powers[0] / powers[1]) / ((long - short) / 10_000)
    print(f"SAX loop cut-back at 3.8 µm: {loss:.2f} dB/cm (assumed rib loss)")

    if ysplitter_die.AVAILABLE:
        _export_splitters(output)
        mzi = edge_mzi.edge_mzi()
        print(mzi.write_gds(output / "edge_mzi.gds"))
        edge_mzi.write_spectrum(mzi, output / "edge_mzi.csv")
    else:
        print(ysplitter_die.UNAVAILABLE)

    if spectrometer:
        if ysplitter_die.AVAILABLE:
            from mycspdk.samples.spectrometer import write_spectrometer

            write_spectrometer(output)
        else:
            print(
                "Skipping the spectrometer. It needs the Ge-on-Si splitter and facet models."
            )

    if coupler_die.AVAILABLE:
        chip = coupler_die.coupler_die()
        print(chip.write_gds(output / "coupler_die.gds"))
        path = output / "coupler.csv"
        coupler_die.write_measurements(chip, path)
        print(f"{path} — directional coupler power fractions at 3.8 µm")
        path = output / "coupler_spectra.csv"
        coupler_die.write_spectra(path)
        print(f"{path} — directional coupler sweep from 3.7 to 3.9 µm")
    else:
        print(
            "Skipping the coupler sweep. It needs the experimental Ge-on-Si coupler model."
        )


def _export_splitters(output: Path) -> None:
    """Write the splitter measurement map in the same order as the fibre rows."""
    chip = ysplitter_die.ysplitter_die()
    print(chip.write_gds(output / "ysplitter_die.gds"))
    ratios = ysplitter_die.normalized_powers()
    path = output / "ysplitter.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "row",
                "flare_um",
                "gap_nm",
                "west_y_um",
                "output",
                "east_y_um",
                "simulated_power_over_ref",
            )
        )
        writer.writerow(
            (0, "", "", chip.ports["west_0"].dy, "east_0", chip.ports["east_0"].dy, 1)
        )
        for row, (length, gap) in enumerate(ysplitter_die.SWEEP, start=1):
            for side, power in zip(("upper", "lower"), ratios[row], strict=True):
                name = f"east_{row}_{side}"
                writer.writerow(
                    (
                        row,
                        length,
                        round(gap * 1000),
                        chip.ports[f"west_{row}"].dy,
                        name,
                        chip.ports[name].dy,
                        f"{power:.6f}",
                    )
                )
    print(f"{path} — simulated TE powers relative to row 0 at 3.8 µm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build"),
        help="Directory for exported files (default: %(default)s).",
    )
    parser.add_argument(
        "--spectrometer",
        action="store_true",
        help="Also export the 18-row Fourier transform spectrometer and synthetic reconstruction.",
    )
    args = parser.parse_args()
    main(args.output, spectrometer=args.spectrometer)
