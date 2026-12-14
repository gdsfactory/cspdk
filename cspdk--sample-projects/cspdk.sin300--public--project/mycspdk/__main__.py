"""Export the SiN300 heater die and optional O-band WDM structures."""

import argparse
import csv
from pathlib import Path

import gdsfactory as gf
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


def _write_layout(chip: gf.Component, destination: Path) -> None:
    """Write the GDS and a port map in µm relative to the layout origin."""
    layout = chip.write_gds(destination)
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


def main(
    output: Path = Path("build"),
    *,
    spectra: bool = False,
    demux: bool = False,
    wdm_die: bool = False,
) -> None:
    """Write the selected layouts, port maps and spectra."""
    PDK.activate()
    output.mkdir(parents=True, exist_ok=True)
    _write_layout(heater_die(), output / "heater_die.gds")
    if wdm_die:
        from mycspdk.samples.demux import HAS_MMI_MODEL
        from mycspdk.samples.wdm_die import wdm_die as build_die
        from mycspdk.samples.wdm_die import write_wdm_channels

        die = build_die()
        _write_layout(die, output / "wdm_die.gds")
        if HAS_MMI_MODEL:
            channels = output / "wdm_channels.csv"
            write_wdm_channels(die, channels)
            print(channels)
        else:
            print("Use the CSPDK checkout to also generate wdm_channels.csv.")
    if demux:
        from mycspdk.samples.demux import demux as build_demux
        from mycspdk.samples.demux import write_demux_spectrum

        device = build_demux()
        _write_layout(device, output / "demux.gds")
        write_demux_spectrum(device, output)
        print(f"{output / 'demux_spectra.csv'} and {output / 'demux.png'}")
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
    parser.add_argument(
        "--demux",
        action="store_true",
        help="Also export the 1×4 O-band demultiplexer and its simulated spectra.",
    )
    parser.add_argument(
        "--wdm-die",
        action="store_true",
        help="Also export the 55-site WDM die, fibre map and modelled channels.",
    )
    args = parser.parse_args()
    main(args.output, spectra=args.spectra, demux=args.demux, wdm_die=args.wdm_die)
