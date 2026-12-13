"""MZI between grating couplers on Cornerstone SiN 200 nm (visible).

The band follows the cross-section: xs_n780 (780 nm) or xs_n638 (638 nm) or xs_n520 (520 nm).
"""

from __future__ import annotations

import gdsfactory as gf
import jax
import jax.numpy as jnp
import sax
from cspdk.sin200 import PDK

# cross-section -> (cell-name suffix, band centre wavelength in um)
_BANDS = {
    "xs_n780": ("n780", 0.78),
    "xs_n638": ("n638", 0.638),
    "xs_n520": ("n520", 0.52),
}


@gf.cell
def mzi_with_gratings(
    delta_length: float | None = None,
    cross_section: str = "xs_n780",
    grating_pitch: float = 127.0,
) -> gf.Component:
    """MZI with one input and two output grating couplers.

    Args:
        delta_length: arm length difference in um. Defaults to 30 at 520 nm and 100 elsewhere.
        cross_section: xs_n780 or xs_n638 or xs_n520.
        grating_pitch: spacing between the output grating couplers in um.
    """
    band = _BANDS[cross_section][0]
    # MPW #4 limits straight runs of the 270 nm core to 20 um. Each
    # long-arm vertical is 2 um plus half the imbalance.
    if delta_length is None:
        delta_length = 30.0 if band == "n520" else 100.0
    if band == "n520" and delta_length > 36:
        raise ValueError("At 520 nm, delta_length must not exceed 36 um")
    c = gf.Component()
    mzi = c.add_ref(
        gf.get_component(f"mzi_{band}", delta_length=delta_length), name="mzi"
    )
    gc = gf.get_component(f"grating_coupler_rectangular_{band}")

    if grating_pitch <= gc.dysize:
        raise ValueError("grating_pitch must leave space between the output gratings")

    lead_length = 10 if band == "n520" else 100
    lead = c << gf.get_component(
        "straight", length=lead_length, cross_section=cross_section
    )
    lead.connect("o2", mzi.ports["o1"])
    gc_in = c << gc
    gc_in.connect("o1", lead.ports["o1"])
    c.add_port("in", port=gc_in.ports["o2"])

    # Match the schematic. The lower arm is o3 and feeds out1.
    span = grating_pitch + 2 * gf.get_cross_section(cross_section).radius
    for port, name, y in (
        ("o3", "out1", -grating_pitch / 2),
        ("o2", "out2", grating_pitch / 2),
    ):
        start = mzi.ports[port]
        bend = c << gf.get_component(
            "bend_s",
            size=(span, y - start.dy),
            cross_section=cross_section,
            allow_min_radius_violation=False,
        )
        bend.connect("o1", start)
        gc_out = c << gc
        gc_out.connect("o1", bend.ports["o2"])
        c.add_port(name, port=gc_out.ports["o2"])
    return c


def mzi_spectrum(
    delta_length: float | None = None,
    cross_section: str = "xs_n780",
    span: float = 0.02,
    points: int = 501,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Return wavelengths and the transmission to each output grating coupler.

    Args:
        delta_length: arm length difference in um. Defaults to 30 at 520 nm and 100 elsewhere.
        cross_section: the band's cross-section, as for mzi_with_gratings.
        span: wavelength span around the band centre in um.
        points: number of wavelength points.
    """
    PDK.activate()
    component = mzi_with_gratings(
        delta_length=delta_length, cross_section=cross_section
    )
    circuit, _ = sax.circuit(component.get_netlist(recursive=True), models=PDK.models)
    wl0 = _BANDS[cross_section][1]
    wl = jnp.linspace(wl0 - span / 2, wl0 + span / 2, points)
    # Keep the SAX circuit alive until the asynchronous solve finishes.
    s = jax.block_until_ready(circuit(wl=wl))
    return wl, {out: jnp.abs(s["in", out]) ** 2 for out in ("out1", "out2")}


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    PDK.activate()
    mzi_with_gratings().show()
    for xs in _BANDS:
        wl, t = mzi_spectrum(cross_section=xs)
        for out, power in t.items():
            plt.plot(wl * 1e3, 10 * jnp.log10(power), label=f"{xs} {out}")
    plt.xlabel("Wavelength [nm]")
    plt.ylabel("Transmission [dB]")
    plt.legend()
    plt.show()
