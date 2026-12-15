"""Grating coupler data of the Run-50 standard components.

Measured performance of the rib gratings (components PDF p6 and p37); the strip
gratings share their grating section, so they use the same data:

* C-band (``SOI220_cband_TE_*_GC``): 5.5-6.5 dB coupling loss, 1 dB bandwidth
  > 35 nm, centre 1550-1580 nm.
* O-band (``SOI220_oband_TE_*_GC``): 5-6 dB coupling loss, 1 dB bandwidth > 30 nm,
  centre 1300-1330 nm.

Each is modelled as a Gaussian at the middle of the loss and centre ranges.
``sax.models.grating_coupler`` takes the 3 dB (full width at half maximum) power
bandwidth, so the 1 dB lower bound is converted: the 1 dB full width of a Gaussian
is 0.5764 times its FWHM, giving 35 / 0.5764 = 60.7 nm (C) and 30 / 0.5764 = 52.0 nm
(O). The elliptical grating is not a foundry component and reuses these data.
"""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
import sax

from cspdk._models import _ONE_DB_PER_FWHM, _grating_model, _supported_response
from cspdk.si220.tech import GRATING_TEMPLATES

nm = 1e-3

GRATINGS: dict[str, dict[str, float]] = {
    "cband": {"wl0": 1.565, "loss": 6.0, "bandwidth": 35 * nm / _ONE_DB_PER_FWHM},
    "oband": {"wl0": 1.315, "loss": 5.5, "bandwidth": 30 * nm / _ONE_DB_PER_FWHM},
}


def _rectangular(*, wl, band, cross_section, **geometry) -> sax.SDict:
    """Only use the measured fit for the layout that it represents."""
    template = GRATING_TEMPLATES[band, cross_section]
    valid = True
    # The dispatcher omits None, which selects the band-specific layout default.
    for key, value in geometry.items():
        if key == "slab_taper_start" and cross_section == "strip":
            continue
        valid = valid & (jnp.asarray(value) == getattr(template, key))
    response = _grating_model(wl=wl, **GRATINGS[band])
    return _supported_response(response, valid)


def _elliptical(*, wl, band, wavelength=1.55, grating_line_width=0.35) -> sax.SDict:
    """The nominal ellipse uses the rectangular grating as a proxy."""
    valid = (jnp.asarray(wavelength) == 1.55) & (
        jnp.asarray(grating_line_width) == 0.35
    )
    response = _grating_model(wl=wl, **GRATINGS[band])
    return _supported_response(response, valid)


def get_models(band: str):
    """Return the grating models for one band."""
    wl = 1.55 if band == "cband" else 1.31
    rectangular = partial(_rectangular, band=band, wl=wl, cross_section="strip")
    return {
        "grating_coupler_rectangular": rectangular,
        "grating_coupler_rectangular_strip": rectangular,
        "grating_coupler_rectangular_rib": partial(rectangular, cross_section="rib"),
        "grating_coupler_elliptical": partial(_elliptical, band=band, wl=wl),
    }
