"""SAX models for the CORNERSTONE SOI 340 nm (si340) PDK.

Waveguide indices
=================
``neff`` and ``ng`` come from a vectorial mode solve of the 49th-call 340 nm
SOI stack (``samples/mode_solver.py``): 340 nm Si on a 2 um SiO2 BOX with a
1 um SiO2 top cladding; strip waveguides are fully etched and rib waveguides
are etched 140 nm (200 nm slab). Vertical sidewalls, tidy3d material library
Si and SiO2, local tidy3d mode solver through ``gplugins.tidy3d`` (grid
resolution 40, group index from a +-10 nm finite difference), cross-checked
against femwell:

==========  =====  ==========  ======  ======  ======
xs          width  wavelength  neff    ng      radius
==========  =====  ==========  ======  ======  ======
xs_sc340    0.45   1.55        2.661   4.281   10
xs_so340    0.40   1.31        2.821   4.283   10
xs_rc340    0.80   1.55        3.022   3.821   100
==========  =====  ==========  ======  ======  ======

The default propagation loss is 0 dB/cm (no foundry value is given).

Component data (49th-call standard components)
==============================================
* C-band strip grating (SOI340nm_1550nm_TE_STRIP_Grating_Coupler): 5-7 dB
  coupling loss, 1 dB bandwidth > 35 nm, centre 1550-1570 nm. Modelled as a
  Gaussian with 6 dB loss at 1.56 um; the 1 dB bandwidth lower bound is
  converted to a 3 dB (FWHM) bandwidth of 35 nm / 0.5764 = 61 nm.
* O-band strip grating (SOI340nm_1310nm_TE_STRIP_Grating_Coupler): no
  performance data; placeholder 6 dB loss and 35 nm FWHM at 1.31 um.
* MMIs: dimensions only, so the models use placeholder values
  (0.3 dB excess loss, 0.2 um FWHM) at the band centre.
* Rib-to-strip transition: lossless, with the mean rib and strip indices.

Rib MMIs and gratings use C-band strip estimates. Elliptical gratings reuse
rectangular grating data. Directional couplers use simulated supermodes and
the two drawn approaches. No foundry coupler measurements are available.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax.numpy as jnp
import sax
from numpy.typing import NDArray

from cspdk._models import (
    _ONE_DB_PER_FWHM,
    WaveguideSpec,
    _bend_s_length,
    _euler_length,
    _fem_coupler,
    _grating_model,
    _matches_dimension,
    _mmi1x2_model,
    _mmi2x2_model,
    _mmi_presets,
    _mmi_response,
    _sdict_models,
    _soi_rectangular_grating,
    _straight_model,
    _supported_response,
    _waveguide_spec,
)
from cspdk.si340 import cells
from cspdk.si340._coupler_data import TABLES
from cspdk.si340.tech import _ELLIPTICAL, _GRATING_SC, _GRATING_SO, TECH

nm = 1e-3

FloatArray = NDArray[jnp.floating]
Float = float | FloatArray

# Mode-solved waveguide parameters (see module docstring).
WAVEGUIDES: dict[str, dict[str, float]] = {
    "xs_sc340": {
        "wl0": 1.55,
        "neff": 2.661,
        "ng": 4.281,
        "radius": 10.0,
        "width": TECH.width_sc,
    },
    "xs_so340": {
        "wl0": 1.31,
        "neff": 2.821,
        "ng": 4.283,
        "radius": 10.0,
        "width": TECH.width_so,
    },
    "xs_rc340": {
        "wl0": 1.55,
        "neff": 3.022,
        "ng": 3.821,
        "radius": 100.0,
        "width": TECH.width_rc,
    },
}

GRATINGS: dict[str, dict[str, float]] = {
    "xs_sc340": {"wl0": 1.56, "loss": 6.0, "bandwidth": 35 * nm / _ONE_DB_PER_FWHM},
    "xs_so340": {"wl0": 1.31, "loss": 6.0, "bandwidth": 35 * nm},  # placeholder
    "xs_rc340": {"wl0": 1.56, "loss": 6.0, "bandwidth": 35 * nm / _ONE_DB_PER_FWHM},
}

# Placeholders: no numeric MMI data in the standard components document.
MMI_LOSS_DB = 0.3
MMI_FWHM = 0.2


def _lookup(table: dict, cross_section: str):
    try:
        return table[cross_section]
    except KeyError:
        raise ValueError(
            f"No model for cross_section={cross_section!r}; "
            f"expected one of {sorted(table)}."
        ) from None


################
# Straights
################


def straight(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss: float = 0.0,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_sc340",
) -> sax.SDict:
    """Returns the S-matrix of a straight waveguide.

    Args:
        wl: Wavelength of the simulation in um.
        length: Length of the waveguide in um.
        loss: Propagation loss in dB/cm.
        width: Waveguide width in um. Only the nominal profile is supported.
        cross_section: Cross section of the waveguide.
    """
    cross_section, _ = _waveguide_spec(cross_section)
    xs = _lookup(WAVEGUIDES, cross_section)
    response = _straight_model(
        wl=jnp.asarray(wl),
        length=length,
        loss_dB_cm=loss,
        wl0=xs["wl0"],
        neff=xs["neff"],
        ng=xs["ng"],
    )
    if width is None:
        return response
    return _supported_response(response, _matches_dimension(width, xs["width"]))


straight_sc = partial(straight, cross_section="xs_sc340")
straight_so = partial(straight, cross_section="xs_so340", wl=1.31)
straight_rc = partial(straight, cross_section="xs_rc340")


################
# Bends
################


def wire_corner(*, wl: Float = 1.55) -> sax.SDict:
    """Returns the S-matrix of a wire corner."""
    zero = jnp.zeros_like(jnp.asarray(wl))
    return sax.reciprocal({("e1", "e2"): zero})


def bend_circular(
    *,
    wl: Float = 1.55,
    radius: float | None = None,
    angle: float = 90.0,
    loss: float = 0.0,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_sc340",
) -> sax.SDict:
    """Returns the S-matrix of a circular bend (arc length radius * angle).

    Args:
        wl: Wavelength of the simulation in um.
        radius: Bend radius in um; defaults to the cross-section radius.
        angle: Bend angle in degrees.
        loss: Propagation loss in dB/cm.
        width: Waveguide width in um. Only the nominal profile is supported.
        cross_section: Cross section of the bend.
    """
    cross_section, radius = _waveguide_spec(cross_section, radius)
    radius = _lookup(WAVEGUIDES, cross_section)["radius"] if radius is None else radius
    length = radius * jnp.deg2rad(jnp.abs(angle))
    return straight(
        wl=wl, length=length, loss=loss, width=width, cross_section=cross_section
    )


bend_circular_sc = partial(bend_circular, cross_section="xs_sc340")
bend_circular_so = partial(bend_circular, cross_section="xs_so340", wl=1.31)
bend_circular_rc = partial(bend_circular, cross_section="xs_rc340")


def bend_euler(
    *,
    wl: Float = 1.55,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    loss: float = 0.0,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_sc340",
) -> sax.SDict:
    """Returns the S-matrix of an Euler bend from its path length.

    Args:
        wl: Wavelength of the simulation in um.
        radius: Effective bend radius in um; defaults to the cross-section radius.
        angle: Bend angle in degrees.
        p: Fraction of the bend that is an Euler curve.
        loss: Propagation loss in dB/cm.
        width: Waveguide width in um. Only the nominal profile is supported.
        cross_section: Cross section of the bend.
    """
    cross_section, radius = _waveguide_spec(cross_section, radius)
    radius = _lookup(WAVEGUIDES, cross_section)["radius"] if radius is None else radius
    length = _euler_length(radius, angle, p)
    return straight(
        wl=wl, length=length, loss=loss, width=width, cross_section=cross_section
    )


bend_euler_sc = partial(bend_euler, cross_section="xs_sc340")
bend_euler_so = partial(bend_euler, cross_section="xs_so340", wl=1.31)
bend_euler_rc = partial(bend_euler, cross_section="xs_rc340")


def bend_s(
    *,
    wl: Float = 1.55,
    size: tuple[float, float] = (20.0, 1.8),
    loss: float = 0.0,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_sc340",
) -> sax.SDict:
    """Returns the S-matrix of an S-bend from its Bezier path length.

    Args:
        wl: Wavelength of the simulation in um.
        size: Length and height of the S-bend in um.
        loss: Propagation loss in dB/cm.
        width: Waveguide width in um. Only the nominal profile is supported.
        cross_section: Cross section of the bend.
    """
    dx, dy = size
    return straight(
        wl=wl,
        length=_bend_s_length(dx, dy),
        loss=loss,
        width=width,
        cross_section=cross_section,
    )


################
# Transitions
################


def taper(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss: float = 0.0,
    cross_section: WaveguideSpec = "xs_sc340",
) -> sax.SDict:
    """Returns the S-matrix of a taper, using the cross-section index.

    Args:
        wl: Wavelength of the simulation in um.
        length: Length of the taper in um.
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the taper.
    """
    return straight(wl=wl, length=length, loss=loss, cross_section=cross_section)


taper_sc = partial(taper, cross_section="xs_sc340", length=10.0)
taper_so = partial(taper, cross_section="xs_so340", length=10.0, wl=1.31)
taper_rc = partial(taper, cross_section="xs_rc340", length=10.0)


def taper_rib_to_strip(
    *,
    wl: Float = 1.55,
    length: float = 200.0,
    loss: float = 0.0,
    width_rib: Float | None = None,
    width_strip: Float | None = None,
    width_slab: Float | None = None,
    cross_section_rib: WaveguideSpec = "xs_rc340",
    cross_section_strip: WaveguideSpec = "xs_sc340",
) -> sax.SDict:
    """Returns the S-matrix of the rib-to-strip transition.

    Lossless by default, with the mean of the rib and strip C-band indices.
    Other endpoint profiles return NaN.

    Args:
        wl: Wavelength of the simulation in um.
        length: Length of the transition in um.
        loss: Propagation loss in dB/cm.
        width_rib: Input rib width in um (nominally 0.8).
        width_strip: Output strip width in um (nominally 0.45).
        width_slab: Input slab width in um (nominally 10.8).
        cross_section_rib: Input C-band rib profile.
        cross_section_strip: Output C-band strip profile.
    """
    rib, strip = WAVEGUIDES["xs_rc340"], WAVEGUIDES["xs_sc340"]
    try:
        rib_name, _ = _waveguide_spec(cross_section_rib)
        strip_name, _ = _waveguide_spec(cross_section_strip)
        valid = rib_name == "xs_rc340" and strip_name == "xs_sc340"
    except ValueError:
        valid = False
    for width, nominal in (
        (width_rib, rib["width"]),
        (width_strip, strip["width"]),
        (width_slab, rib["width"] + 2 * TECH.width_slab),
    ):
        if width is not None:
            valid = valid & _matches_dimension(width, nominal)
    response = _straight_model(
        wl=jnp.asarray(wl),
        length=length,
        loss_dB_cm=loss,
        wl0=1.55,
        neff=(rib["neff"] + strip["neff"]) / 2,
        ng=(rib["ng"] + strip["ng"]) / 2,
    )
    return _supported_response(response, valid)


################
# MMIs
################

_MMI1X2 = _mmi_presets(cells.mmi1x2_sc, cells.mmi1x2_so, cells.mmi1x2_rc)
_MMI2X2 = _mmi_presets(cells.mmi2x2_sc, cells.mmi2x2_so, cells.mmi2x2_rc)


def mmi1x2(
    wl: Float = 1.55,
    loss_dB: Float = MMI_LOSS_DB,
    cross_section: str = "xs_sc340",
    *,
    wl0: Float | None = None,
    fwhm: Float = MMI_FWHM,
    width: float | None = None,
    width_taper: float | None = None,
    length_taper: float | None = None,
    length_mmi: float | None = None,
    width_mmi: float | None = None,
    gap_mmi: float | None = None,
) -> sax.SDict:
    """Estimate the nominal 1×2 MMI for this band. Custom dimensions return NaN."""
    profile = _lookup(WAVEGUIDES, cross_section)
    response = _mmi1x2_model(
        wl=jnp.asarray(wl),
        wl0=profile["wl0"] if wl0 is None else wl0,
        loss_dB=loss_dB,
        fwhm=fwhm,
    )
    return _mmi_response(response, _MMI1X2[cross_section], profile["width"], locals())


mmi1x2_sc = partial(mmi1x2, cross_section="xs_sc340")
mmi1x2_so = partial(mmi1x2, cross_section="xs_so340", wl=1.31)
mmi1x2_rc = partial(mmi1x2, cross_section="xs_rc340")


def mmi2x2(
    wl: Float = 1.55,
    loss_dB: Float = MMI_LOSS_DB,
    cross_section: str = "xs_sc340",
    *,
    wl0: Float | None = None,
    fwhm: Float = MMI_FWHM,
    shift: Float = 0.0,
    loss_dB_cross: Float | None = None,
    loss_dB_thru: Float | None = None,
    splitting_ratio_cross: Float = 0.5,
    splitting_ratio_thru: Float = 0.5,
    width: float | None = None,
    width_taper: float | None = None,
    length_taper: float | None = None,
    length_mmi: float | None = None,
    width_mmi: float | None = None,
    gap_mmi: float | None = None,
) -> sax.SDict:
    """Estimate the nominal 2×2 MMI for this band. Custom dimensions return NaN."""
    profile = _lookup(WAVEGUIDES, cross_section)
    response = _mmi2x2_model(
        wl=jnp.asarray(wl),
        wl0=profile["wl0"] if wl0 is None else wl0,
        loss_dB=loss_dB,
        fwhm=fwhm,
        shift=shift,
        loss_dB_cross=loss_dB_cross,
        loss_dB_thru=loss_dB_thru,
        splitting_ratio_cross=splitting_ratio_cross,
        splitting_ratio_thru=splitting_ratio_thru,
    )
    return _mmi_response(response, _MMI2X2[cross_section], profile["width"], locals())


mmi2x2_sc = partial(mmi2x2, cross_section="xs_sc340")
mmi2x2_so = partial(mmi2x2, cross_section="xs_so340", wl=1.31)
mmi2x2_rc = partial(mmi2x2, cross_section="xs_rc340")


##############################
# Evanescent couplers
##############################

_coupler = _fem_coupler(straight, TABLES)


def coupler(
    wl: Float = 1.55,
    loss_dB: Float = MMI_LOSS_DB,
    cross_section: WaveguideSpec = "xs_sc340",
    *,
    gap: Float = 0.236,
    length: Float = 20.0,
    dx: float | None = None,
    dy: float = 4.0,
) -> sax.SDict:
    """Estimate TE coupling and phase from the simulated even and odd modes.

    Supports 200–400 nm gaps, 1500–1600 nm for both C-band profiles and
    1260–1360 nm for the O-band strip. Other wavelengths return NaN.

    Args:
        wl: Wavelength in µm.
        loss_dB: Assumed excess loss in dB, common to both paths.
        cross_section: Waveguide band and profile.
        gap: Edge separation in µm.
        length: Parallel coupling length in µm.
        dx: S-bend span in µm. Only 15 for strip and 30 for rib are supported.
        dy: Port pitch in µm. Only 4 is supported.
    """
    return _coupler(**locals())


coupler_sc = partial(coupler, loss_dB=MMI_LOSS_DB, cross_section="xs_sc340", dx=15.0)


def coupler_so(
    wl: Float = 1.31,
    *,
    loss_dB: Float = 0.3,
    cross_section: WaveguideSpec = "xs_so340",
    gap: Float = 0.236,
    length: Float = 20.0,
    dx: float | None = 15.0,
    dy: float = 4.0,
) -> sax.SDict:
    """O-band directional coupler. Accept a positional wavelength sweep."""
    return _coupler(**locals())


coupler_rc = partial(coupler, loss_dB=MMI_LOSS_DB, cross_section="xs_rc340", dx=30.0)


##############################
# Grating couplers
##############################

grating_coupler_rectangular = _soi_rectangular_grating(
    "xs_sc340",
    {"xs_sc340": _GRATING_SC, "xs_rc340": _GRATING_SC, "xs_so340": _GRATING_SO},
    GRATINGS,
)
grating_coupler_rectangular_sc = partial(
    grating_coupler_rectangular, cross_section="xs_sc340"
)
grating_coupler_rectangular_so = partial(
    grating_coupler_rectangular, wl=1.31, cross_section="xs_so340"
)
grating_coupler_rectangular_rc = partial(
    grating_coupler_rectangular, cross_section="xs_rc340"
)


def grating_coupler_elliptical(
    wl: Float = 1.55,
    cross_section: WaveguideSpec = "xs_sc340",
    *,
    wavelength: float | None = None,
    grating_line_width: float = 0.35,
    trenches_extra_angle: float | None = None,
    wl0: float | None = None,
    loss: float | None = None,
    bandwidth: float | None = None,
    reflection: float = 0.0,
    reflection_fiber: float = 0.0,
) -> sax.SDict:
    """Use the rectangular grating estimate only on the nominal elliptical mask."""
    name, _ = _waveguide_spec(cross_section)
    fit = _lookup(GRATINGS, name)
    mask = _ELLIPTICAL[name]
    valid = (
        (wavelength is None or wavelength == mask["wavelength"])
        & (grating_line_width == 0.35)
        & (
            trenches_extra_angle is None
            or trenches_extra_angle == mask["trenches_extra_angle"]
        )
    )
    response = _grating_model(
        wl=jnp.asarray(wl),
        wl0=fit["wl0"] if wl0 is None else wl0,
        loss=fit["loss"] if loss is None else loss,
        bandwidth=fit["bandwidth"] if bandwidth is None else bandwidth,
        reflection=reflection,
        reflection_fiber=reflection_fiber,
    )
    return _supported_response(response, valid)


grating_coupler_elliptical_sc = partial(
    grating_coupler_elliptical, cross_section="xs_sc340"
)
grating_coupler_elliptical_so = partial(
    grating_coupler_elliptical, wl=1.31, cross_section="xs_so340"
)
grating_coupler_elliptical_rc = partial(
    grating_coupler_elliptical, cross_section="xs_rc340"
)


################
# Models Dict
################


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Returns a dictionary of all models in this module."""
    return _sdict_models(globals())


if __name__ == "__main__":
    print(list(get_models()))
