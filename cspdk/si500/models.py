"""SAX models for the CORNERSTONE SOI 500 nm (si500) PDK.

Waveguide indices
=================
``neff`` and ``ng`` come from a vectorial mode solve of the 42nd-call
500 nm SOI stack (``samples/mode_solver_r500.py``): 500 nm Si rib etched
300 nm (200 nm slab), 3 um SiO2 BOX and 2 um SiO2 top cladding, vertical
sidewalls, tidy3d material library Si and SiO2, solved with the local tidy3d
mode solver through ``gplugins.tidy3d`` (grid resolution 40, group index from
a +-10 nm finite difference) and cross-checked against femwell to within
0.01 in ``neff``:

==========  =====  ==========  ======  ======
xs          width  wavelength  neff    ng
==========  =====  ==========  ======  ======
xs_rc500    0.45   1.55        2.990   3.881
xs_ro500    0.40   1.31        3.099   3.933
==========  =====  ==========  ======  ======

The propagation loss defaults to 0 dB/cm. The 42nd-call guidelines give
a < 4 dB/cm qualification target for strips. Rib loss is unspecified.

Component data (42nd-call standard components)
==============================================
* Grating coupler (SOI500nm_1550nm_TE_RIB_Grating_Coupler): 5-6 dB coupling
  loss, 1 dB bandwidth > 30 nm, centre wavelength 1550-1570 nm. Modelled as a
  Gaussian with 5.5 dB loss at 1.56 um; the 1 dB bandwidth lower bound is
  converted to a 3 dB (FWHM) bandwidth of 30 nm / 0.5764 = 52 nm.
* MMIs: path losses come from the cutback slopes on pp. 7–8. The bandwidth
  (0.2 um FWHM) and relative phases are SAX assumptions. Page 7 names the
  500 nm GDS cell and gives a 300 nm rib etch but lists a 220 nm platform.
* Directional coupler: adiabatic estimate from simulated supermode indices
  for the nominal rib profiles. The elliptical grating reuses the rectangular fit.

O-band (``xs_ro500``)
=====================
The 500 nm platform is 1550 nm only: there is no O-band foundry data, and
whether the platform supports the O-band is an open question for
Cornerstone. The waveguide models (straight, bends, taper) use the
mode-solved ``xs_ro500`` indices above. The directional coupler uses
simulated supermodes with an assumed 0.3 dB loss. The MMI placeholders
assume 0.3 dB excess loss and 0.2 um FWHM. Gratings assume 5.5 dB loss and 52 nm FWHM.
These values have no O-band foundry basis.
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
    _sdict_models,
    _soi_rectangular_grating,
    _straight_model,
    _supported_response,
    _waveguide_spec,
)
from cspdk.si500._coupler_data import TABLES
from cspdk.si500.tech import _ELLIPTICAL, TECH

nm = 1e-3

FloatArray = NDArray[jnp.floating]
Float = float | FloatArray

# Mode-solved waveguide parameters (see module docstring).
WAVEGUIDES: dict[str, dict[str, float]] = {
    "xs_rc500": {
        "wl0": 1.55,
        "neff": 2.990,
        "ng": 3.881,
        "radius": 25.0,
        "width": TECH.width_rc,
    },
    "xs_ro500": {
        "wl0": 1.31,
        "neff": 3.099,
        "ng": 3.933,
        "radius": 25.0,
        "width": TECH.width_ro,
    },
}

GRATING_WL0 = 1.56
GRATING_LOSS_DB = 5.5
GRATING_BANDWIDTH = 30 * nm / _ONE_DB_PER_FWHM

# Fallback loss for the O-band MMIs and the directional coupler estimate.
MMI_LOSS_DB = 0.3
MMI_FWHM = 0.2

# Centre wavelengths of the MMI, coupler and grating models per cross-section.
# The xs_ro500 entries are O-band placeholders (see module docstring).
MMI_WL0: dict[str, float] = {"xs_rc500": 1.55, "xs_ro500": 1.31}
GRATING_WL0S: dict[str, float] = {"xs_rc500": GRATING_WL0, "xs_ro500": 1.31}


def _lookup(table: dict, cross_section: str):
    try:
        return table[cross_section]
    except KeyError:
        raise ValueError(
            f"No model for cross_section={cross_section!r}; "
            f"expected one of {sorted(table)}."
        ) from None


def _waveguide(cross_section: str) -> dict[str, float]:
    return _lookup(WAVEGUIDES, cross_section)


################
# Straights
################


def straight(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss: float = 0.0,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_rc500",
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
    xs = _waveguide(cross_section)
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


straight_rc = partial(straight, cross_section="xs_rc500")
straight_ro = partial(straight, cross_section="xs_ro500", wl=1.31)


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
    cross_section: WaveguideSpec = "xs_rc500",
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
    radius = _waveguide(cross_section)["radius"] if radius is None else radius
    length = radius * jnp.deg2rad(jnp.abs(angle))
    return straight(
        wl=wl, length=length, loss=loss, width=width, cross_section=cross_section
    )


bend_circular_rc = partial(bend_circular, cross_section="xs_rc500")
bend_circular_ro = partial(bend_circular, cross_section="xs_ro500", wl=1.31)


def bend_euler(
    *,
    wl: Float = 1.55,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    loss: float = 0.0,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_rc500",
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
    radius = _waveguide(cross_section)["radius"] if radius is None else radius
    length = _euler_length(radius, angle, p)
    return straight(
        wl=wl, length=length, loss=loss, width=width, cross_section=cross_section
    )


bend_euler_rc = partial(bend_euler, cross_section="xs_rc500")
bend_euler_ro = partial(bend_euler, cross_section="xs_ro500", wl=1.31)


def bend_s(
    *,
    wl: Float = 1.55,
    size: tuple[float, float] = (20.0, 1.8),
    loss: float = 0.0,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_rc500",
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
    cross_section: WaveguideSpec = "xs_rc500",
) -> sax.SDict:
    """Returns the S-matrix of a taper, using the cross-section index.

    Args:
        wl: Wavelength of the simulation in um.
        length: Length of the taper in um.
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the taper.
    """
    return straight(wl=wl, length=length, loss=loss, cross_section=cross_section)


taper_rc = partial(taper, cross_section="xs_rc500", length=10.0)
taper_ro = partial(taper, cross_section="xs_ro500", length=10.0, wl=1.31)


################
# MMIs
################

# 42nd call pp. 7–8, insertion loss in dB per device from the cutback slopes.
# Port order follows the drawn layout. The upper right port is o2 or o3.
_MMI1X2_DB = (2.9723, 3.424)
_MMI2X2_DB = {
    ("o1", "o3"): 3.2954,
    ("o1", "o4"): 3.072,
    ("o2", "o3"): 2.8489,
    ("o2", "o4"): 3.383,
}


def _mmi_access(width, width_mmi, length_taper, width_taper, cross_section):
    """The two foundry MMIs have identical body, taper and rib widths."""
    nominal = TECH.width_rc if cross_section == "xs_rc500" else TECH.width_ro
    return (
        (width is None or _matches_dimension(width, nominal))
        & (width_mmi == TECH.mmi_width)
        & (length_taper == TECH.mmi_taper_length)
        & (width_taper == TECH.mmi_taper_width)
    )


def mmi1x2(
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    cross_section: str = "xs_rc500",
    *,
    wl0: Float | None = None,
    fwhm: Float = MMI_FWHM,
    width: float | None = None,
    width_taper: float = TECH.mmi_taper_width,
    length_taper: float = TECH.mmi_taper_length,
    length_mmi: float = TECH.mmi1x2_length,
    width_mmi: float = TECH.mmi_width,
    gap_mmi: float = TECH.mmi1x2_gap,
) -> sax.SDict:
    """Nominal 1×2 MMI with C-band cutback losses or an O-band estimate.

    A numeric ``loss_dB`` selects an equal split with that excess loss.
    Wavelengths and dimensions are in µm. Custom geometries return NaN.
    """
    centre = _lookup(MMI_WL0, cross_section)
    response = _mmi1x2_model(
        wl=jnp.asarray(wl),
        wl0=centre if wl0 is None else wl0,
        fwhm=fwhm,
        loss_dB=loss_dB,
        cutback=_MMI1X2_DB if cross_section == "xs_rc500" else None,
    )
    valid = (
        (length_mmi == TECH.mmi1x2_length)
        & (gap_mmi == TECH.mmi1x2_gap)
        & _mmi_access(width, width_mmi, length_taper, width_taper, cross_section)
    )
    return _supported_response(response, valid)


mmi1x2_rc = partial(mmi1x2, wl0=1.55)


def mmi2x2(
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    cross_section: str = "xs_rc500",
    *,
    wl0: Float | None = None,
    fwhm: Float = MMI_FWHM,
    shift: Float = 0.0,
    loss_dB_cross: Float | None = None,
    loss_dB_thru: Float | None = None,
    splitting_ratio_cross: Float = 0.5,
    splitting_ratio_thru: Float = 0.5,
    width: float | None = None,
    width_taper: float = TECH.mmi_taper_width,
    length_taper: float = TECH.mmi_taper_length,
    length_mmi: float = TECH.mmi2x2_length,
    width_mmi: float = TECH.mmi_width,
    gap_mmi: float = TECH.mmi2x2_gap,
) -> sax.SDict:
    """Nominal 2×2 MMI with path-specific C-band cutbacks and SAX quadrature.

    Explicit excess losses replace the cutback values. The O-band model
    assumes 0.3 dB excess loss. Wavelengths and dimensions are in µm.
    Custom geometries return NaN.
    """
    centre = _lookup(MMI_WL0, cross_section)
    response = _mmi2x2_model(
        wl=jnp.asarray(wl),
        wl0=centre if wl0 is None else wl0,
        fwhm=fwhm,
        loss_dB=loss_dB,
        shift=shift,
        loss_dB_cross=loss_dB_cross,
        loss_dB_thru=loss_dB_thru,
        splitting_ratio_cross=splitting_ratio_cross,
        splitting_ratio_thru=splitting_ratio_thru,
        cutback=_MMI2X2_DB if cross_section == "xs_rc500" else None,
    )
    valid = (
        (length_mmi == TECH.mmi2x2_length)
        & (gap_mmi == TECH.mmi2x2_gap)
        & _mmi_access(width, width_mmi, length_taper, width_taper, cross_section)
    )
    return _supported_response(response, valid)


mmi2x2_rc = partial(mmi2x2, wl0=1.55)


##############################
# Evanescent couplers
##############################

_coupler = _fem_coupler(straight, TABLES)


def coupler(
    wl: Float = 1.55,
    loss_dB: Float = MMI_LOSS_DB,
    cross_section: WaveguideSpec = "xs_rc500",
    *,
    gap: Float = TECH.coupler_gap,
    length: Float = 20.0,
    dx: float = 15.0,
    dy: float = 4.0,
) -> sax.SDict:
    """Estimate the TE split and phase including both curved approaches.

    The C-band model uses simulated supermodes for 200–400 nm gaps at
    1500–1600 nm. The experimental O-band simulation covers
    236–400 nm gaps at 1260–1360 nm.

    Args:
        wl: Wavelength in µm.
        loss_dB: Assumed excess loss in dB, common to both paths.
        cross_section: Waveguide band.
        gap: Edge separation in µm.
        length: Parallel coupling length in µm.
        dx: Horizontal span of each S-bend in µm. Only 15 is supported.
        dy: Port pitch in µm. Only 4 is supported.
    """
    return _coupler(**locals())


# The former splitter alias took wl0 second. Require keyword loss to avoid
# interpreting a positional centre wavelength as attenuation.
coupler_rc = partial(coupler, loss_dB=MMI_LOSS_DB, cross_section="xs_rc500")


##############################
# Grating couplers
##############################

# The experimental 400 nm feed reuses the C-band mask, including its fibre label.
_GRATING_RC = dict(
    period=0.53, fill_factor=0.5283, grating_offset=7.116, wavelength=1.55
)
grating_coupler_rectangular = _soi_rectangular_grating(
    "xs_rc500",
    {"xs_rc500": _GRATING_RC, "xs_ro500": _GRATING_RC},
    {
        name: dict(wl0=wl0, loss=GRATING_LOSS_DB, bandwidth=GRATING_BANDWIDTH)
        for name, wl0 in GRATING_WL0S.items()
    },
)
grating_coupler_rectangular_rc = partial(
    grating_coupler_rectangular, cross_section="xs_rc500"
)


def grating_coupler_elliptical(
    wl: Float = 1.55,
    cross_section: WaveguideSpec = "xs_rc500",
    *,
    wavelength: float | None = None,
    grating_line_width: float = 0.35,
    wl0: float | None = None,
    loss: float = GRATING_LOSS_DB,
    bandwidth: float = GRATING_BANDWIDTH,
    reflection: float = 0.0,
    reflection_fiber: float = 0.0,
) -> sax.SDict:
    """Rectangular grating proxy for the nominal ridge. O-band is a placeholder."""
    name, _ = _waveguide_spec(cross_section)
    centre = _lookup(GRATING_WL0S, name)
    valid = (grating_line_width == 0.35) & (
        wavelength is None or wavelength == _ELLIPTICAL[name]["wavelength"]
    )
    response = _grating_model(
        wl=jnp.asarray(wl),
        wl0=centre if wl0 is None else wl0,
        loss=loss,
        bandwidth=bandwidth,
        reflection=reflection,
        reflection_fiber=reflection_fiber,
    )
    return _supported_response(response, valid)


grating_coupler_elliptical_rc = partial(
    grating_coupler_elliptical, cross_section="xs_rc500"
)


################
# Models Dict
################


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Returns a dictionary of all models in this module."""
    return _sdict_models(globals())


if __name__ == "__main__":
    print(list(get_models()))
