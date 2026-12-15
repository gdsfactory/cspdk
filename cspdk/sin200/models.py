"""SAX models for S-parameter circuit simulations of the SiN200 visible PDK.

Each model dispatches on ``cross_section`` (``xs_n780``, ``xs_n638`` or
``xs_n520``), which is how layout netlists reference the band: the MZI netlist
instantiates ``mmi1x2`` with ``cross_section="xs_n638"``. Band aliases such as
``straight_n638`` are also registered.

TE0 phase uses vector FEM dispersion for fully etched guides with
10° sidewalls. Tapers integrate the local index along the linear width
profile. The model neglects reflections, radiation and mode conversion.

Grating couplers use the insertion loss and 3 dB bandwidth published in the
Visible MPW #4 standard-components PDF. Propagation loss defaults to 5 dB/cm,
the foundry's 780 nm quality-assessment bound (design guidelines, table 4); no
value is published for 638 nm or 520 nm, so the same bound is used there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import NamedTuple

import jax.numpy as jnp
import sax
from numpy.typing import NDArray

from cspdk._models import (
    WaveguideSpec,
    _bend_s_length,
    _euler_length,
    _fem_coupler,
    _grating_model,
    _mmi1x2_model,
    _mmi2x2_model,
    _mmi_presets,
    _mmi_response,
    _sdict_models,
    _supported_response,
    _valid_path,
    _waveguide_spec,
)
from cspdk.sin200 import cells
from cspdk.sin200._coupler_data import TABLES
from cspdk.sin200.tech import _ELLIPTICAL, _RECTANGULAR, Tech

nm = 1e-3

FloatArray = NDArray[jnp.floating]
Float = float | FloatArray


class Band(NamedTuple):
    """Nominal guide dispersion and grating parameters."""

    wl0: float
    span: tuple[float, float]
    radius: float
    loss: float  # propagation loss (dB/cm)
    gc_loss: float  # grating coupler insertion loss (dB)
    gc_bandwidth: float  # grating coupler 3 dB bandwidth (um)
    index: tuple[float, ...]

    @property
    def neff(self) -> float:
        """Effective index at band centre."""
        return self.index[-1]

    @property
    def ng(self) -> float:
        """Group index at band centre, including material dispersion."""
        return self.neff - self.wl0 * self.index[-2]


# scripts/nitride_modes.py. Descending powers of (wl - wl0) in µm.
BANDS = {
    "xs_n780": Band(
        0.78,
        (0.755, 0.805),
        Tech.radius_n780,
        5.0,
        9.0,
        64 * nm,
        (0.1706, 0.040336, 0.4079951, -0.563618388, 1.6608320087),
    ),
    "xs_n638": Band(
        0.638,
        (0.618, 0.658),
        Tech.radius_n638,
        5.0,
        8.34,
        43 * nm,
        (0.94713, 0.000105, 0.6410025, -0.762667404, 1.6949023792),
    ),
    "xs_n520": Band(
        0.52,
        (0.50, 0.54),
        Tech.radius_n520,
        5.0,
        10.4,
        28 * nm,
        (4.63831, -0.666946, 1.0877921, -1.031903765, 1.7377759894),
    ),
}

# Sorted end widths. Unequal widths use the mean index along the linear taper.
_N520_INDEX = {
    (0.35, 0.35): (5.15779, -1.172651, 0.8147698, -0.935416524, 1.7894397861),
    (0.36, 0.36): (5.16477, -1.217118, 0.7988353, -0.924435186, 1.7941007153),
    (0.27, 0.35): (5.0019, -0.941343, 0.9238328, -0.983075515, 1.7660483134),
    (0.27, 0.36): (5.01959, -0.969565, 0.9108124, -0.977164932, 1.7689089881),
    (0.35, 0.36): (5.16168, -1.195205, 0.8065945, -0.929894229, 1.7917961108),
}

_WIDE = {"xs_n520_350": 0.35, "xs_n520_360": 0.36}

_WIDTHS = {
    "xs_n780": Tech.width_n780,
    "xs_n638": Tech.width_n638,
    "xs_n520": Tech.width_n520,
}


def _band(cross_section: str) -> Band:
    try:
        return BANDS[cross_section]
    except (KeyError, TypeError):
        msg = (
            f"No SiN200 model for cross_section={cross_section!r}; "
            f"expected one of {sorted(BANDS)}."
        )
        raise ValueError(msg) from None


################
# Straights
################


def _guide_spec(cross_section, radius=None):
    """Read widths from named routes and serialized cross-section overrides."""
    width = None
    if isinstance(cross_section, Mapping):
        settings = dict(cross_section.get("settings", {}))
        width = settings.pop("width", None)
        cross_section = {**cross_section, "settings": settings}
    name, radius = _waveguide_spec(cross_section, radius)
    if name in _WIDE:
        if width is None:
            width = _WIDE[name]
        name = "xs_n520"
    return name, radius, width


def _propagation(wl, length, loss, cross_section, width1, width2):
    name, _, width = _guide_spec(cross_section)
    band = _band(name)
    if width1 is None:
        width1 = _WIDTHS[name] if width is None else width
    if width2 is None:
        width2 = width1
    lo, hi = jnp.minimum(width1, width2), jnp.maximum(width1, width2)
    nominal = _WIDTHS[name]
    match = (jnp.abs(lo - nominal) < 1e-7) & (jnp.abs(hi - nominal) < 1e-7)
    coeffs = jnp.where(match[..., None], jnp.asarray(band.index), jnp.nan)
    if name == "xs_n520":
        for (a, b), values in _N520_INDEX.items():
            match = (jnp.abs(lo - a) < 1e-7) & (jnp.abs(hi - b) < 1e-7)
            coeffs = jnp.where(match[..., None], jnp.asarray(values), coeffs)
    wl = jnp.asarray(wl)
    neff = jnp.polyval(jnp.moveaxis(coeffs, -1, 0), wl - band.wl0)
    loss = band.loss if loss is None else loss
    valid = (wl >= band.span[0]) & (wl <= band.span[1]) & _valid_path(length, loss)
    t = 10 ** (-loss * length * 1e-4 / 20) * jnp.exp(2j * jnp.pi * neff * length / wl)
    return sax.reciprocal({("o1", "o2"): jnp.where(valid, t, jnp.nan)})


def straight(
    *,
    wl: Float = 0.78,
    length: float = 10.0,
    loss: float | None = None,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_n780",
) -> sax.SDict:
    """Returns the S-matrix of a straight waveguide.

    Args:
        wl: wavelength in um.
        length: length in um.
        loss: propagation loss in dB/cm (defaults to the band value).
        width: Guide width in µm. At 520 nm, 0.27, 0.35 and 0.36 are supported.
        cross_section: band cross-section name.
    """
    return _propagation(wl, length, loss, cross_section, width, None)


straight_n780 = partial(straight, cross_section="xs_n780")
straight_n638 = partial(straight, cross_section="xs_n638", wl=0.638)
straight_n520 = partial(straight, cross_section="xs_n520", wl=0.52)


################
# Bends
################


def wire_corner(*, wl: Float = 0.78) -> sax.SDict:
    """Returns the S-matrix of a wire corner (electrical, no optical path)."""
    zero = jnp.zeros_like(jnp.asarray(wl))
    return sax.reciprocal({("e1", "e2"): zero})


def bend_euler(
    *,
    wl: Float = 0.78,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    length: float | None = None,
    loss: float | None = None,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_n780",
) -> sax.SDict:
    """Returns the S-matrix of an euler bend, modelled as a straight.

    Layout netlists pass ``radius``, ``angle`` and ``p`` but not the path
    length, so the length defaults to that of the drawn euler bend
    (``gf.path.euler(radius, angle, p, use_eff=True)``). Pass ``length`` to
    override.

    Args:
        wl: wavelength in um.
        radius: effective bend radius in um (defaults to the band radius).
        angle: bend angle in degrees.
        p: fraction of the bend that is an euler curve.
        length: path length in um (overrides radius, angle and p).
        loss: propagation loss in dB/cm (defaults to the band value).
        width: Guide width in µm. At 520 nm, 0.27, 0.35 and 0.36 are supported.
        cross_section: band cross-section name.
    """
    if length is None:
        name, radius, _ = _guide_spec(cross_section, radius)
        r = _band(name).radius if radius is None else radius
        length = _euler_length(r, angle, p)
    return straight(
        wl=wl, length=length, loss=loss, width=width, cross_section=cross_section
    )


bend_euler_n780 = partial(bend_euler, cross_section="xs_n780")
bend_euler_n638 = partial(bend_euler, cross_section="xs_n638", wl=0.638)
bend_euler_n520 = partial(bend_euler, cross_section="xs_n520", wl=0.52)


def bend_s(
    *,
    wl: Float = 0.78,
    size: tuple[float, float] = (15.0, 1.8),
    length: float | None = None,
    loss: float | None = None,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_n780",
) -> sax.SDict:
    """Returns the S-matrix of an S-bend, modelled as a straight.

    Args:
        wl: wavelength in um.
        size: S-bend (dx, dy) in um; the default path length is that of the
            drawn Bezier S-bend.
        length: path length in um (overrides size).
        loss: propagation loss in dB/cm (defaults to the band value).
        width: Guide width in µm. At 520 nm, 0.27, 0.35 and 0.36 are supported.
        cross_section: band cross-section name.
    """
    if length is None:
        length = _bend_s_length(size[0], size[1])
    return straight(
        wl=wl, length=length, loss=loss, width=width, cross_section=cross_section
    )


################
# Transitions
################


def taper(
    *,
    wl: Float = 0.78,
    length: float = 10.0,
    loss: float | None = None,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: WaveguideSpec = "xs_n780",
) -> sax.SDict:
    """Propagate the fundamental TE mode through a linear taper.

    The 520 nm model connects any two of 270, 350 and 360 nm. Other
    bands support uniform nominal guides only. Dimensions are in µm.
    """
    response = _propagation(wl, length, loss, cross_section, width1, width2)
    return _supported_response(response, length > 0)


taper_n780 = partial(taper, cross_section="xs_n780")
taper_n638 = partial(taper, cross_section="xs_n638", wl=0.638)
taper_n520 = partial(taper, cross_section="xs_n520", wl=0.52)


################
# MMIs
################


_MMI1X2 = _mmi_presets(cells.mmi1x2_n780, cells.mmi1x2_n638, cells.mmi1x2_n520)
_MMI2X2 = _mmi_presets(cells.mmi2x2_n780, cells.mmi2x2_n638, cells.mmi2x2_n520)


# Visible MPW 4, pp. 5 and 11. O11 (upper) and O12 (lower) include the split.
# The 638 nm pair on p. 8 implies gain and is flagged for large errors.
_MMI1X2_DB = {"xs_n780": (3.35, 3.08), "xs_n520": (3.03, 3.19)}


def mmi1x2(
    *,
    wl: Float = 0.78,
    loss_dB: Float | None = None,
    fwhm: float = 0.2,
    cross_section: str = "xs_n780",
    width: float | None = None,
    width_taper: float | None = None,
    length_taper: float | None = None,
    length_mmi: float | None = None,
    width_mmi: float | None = None,
    gap_mmi: float | None = None,
) -> sax.SDict:
    """Use cutbacks at 780 and 520 nm and an estimated equal split at 638 nm.

    Numeric ``loss_dB`` selects an equal split with that excess loss.
    Custom dimensions return NaN.
    """
    profile = _band(cross_section)
    response = _mmi1x2_model(
        wl=jnp.asarray(wl),
        wl0=profile.wl0,
        loss_dB=loss_dB,
        fwhm=fwhm,
        cutback=_MMI1X2_DB.get(cross_section),
    )
    return _mmi_response(
        response, _MMI1X2[cross_section], _WIDTHS[cross_section], locals()
    )


mmi1x2_n780 = partial(mmi1x2, cross_section="xs_n780", wl=0.78)
mmi1x2_n638 = partial(mmi1x2, cross_section="xs_n638", wl=0.638)
mmi1x2_n520 = partial(mmi1x2, cross_section="xs_n520", wl=0.52)


def mmi2x2(
    *,
    wl: Float = 0.78,
    loss_dB: Float = 0.3,
    fwhm: float = 0.2,
    cross_section: str = "xs_n780",
    width: float | None = None,
    width_taper: float | None = None,
    length_taper: float | None = None,
    length_mmi: float | None = None,
    width_mmi: float | None = None,
    gap_mmi: float | None = None,
) -> sax.SDict:
    """Estimate the nominal 2×2 MMI for this band. Custom dimensions return NaN."""
    profile = _band(cross_section)
    response = _mmi2x2_model(
        wl=jnp.asarray(wl),
        wl0=profile.wl0,
        loss_dB=loss_dB,
        fwhm=fwhm,
    )
    return _mmi_response(
        response, _MMI2X2[cross_section], _WIDTHS[cross_section], locals()
    )


mmi2x2_n780 = partial(mmi2x2, cross_section="xs_n780", wl=0.78)
mmi2x2_n638 = partial(mmi2x2, cross_section="xs_n638", wl=0.638)
mmi2x2_n520 = partial(mmi2x2, cross_section="xs_n520", wl=0.52)


##############################
# Evanescent couplers
##############################


_coupler = _fem_coupler(straight, TABLES)


def coupler(
    *,
    wl: Float = 0.78,
    loss_dB: Float = 0.3,
    cross_section: WaveguideSpec = "xs_n780",
    gap: Float = 0.236,
    length: Float = 20.0,
    dx: float = 25.0,
    dy: float = 4.0,
) -> sax.SDict:
    """Estimate TE coupling and phase including both curved approaches.

    Args:
        wl: Wavelength in µm.
        loss_dB: Assumed total device loss in dB, common to both paths.
        cross_section: Waveguide band.
        gap: Edge separation in µm, from 0.2 to 0.4.
        length: Parallel coupling length in µm.
        dx: Horizontal span of each S-bend in µm. Only 25 is supported.
        dy: Port pitch in µm. Only 4 is supported.
    """
    return _coupler(**locals())


coupler_n780 = partial(coupler, cross_section="xs_n780")
coupler_n638 = partial(coupler, cross_section="xs_n638", wl=0.638)
coupler_n520 = partial(coupler, cross_section="xs_n520", wl=0.52)


##############################
# Grating couplers
##############################


def _visible_grating(template, settings, valid=True) -> sax.SDict:
    """Use the band fit only for the nominal grating and fibre alignment."""
    cross_section, _ = _waveguide_spec(settings["cross_section"])
    band = _band(cross_section)
    for key, expected in template[cross_section].items():
        if settings[key] is None:
            continue
        # Layout netlists round fill_factor and neff to three decimals.
        # Match either stored form without rounding an arbitrary sweep point.
        value = jnp.asarray(settings[key])
        valid = valid & ((value == expected) | (value == round(expected, 3)))
    loss = settings["loss"]
    bandwidth = settings["bandwidth"]
    response = _grating_model(
        wl=jnp.asarray(settings["wl"]),
        wl0=band.wl0,
        loss=band.gc_loss if loss is None else loss,
        bandwidth=band.gc_bandwidth if bandwidth is None else bandwidth,
    )
    return _supported_response(response, valid)


def grating_coupler_rectangular(
    *,
    wl: Float = 0.78,
    loss: float | None = None,
    bandwidth: float | None = None,
    cross_section: WaveguideSpec = "xs_n780",
    period: Float | None = None,
    n_periods: int = 30,
    fill_factor: Float | None = None,
    length_taper: Float = 200.0,
    width_slab: Float | None = None,
    width_grating: Float | None = None,
    length_start: Float | None = None,
    length_end: Float | None = None,
    wavelength: Float | None = None,
    fiber_angle: Float | None = None,
) -> sax.SDict:
    """Apply the Visible MPW 4 fit only to the band template.

    Sweep ``wl`` in µm. The design wavelength, dimensions and fibre angle
    come from the mask and its specified alignment. Changes return NaN.
    Override the peak loss in dB and power FWHM in µm with ``loss`` and
    ``bandwidth``.
    """
    return _visible_grating(
        _RECTANGULAR, locals(), valid=(n_periods == 30) & (length_taper == 200.0)
    )


grating_coupler_rectangular_n780 = partial(
    grating_coupler_rectangular, cross_section="xs_n780"
)
grating_coupler_rectangular_n638 = partial(
    grating_coupler_rectangular, cross_section="xs_n638", wl=0.638
)
grating_coupler_rectangular_n520 = partial(
    grating_coupler_rectangular, cross_section="xs_n520", wl=0.52
)


def grating_coupler_elliptical(
    *,
    wl: Float = 0.78,
    loss: float | None = None,
    bandwidth: float | None = None,
    cross_section: WaveguideSpec = "xs_n780",
    wavelength: Float | None = None,
    grating_line_width: Float | None = None,
    neff: Float | None = None,
    fiber_angle: Float | None = None,
) -> sax.SDict:
    """Use the rectangular fit as a proxy for the nominal elliptical design.

    The default ellipse shares the pitch and fibre angle of the band
    template. Changes to the ellipse parameters return NaN.
    """
    return _visible_grating(_ELLIPTICAL, locals())


grating_coupler_elliptical_n780 = partial(
    grating_coupler_elliptical, cross_section="xs_n780"
)
grating_coupler_elliptical_n638 = partial(
    grating_coupler_elliptical, cross_section="xs_n638", wl=0.638
)
grating_coupler_elliptical_n520 = partial(
    grating_coupler_elliptical, cross_section="xs_n520", wl=0.52
)


################
# Models Dict
################


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Returns a dictionary of all models in this module."""
    return _sdict_models(globals())


if __name__ == "__main__":
    for name, model in get_models().items():
        print(name, model())
