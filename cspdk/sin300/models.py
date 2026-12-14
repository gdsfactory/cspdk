"""SAX models for S-parameter circuit simulations."""

from __future__ import annotations

import math
from collections.abc import Callable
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
    _matches_dimension,
    _mmi1x2_model,
    _mmi2x2_model,
    _mmi_presets,
    _mmi_response,
    _sdict_models,
    _straight_model,
    _supported_response,
    _waveguide_spec,
)
from cspdk.sin300 import cells
from cspdk.sin300._coupler_data import TABLES
from cspdk.sin300.tech import (
    _ELLIPTICAL,
    _ELLIPTICAL_NC_WIDTH,
    _GRATING_NC,
    _GRATING_NO,
    Tech,
)

nm = 1e-3

FloatArray = NDArray[jnp.floating]
Float = float | FloatArray


class _Band(NamedTuple):
    wl0: float
    neff: float
    ng: float
    bend_db90: float
    width: float


# TE0 solutions in scripts/nitride_modes.py and MPW 14 cutback slopes (pp. 9, 15).
_C = _Band(1.55, 1.5978, 1.9680, 0.023308, Tech.width_nc)
_O = _Band(1.31, 1.6337, 2.0292, 0.013785, Tech.width_no)
_BANDS = {"xs_nc": _C, "xs_no": _O}


# Bend radius the cell uses when ``radius`` is not given: ``bend_euler`` passes
# ``radius=None`` through to the cross-section, whose radius is this.
_BEND_RADIUS = {"xs_nc": Tech.radius_nc, "xs_no": Tech.radius_no}


def _bend_radius(cross_section: str) -> float:
    """Radius of ``cross_section``, or a clear error if this flavour has no bend for it."""
    try:
        return _BEND_RADIUS[cross_section]
    except KeyError:
        msg = (
            f"No SiN300 bend radius for cross_section={cross_section!r}; "
            f"expected one of {sorted(_BEND_RADIUS)}."
        )
        raise ValueError(msg) from None


def _straight(
    nominal_width: float,
    /,
    *,
    width: float | None = None,
    wl: Float,
    length: float = 10.0,
    loss: float = 0.0,
    wl0: float,
    neff: float,
    ng: float,
) -> sax.SDict:
    """Adapt the legacy SiN loss argument (dB/cm) to the SAX API."""
    response = _straight_model(
        wl=jnp.asarray(wl), length=length, loss_dB_cm=loss, wl0=wl0, neff=neff, ng=ng
    )
    if width is None:
        return response
    return _supported_response(response, _matches_dimension(width, nominal_width))


straight_nc = partial(
    _straight, _C.width, wl=_C.wl0, wl0=_C.wl0, neff=_C.neff, ng=_C.ng
)
straight_no = partial(
    _straight, _O.width, wl=_O.wl0, wl0=_O.wl0, neff=_O.neff, ng=_O.ng
)


def straight(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss: float = 0.0,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_nc",
) -> sax.SDict:
    """Returns the S-matrix of a straight waveguide.

    Args:
        wl: Wavelength of the simulation.
        length: Length of the waveguide.
        loss: Propagation loss in dB/cm.
        width: Guide width in µm. Only the nominal width is supported.
        cross_section: Cross section of the waveguide.
    """
    cross_section, _ = _waveguide_spec(cross_section)
    if cross_section not in _BANDS:
        raise ValueError(
            f"No SiN300 model for cross_section={cross_section!r}. "
            f"Expected one of {sorted(_BANDS)}."
        )
    band = _BANDS[cross_section]
    return _straight(
        band.width,
        wl=wl,
        length=length,
        width=width,
        loss=loss,
        wl0=band.wl0,
        neff=band.neff,
        ng=band.ng,
    )


def wire_corner(*, wl: Float = 1.55) -> sax.SDict:
    """Returns the S-matrix of a wire corner."""
    zero = jnp.zeros_like(jnp.asarray(wl))
    return sax.reciprocal({("e1", "e2"): zero})


def bend_s(
    *,
    wl: Float = 1.55,
    size: tuple[float, float] = (15.0, 1.8),
    length: float | None = None,
    loss: float = 0.03,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_nc",
) -> sax.SDict:
    """Returns the S-matrix of a bend with a spline curve.

    Layout netlists pass ``size`` but not the path length, so the length defaults to
    that of the drawn Bezier S-bend (``gf.components.bend_s``'s 99-point polyline,
    reproduced by ``_bend_s_length``). Pass ``length`` to override.

    The MPW 14 cutback measured circular bends only. This model includes
    propagation loss alone and may underestimate loss in routed circuits.

    Args:
        wl: Wavelength of the simulation.
        size: S-bend (dx, dy) in um.
        length: Path length in um (overrides ``size``).
        loss: Propagation loss in dB/cm.
        width: Guide width in µm. Only the nominal width is supported.
        cross_section: Cross section of the bend.
    """
    path_length = length if length is not None else _bend_s_length(size[0], size[1])
    return straight(
        wl=wl,
        length=path_length,
        width=width,
        loss=loss,
        cross_section=cross_section,
    )


def bend_euler(
    *,
    wl: Float = 1.55,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    length: float | None = None,
    loss: float = 0.03,
    width: float | None = None,
    cross_section: WaveguideSpec = "xs_nc",
) -> sax.SDict:
    """Returns the S-matrix of a bend with an Euler curve.

    Layout netlists pass ``radius``, ``angle`` and ``p`` but not the path length, so the
    length defaults to that of the drawn Euler bend
    (``gf.path.euler(radius, angle, p, use_eff=True)``, reproduced by ``_euler_length``).
    Pass ``length`` to override.

    The MPW 14 cutback measured circular bends only. This model includes
    propagation loss alone and may underestimate loss in routed circuits.

    Args:
        wl: Wavelength of the simulation.
        radius: Effective bend radius in um (``None`` is the cross-section radius).
        angle: Bend angle in degrees.
        p: Fraction of the bend that is an euler curve.
        length: Path length in um (overrides ``radius``, ``angle`` and ``p``).
        loss: Propagation loss in dB/cm.
        width: Guide width in µm. Only the nominal width is supported.
        cross_section: Cross section of the bend.
    """
    cross_section, radius = _waveguide_spec(cross_section, radius)
    r = _bend_radius(cross_section) if radius is None else radius
    path_length = length if length is not None else _euler_length(r, angle, p)
    return straight(
        wl=wl,
        length=path_length,
        width=width,
        loss=loss,
        cross_section=cross_section,
    )


bend_euler_nc = partial(bend_euler, cross_section="xs_nc")
bend_euler_no = partial(bend_euler, cross_section="xs_no", wl=1.31)


def bend_circular(
    *,
    wl: Float = 1.55,
    radius: float = 80.0,
    angle: float = 90.0,
    length: float | None = None,
    loss: float | None = None,
    cross_section: WaveguideSpec = "xs_nc",
) -> sax.SDict:
    """Circular bend with straight-guide phase and MPW 14 loss per turn.

    The measured 90° loss includes propagation. It scales with absolute angle
    and is held constant across wavelengths and radii within each band.
    Supply a numeric loss in dB/cm to replace it with propagation loss alone.
    An explicit length in µm overrides the arc length for propagation.
    """
    cross_section, _ = _waveguide_spec(cross_section)
    path_length = length if length is not None else abs(radius * angle) * math.pi / 180
    result = straight(
        wl=wl,
        length=path_length,
        loss=0.0 if loss is None else loss,
        cross_section=cross_section,
    )
    if loss is not None:
        return result
    loss_db = _BANDS[cross_section].bend_db90 * abs(angle) / 90
    amplitude = 10 ** (-loss_db / 20)
    return {ports: value * amplitude for ports, value in result.items()}


bend_circular_nc = partial(bend_circular, radius=80.0, cross_section="xs_nc")
bend_circular_no = partial(bend_circular, radius=60.0, cross_section="xs_no", wl=1.31)


def taper(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss: float = 0.0,
    cross_section: WaveguideSpec = "xs_nc",
) -> sax.SDict:
    """Returns the S-matrix of a taper.

    The phase uses the nominal strip width along the entire taper.

    Args:
        wl: Wavelength of the simulation.
        length: Length of the taper.
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the taper.
    """
    return straight(
        wl=wl,
        length=length,
        loss=loss,
        cross_section=cross_section,
    )


taper_nc = partial(taper, cross_section="xs_nc", length=10.0)
taper_no = partial(taper, cross_section="xs_no", length=10.0, wl=1.31)


_MMI1X2 = _mmi_presets(cells.mmi1x2_nc, cells.mmi1x2_no)
_MMI2X2 = _mmi_presets(cells.mmi2x2_nc, cells.mmi2x2_no)


# MPW 14 cutback slopes (dB/path). Assume symmetric outputs on pp. 7 and 13
# and mirror the input on p. 14. The C-band 2×2 pair on p. 8 implies gain.
_MMI1X2_DB = {"xs_nc": 3.4016, "xs_no": 3.2388}
_MMI2X2_NO_DB = {
    ("o1", "o3"): 3.194,
    ("o2", "o4"): 3.194,
    ("o1", "o4"): 3.6328,
    ("o2", "o3"): 3.6328,
}


def mmi1x2(
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    cross_section: str = "xs_nc",
    *,
    wl0: Float | None = None,
    fwhm: Float = 0.2,
    width: float | None = None,
    width_taper: float | None = None,
    length_taper: float | None = None,
    length_mmi: float | None = None,
    width_mmi: float | None = None,
    gap_mmi: float | None = None,
) -> sax.SDict:
    """Use the measured path loss for both outputs of the nominal splitter.

    Numeric ``loss_dB`` overrides the cutback with a common excess loss.
    Custom dimensions return NaN.
    """
    profile = _BANDS[cross_section]
    response = _mmi1x2_model(
        wl=jnp.asarray(wl),
        wl0=profile.wl0 if wl0 is None else wl0,
        loss_dB=loss_dB,
        fwhm=fwhm,
        cutback=(_MMI1X2_DB[cross_section],) * 2,
    )
    return _mmi_response(response, _MMI1X2[cross_section], profile.width, locals())


mmi1x2_nc = partial(mmi1x2, cross_section="xs_nc")
mmi1x2_no = partial(mmi1x2, cross_section="xs_no", wl=1.31)


def mmi2x2(
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    cross_section: str = "xs_nc",
    *,
    wl0: Float | None = None,
    fwhm: Float = 0.2,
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
    """Use O-band cross and bar cutbacks and a C-band equal-split estimate.

    Explicit losses or split ratios replace the cutbacks. Custom dimensions
    return NaN.
    """
    profile = _BANDS[cross_section]
    response = _mmi2x2_model(
        wl=jnp.asarray(wl),
        wl0=profile.wl0 if wl0 is None else wl0,
        loss_dB=loss_dB,
        fwhm=fwhm,
        shift=shift,
        cutback=_MMI2X2_NO_DB if cross_section == "xs_no" else None,
        loss_dB_cross=loss_dB_cross,
        loss_dB_thru=loss_dB_thru,
        splitting_ratio_cross=splitting_ratio_cross,
        splitting_ratio_thru=splitting_ratio_thru,
    )
    return _mmi_response(response, _MMI2X2[cross_section], profile.width, locals())


mmi2x2_nc = partial(mmi2x2, cross_section="xs_nc")
mmi2x2_no = partial(mmi2x2, cross_section="xs_no", wl=1.31)


def coupler_straight() -> sax.SDict:
    """Returns the S-matrix of a straight coupler."""
    raise NotImplementedError("No model for 'coupler_straight'")


def coupler_symmetric() -> sax.SDict:
    """Returns the S-matrix of a symmetric coupler."""
    raise NotImplementedError("No model for 'coupler_symmetric'")


_coupler = _fem_coupler(straight, TABLES)


def coupler(
    wl: Float = 1.55,
    loss_dB: Float = 0.3,
    cross_section: WaveguideSpec = "xs_nc",
    *,
    gap: Float = 0.25,
    length: Float = 20.0,
    dx: float = 20.0,
    dy: float = 4.0,
) -> sax.SDict:
    """Estimate TE coupling and phase including both curved approaches.

    Args:
        wl: Wavelength in µm.
        loss_dB: Assumed total device loss in dB, common to both paths.
        cross_section: Waveguide band.
        gap: Edge separation in µm, from 0.25 to 0.5.
        length: Parallel coupling length in µm.
        dx: Horizontal span of each S-bend in µm. Only 20 is supported.
        dy: Port pitch in µm. Only 4 is supported.
    """
    return _coupler(**locals())


coupler_nc = partial(coupler, loss_dB=0.3, cross_section="xs_nc")


def coupler_no(
    wl: Float = 1.31,
    *,
    loss_dB: Float = 0.3,
    cross_section: WaveguideSpec = "xs_no",
    gap: Float = 0.25,
    length: Float = 20.0,
    dx: float = 20.0,
    dy: float = 4.0,
) -> sax.SDict:
    """O-band directional coupler. Accept a positional wavelength sweep."""
    return _coupler(**locals())


# MPW 14, pp. 6 and 12. Split the measured pair transmission equally
# between two identical Gaussian power responses (see model_sources.md).
# Each row is fibre angle (degrees), peak (µm), loss (dB), FWHM (µm).
_GRATING_FITS = {
    "xs_nc": (
        (19, 1.575, 10.1, 0.110),
        (20, 1.555, 11.6, 0.096),
    ),
    "xs_no": (
        (7, 1.298, 10.9, 0.082),
        (8, 1.294, 11.2, 0.076),
        (9, 1.279, 9.1, 0.075),
        (10, 1.271, 8.7, 0.069),
        (11, 1.255, 8.1, 0.076),
    ),
}


def grating_coupler_rectangular(
    wl: Float = 1.55,
    cross_section: WaveguideSpec = "xs_nc",
    *,
    period: Float | None = None,
    n_periods: int = 30,
    fill_factor: Float = 0.5,
    length_taper: Float = 200.0,
    width_grating: Float = 10.0,
    length_grating: Float | None = None,
    grating_offset: Float = 0.342,
    teeth_overhang: Float = 0.5,
    wavelength: Float | None = None,
    fiber_angle: Float | None = None,
    wl0: float | None = None,
    loss: float | None = None,
    bandwidth: float | None = None,
    reflection: Float = 0.0,
    reflection_fiber: Float = 0.0,
) -> sax.SDict:
    """Estimate one rectangular grating from the measured two-grating link.

    Interpolate the fit parameters over 19–20° (C) or 7–11° (O). Outside
    those angles use the nearest measured setting. Override the peak
    wavelength and power FWHM in µm or the peak insertion loss in dB.
    Changes to the MPW 14 mask or design wavelength return NaN.
    """
    cross_section, _ = _waveguide_spec(cross_section)
    template = _GRATING_NO if cross_section == "xs_no" else _GRATING_NC
    if fiber_angle is None:
        fiber_angle = template["fiber_angle"]
    valid = (
        (period is None or period == template["period"])
        & (length_grating is None or length_grating == template["length_grating"])
        & (wavelength is None or wavelength == template["wavelength"])
        & (n_periods == 30)
        & (fill_factor == 0.5)
        & (length_taper == 200.0)
        & (width_grating == 10.0)
        & (grating_offset == 0.342)
        & (teeth_overhang == 0.5)
    )
    angles, peaks, losses, widths = jnp.asarray(_GRATING_FITS[cross_section]).T
    response = _grating_model(
        wl=jnp.asarray(wl),
        wl0=jnp.interp(fiber_angle, angles, peaks) if wl0 is None else wl0,
        loss=jnp.interp(fiber_angle, angles, losses) if loss is None else loss,
        bandwidth=jnp.interp(fiber_angle, angles, widths)
        if bandwidth is None
        else bandwidth,
        reflection=reflection,
        reflection_fiber=reflection_fiber,
    )
    return _supported_response(response, valid)


grating_coupler_rectangular_nc = partial(
    grating_coupler_rectangular, cross_section="xs_nc", fiber_angle=Tech.fiber_angle_nc
)
grating_coupler_rectangular_no = partial(
    grating_coupler_rectangular,
    wl=1.31,
    cross_section="xs_no",
    fiber_angle=Tech.fiber_angle_no,
)


def grating_coupler_elliptical(
    wl: Float = 1.55,
    bandwidth: float = 35e-3,
    cross_section: WaveguideSpec = "xs_nc",
    *,
    wavelength: float | None = None,
    grating_line_width: float | None = None,
    wl0: float | None = None,
    loss: float = 6.0,
    reflection: float = 0.0,
    reflection_fiber: float = 0.0,
) -> sax.SDict:
    """Placeholder for the two C-band ridge widths and the O-band preset."""
    name, _ = _waveguide_spec(cross_section)
    mask = _ELLIPTICAL[name]
    valid = wavelength is None or wavelength == mask["wavelength"]
    if grating_line_width is not None:
        supported = grating_line_width == mask["grating_line_width"]
        if name == "xs_nc":
            supported = supported | (grating_line_width == _ELLIPTICAL_NC_WIDTH)
        valid = valid & supported
    response = _grating_model(
        wl=jnp.asarray(wl),
        wl0=_BANDS[name].wl0 if wl0 is None else wl0,
        loss=loss,
        bandwidth=bandwidth,
        reflection=reflection,
        reflection_fiber=reflection_fiber,
    )
    return _supported_response(response, valid)


grating_coupler_elliptical_nc = partial(
    grating_coupler_elliptical,
    cross_section="xs_nc",
    grating_line_width=_ELLIPTICAL_NC_WIDTH,
)
grating_coupler_elliptical_no = partial(
    grating_coupler_elliptical, cross_section="xs_no", wl=1.31
)


def heater() -> sax.SDict:
    """Returns the S-matrix of a heater."""
    raise NotImplementedError("No model for 'heater'")


def crossing(
    *,
    wl: Float = 1.55,
    length_straight: float = 0.0,
    cross_section: str = "xs_nc",
) -> sax.SDict:
    """Ideal crossing centre with propagation through two access straights."""
    field = straight(wl=wl, length=2 * length_straight, cross_section=cross_section)[
        "o1", "o2"
    ]
    response = sax.reciprocal({("o1", "o3"): field, ("o2", "o4"): field})
    return _supported_response(response, length_straight >= 0)


crossing_nc = partial(crossing, cross_section="xs_nc")
crossing_no = partial(crossing, cross_section="xs_no", wl=1.31)


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Returns a dictionary of all models in this module."""
    return _sdict_models(
        globals(), exclude={"heater", "coupler_straight", "coupler_symmetric"}
    )


if __name__ == "__main__":
    print(list(get_models()))
    for name, model in get_models().items():
        try:
            print(name, model())
        except NotImplementedError:
            continue
