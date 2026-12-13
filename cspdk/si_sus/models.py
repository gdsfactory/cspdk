"""SAX models for the suspended-Si 3.8um TE platform.

Waveguide index: femwell mode solve of the 1.4–1.6um x 450nm suspended Si core
with the slotted side cladding as a zeroth-order effective medium (see
cspdk/si_sus/samples/mode_solver.py for the set-up and approximations).

Loss: the MPW #7 quality target is < 5 dB/cm for the straight single-mode
waveguide at 3.8um; 5 dB/cm is used for straights, bends and tapers. The
foundry library has no measured data for any component ("No data at the
moment"), so bends carry no extra loss and the grating-coupler model is a
placeholder (6 dB peak loss, 150nm 3-dB bandwidth at 3.8um).
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import sax
from numpy.typing import NDArray

from cspdk._models import (
    WaveguideSpec,
    _euler_length,
    _grating_model,
    _straight_model,
    _supported_response,
    _table_coordinate,
    _waveguide_spec,
)
from cspdk.si_sus.tech import GRATING, TECH

FloatArray = NDArray[jnp.floating]
Float = float | FloatArray

WL0 = 3.8
# samples/mode_solver.py; the bare core in air gives neff 2.2826, ng 4.0141
NEFF = 2.3828
NG = 3.7328
# TE mode solves at 3.8 µm. Retain the published nominal index pair.
_WIDTHS = jnp.array([1.4, 1.45, 1.5, 1.55, 1.6])
_NEFF = jnp.array([2.355762, 2.369793, NEFF, 2.394871, 2.405874])
_NG = jnp.array([3.746388, 3.739718, NG, 3.725862, 3.718995])
LOSS_DB_CM = 5.0
GRATING_LOSS_DB = 6.0
GRATING_BANDWIDTH = 0.15


################
# Waveguides
################


def _propagate(
    wl: Float,
    length: Float,
    loss: Float,
    cross_section: WaveguideSpec,
    width1: Float,
    width2: Float | None = None,
) -> sax.SDict:
    """Interpolate TE indices at equally spaced positions along the path."""
    profile, _ = _waveguide_spec(cross_section)
    if profile != "xs_sus":
        raise ValueError(f"No suspended-Si model for cross_section={profile!r}")

    widths = _table_coordinate(width1, _WIDTHS)
    if width2 is not None:
        widths = jnp.linspace(widths, _table_coordinate(width2, _WIDTHS), 17)

    def mean_index(indices):
        samples = jnp.interp(widths, _WIDTHS, indices, left=jnp.nan, right=jnp.nan)
        if width2 is None:
            return samples
        return jnp.trapezoid(samples, axis=0) / (len(samples) - 1)

    valid = (jnp.asarray(length) >= 0) & (jnp.asarray(loss) >= 0)
    return _straight_model(
        wl=jnp.asarray(wl),
        length=length,
        loss_dB_cm=loss,
        wl0=WL0,
        neff=jnp.where(valid, mean_index(_NEFF), jnp.nan),
        ng=mean_index(_NG),
    )


def straight(
    *,
    wl: Float = WL0,
    length: float = 10.0,
    width: Float | None = TECH.width_sus,
    loss: float = LOSS_DB_CM,
    cross_section: WaveguideSpec = "xs_sus",
) -> sax.SDict:
    """Propagate the suspended TE mode for core widths of 1.4 to 1.6 µm."""
    width = TECH.width_sus if width is None else width
    return _propagate(wl, length, loss, cross_section, width)


def taper(
    *,
    wl: Float = WL0,
    length: float = 10.0,
    width1: Float = TECH.width_sus,
    width2: Float | None = None,
    loss: float = LOSS_DB_CM,
    cross_section: WaveguideSpec = "xs_sus",
) -> sax.SDict:
    """Estimate the phase along a linear taper without mode mismatch loss.

    Both endpoints must lie in the 1.4–1.6 µm simulated interval.
    """
    return _propagate(wl, length, loss, cross_section, width1, width2)


################
# Bends
################


def bend_circular(
    *,
    wl: Float = WL0,
    radius: float | None = None,
    angle: float = 90.0,
    width: Float | None = TECH.width_sus,
    loss: float = LOSS_DB_CM,
    cross_section: WaveguideSpec = "xs_sus",
) -> sax.SDict:
    """Returns the S-matrix of a circular bend (straight-waveguide propagation).

    Args:
        wl: wavelength in um.
        radius: center-line radius in um (defaults to the xs_sus radius).
        angle: bend angle in degrees.
        width: Core width in µm, 1.4 to 1.6. None uses 1.5.
        loss: propagation loss in dB/cm.
        cross_section: cross-section name (only xs_sus exists).
    """
    cross_section, radius = _waveguide_spec(cross_section, radius)
    radius = TECH.radius_sus if radius is None else radius
    length = jnp.abs(jnp.deg2rad(angle)) * jnp.where(radius > 0, radius, jnp.nan)
    return straight(
        wl=wl, length=length, width=width, loss=loss, cross_section=cross_section
    )


def bend_euler(
    *,
    wl: Float = WL0,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    width: Float | None = TECH.width_sus,
    loss: float = LOSS_DB_CM,
    cross_section: WaveguideSpec = "xs_sus",
) -> sax.SDict:
    """Returns the S-matrix of an euler bend (straight-waveguide propagation).

    Args:
        wl: wavelength in um.
        radius: effective radius in um (defaults to the xs_sus radius).
        angle: bend angle in degrees.
        p: euler fraction of the bend.
        width: Core width in µm, 1.4 to 1.6. None uses 1.5.
        loss: propagation loss in dB/cm.
        cross_section: cross-section name (only xs_sus exists).
    """
    cross_section, radius = _waveguide_spec(cross_section, radius)
    radius = TECH.radius_sus if radius is None else radius
    length = jnp.where(
        (radius > 0) & (p >= 0) & (p <= 1), _euler_length(radius, angle, p), jnp.nan
    )
    return straight(
        wl=wl, length=length, width=width, loss=loss, cross_section=cross_section
    )


def _cosine_sbend_length(dx: Float, dy: Float) -> Float:
    """Arc length of the raised-cosine centre line, in jax.numpy so it traces."""
    t = jnp.linspace(0.0, 1.0, 4001)
    slope = dy / 2 * jnp.pi / dx * jnp.sin(jnp.pi * t)
    return dx * jnp.trapezoid(jnp.hypot(1, slope), t)


def bend_s(
    *,
    wl: Float = WL0,
    size: tuple[float, float] = (40.0, 8.0),
    width: Float | None = TECH.width_sus,
    loss: float = LOSS_DB_CM,
    cross_section: WaveguideSpec = "xs_sus",
) -> sax.SDict:
    """Returns the S-matrix of the cosine S-bend (straight-waveguide propagation).

    Args:
        wl: wavelength in um.
        size: S-bend length and height in um.
        width: Core width in µm, 1.4 to 1.6. None uses 1.5.
        loss: propagation loss in dB/cm.
        cross_section: cross-section name (only xs_sus exists).
    """
    length = _cosine_sbend_length(size[0], size[1])
    return straight(
        wl=wl, length=length, width=width, loss=loss, cross_section=cross_section
    )


################
# Grating couplers
################


def grating_coupler_rectangular(
    *,
    wl: Float = WL0,
    loss: float = GRATING_LOSS_DB,
    bandwidth: float = GRATING_BANDWIDTH,
    cross_section: WaveguideSpec = "xs_sus",
    length_input: float = GRATING.length_input,
    length_taper: float = GRATING.length_taper,
    width_grating: float = GRATING.width_grating,
    length_grating: float = GRATING.length_grating,
    hole_size: tuple[float, float] = GRATING.hole_size,
    hole_period: tuple[float, float] = GRATING.hole_period,
    n_holes: tuple[int, int] = GRATING.n_holes,
    hole_offset: float = GRATING.hole_offset,
    slot_length: float = GRATING.slot_length,
    slot_pitch: float = GRATING.slot_pitch,
    slot_width_taper: float = GRATING.slot_width_taper,
    slot_width_grating: float = GRATING.slot_width_grating,
    wavelength: float = GRATING.wavelength,
    fiber_angle: float = GRATING.fiber_angle,
) -> sax.SDict:
    """Use the illustrative Gaussian only for the nominal 3.8 µm grating.

    The foundry provides no measured spectrum. Loss and bandwidth can be
    overridden for calibration. Edited gratings need their own model.
    """
    profile, _ = _waveguide_spec(cross_section)
    valid = (profile == "xs_sus") & (loss >= 0) & (bandwidth > 0)
    settings = locals()
    for name, nominal in GRATING._asdict().items():
        value = settings[name]
        if isinstance(nominal, tuple):
            # Compare the two axes separately so JAX preserves the sweep dimension.
            valid &= (value[0] == nominal[0]) & (value[1] == nominal[1])
        else:
            valid &= value == nominal
    response = _grating_model(
        wl=jnp.asarray(wl), wl0=WL0, loss=loss, bandwidth=bandwidth
    )
    return _supported_response(response, valid)


################
# Models Dict
################


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Returns the models of the suspended-Si cells, keyed by cell name."""
    return {
        "straight": straight,
        "taper": taper,
        "bend_circular": bend_circular,
        "bend_euler": bend_euler,
        "bend_s": bend_s,
        "grating_coupler_rectangular": grating_coupler_rectangular,
    }
