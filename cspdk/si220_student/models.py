"""Student MPW 9 SAX models for the 1550 nm TE rib. Lengths are in µm."""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import sax

from cspdk._models import (
    _ONE_DB_PER_FWHM,
    _grating_model,
    _sdict_models,
    _straight_model,
)
from cspdk.si220_student.tech import GRATING_PEAK, GRATING_TEMPLATE

WL0 = 1.55


def straight(
    *,
    wl: sax.FloatArrayLike = WL0,
    length: float = 100.0,
    width: float | None = 0.45,
    cross_section: str = "rib",
    loss_dB_cm: float = 3.0,
) -> sax.SDict:
    """Propagate the 450 nm TE rib mode. Other widths return NaN."""
    # The layout uses None to inherit the rib width.
    if width is None:
        width = 0.45
    valid = (cross_section == "rib") & (width == 0.45)
    return _straight_model(
        wl=jnp.asarray(wl),
        wl0=WL0,
        neff=jnp.where(valid, 2.54, jnp.nan),
        ng=3.87,
        length=length,
        loss_dB_cm=loss_dB_cm,
    )


def bend_circular(
    *,
    wl: sax.FloatArrayLike = WL0,
    radius: float = 25.0,
    angle: float = 90.0,
    width: float | None = 0.45,
    cross_section: str = "rib",
) -> sax.SDict:
    """Use arc-length phase and the measured loss per quarter turn at R = 25 µm."""
    length = radius * jnp.deg2rad(jnp.abs(angle))
    phase = straight(
        wl=wl, length=length, width=width, cross_section=cross_section, loss_dB_cm=0
    )
    loss_dB = 0.030998 * jnp.abs(angle) / 90
    return {ports: value * 10 ** (-loss_dB / 20) for ports, value in phase.items()}


def _transmission(wl: sax.FloatArrayLike, loss_dB: float):
    """Broadcast a measured insertion loss over a wavelength sweep."""
    return jnp.full(jnp.shape(wl), 10 ** (-loss_dB / 20))


def _standard_mmi_access(
    width_mmi, length_taper, width_taper, length_straight, cross_section
):
    """Both MMI cutbacks use the same body width, tapers and access ribs."""
    return (
        (width_mmi == 6.0)
        & (length_taper == 20.0)
        & (width_taper == 1.5)
        & (length_straight == 10.0)
        & (cross_section == "rib")
    )


def mmi1x2(
    *,
    wl: sax.FloatArrayLike = WL0,
    length_mmi: float = 32.7,
    width_mmi: float = 6.0,
    gap_mmi: float = 1.64,
    length_taper: float = 20.0,
    width_taper: float = 1.5,
    length_straight: float = 10.0,
    cross_section: str = "rib",
) -> sax.SDict:
    """Symmetric splitter. Each measured path loss already includes the split."""
    valid = (
        (length_mmi == 32.7)
        & (gap_mmi == 1.64)
        & _standard_mmi_access(
            width_mmi, length_taper, width_taper, length_straight, cross_section
        )
    )
    t = jnp.where(valid, _transmission(wl, 3.0621), jnp.nan)
    return sax.reciprocal({("o1", "o2"): t, ("o1", "o3"): t})


def mmi2x2(
    *,
    wl: sax.FloatArrayLike = WL0,
    length_mmi: float = 44.8,
    width_mmi: float = 6.0,
    gap_mmi: float = 0.53,
    length_taper: float = 20.0,
    width_taper: float = 1.5,
    length_straight: float = 10.0,
    cross_section: str = "rib",
) -> sax.SDict:
    """Use the two cutback losses and assume quadrature between the outputs."""
    valid = (
        (length_mmi == 44.8)
        & (gap_mmi == 0.53)
        & _standard_mmi_access(
            width_mmi, length_taper, width_taper, length_straight, cross_section
        )
    )
    bar = jnp.where(valid, _transmission(wl, 3.3673), jnp.nan)
    cross = 1j * jnp.where(valid, _transmission(wl, 3.3073), jnp.nan)
    return sax.reciprocal(
        {
            ("o1", "o4"): bar,
            ("o2", "o3"): bar,
            ("o1", "o3"): cross,
            ("o2", "o4"): cross,
        }
    )


def crossing(
    *, wl: sax.FloatArrayLike = WL0, length_straight: float = 0.0
) -> sax.SDict:
    """Connect opposite ports with the 450 nm rib loss and zero crosstalk."""
    leads = straight(wl=wl, length=2 * length_straight)
    t = _transmission(wl, 0.12467) * leads["o1", "o2"]
    return sax.reciprocal({("o1", "o3"): t, ("o2", "o4"): t})


def grating_coupler(
    *,
    wl: sax.FloatArrayLike = WL0,
    period: float = GRATING_TEMPLATE.period,
    fill_factor: float = GRATING_TEMPLATE.fill_factor,
    n_periods: int = GRATING_TEMPLATE.n_periods,
    length_taper: float = GRATING_TEMPLATE.length_taper,
    width_grating: float = GRATING_TEMPLATE.width_grating,
    length_end: float = GRATING_TEMPLATE.length_end,
    cross_section: str = GRATING_TEMPLATE.cross_section,
) -> sax.SDict:
    """Use the 1565 nm Gaussian for the MPW 9 template. Other layouts return NaN."""
    valid = (
        (period == GRATING_TEMPLATE.period)
        & (fill_factor == GRATING_TEMPLATE.fill_factor)
        & (n_periods == GRATING_TEMPLATE.n_periods)
        & (length_taper == GRATING_TEMPLATE.length_taper)
        & (width_grating == GRATING_TEMPLATE.width_grating)
        & (length_end == GRATING_TEMPLATE.length_end)
        & (cross_section == GRATING_TEMPLATE.cross_section)
    )
    response = _grating_model(
        wl=jnp.asarray(wl),
        wl0=GRATING_PEAK,
        loss=6.0,
        bandwidth=0.035 / _ONE_DB_PER_FWHM,
    )
    return {ports: jnp.where(valid, t, jnp.nan) for ports, t in response.items()}


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Return the six student component models keyed by cell name."""
    return _sdict_models(globals())
