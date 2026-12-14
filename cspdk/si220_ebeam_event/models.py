"""SAX models of cspdk.si220_ebeam_event (1550 nm TE).

* Rib n_g 3.85 and 2.5 dB/cm: CORNERSTONE's event spec.
* neff 2.54: placeholder, the cspdk si220 rib mode solve of the same geometry.
* Grating: the student-batch rib grating datasheet (5.5-6.5 dB, 1 dB bandwidth
  > 35 nm, centre 1550-1580 nm), as a Gaussian: 6 dB at 1.565 um, 61 nm FWHM.
* Couplers: placeholders. The power coupling is a parameter, with no gap
  dependence; phase and loss are the rib's over the coupler's path.

Bend models take the cell's geometry settings because SAX passes instance
settings, not ``info["length"]``. No bend radiation loss is modelled.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import jax.numpy as jnp
import sax
from gdsfactory.typings import ComponentSpec
from numpy.typing import NDArray

from cspdk._models import (
    _ONE_DB_PER_FWHM,
    WaveguideSpec,
    _bend_s_length,
    _euler_length,
    _grating_model,
    _sdict_models,
    _straight_model,
    _supported_response,
    _waveguide_spec,
)
from cspdk.si220_ebeam_event.tech import GRATING_TEMPLATE, TECH, nm

FloatArray = NDArray[jnp.floating]
Float = float | FloatArray

WL0 = 1.55
NEFF = 2.54  # placeholder
NG = 3.85
LOSS_DB_CM = 2.5

GRATING_WL0 = 1.565
GRATING_LOSS_DB = 6.0
GRATING_BANDWIDTH = 35 * nm / _ONE_DB_PER_FWHM

# Placeholder power coupling ratios.
COUPLER_COUPLING = 0.5
COUPLER_RING_COUPLING = 0.1


def _rib_spec(cross_section: WaveguideSpec, radius: float | None = None):
    """Resolve routing overrides without applying the rib index to another profile."""
    try:
        return _waveguide_spec(cross_section, radius)
    except ValueError:
        return "", radius


def _transmission(
    wl: Float, length: Float, loss: float, cross_section: WaveguideSpec
) -> Float:
    """Complex field transmission of the rib waveguide over ``length`` um."""
    return straight(wl=wl, length=length, loss=loss, cross_section=cross_section)[
        "o1", "o2"
    ]


def _coupler_sdict(through: Float, cross: Float) -> sax.SDict:
    """2x2 coupler with ports o1, o2 (west) and o3, o4 (east).

    o1 faces o4 and o2 faces o3 (the gdsfactory coupler port layout).
    """
    return sax.reciprocal(
        {
            ("o1", "o4"): through,
            ("o1", "o3"): cross,
            ("o2", "o3"): through,
            ("o2", "o4"): cross,
        }
    )


################
# Straights
################


def straight(
    *,
    wl: Float = WL0,
    length: float = 10.0,
    loss: float = LOSS_DB_CM,
    width: Float | None = TECH.width_rib,
    cross_section: WaveguideSpec = "rib",
) -> sax.SDict:
    """Returns the S-matrix of a straight rib waveguide.

    Args:
        wl: Wavelength in um.
        length: Length of the waveguide in um.
        loss: Propagation loss in dB/cm.
        width: Only the nominal 450 nm rib is supported.
        cross_section: Cross section of the waveguide (only rib exists).
    """
    profile, _ = _rib_spec(cross_section)
    width = TECH.width_rib if width is None else width
    valid = (profile == "rib") & (jnp.asarray(width) == TECH.width_rib)
    return _straight_model(
        wl=jnp.asarray(wl),
        length=length,
        loss_dB_cm=loss,
        wl0=WL0,
        neff=jnp.where(valid, NEFF, jnp.nan),
        ng=NG,
    )


################
# Bends
################


def bend_circular(
    *,
    wl: Float = WL0,
    radius: float | None = None,
    angle: float = 90.0,
    loss: float = LOSS_DB_CM,
    width: Float | None = TECH.width_rib,
    cross_section: WaveguideSpec = "rib",
) -> sax.SDict:
    """Returns the S-matrix of a circular bend.

    Args:
        wl: Wavelength in um.
        radius: Centre-line radius in um (defaults to the 25 um rib radius).
        angle: Bend angle in degrees.
        loss: Propagation loss in dB/cm.
        width: Only the nominal 450 nm rib is supported.
        cross_section: Cross section of the bend.
    """
    cross_section, radius = _rib_spec(cross_section, radius)
    radius = TECH.radius_rib if radius is None else radius
    length = radius * jnp.deg2rad(jnp.abs(angle))
    return straight(
        wl=wl, length=length, loss=loss, width=width, cross_section=cross_section
    )


def bend_euler(
    *,
    wl: Float = WL0,
    radius: float = TECH.radius_euler,
    angle: float = 90.0,
    p: float = 0.5,
    loss: float = LOSS_DB_CM,
    width: Float | None = TECH.width_rib,
    cross_section: WaveguideSpec = "rib",
) -> sax.SDict:
    """Returns the S-matrix of an Euler bend.

    Args:
        wl: Wavelength in um.
        radius: Effective radius in um (the bend_euler cell default, 36 um).
        angle: Bend angle in degrees.
        p: Fraction of the bend that is an Euler curve.
        loss: Propagation loss in dB/cm.
        width: Only the nominal 450 nm rib is supported.
        cross_section: Cross section of the bend.
    """
    length = _euler_length(radius, angle, p)
    return straight(
        wl=wl, length=length, loss=loss, width=width, cross_section=cross_section
    )


def bend_s(
    *,
    wl: Float = WL0,
    size: tuple[float, float] = (50.0, 5.0),
    loss: float = LOSS_DB_CM,
    cross_section: WaveguideSpec = "rib",
) -> sax.SDict:
    """Returns the S-matrix of a Bezier S-bend.

    Args:
        wl: Wavelength in um.
        size: S-bend (dx, dy) in um.
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the bend.
    """
    length = _bend_s_length(size[0], size[1])
    return straight(wl=wl, length=length, loss=loss, cross_section=cross_section)


################
# Couplers
################


def coupler(
    *,
    wl: Float = WL0,
    gap: float = TECH.gap,
    length: float = 20.0,
    dx: float = 16.0,
    dy: float = 3.5,
    coupling: float = COUPLER_COUPLING,
    loss: float = LOSS_DB_CM,
    cross_section: WaveguideSpec = "rib",
) -> sax.SDict:
    """Returns the S-matrix of a directional coupler (placeholder coupling).

    Each arm is the coupling straight plus two S-bends of offset
    (dy - gap - width) / 2.

    Args:
        wl: Wavelength in um.
        gap: Gap of the coupling region in um (sets the S-bend offset only).
        length: Length of the coupling region in um.
        dx: Length of each S-bend in um.
        dy: Height of each S-bend in um.
        coupling: Power coupling ratio (0 to 1).
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the coupler.
    """
    offset = (dy - gap - TECH.width_rib) / 2
    arm = _transmission(
        wl, length + 2 * _bend_s_length(dx, offset), loss, cross_section
    )
    return _coupler_sdict(
        through=jnp.sqrt(1 - coupling) * arm, cross=1j * jnp.sqrt(coupling) * arm
    )


def _ring_turn_length(bend: ComponentSpec, radius: Float) -> Float:
    """Resolve the event quarter turns, including saved Euler fractions."""
    settings = {}
    if isinstance(bend, Mapping):
        settings = bend.get("settings", {})
        bend = bend.get("component") or bend.get("function")
    if not isinstance(bend, str):
        bend = getattr(bend, "__name__", None)
    if bend == "bend_circular" and not settings:
        return jnp.pi * radius / 2
    if bend == "bend_euler" and settings.keys() <= {"p"}:
        p = settings.get("p", 0.5)
        return jnp.where((p >= 0) & (p <= 1), _euler_length(radius, 90.0, p), jnp.nan)
    return jnp.nan


def coupler_ring(
    *,
    wl: Float = WL0,
    radius: float = TECH.radius_rib,
    length_x: float = 4.0,
    length_extension: float | None = None,
    bend: ComponentSpec = "bend_circular",
    coupling: float = COUPLER_RING_COUPLING,
    loss: float = LOSS_DB_CM,
    cross_section: WaveguideSpec = "rib",
) -> sax.SDict:
    """Returns the S-matrix of a ring coupler (placeholder coupling).

    Bus o1 to o4; ring ports o2 and o3 at the ends of the quarter turns.
    Each bus extension contributes propagation up to its port.

    Args:
        wl: Wavelength in um.
        radius: Ring bend radius in um.
        length_x: Length of the straight coupling section in um.
        length_extension: Bus length per end in um. Defaults to radius + 5.
        bend: Circular or Euler quarter turn, as drawn by the ring coupler.
        coupling: Power coupling ratio between bus and ring (0 to 1).
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the coupler.
    """
    if length_extension is None:
        length_extension = radius + 5.0
    bus = _transmission(wl, length_extension, loss, cross_section)
    t = _transmission(wl, length_x, loss, cross_section)
    turn = _transmission(wl, _ring_turn_length(bend, radius), loss, cross_section)
    tau = jnp.sqrt(1 - coupling) * t
    kappa = 1j * jnp.sqrt(coupling) * t
    return sax.reciprocal(
        {
            ("o1", "o4"): bus * tau * bus,
            ("o1", "o3"): bus * kappa * turn,
            ("o2", "o4"): turn * kappa * bus,
            ("o2", "o3"): turn * tau * turn,
        }
    )


################
# Grating couplers
################


def grating_coupler(
    *,
    wl: Float = WL0,
    loss: float = GRATING_LOSS_DB,
    bandwidth: float = GRATING_BANDWIDTH,
    period: float = GRATING_TEMPLATE.period,
    fill_factor: float = GRATING_TEMPLATE.fill_factor,
    n_periods: int = GRATING_TEMPLATE.n_periods,
    length_taper: float = GRATING_TEMPLATE.length_taper,
    width_grating: float = GRATING_TEMPLATE.width_grating,
    length_end: float = GRATING_TEMPLATE.length_end,
    cross_section: str = GRATING_TEMPLATE.cross_section,
) -> sax.SDict:
    """Estimate the nominal event grating only. Other layouts return NaN.

    Args:
        wl: Wavelength in um.
        loss: Peak coupling loss in dB.
        bandwidth: 3 dB (full width at half maximum) bandwidth in um.
        period: Tooth pitch in um.
        fill_factor: Etched fraction of the pitch.
        n_periods: Number of teeth.
        length_taper: Taper length in um.
        width_grating: Grating width in um.
        length_end: Unetched length after the final tooth in um.
        cross_section: Cross section of the grating's waveguide port.
    """
    valid = GRATING_TEMPLATE.matches(locals())
    response = _grating_model(
        wl=jnp.asarray(wl), wl0=GRATING_WL0, loss=loss, bandwidth=bandwidth
    )
    return _supported_response(response, valid)


################
# Models Dict
################


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Returns a dictionary of all models in this module."""
    return _sdict_models(globals())


if __name__ == "__main__":
    for name, model in get_models().items():
        print(name, model())
