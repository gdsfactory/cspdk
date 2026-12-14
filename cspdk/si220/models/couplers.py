"""Si220 coupled-mode models fitted to simulated TE supermode splittings."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import sax

from cspdk._models import (
    _bend_s_length,
    _coupler_fields,
    _matches_dimension,
    _supported_response,
)
from cspdk.si220.tech import TECH

from . import foundry, oband
from .waveguides import _bend_euler, _straight_rib, _straight_strip

if TYPE_CHECKING:
    SDict = sax.SDict
else:
    SDict = "sax.SDict"

_FITS = json.loads(Path(__file__).with_name("coupler_fits.json").read_text())
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)
_STRAIGHT = {
    ("cband", "strip"): _straight_strip,
    ("cband", "rib"): _straight_rib,
    ("oband", "strip"): oband._straight_strip,
    ("oband", "rib"): oband._straight_rib,
}
_EULER = {"cband": _bend_euler, "oband": oband._bend_euler}
_CIRCULAR = {band: foundry.get_models(band)["bend_circular"] for band in _EULER}


def _ring_ends(radius, p, extension, decay):
    """Integrate evanescent overlap along the bus under both quarter turns.

    The Euler bend heading is quadratic along the clothoid, linear along
    the arc and symmetric about 45°. Sample mid-segment headings and scale
    the integrated path to the effective radius used by the layout.
    """
    segments = 1024
    u = (np.arange(segments) + 0.5) / segments
    p = jnp.asarray(p)[..., None]
    ramp = p / (1 + p)
    t = np.minimum(u, 1 - u)
    angle = jnp.where(t < ramp, t**2 / jnp.maximum(2 * ramp, 1e-12), t - ramp / 2)
    angle *= (1 + p) * jnp.pi / 2
    dx = jnp.where(u < 0.5, jnp.cos(angle), jnp.sin(angle))
    dx *= jnp.asarray(radius)[..., None] / dx.sum(axis=-1, keepdims=True)
    y = jnp.cumsum(dx[..., ::-1], axis=-1) - dx[..., ::-1] / 2
    if extension is not None:
        remaining = jnp.asarray(extension)[..., None] - jnp.cumsum(dx, axis=-1) + dx
        dx = jnp.clip(remaining, 0, dx)
    return 2 * jnp.sum(dx * jnp.exp(-decay[..., None] * y), axis=-1)


def _coupling_phase(
    fit, wl, gap, length, radius, *, offset=None, dx=None, p=0.0, extension=None
):
    """Integrate π Δn / λ along the parallel section and both approaches."""
    wl, gap, length = jnp.asarray(wl), jnp.asarray(gap), jnp.asarray(length)
    dwl = wl - fit["wl0"]
    gaps = jnp.asarray(fit["gaps"])
    a, b, c = (jnp.interp(gap, gaps, row) for row in jnp.asarray(fit["log_dn"]))
    rate = jnp.pi * jnp.exp((a * dwl + b) * dwl + c) / wl
    decay = jnp.polyval(jnp.asarray(fit["decay"]), dwl)

    if offset is None:
        ends = _ring_ends(radius, p, extension, decay)
    elif dx is not None:
        # Project the two mirrored cubic Béziers onto the coupling axis.
        t = (_NODES + 1) / 2
        separation = 2 * jnp.asarray(offset)[..., None] * t**2 * (3 - 2 * t)
        speed = dx * (1.5 - 3 * t + 3 * t**2)
        ends = jnp.sum(
            _WEIGHTS * speed * jnp.exp(-decay[..., None] * separation), axis=-1
        )
    else:
        # An explicit radius selects the circular approach approximation.
        rise = jnp.minimum(offset / 2, 1.0)
        span = jnp.sqrt(rise * (2 * radius - rise))
        x = span[..., None] * ((_NODES + 1) / 2)
        r = jnp.asarray(radius)[..., None]
        separation = 2 * (r - jnp.sqrt(r**2 - x**2))
        ends = span * jnp.sum(
            _WEIGHTS * jnp.exp(-decay[..., None] * separation), axis=-1
        )
    valid = (
        (wl >= fit["wavelength_min_um"])
        & (wl <= fit["wavelength_max_um"])
        & (gap >= fit["solved_gap_min_um"])
        & (gap <= fit["solved_gap_max_um"])
        & (length >= 0)
        & (radius >= TECH.radius_min)
    )
    return jnp.where(valid, rate * (length + ends), jnp.nan)


def _directional_coupler_no_phase(
    *,
    wl: float = 1.55,
    coupler_length: float = 10.0,
    gap: float = 0.5,
    offset: float = 20,
    bend_radius: float = 25,
    width: float | None = None,
    cross_section: str = "strip",
    band: str = "cband",
    dx: float | None = None,
) -> SDict:
    """Coupling only, without the common propagation phase and loss."""
    fit = _FITS[f"{band},{cross_section}"]
    phase = _coupling_phase(
        fit, wl, gap, coupler_length, bend_radius, offset=offset, dx=dx
    )
    valid = (offset > 0) & (offset <= 2 * bend_radius)
    if width is not None:
        valid = valid & _matches_dimension(width, fit["core_width_um"])
    return _coupler_fields(jnp.where(valid, phase, jnp.nan))


def _directional_coupler(
    *,
    wl: float = 1.55,
    length: float | None = None,
    gap: float = TECH.gap_strip,
    offset: float | None = None,
    bend_radius: float | None = None,
    width: float | None = None,
    with_euler: bool = False,
    cross_section: str = "strip",
    band: str = "cband",
) -> SDict:
    """Use the drawn Bézier path for propagation and coupling."""
    if cross_section == "rib":
        dx, pitch = TECH.dx_coupler_rib, TECH.dy_coupler_rib
        default_length = TECH.length_coupler_rib
    else:
        dx, pitch = TECH.dx_coupler, TECH.dy_coupler
        default_length = (
            TECH.length_coupler_oband if band == "oband" else TECH.length_coupler
        )
    if length is None:
        length = default_length
    length = jnp.asarray(length)
    gap = jnp.asarray(gap)
    if offset is None:
        offset = (pitch - gap - _FITS[f"{band},{cross_section}"]["core_width_um"]) / 2
    offset = jnp.asarray(offset)
    if bend_radius is None:
        bend_radius = (dx**2 + offset**2) / (4 * offset)
        arm = _bend_s_length(dx, offset)
    else:
        dx = None
        arm = 2 * bend_radius * jnp.arccos(1 - offset / (2 * bend_radius))
    t = _STRAIGHT[band, cross_section](wl=wl, length=length + 2 * arm)["o1", "o2"]
    coupling = _directional_coupler_no_phase(
        wl=wl,
        coupler_length=length,
        gap=gap,
        offset=offset,
        bend_radius=bend_radius,
        dx=dx,
        width=width,
        cross_section=cross_section,
        band=band,
    )
    t = jnp.where(with_euler, jnp.nan, t)
    return {ports: field * t for ports, field in coupling.items()}


def _coupler_ring_coupling_area(
    *,
    wl: float = 1.55,
    gap: float = 0.1,
    radius: float = 5.0,
    length_x: float = 1.0,
    loss_dB: float = 0.0,
    cross_section: str = "strip",
    band: str = "cband",
    p: float = 0.0,
    extension: float | None = None,
) -> SDict:
    """Include propagation along the common straight coupling section."""
    fit = _FITS[f"{band},{cross_section}"]
    phase = _coupling_phase(fit, wl, gap, length_x, radius, p=p, extension=extension)
    t = _STRAIGHT[band, cross_section](wl=wl, length=length_x)["o1", "o2"]
    return _coupler_fields(
        phase, t * jnp.where(loss_dB >= 0, 10 ** (-loss_dB / 20), jnp.nan)
    )


def _coupler_ring(
    *,
    wl: float = 1.55,
    gap: float = TECH.gap_strip,
    radius: float = TECH.radius_strip,
    length_x: float = 4.0,
    length_extension: float = 10.0,
    p: float | None = None,
    bend: str = "bend_euler",
    wl0: float = 0,
    loss_dB: float = 0.0,
    cross_section: str = "strip",
    band: str = "cband",
) -> SDict:
    """Each bus port contributes a straight extension and each ring port a bend."""
    bus = _STRAIGHT[band, cross_section](wl=wl, length=length_extension)["o1", "o2"]
    if bend == "bend_circular":
        p = 0.0 if p is None else jnp.where(p == 0, 0.0, jnp.nan)
        turn = _CIRCULAR[band](wl=wl, radius=radius, cross_section=cross_section)
    else:
        p = 0.5 if p is None else p
        turn = _EULER[band](wl=wl, radius=radius, p=p, cross_section=cross_section)
    field = turn["o1", "o2"]
    c = _coupler_ring_coupling_area(
        wl=wl,
        gap=gap,
        radius=radius,
        length_x=length_x,
        p=p,
        extension=length_extension,
        loss_dB=loss_dB,
        cross_section=cross_section,
        band=band,
    )
    response = sax.reciprocal(
        {
            ("o1", "o4"): bus * c["o1", "o4"] * bus,
            ("o1", "o3"): bus * c["o1", "o3"] * field,
            ("o2", "o4"): field * c["o2", "o4"] * bus,
            ("o2", "o3"): field * c["o2", "o3"] * field,
        }
    )
    valid = (
        (length_extension >= 0)
        & (length_x + length_extension > 0)
        & (p >= 0)
        & (p <= 1)
        & ((wl0 == 0) | (wl0 == _FITS[f"{band},{cross_section}"]["wl0"]))
    )
    return _supported_response(response, valid)


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Return the shared coupler models keyed by model name."""
    return {
        "directional_coupler_no_phase": _directional_coupler_no_phase,
        "directional_coupler": _directional_coupler,
        "coupler_ring_coupling_area": _coupler_ring_coupling_area,
        "coupler_ring": _coupler_ring,
        "coupler_strip": _directional_coupler,
        "coupler_rib": _directional_coupler,
        "coupler": _directional_coupler,
    }
