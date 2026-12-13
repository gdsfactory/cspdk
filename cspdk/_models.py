"""Private helpers shared by the flavour SAX models.

Path lengths are written with ``jax.numpy`` and have no Python branching on
their arguments, so circulax and ``jax.jit`` can trace every setting.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from functools import partial, wraps
from typing import Any

import jax.numpy as jnp
import numpy as np
import sax
import sax.models as sm

# 32-point Gauss-Legendre rule for the Fresnel integrals of the Euler bend.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(32)


def _optical_model(model: Callable, inputs: int, outputs: int) -> Callable:
    """Normalize SAX ports without changing its process-wide naming strategy.

    Translate input/output and zero-based optical keys, preserving one-based
    optical keys. Inspect the returned keys because jitted models may retain
    a naming convention cached before the current strategy was selected.
    """
    count = inputs + outputs
    port_map = {f"in{i}": f"o{i + 1}" for i in range(inputs)}
    port_map.update({f"out{i}": f"o{count - i}" for i in range(outputs)})
    zero_based = port_map | {f"o{i}": f"o{i + 1}" for i in range(count)}

    @wraps(model)
    def optical(*args, **kwargs):
        result = model(*args, **kwargs)
        mapping = zero_based if any("o0" in pair for pair in result) else port_map
        return {
            (mapping.get(p, p), mapping.get(q, q)): value
            for (p, q), value in result.items()
        }

    return optical


# All flavours use the same optical port order. Each PDK supplies its own
# wavelength, loss and waveguide parameters when calling these models.
_straight_model = _optical_model(sm.straight, 1, 1)
_grating_model = _optical_model(sm.grating_coupler, 1, 1)
_mmi1x2_model = _optical_model(sm.mmi1x2, 1, 2)
_mmi2x2_model = _optical_model(sm.mmi2x2, 2, 2)


def _table_coordinate(value: Any, grid: jnp.ndarray) -> jnp.ndarray:
    """Map each endpoint in the input precision to its exact table coordinate."""
    x = jnp.asarray(value)
    coordinate = x.astype(grid.dtype)
    if jnp.issubdtype(x.dtype, jnp.floating) and x.dtype != grid.dtype:
        # For example, float32 can round 0.7 below the Ge gap grid and
        # 3.92 above its wavelength grid. Preserve the derivative.
        for endpoint in (grid[0], grid[-1]):
            rounded = endpoint.astype(x.dtype)
            coordinate += jnp.where(x == rounded, endpoint - rounded, 0.0)
    return coordinate


def _supported_response(response: sax.SDict, valid: Any) -> sax.SDict:
    """Return NaN at unsupported sweep points while preserving the model ports."""
    return {ports: jnp.where(valid, t, jnp.nan) for ports, t in response.items()}


def _coupler_estimate(centre: float, nominal_gap: float) -> Callable[..., sax.SDict]:
    """Keep the SAX splitter controls for band aliases without extrapolating geometry."""

    def estimate(
        wl: sax.FloatArrayLike = centre,
        wl0: sax.FloatArrayLike = centre,
        fwhm: sax.FloatArrayLike = 0.2,
        loss_dB: sax.FloatArrayLike = 0.3,
        shift: sax.FloatArrayLike = 0.0,
        loss_dB_cross: sax.FloatArrayLike | None = None,
        loss_dB_thru: sax.FloatArrayLike | None = None,
        splitting_ratio_cross: sax.FloatArrayLike = 0.5,
        splitting_ratio_thru: sax.FloatArrayLike = 0.5,
        *,
        gap: float = nominal_gap,
        length: float = 20.0,
    ) -> sax.SDict:
        """Estimate only the nominal coupling region. No gap sweep data is available."""
        response = _mmi2x2_model(
            wl=jnp.asarray(wl),
            wl0=wl0,
            fwhm=fwhm,
            loss_dB=loss_dB,
            shift=shift,
            loss_dB_cross=loss_dB_cross,
            loss_dB_thru=loss_dB_thru,
            splitting_ratio_cross=splitting_ratio_cross,
            splitting_ratio_thru=splitting_ratio_thru,
        )
        valid = (gap == nominal_gap) & (length == 20.0)
        return _supported_response(response, valid)

    return estimate


# Foundry grating data give the 1 dB full width. SAX takes the power FWHM.
_ONE_DB_PER_FWHM = float(np.sqrt(np.log(10**0.1) / np.log(2)))


WaveguideSpec = str | Mapping[str, Any]


def _waveguide_spec(
    cross_section: WaveguideSpec, radius: float | None = None
) -> tuple[str, float | None]:
    """Read a named waveguide and its bend radius from layout settings.

    A cell's explicit radius overrides the cross-section default. Only radius
    settings leave the mode-solved profile unchanged. Resolve the name locally
    so simulation does not depend on which layout PDK happens to be active.
    """
    if isinstance(cross_section, str):
        return cross_section, radius
    if not isinstance(cross_section, Mapping):
        raise ValueError("Expected a named cross_section or a layout settings mapping")
    name = cross_section.get("cross_section")
    settings = cross_section.get("settings", {})
    if not isinstance(name, str) or not isinstance(settings, Mapping):
        raise ValueError(f"Invalid waveguide cross_section={cross_section!r}")
    unsupported = settings.keys() - {"radius", "radius_min"}
    if unsupported:
        raise ValueError(
            f"No {name} waveguide model for cross_section settings {sorted(unsupported)}"
        )
    return name, settings.get("radius") if radius is None else radius


def _soi_rectangular_grating(
    default_xs: str,
    templates: Mapping[str, Mapping[str, float]],
    spectra: Mapping[str, Mapping[str, float]],
) -> Callable[..., sax.SDict]:
    """Bind the 60-tooth Si340 or Si500 mask to its band-specific fit."""

    def grating_coupler_rectangular(
        wl: sax.FloatArrayLike = 1.55,
        cross_section: WaveguideSpec = default_xs,
        *,
        period: float | None = None,
        n_periods: int = 60,
        fill_factor: float | None = None,
        length_taper: float = 350.0,
        width_grating: float = 10.0,
        length_grating: float = 42.0,
        grating_offset: float | None = None,
        teeth_overhang: float = 0.5,
        wavelength: float | None = None,
        wl0: float | None = None,
        loss: float | None = None,
        bandwidth: float | None = None,
        reflection: float = 0.0,
        reflection_fiber: float = 0.0,
    ) -> sax.SDict:
        """Use the nominal mask only. A change in the drawn teeth returns NaN."""
        name, _ = _waveguide_spec(cross_section)
        if name not in templates:
            raise ValueError(f"No rectangular grating model for {name!r}")
        mask = templates[name]
        fit = spectra[name]
        # Layout netlists round the fill fraction to three decimal places.
        # Compare the etched width on the same 1 nm grid as the layout.
        pitch_nm = mask["period"] * 1000
        valid = (
            (period is None or period == mask["period"])
            & (
                fill_factor is None
                or jnp.rint(pitch_nm * fill_factor)
                == round(pitch_nm * mask["fill_factor"])
            )
            & (grating_offset is None or grating_offset == mask["grating_offset"])
            & (wavelength is None or wavelength == mask["wavelength"])
            & (n_periods == 60)
            & (length_taper == 350.0)
            & (width_grating == 10.0)
            & (length_grating == 42.0)
            & (teeth_overhang == 0.5)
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

    return grating_coupler_rectangular


def _euler_length(radius: Any, angle: Any, p: Any) -> Any:
    """Length of gf.path.euler(use_eff=True) with angle in degrees.

    Scale the unit clothoid/arc/clothoid curve to match an arc of the
    requested radius. The Euler fraction p tends to zero for a circular arc.
    """
    angle_rad = jnp.deg2rad(jnp.abs(angle))
    # A zero-angle bend has zero length; evaluate the curve at a safe angle
    # instead so neither the value nor its gradient becomes 0/0.
    straight = angle_rad < 1e-9
    alpha = jnp.where(straight, 1.0, angle_rad)
    p = jnp.clip(p, 1e-12, 1.0)
    sp = jnp.sqrt(p * alpha)
    rp = 1 / sp
    # Clothoid end point: sqrt(2) * int_0^u (cos t^2, sin t^2) dt, u = sp/sqrt(2).
    u = sp / np.sqrt(2)
    t = u * (_GL_NODES + 1) / 2
    w = u * _GL_WEIGHTS / 2
    xp = np.sqrt(2) * jnp.sum(w * jnp.cos(t**2))
    yp = np.sqrt(2) * jnp.sum(w * jnp.sin(t**2))
    # Midpoint of the symmetric curve (end of the half arc at alpha/2).
    x1 = rp * (jnp.sin(alpha / 2) - jnp.sin(p * alpha / 2)) + xp
    y1 = rp * (jnp.cos(p * alpha / 2) - jnp.cos(alpha / 2)) + yp
    r_eff = (x1 * jnp.cos(alpha / 2) + y1 * jnp.sin(alpha / 2)) / jnp.sin(alpha / 2)
    s0 = 2 * sp + rp * alpha * (1 - p)
    return jnp.where(straight, radius * angle_rad, s0 * radius / r_eff)


def _bend_s_length(dx: Any, dy: Any, npoints: int = 99) -> Any:
    """Match the length of the sampled cubic Bezier in gf.components.bend_s."""
    t = np.linspace(0, 1, npoints)
    x = (3 * (1 - t) ** 2 * t + 3 * (1 - t) * t**2) * dx / 2 + t**3 * dx
    y = (3 * (1 - t) * t**2 + t**3) * dy
    return jnp.sum(jnp.hypot(jnp.diff(x), jnp.diff(y)))


def _sdict_models(
    namespace: Mapping[str, Any], exclude: Iterable[str] = ()
) -> dict[str, Callable]:
    """Discover public SAX models by their SDict return annotation."""
    exclude = set(exclude)
    models = {}
    for name, func in list(namespace.items()):
        if name.startswith("_") or name in exclude or not callable(func):
            continue
        _func = func
        while isinstance(_func, partial):
            _func = _func.func
        try:
            sig = inspect.signature(_func)
        except (ValueError, TypeError):
            continue
        if (
            sig.return_annotation == sax.SDict
            or str(sig.return_annotation).lower().split(".")[-1] == "sdict"
        ):
            models[name] = func
    return models
