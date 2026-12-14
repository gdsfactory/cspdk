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
from jax.scipy.interpolate import RegularGridInterpolator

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
_sax_straight = _optical_model(sm.straight, 1, 1)
_grating_model = _optical_model(sm.grating_coupler, 1, 1)


def _valid_path(length, loss):
    """A passive guide cannot amplify by reversing its length or attenuation."""
    length, loss = jnp.asarray(length), jnp.asarray(loss)
    return (length >= 0) & (loss >= 0) & jnp.isfinite(length) & jnp.isfinite(loss)


@wraps(sm.straight)
def _straight_model(*, length=10.0, loss_dB_cm=0.0, **kwargs):
    valid = _valid_path(length, loss_dB_cm)
    return _sax_straight(
        length=jnp.where(valid, length, jnp.nan), loss_dB_cm=loss_dB_cm, **kwargs
    )


def _mmi_envelope(wl, wl0, fwhm):
    """Field envelope with a power FWHM in µm, independent of sweep sampling."""
    detuning = (jnp.asarray(wl) - wl0) / fwhm
    return jnp.where((wl0 > 0) & (fwhm > 0), jnp.exp2(-2 * detuning**2), jnp.nan)


def _mmi1x2_model(
    *, wl, wl0, fwhm, loss_dB, cutback: tuple[float, float] | None = None
) -> sax.SDict:
    """Use upper and lower path insertion losses or an equal split with excess loss."""
    field = _mmi_envelope(wl, wl0, fwhm)
    if loss_dB is None and cutback is not None:
        upper, lower = (field * 10 ** (-db / 20) for db in cutback)
    else:
        loss = 0.3 if loss_dB is None else loss_dB
        upper = lower = jnp.where(
            loss >= 0, field * 10 ** (-loss / 20) / 2**0.5, jnp.nan
        )
    return sax.reciprocal({("o1", "o2"): upper, ("o1", "o3"): lower})


def _mmi2x2_model(
    *,
    wl,
    wl0,
    fwhm,
    loss_dB=None,
    shift=0.0,
    loss_dB_cross=None,
    loss_dB_thru=None,
    splitting_ratio_cross=0.5,
    splitting_ratio_thru=0.5,
    cutback: dict[tuple[str, str], float] | None = None,
) -> sax.SDict:
    """Apply controls to the drawn paths, preserving SAX's nominal quadrature."""
    common = 0.3 if loss_dB is None else loss_dB
    cross = common if loss_dB_cross is None else loss_dB_cross
    bar = common if loss_dB_thru is None else loss_dB_thru
    valid = (
        (cross >= 0)
        & (bar >= 0)
        & (splitting_ratio_cross >= 0)
        & (splitting_ratio_thru >= 0)
        & (splitting_ratio_cross + splitting_ratio_thru <= 1)
    )
    # Measured insertion losses already include the split. A numeric loss
    # or a custom split replaces them, including under JAX tracing.
    if loss_dB is not None or loss_dB_cross is not None or loss_dB_thru is not None:
        cutback = None
    equal = (splitting_ratio_cross == 0.5) & (splitting_ratio_thru == 0.5)
    cross_power = splitting_ratio_cross * 10 ** (-cross / 10)
    bar_power = splitting_ratio_thru * 10 ** (-bar / 10)
    cross_field = _mmi_envelope(wl, wl0 + shift, fwhm)
    bar_field = 1j * _mmi_envelope(wl, wl0, fwhm)

    def amplitude(pair, power):
        if cutback is not None:
            power = jnp.where(equal, 10 ** (-cutback[pair] / 10), power)
        return jnp.sqrt(jnp.where(valid, power, jnp.nan))

    fields = {}
    for pair in (("o1", "o3"), ("o2", "o4")):
        fields[pair] = cross_field * amplitude(pair, cross_power)
    for pair in (("o1", "o4"), ("o2", "o3")):
        fields[pair] = bar_field * amplitude(pair, bar_power)
    return sax.reciprocal(fields)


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


def _matches_dimension(value: Any, nominal: float) -> jnp.ndarray:
    """Allow rounding when converting layout dimensions to µm, well below one DBU."""
    return jnp.abs(jnp.asarray(value) - nominal) < 1e-9


def _mmi_presets(*cells: Callable) -> dict[str, dict]:
    """Read band presets once without activating a PDK or building any masks."""
    presets = {}
    for cell in cells:
        defaults = {k: v.default for k, v in inspect.signature(cell).parameters.items()}
        presets[defaults.pop("cross_section")] = defaults
    return presets


def _mmi_response(
    response: sax.SDict, preset: dict, width: float, settings: Mapping[str, Any]
) -> sax.SDict:
    """Use the nominal MMI only. An omitted dimension inherits its band preset."""
    valid = True
    for key, nominal in preset.items():
        value = settings[key]
        if value is not None:
            target = width if key == "width" else nominal
            valid = valid & _matches_dimension(value, target)
    return _supported_response(response, valid)


def _coupler_fields(phase: Any, transmission: Any = 1.0) -> sax.SDict:
    """Preserve the sign of each field through successive coupling nulls."""
    through = jnp.cos(phase) * transmission
    cross = 1j * jnp.sin(phase) * transmission
    return sax.reciprocal(
        {
            ("o1", "o4"): through,
            ("o1", "o3"): cross,
            ("o2", "o4"): cross,
            ("o2", "o3"): through,
        }
    )


def _fem_coupler(
    straight: Callable, tables: Mapping[str, dict]
) -> Callable[..., sax.SDict]:
    """Bind the even and odd TE phase coefficients to each uncoupled guide."""
    interpolators = {}
    for name, table in tables.items():
        grid = jnp.array(table["wavelengths"]), jnp.array(table["gaps"])
        # Splitting falls nearly exponentially with gap. Interpolate only
        # those two terms in log space and keep the mean correction signed.
        data = jnp.array(table["phases"])
        interpolators[name] = RegularGridInterpolator(
            grid, data.at[..., :2].set(jnp.log(data[..., :2]))
        )

    def coupler(wl, *, cross_section, loss_dB, length, gap, dx, dy) -> sax.SDict:
        name, _ = _waveguide_spec(cross_section)
        if name not in tables:
            raise ValueError(f"No directional coupler model for {name!r}")
        table = tables[name]
        span = table["span"]
        interpolate = interpolators[name]
        wl = _table_coordinate(wl, interpolate.grid[0])
        gap = _table_coordinate(gap, interpolate.grid[1])
        terms = interpolate((wl, gap))
        phase = jnp.exp(terms[..., 0]) * length + jnp.exp(terms[..., 1])
        shift = terms[..., 2] * length + terms[..., 3]
        offset = (dy - table["width"] - gap) / 2
        path = length + 2 * _bend_s_length(span, offset)
        # loss_dB is the lumped device loss. Use the straight for phase only.
        reference = straight(wl=wl, length=path, cross_section=name, loss=0)["o1", "o2"]
        valid = _matches_dimension(dy, table["dy"]) & (length >= 0) & (loss_dB >= 0)
        if dx is not None:
            valid = valid & _matches_dimension(dx, span)
        field = reference * jnp.exp(1j * shift) * 10 ** (-loss_dB / 20)
        return _coupler_fields(phase, jnp.where(valid, field, jnp.nan))

    return coupler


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
    u = sp[..., None] / np.sqrt(2)
    t = u * (_GL_NODES + 1) / 2
    w = u * _GL_WEIGHTS / 2
    xp = np.sqrt(2) * jnp.sum(w * jnp.cos(t**2), axis=-1)
    yp = np.sqrt(2) * jnp.sum(w * jnp.sin(t**2), axis=-1)
    # Midpoint of the symmetric curve (end of the half arc at alpha/2).
    x1 = rp * (jnp.sin(alpha / 2) - jnp.sin(p * alpha / 2)) + xp
    y1 = rp * (jnp.cos(p * alpha / 2) - jnp.cos(alpha / 2)) + yp
    r_eff = (x1 * jnp.cos(alpha / 2) + y1 * jnp.sin(alpha / 2)) / jnp.sin(alpha / 2)
    s0 = 2 * sp + rp * alpha * (1 - p)
    return jnp.where(straight, radius * angle_rad, s0 * radius / r_eff)


def _bend_s_length(dx: Any, dy: Any, npoints: int = 99) -> Any:
    """Match the length of the sampled cubic Bezier in gf.components.bend_s."""
    dx, dy = jnp.asarray(dx)[..., None], jnp.asarray(dy)[..., None]
    t = np.linspace(0, 1, npoints)
    x = (3 * (1 - t) ** 2 * t + 3 * (1 - t) * t**2) * dx / 2 + t**3 * dx
    y = (3 * (1 - t) * t**2 + t**3) * dy
    return jnp.sum(jnp.hypot(jnp.diff(x), jnp.diff(y)), axis=-1)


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
