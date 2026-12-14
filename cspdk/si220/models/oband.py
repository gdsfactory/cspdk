"""SAX models for Sparameter circuit simulations."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax.numpy as jnp
import sax
from numpy.typing import NDArray

from cspdk._models import _bend_s_length, _euler_length, _straight_model

from . import gratings, waveguides

FloatArray = NDArray[jnp.floating]
Float = float | FloatArray

################
# Straights
################

# loss_dB_cm: placeholder equal to C-band until measured O-band data is available
_straight_strip = partial(
    _straight_model,
    length=10.0,
    loss_dB_cm=3.0,
    wl0=1.31,
    neff=2.56,
    ng=4.34,
)

_straight_rib = partial(
    _straight_model,
    length=10.0,
    loss_dB_cm=3.0,
    wl0=1.31,
    neff=2.72,
    ng=3.98,
)


def _straight(
    *,
    wl: Float = 1.31,
    length: float = 10.0,
    loss_dB_cm: float = 3.0,
    cross_section: str = "strip",
) -> sax.SDict:
    """Straight waveguide model."""
    wl = jnp.asarray(wl)  # type: ignore
    fs = {
        "strip": _straight_strip,
        "rib": _straight_rib,
    }
    f = fs[cross_section]
    return f(
        wl=wl,  # type: ignore
        length=length,
        loss_dB_cm=loss_dB_cm,
    )


################
# Bends
################


def _wire_corner(*, wl: Float = 1.31) -> sax.SDict:
    """Wire corner model."""
    wl = jnp.asarray(wl)  # type: ignore
    zero = jnp.zeros_like(wl)
    return sax.reciprocal({("e1", "e2"): zero})


def _bend_s(
    *,
    wl: Float = 1.31,
    size: tuple[float, float] = (11.0, 1.8),
    length: float | None = None,
    loss_dB_cm: float = 3.0,
    cross_section="strip",
) -> sax.SDict:
    """Bend S model.

    ``length=None`` is the drawn Bezier S-bend's path length (``_bend_s_length``, the
    99-point polyline ``gf.components.bend_s`` reports); pass ``length`` to override.
    """
    path_length = length if length is not None else _bend_s_length(size[0], size[1])
    return _straight(
        wl=wl,
        length=path_length,
        loss_dB_cm=loss_dB_cm,
        cross_section=cross_section,
    )


def _bend_euler(
    *,
    wl: Float = 1.31,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    length: float | None = None,
    loss_dB_cm: float = 3.0,
    cross_section="strip",
) -> sax.SDict:
    """Euler bend model.

    Layout netlists pass ``radius``, ``angle`` and ``p`` but not the path length, so the
    length defaults to that of the drawn Euler bend (``_euler_length``); pass ``length``
    to override. ``radius=None`` is the cross-section radius, like the cell.
    """
    r = waveguides._BEND_RADIUS[cross_section] if radius is None else radius
    path_length = length if length is not None else _euler_length(r, angle, p)
    return _straight(
        wl=wl,
        length=path_length,
        loss_dB_cm=loss_dB_cm,
        cross_section=cross_section,
    )


_bend_euler_strip = partial(_bend_euler, cross_section="strip")
_bend_euler_rib = partial(_bend_euler, cross_section="rib")


################
# Transitions
################


def _taper(
    *,
    wl: Float = 1.31,
    length: float = 10.0,
    loss_dB_cm: float = 0.0,
    cross_section="strip",
) -> sax.SDict:
    """Taper model."""
    # ``length`` is a cell setting (``taper(length=...)``), so a layout netlist carries it
    # and this default is only the fallback for a circuit that sets nothing.
    # TODO: take width1 and width2 into account.
    return _straight(
        wl=wl,
        length=length,
        loss_dB_cm=loss_dB_cm,
        cross_section=cross_section,
    )


_taper_rib = partial(_taper, cross_section="rib")


def _taper_strip_to_ridge(
    *,
    wl: Float = 1.31,
    length: float = 10.0,
    loss_dB_cm: float = 0.0,
    cross_section="strip",
) -> sax.SDict:
    """Taper strip to ridge model."""
    # ``length`` is a cell setting (``taper_strip_to_ridge(length=...)``), so a layout
    # netlist carries it; this default is the fallback for a circuit that sets nothing.
    # TODO: take w_slab1 and w_slab2 into account.
    return _straight(
        wl=wl,
        length=length,
        loss_dB_cm=loss_dB_cm,
        cross_section=cross_section,
    )


_trans_rib10 = partial(_taper_strip_to_ridge, length=10.0)
_trans_rib20 = partial(_taper_strip_to_ridge, length=20.0)
_trans_rib50 = partial(_taper_strip_to_ridge, length=50.0)

# MMIs, crossings and the other Cornerstone components: see foundry.py.

################
# Imported
################


# Same heater as the C-band model, with the O-band strip waveguide's indices.
_straight_heater_metal = partial(
    waveguides._straight_heater_metal, wl=1.31, wl0=1.31, neff=2.56, ng=4.34
)
_straight_heater_meander = _straight_heater_metal


################
# Models Dict
################


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Return the O-band models keyed by model name."""
    from . import couplers

    return {
        "straight_strip": _straight_strip,
        "straight_rib": _straight_rib,
        "straight": _straight,
        "wire_corner": _wire_corner,
        "bend_s": _bend_s,
        "bend_euler": _bend_euler,
        "bend_euler_strip": _bend_euler_strip,
        "bend_euler_rib": _bend_euler_rib,
        "taper": _taper,
        "taper_rib": _taper_rib,
        "taper_strip_to_ridge": _taper_strip_to_ridge,
        "trans_rib10": _trans_rib10,
        "trans_rib20": _trans_rib20,
        "trans_rib50": _trans_rib50,
        **{
            name: partial(model, band="oband", wl=1.31)
            for name, model in couplers.get_models().items()
        },
        **gratings.get_models("oband"),
        "straight_heater_metal": _straight_heater_metal,
        "straight_heater_meander": _straight_heater_meander,
    }
