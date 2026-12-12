"""SAX models for the fundamental Ge-on-Si TE mode near 3.8 um.

The rib indices come from a second-order Femwell solve with vertical walls,
air cladding and a silicon substrate. The 3.2 um rib sits in a 3 um Ge film.
Two 20 um trenches leave a 1.2 um Ge floor. The material indices at 3.8 um
are 4.0276 for Ge (Icenogle 1976) and 3.4239 for Si (Li 1993, 293 K), from
the Tidy3D material library. The selected TE mode carries 97% of its power
in the rib. Modes of the unetched Ge beyond the trenches have higher indices
but negligible rib confinement.

The effective index is 3.9529 and the group index is 4.144 (central
difference at ±10 nm). SAX uses first-order dispersion around 3.8 um.
The 5 dB/cm loss assumption comes from the straight strip qualification
target in MPW #7, table 3. Rib loss needs experimental characterisation.
The Y and directional coupler simulations span 3.68 to 3.92 um. Facet
overlap remains a single-wavelength estimate at 3.8 um.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import sax
from jax.scipy.interpolate import RegularGridInterpolator
from numpy.typing import NDArray

from cspdk._models import _bend_s_length, _euler_length, _sdict_models, _straight_model
from cspdk.ge_on_si._bpm_data import COUPLER_MODES, Y_TRANSFER
from cspdk.ge_on_si._ysplitter import (
    ARM_SPAN,
    COUPLER_LENGTHS,
    GAPS,
    TAPER_LENGTHS,
    WAVELENGTHS,
)

FloatArray = NDArray[jnp.floating]
Float = float | FloatArray

WL0 = 3.8
NEFF = 3.9529
NG = 4.144
LOSS_DB_CM = 5.0
RADIUS = 300.0  # xs_rib default radius (foundry bend centre-line radius)


################
# Straights
################


def straight(
    *,
    wl: Float = WL0,
    length: float = 10.0,
    loss: float = LOSS_DB_CM,
    cross_section: str = "xs_rib",
) -> sax.SDict:
    """Propagate the fundamental TE mode along the 3.2 um Ge rib.

    Override ``loss`` with a measured value for your process. Changing the
    layout width or cross-section does not recompute the mode indices.

    Args:
        wl: Wavelength in um.
        length: Length of the waveguide in um.
        loss: Propagation loss in dB/cm.
        cross_section: Layout setting. The indices assume xs_rib.
    """
    del cross_section
    return _straight_model(
        wl=jnp.asarray(wl),
        length=length,
        loss_dB_cm=loss,
        wl0=WL0,
        neff=NEFF,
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
    cross_section: str = "xs_rib",
) -> sax.SDict:
    """Apply straight-rib propagation along a circular arc.

    The 90 degree default matches the foundry geometry. Bend radiation
    and transitions between straight and curved modes are omitted.

    Args:
        wl: Wavelength in um.
        radius: Centre-line radius in um (defaults to the 300 um xs_rib radius).
        angle: Bend angle in degrees.
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the bend.
    """
    radius = RADIUS if radius is None else radius
    length = radius * jnp.deg2rad(jnp.abs(angle))
    return straight(wl=wl, length=length, loss=loss, cross_section=cross_section)


def bend_euler(
    *,
    wl: Float = WL0,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    loss: float = LOSS_DB_CM,
    cross_section: str = "xs_rib",
) -> sax.SDict:
    """Apply straight-rib propagation along the Euler bend centreline.

    The effective radius sets the footprint. The minimum local radius
    can be smaller. The model omits bend radiation.

    Args:
        wl: Wavelength in um.
        radius: Effective radius in um (defaults to the 300 um xs_rib radius).
        angle: Bend angle in degrees.
        p: Fraction of the bend following Euler curves, from 0 to 1.
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the bend.
    """
    radius = RADIUS if radius is None else radius
    length = _euler_length(radius, angle, p)
    return straight(wl=wl, length=length, loss=loss, cross_section=cross_section)


def bend_s(
    *,
    wl: Float = WL0,
    size: tuple[float, float] = (100.0, 5.0),
    loss: float = LOSS_DB_CM,
    cross_section: str = "xs_rib",
) -> sax.SDict:
    """Apply straight-rib propagation over the sampled Bézier centreline.

    The model follows the layout's 99-point curve and omits bend radiation.

    Args:
        wl: Wavelength in um.
        size: S-bend (dx, dy) in um.
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the bend.
    """
    length = _bend_s_length(size[0], size[1])
    return straight(wl=wl, length=length, loss=loss, cross_section=cross_section)


################
# Transitions
################


def taper(
    *,
    wl: Float = WL0,
    length: float = 10.0,
    loss: float = LOSS_DB_CM,
    cross_section: str = "xs_rib",
) -> sax.SDict:
    """Approximate a taper by a uniform 3.2 um rib of the same length.

    The end widths have no effect on phase or loss. Use ``edge_coupler``
    for the experimental facet taper with a width-dependent phase estimate.

    Args:
        wl: Wavelength in um.
        length: Length of the taper in um.
        loss: Propagation loss in dB/cm.
        cross_section: Cross section of the taper.
    """
    return straight(wl=wl, length=length, loss=loss, cross_section=cross_section)


def edge_coupler(
    *,
    wl: Float = WL0,
    taper_length: float = 500.0,
    facet_width: float = 10.5,
    facet_length: float = 50.0,
    loss: float = LOSS_DB_CM,
) -> sax.SDict:
    """Estimate TE coupling from the rib (o1) to a Gaussian at the facet (o2).

    scripts/ge_on_si_facet_modes.py computes the squared field overlap with
    a centred Gaussian of 8 um mode-field diameter at 3.8 um. The reference
    plane is the drawn tip, including the dicing allowance. The taper is
    assumed adiabatic, so changing its length cannot predict conversion loss.
    Reflection, alignment errors and higher-order modes are excluded.
    Unsupported dimensions return NaN. This model awaits foundry validation.

    Args:
        wl: wavelength in um.
        taper_length: positive linear taper length in um.
        facet_width: simulated facet width in um, from 10 to 11.
        facet_length: constant-width length in um, at least the 35 um bleed.
        loss: assumed propagation loss in dB/cm.
    """
    widths = jnp.array([10.0, 10.5, 11.0])
    overlap = jnp.interp(
        facet_width,
        widths,
        jnp.array([0.530734, 0.532668, 0.533247]),
        left=jnp.nan,
        right=jnp.nan,
    )
    taper_index = jnp.interp(
        facet_width, widths, jnp.array([3.977038, 3.977622, 3.978155])
    )
    facet_index = jnp.interp(
        facet_width, widths, jnp.array([3.985351, 3.985740, 3.986078])
    )
    valid = (taper_length > 0) & (facet_length >= 35)
    total = jnp.where(valid, taper_length + facet_length, jnp.nan)
    propagation = _straight_model(
        wl=jnp.asarray(wl),
        length=total,
        loss_dB_cm=loss,
        wl0=WL0,
        neff=(taper_index * taper_length + facet_index * facet_length) / total,
        ng=NG,
    )
    return {pair: jnp.sqrt(overlap) * s for pair, s in propagation.items()}


# All excess phases lie on the same branch, relative to a straight rib
# spanning the footprint at the corresponding wavelength.
_Y_TRANSFER = RegularGridInterpolator(
    (jnp.array(WAVELENGTHS), jnp.array(TAPER_LENGTHS), jnp.array(GAPS)),
    jnp.array(Y_TRANSFER),
)


def ysplitter(
    *,
    wl: Float = WL0,
    taper_length: float = 40.0,
    gap: float = 0.8,
    loss: float = LOSS_DB_CM,
) -> sax.SDict:
    """Split o1 into equal upper (o2) and lower (o3) TE amplitudes.

    The scalar beam propagation table gives excess phase and total
    fundamental power versus wavelength, flare length and gap. Divide
    the power equally and apply rib propagation over the footprint.
    The model omits reflection and output-to-output coupling. Inputs
    outside the table return NaN. This model awaits foundry validation.

    Args:
        wl: wavelength in um, from 3.68 to 3.92.
        taper_length: flare length in um, 30 to 50.
        gap: notch width in um, 0.7 to 1.
        loss: additional assumed propagation loss in dB/cm.
    """
    transfer = _Y_TRANSFER((wl, taper_length, gap))
    propagation = straight(wl=wl, length=taper_length + ARM_SPAN, loss=loss)
    arm = (
        propagation["o1", "o2"]
        * jnp.sqrt(transfer[..., 0] / 2)
        * jnp.exp(1j * transfer[..., 1])
    )
    return sax.reciprocal({("o1", "o2"): arm, ("o1", "o3"): arm})


# Interpolating complex modal weights and phase slopes before propagation
# preserves the length-dependent beating of all four modes.
_COUPLER_MODES = RegularGridInterpolator(
    (jnp.array(WAVELENGTHS), jnp.array(GAPS)),
    jnp.array(COUPLER_MODES),
)


def coupler(
    *,
    wl: Float = WL0,
    length: float = 155.0,
    gap: float = 1.0,
    loss: float = LOSS_DB_CM,
) -> sax.SDict:
    """Estimate TE through (o1 to o4) and cross (o1 to o3) amplitudes.

    Interpolate the two fan transitions and four guided mode phase slopes
    in wavelength and gap, then propagate over the parallel section. The scalar
    calculation omits reflections, vertical radiation, polarisation conversion
    and coupling back from radiation modes in the straight interaction region.
    The nominal 49.8% cross fraction applies at 3.8 um. Out-of-range wavelengths
    or dimensions return NaN. This model awaits foundry validation.

    Args:
        wl: wavelength in um, from 3.68 to 3.92.
        length: parallel section length in um, 60 to 210.
        gap: edge-to-edge spacing in um, 0.7 to 1.
        loss: assumed propagation loss in dB/cm over the full footprint.
    """
    modes = _COUPLER_MODES((wl, gap))
    length = jnp.asarray(length)
    valid = (length >= COUPLER_LENGTHS[0]) & (length <= COUPLER_LENGTHS[1])
    reference = straight(wl=wl, length=length + 2 * ARM_SPAN, loss=loss)["o1", "o2"]
    propagation = jnp.where(valid, reference, jnp.nan)
    weights = modes[..., 1] + 1j * modes[..., 2]
    terms = weights * jnp.exp(1j * modes[..., 0] * length[..., None])
    # Mirroring the output reverses the sign of each odd mode.
    through = propagation * jnp.sum(terms, axis=-1)
    cross = propagation * jnp.sum(terms * jnp.array([1, -1, 1, -1]), axis=-1)
    return sax.reciprocal(
        {
            ("o1", "o4"): through,
            ("o2", "o3"): through,
            ("o1", "o3"): cross,
            ("o2", "o4"): cross,
        }
    )


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Returns a dictionary of all models in this module."""
    return _sdict_models(globals())


if __name__ == "__main__":
    for name, model in get_models().items():
        print(name, model())
