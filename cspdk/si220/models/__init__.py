"""SAX models for Sparameter circuit simulations."""

from __future__ import annotations

import inspect
from collections.abc import Callable

import gdsfactory as gf
import jax.numpy as jnp
import sax
from gdsfactory.typings import ComponentSpec, CrossSectionSpec
from numpy.typing import NDArray

from cspdk._models import _matches_dimension, _supported_response, _waveguide_spec
from cspdk.si220.tech import _LENGTH_STRAIGHT_RIB, _MMI_DEFAULTS, TECH, get_band, is_rib

from . import couplers, foundry, gratings, oband, waveguides

FloatArray = NDArray[jnp.floating]
Float = float | FloatArray


################
# Band dispatch
################


def _foundry_models(band: str) -> dict[str, Callable[..., sax.SDict]]:
    """The foundry component models of ``band``, under every model name using them."""
    models = foundry.get_models(band)
    return {
        **models,
        "mmi1x2_strip": models["mmi1x2"],
        "mmi1x2_rib": models["mmi1x2"],
        "mmi2x2_strip": models["mmi2x2"],
        "mmi2x2_rib": models["mmi2x2"],
    }


_CBAND: dict[str, Callable[..., sax.SDict]] = {
    **waveguides.get_models(),
    **couplers.get_models(),
    # Run-50 grating data (models/gratings.py); strip, rib and elliptical share it.
    **gratings.get_models("cband"),
    **_foundry_models("cband"),
}
_OBAND = {**oband.get_models(), **_foundry_models("oband")}


def _dispatch(name: str, cross_section: CrossSectionSpec, **kwargs) -> sax.SDict:
    """Call the band implementation of model ``name`` selected by ``cross_section``.

    SAX (and circulax, which bakes the defaults into its components) calls a model
    with every parameter of its signature, filling unset ones with the signature
    defaults. The public models below therefore expose only the parameters a circuit
    sets, with concrete C-band defaults (``wl=1.55``). Band constants (``wl0``,
    ``neff``, ``ng``, grating and MMI data) are left out, so the O-band model keeps
    its own values instead of receiving C-band ones. The coupler's ``length``,
    ``offset`` and ``bend_radius`` default to ``None``: they mean "the cell geometry",
    which depends on band and type. With an O-band ``cross_section``, pass ``wl``
    explicitly.
    """
    cross_section = cross_section or "strip_cband"
    target = (_OBAND if get_band(cross_section) == "oband" else _CBAND)[name]
    signature = inspect.signature(target)
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    call_kwargs = {
        key: value
        for key, value in kwargs.items()
        if value is not None and (accepts_kwargs or key in signature.parameters)
    }
    if "cross_section" in signature.parameters:
        # A model named *_rib / *_strip is that geometry whatever the cross-section says.
        if name.endswith(("_rib", "_strip")):
            call_kwargs["cross_section"] = name.rsplit("_", 1)[1]
        else:
            call_kwargs["cross_section"] = "rib" if is_rib(cross_section) else "strip"
    return target(**call_kwargs)


################
# Models
################
# One public ``def`` per model, here and nowhere else: GDSFactory+ finds models by
# scanning the source of this package for public functions returning ``sax.SDict``,
# so the band implementations above and in the submodules stay private.


def _profile_name(cross_section: CrossSectionSpec) -> str:
    """Resolve serialized settings without relying on the active layout PDK."""
    if isinstance(cross_section, dict):
        try:
            return _waveguide_spec(cross_section)[0]
        except ValueError:
            # Unsolved geometry must not borrow a nominal template.
            return ""
    if isinstance(cross_section, str):
        return cross_section
    return gf.get_cross_section(cross_section).name


def _waveguide_response(
    name: str, cross_section: CrossSectionSpec, width: float | None, **kwargs
) -> sax.SDict:
    """Respect layout radius overrides without extrapolating simulated indices."""
    if (
        isinstance(cross_section, dict)
        and "radius" in kwargs
        and kwargs["radius"] is None
    ):
        kwargs["radius"] = cross_section.get("settings", {}).get("radius")
    cross_section = _profile_name(cross_section)
    response = _template_response(name, cross_section, **kwargs)
    if width is None:
        return response
    nominal = (
        TECH.width_oband if get_band(cross_section) == "oband" else TECH.width_cband
    )
    return _supported_response(response, _matches_dimension(width, nominal))


def straight_strip(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss_dB_cm: float = 3.0,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Straight strip waveguide model."""
    return _waveguide_response("straight_strip", **locals())


def straight_rib(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss_dB_cm: float = 3.0,
    width: float | None = None,
    cross_section: CrossSectionSpec = "rib_cband",
) -> sax.SDict:
    """Straight rib waveguide model."""
    return _waveguide_response("straight_rib", **locals())


def straight(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss_dB_cm: float = 3.0,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Straight waveguide model."""
    return _waveguide_response("straight", **locals())


def wire_corner(
    *,
    wl: Float = 1.55,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Wire corner model."""
    return _dispatch("wire_corner", **locals())


def bend_s(
    *,
    wl: Float = 1.55,
    size: tuple[float, float] = (11.0, 1.8),
    length: float | None = None,
    loss_dB_cm: float = 3.0,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Bend S model.

    ``length=None`` is the drawn S-bend's path length; pass ``length`` to override.
    """
    return _waveguide_response("bend_s", **locals())


def bend_euler(
    *,
    wl: Float = 1.55,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    length: float | None = None,
    loss_dB_cm: float = 3,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Euler bend model.

    ``radius=None`` is the cross-section radius and ``length=None`` is the drawn Euler
    bend's path length (``gf.path.euler(radius, angle, p, use_eff=True)``); pass
    ``length`` to override.
    """
    return _waveguide_response("bend_euler", **locals())


def bend_euler_strip(
    *,
    wl: Float = 1.55,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    length: float | None = None,
    loss_dB_cm: float = 3,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Euler bend strip model.

    ``radius=None`` is the cross-section radius and ``length=None`` is the drawn Euler
    bend's path length; pass ``length`` to override.
    """
    return _waveguide_response("bend_euler_strip", **locals())


def bend_euler_rib(
    *,
    wl: Float = 1.55,
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    length: float | None = None,
    loss_dB_cm: float = 3,
    width: float | None = None,
    cross_section: CrossSectionSpec = "rib_cband",
) -> sax.SDict:
    """Euler bend rib model.

    ``radius=None`` is the cross-section radius and ``length=None`` is the drawn Euler
    bend's path length; pass ``length`` to override.
    """
    return _waveguide_response("bend_euler_rib", **locals())


def taper(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss_dB_cm: float = 0.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Taper model."""
    return _dispatch("taper", **locals())


def taper_rib(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss_dB_cm: float = 0.0,
    cross_section: CrossSectionSpec = "rib_cband",
) -> sax.SDict:
    """Taper rib model."""
    return _dispatch("taper_rib", **locals())


def taper_strip_to_ridge(
    *,
    wl: Float = 1.55,
    length: float = 10.0,
    loss_dB_cm: float = 0.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Taper strip to ridge model."""
    return _dispatch("taper_strip_to_ridge", **locals())


def trans_rib10(
    *,
    wl: Float = 1.55,
    loss_dB_cm: float = 0.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Taper strip to ridge 10um model."""
    return _dispatch("trans_rib10", **locals())


def trans_rib20(
    *,
    wl: Float = 1.55,
    loss_dB_cm: float = 0.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Taper strip to ridge 20um model."""
    return _dispatch("trans_rib20", **locals())


def trans_rib50(
    *,
    wl: Float = 1.55,
    loss_dB_cm: float = 0.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Taper strip to ridge 50um model."""
    return _dispatch("trans_rib50", **locals())


def directional_coupler_no_phase(
    *,
    wl: float = 1.55,
    coupler_length: float = 10.0,
    gap: float = 0.5,
    offset: float = 20,
    bend_radius: float = 25,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Directional coupler coupling-region model (no propagation phase)."""
    return _template_response("directional_coupler_no_phase", **locals())


def directional_coupler(
    *,
    wl: float = 1.55,
    length: float | None = None,
    gap: float = 0.27,
    offset: float | None = None,
    bend_radius: float | None = None,
    width: float | None = None,
    with_euler: bool = False,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Directional coupler model."""
    return _template_response("directional_coupler", **locals())


def coupler_ring_coupling_area(
    *,
    wl: float = 1.55,
    gap: float = 0.1,
    radius: float = 5.0,
    length_x: float = 1.0,
    loss_dB: float = 0.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Ring coupler coupling-region model."""
    return _template_response("coupler_ring_coupling_area", **locals())


def coupler_ring(
    *,
    wl: float = 1.55,
    gap: float = TECH.gap_strip,
    radius: float = TECH.radius_strip,
    length_x: float = 4.0,
    length_extension: float | None = 10.0,
    p: float | None = None,
    wl0: float = 0,
    loss_dB: float = 0.0,
    cross_section: CrossSectionSpec = "strip_cband",
    bend: ComponentSpec = "bend_euler",
) -> sax.SDict:
    """Propagate through both bus extensions and the specified quarter turns."""
    cross_section = _profile_name(cross_section)
    valid = True
    if isinstance(bend, dict):
        settings = bend.get("settings", {})
        p = settings.get("p", p)
        valid = settings.get("angle", 90) == 90
        if settings.get("width") is not None:
            width = (
                TECH.width_oband
                if get_band(cross_section) == "oband"
                else TECH.width_cband
            )
            valid = valid & _matches_dimension(settings["width"], width)
        bend = bend.get("component") or bend.get("function")
    if not isinstance(bend, str):
        bend = getattr(bend, "__name__", None)
    if bend not in ("bend_euler", "bend_circular"):
        p = jnp.nan
    if length_extension is None:
        # An explicit None selects gf.c.coupler_ring's extension at each end.
        length_extension = radius + 3.0
    response = _template_response(
        "coupler_ring",
        cross_section,
        wl=wl,
        gap=gap,
        radius=radius,
        length_x=length_x,
        length_extension=length_extension,
        p=p,
        bend=bend,
        wl0=wl0,
        loss_dB=loss_dB,
    )
    return _supported_response(response, valid)


def coupler_strip(
    *,
    wl: float = 1.55,
    length: float | None = None,
    gap: float = 0.27,
    offset: float | None = None,
    bend_radius: float | None = None,
    width: float | None = None,
    with_euler: bool = False,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Directional coupler model."""
    return _template_response("coupler_strip", **locals())


def coupler_rib(
    *,
    wl: float = 1.55,
    length: float | None = None,
    gap: float = 0.27,
    offset: float | None = None,
    bend_radius: float | None = None,
    width: float | None = None,
    with_euler: bool = False,
    cross_section: CrossSectionSpec = "rib_cband",
) -> sax.SDict:
    """Directional coupler model."""
    return _template_response("coupler_rib", **locals())


def coupler(
    *,
    wl: float = 1.55,
    length: float | None = None,
    gap: float = 0.27,
    offset: float | None = None,
    bend_radius: float | None = None,
    width: float | None = None,
    with_euler: bool = False,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Directional coupler model."""
    return _template_response("coupler", **locals())


def _mmi_response(
    name,
    *,
    wl,
    cross_section,
    width,
    width_taper,
    length_taper,
    length_mmi,
    width_mmi,
    gap_mmi,
    length_straight,
    **kwargs,
) -> sax.SDict:
    """Keep the Run 50 reference planes and propagate through any added leads."""
    cross_section = _profile_name(cross_section)
    band = get_band(cross_section)
    ports, _, kind = name.removeprefix("mmi").partition("_")
    rib = kind == "rib" if kind else is_rib(cross_section)
    length, gap = _MMI_DEFAULTS[ports, band, rib]
    lead = _LENGTH_STRAIGHT_RIB if rib else 0.0
    valid = (
        (width_taper == 1.5)
        & (length_taper == 20.0)
        & (width_mmi == 6.0)
        & (length_mmi is None or length_mmi == length)
        & (gap_mmi is None or gap_mmi == gap)
    )
    response = _waveguide_response(name, cross_section, width, wl=wl, **kwargs)
    if length_straight is not None:
        extra = length_straight - lead
        xs = f"{'rib' if rib else 'strip'}_{band}"
        t = straight(wl=wl, length=2 * extra, cross_section=xs)["o1", "o2"]
        response = {pair: field * t for pair, field in response.items()}
        valid = valid & (extra >= 0)
    return _supported_response(response, valid)


def mmi1x2_strip(
    *,
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    fwhm: Float = 0.2,
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float | None = None,
    width_mmi: float = 6.0,
    gap_mmi: float | None = None,
    length_straight: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """MMI 1x2 strip model.

    ``loss_dB`` is the excess loss; ``None`` uses the foundry measurement.
    """
    return _mmi_response("mmi1x2_strip", **locals())


def mmi1x2_rib(
    *,
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    fwhm: Float = 0.2,
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float | None = None,
    width_mmi: float = 6.0,
    gap_mmi: float | None = None,
    length_straight: float | None = None,
    cross_section: CrossSectionSpec = "rib_cband",
) -> sax.SDict:
    """MMI 1x2 rib model.

    ``loss_dB`` is the excess loss; ``None`` uses the foundry measurement.
    """
    return _mmi_response("mmi1x2_rib", **locals())


def mmi1x2(
    *,
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float | None = None,
    width_mmi: float = 6.0,
    gap_mmi: float | None = None,
    length_straight: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """MMI 1x2 model.

    ``loss_dB`` is the excess loss; ``None`` uses the foundry measurement.
    """
    return _mmi_response("mmi1x2", **locals())


def mmi2x2_strip(
    *,
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    fwhm: Float = 0.2,
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float | None = None,
    width_mmi: float = 6.0,
    gap_mmi: float | None = None,
    length_straight: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """MMI 2x2 strip model.

    ``loss_dB`` is the excess loss; ``None`` uses the foundry measurement.
    """
    return _mmi_response("mmi2x2_strip", **locals())


def mmi2x2_rib(
    *,
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    fwhm: Float = 0.2,
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float | None = None,
    width_mmi: float = 6.0,
    gap_mmi: float | None = None,
    length_straight: float | None = None,
    cross_section: CrossSectionSpec = "rib_cband",
) -> sax.SDict:
    """MMI 2x2 rib model.

    ``loss_dB`` is the excess loss; ``None`` uses the foundry measurement.
    """
    return _mmi_response("mmi2x2_rib", **locals())


def mmi2x2(
    *,
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float | None = None,
    width_mmi: float = 6.0,
    gap_mmi: float | None = None,
    length_straight: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """MMI 2x2 model.

    ``loss_dB`` is the excess loss; ``None`` uses the foundry measurement.
    """
    return _mmi_response("mmi2x2", **locals())


def _template_response(
    name: str, cross_section: CrossSectionSpec, **kwargs
) -> sax.SDict:
    """Check the original profile before dispatch reduces it to strip or rib."""
    cross_section = _profile_name(cross_section)
    response = _dispatch(name, cross_section, **kwargs)
    if cross_section in ("strip_cband", "strip_oband", "rib_cband", "rib_oband"):
        return response
    return {ports: jnp.full_like(t, jnp.nan) for ports, t in response.items()}


def grating_coupler_rectangular_strip(
    *,
    wl: Float = 1.55,
    period: Float | None = None,
    n_periods: int | None = None,
    fill_factor: Float = 0.5,
    length_taper: Float = 350.0,
    width_grating: Float = 10.0,
    length_grating: Float = 42.0,
    grating_offset: Float | None = None,
    grating_overhang: Float = 0.5,
    length_straight: Float | None = None,
    slab_taper_start: Float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Grating coupler rectangular strip model."""
    return _template_response("grating_coupler_rectangular_strip", **locals())


def grating_coupler_rectangular_rib(
    *,
    wl: Float = 1.55,
    period: Float | None = None,
    n_periods: int | None = None,
    fill_factor: Float = 0.5,
    length_taper: Float = 350.0,
    width_grating: Float = 10.0,
    length_grating: Float = 42.0,
    grating_offset: Float | None = None,
    grating_overhang: Float = 0.5,
    length_straight: Float | None = None,
    slab_taper_start: Float | None = None,
    cross_section: CrossSectionSpec = "rib_cband",
) -> sax.SDict:
    """Grating coupler rectangular rib model."""
    return _template_response("grating_coupler_rectangular_rib", **locals())


def grating_coupler_rectangular(
    *,
    wl: Float = 1.55,
    period: Float | None = None,
    n_periods: int | None = None,
    fill_factor: Float = 0.5,
    length_taper: Float = 350.0,
    width_grating: Float = 10.0,
    length_grating: Float = 42.0,
    grating_offset: Float | None = None,
    grating_overhang: Float = 0.5,
    length_straight: Float | None = None,
    slab_taper_start: Float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Measured Run 50 response. Non-template dimensions return NaN."""
    return _template_response("grating_coupler_rectangular", **locals())


def grating_coupler_elliptical(
    *,
    wl: Float = 1.55,
    wavelength: Float = 1.55,
    grating_line_width: Float = 0.35,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Nominal elliptical grating estimate. Changed dimensions return NaN."""
    return _template_response("grating_coupler_elliptical", **locals())


def straight_heater_metal(
    *,
    wl: Float = 1.55,
    voltage: float = 0.0,
    vpi: float = 1.0,
    length: float = TECH.phase_shifter_length,
    loss_dB_cm: float = 3.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Thermo-optic phase shifter on a strip waveguide."""
    return _dispatch("straight_heater_metal", **locals())


def straight_heater_meander(
    *,
    wl: Float = 1.55,
    voltage: float = 0.0,
    vpi: float = 1.0,
    length: float = TECH.phase_shifter_length,
    loss_dB_cm: float = 3.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Meander thermo-optic phase shifter (heated length only)."""
    return _dispatch("straight_heater_meander", **locals())


def crossing_rib(
    *,
    wl: Float = 1.55,
    length_straight: float = 0.0,
    cross_section: CrossSectionSpec = "rib_cband",
) -> sax.SDict:
    """Default to rib and follow an explicit profile just like the layout."""
    return crossing(wl=wl, length_straight=length_straight, cross_section=cross_section)


def crossing(
    *,
    wl: Float = 1.55,
    length_straight: float = 0.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Measured crossing loss with phase only from the two added straights."""
    response = _template_response("crossing", **locals())
    return _supported_response(response, length_straight >= 0)


def bend_circular(
    *,
    wl: Float = 1.55,
    radius: float | None = None,
    angle: float = 90.0,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Circular bend model with the foundry's measured loss per 90 degrees.

    ``radius=None`` is the cross-section radius, like the cell.
    """
    return _waveguide_response("bend_circular", **locals())


def taper_mm2sm(
    *,
    wl: Float = 1.55,
    length: float = 450.0,
    width_mm: Float = 10.0,
    width: Float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Apply the measured loss only from 10 µm to the nominal band width."""
    response = _waveguide_response(
        "taper_mm2sm", cross_section, width, wl=wl, length=length
    )
    return _supported_response(response, jnp.asarray(width_mm) == 10.0)


def taper_rib_to_strip(
    *,
    wl: Float = 1.55,
    length: float = 50.0,
    length_rib: float = 5.0,
    length_strip: float = 5.0,
    width: Float | None = None,
    cross_section: CrossSectionSpec = "rib_cband",
) -> sax.SDict:
    """Apply the measured loss only to a nominal rib-to-strip profile."""
    cross_section = _profile_name(cross_section)
    response = _waveguide_response("taper_rib_to_strip", **locals())
    return _supported_response(response, is_rib(cross_section))


def heater(
    *,
    wl: Float = 1.55,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """Heater filament with pads: an ideal electrical connection between e1 and e2."""
    return _dispatch("heater", **locals())


def mzi_heater_loop(
    *,
    wl: Float = 1.55,
    delta_length: float = 160.0,
    length_x: float = 616.3,
    length_y: float = 35.0,
    radius: float = 30.0,
    voltage: float = 0.0,
    vpi: float = 1.0,
    loss_dB_cm: float = 3.0,
    cross_section: CrossSectionSpec = "strip_cband",
) -> sax.SDict:
    """MZI with looped arms and a heater on the upper arm."""
    return _dispatch("mzi_heater_loop", **locals())


def ysplitter(
    *,
    wl: Float = 1.55,
    loss_dB: Float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
    length: float = 40.0,
    output_pitch: float = 20.0,
) -> sax.SDict:
    """Ideal 50/50 Y-splitter with wavelength-independent excess loss.

    The measured loss applies to the 40 um long Run 50 splitter with a
    20 um output pitch and the standard C- or O-band strip. Other geometries
    return NaN unless you supply an excess loss in dB via ``loss_dB``.
    """
    # Keep the original name before band dispatch reduces custom strips to "strip".
    cross_section = _profile_name(cross_section)
    return _dispatch(
        "ysplitter",
        **locals(),
        template_strip=cross_section in ("strip_cband", "strip_oband"),
    )


def get_models() -> dict[str, Callable[..., sax.SDict]]:
    """Return the public models, which dispatch to the C- or O-band behaviour."""
    return {
        "straight_strip": straight_strip,
        "straight_rib": straight_rib,
        "straight": straight,
        "wire_corner": wire_corner,
        "bend_s": bend_s,
        "bend_euler": bend_euler,
        "bend_euler_strip": bend_euler_strip,
        "bend_euler_rib": bend_euler_rib,
        "taper": taper,
        "taper_rib": taper_rib,
        "taper_strip_to_ridge": taper_strip_to_ridge,
        "trans_rib10": trans_rib10,
        "trans_rib20": trans_rib20,
        "trans_rib50": trans_rib50,
        "directional_coupler_no_phase": directional_coupler_no_phase,
        "directional_coupler": directional_coupler,
        "coupler_ring_coupling_area": coupler_ring_coupling_area,
        "coupler_ring": coupler_ring,
        "coupler_strip": coupler_strip,
        "coupler_rib": coupler_rib,
        "coupler": coupler,
        "mmi1x2_strip": mmi1x2_strip,
        "mmi1x2_rib": mmi1x2_rib,
        "mmi1x2": mmi1x2,
        "mmi2x2_strip": mmi2x2_strip,
        "mmi2x2_rib": mmi2x2_rib,
        "mmi2x2": mmi2x2,
        "grating_coupler_rectangular_strip": grating_coupler_rectangular_strip,
        "grating_coupler_rectangular_rib": grating_coupler_rectangular_rib,
        "grating_coupler_rectangular": grating_coupler_rectangular,
        "grating_coupler_elliptical": grating_coupler_elliptical,
        "straight_heater_metal": straight_heater_metal,
        "straight_heater_meander": straight_heater_meander,
        "crossing_rib": crossing_rib,
        "crossing": crossing,
        "bend_circular": bend_circular,
        "taper_mm2sm": taper_mm2sm,
        "taper_rib_to_strip": taper_rib_to_strip,
        "heater": heater,
        "mzi_heater_loop": mzi_heater_loop,
        "ysplitter": ysplitter,
    }
