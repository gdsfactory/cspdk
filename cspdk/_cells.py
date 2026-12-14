"""Private cell bodies shared by several cspdk flavours.

The flavours keep their own decorated public cells (names, defaults and
docstrings) as thin wrappers around these helpers.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping
from functools import wraps
from typing import NamedTuple

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
from gdsfactory.typings import ComponentSpec, CrossSectionSpec, LayerSpec

from cspdk._checks import check_min


def _resolve_taper_port(factory: Callable) -> Callable:
    """Convert a mutable DPort into its input width before the cell cache runs."""
    signature = inspect.signature(factory)

    @wraps(factory)
    def taper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        port = bound.arguments.pop("port", None)
        if port is not None:
            bound.arguments["width1"] = port.width
        return factory(**bound.arguments)

    return taper


def _taper(
    length: float,
    width1: float | None,
    width2: float | None,
    cross_section: CrossSectionSpec,
) -> gf.Component:
    if width1 is None:
        width1 = gf.get_cross_section(cross_section).width
    if width2 is None:
        width2 = width1
    if not all(math.isfinite(d) and d > 0 for d in (length, width1, width2)):
        raise ValueError("Taper length and widths must be positive and finite.")
    return gf.c.taper(
        length=length, width1=width1, width2=width2, cross_section=cross_section
    )


def _slab_offset(xs: gf.CrossSection, slab: LayerSpec) -> float | None:
    """Return the rib slab extension on either side of the waveguide."""
    for layer, offset in zip(xs.bbox_layers or (), xs.bbox_offsets or ()):
        if gf.get_layer(layer) == gf.get_layer(slab):
            return offset
    return None


def _coupler(
    *,
    gap: float,
    length: float,
    dx: float,
    dy: float,
    cross_section: CrossSectionSpec,
    gap_min: float,
    design_rules: str,
    bend: ComponentSpec = "bend_s",
) -> gf.Component:
    """Connect each S-bend to the corresponding port of the coupling section."""
    check_min("gap", gap, gap_min, design_rules)
    xs = gf.get_cross_section(cross_section)
    check_min("dy", dy, xs.width + gap_min, design_rules)
    c = gf.Component()
    if c.kcl.to_dbu(dx) <= 0:
        raise ValueError("dx must span at least one grid unit")

    centre = c << gf.c.coupler_straight(
        length=length, gap=gap, cross_section=cross_section
    )
    # The centre pitch may be odd in database units. Give the spare grid
    # unit to the upper guide so both joins and the port pitch stay exact.
    pitch = centre.ports["o2"].iy - centre.ports["o1"].iy
    spread = c.kcl.to_dbu(dy) - pitch
    lower = spread // 2
    ports = {}
    lengths = []
    radii = []
    for offset, west, east in ((lower, "o1", "o4"), (spread - lower, "o2", "o3")):
        if offset:
            arm = gf.get_component(
                bend,
                size=(dx, c.kcl.to_um(offset)),
                cross_section=cross_section,
                allow_min_radius_violation=False,
            )
            radii.append(arm.info["min_bend_radius"])
        else:
            arm = gf.c.straight(length=dx, cross_section=cross_section)
        lengths.append(arm.info["length"])
        for name in (west, east):
            ref = c << arm
            ref.connect("o1", centre.ports[name], mirror=name in ("o2", "o4"))
            ports[name] = ref.ports["o2"]

    for name in ("o1", "o2", "o3", "o4"):
        c.add_port(name, port=ports[name])
    # Average of the two paths, each of which has two identical bends.
    c.info["path_length"] = sum(lengths) + length
    if radii:
        c.info["min_bend_radius"] = min(radii)
    xs.add_bbox(c)
    c.flatten()
    return c


def _coupler_ring(
    *,
    gap: float,
    radius: float,
    length_x: float,
    length_extension: float,
    bend: ComponentSpec,
    straight: ComponentSpec,
    cross_section: CrossSectionSpec,
) -> gf.Component:
    """Build the bus and both bends at the requested single-grid spacing."""
    if length_x < 0 or length_extension < 0:
        raise ValueError("Ring bus length_x and length_extension must be non-negative")
    c = gf.Component()
    if not (c.kcl.to_dbu(length_x) or c.kcl.to_dbu(length_extension)):
        raise ValueError(
            "Ring bus must have positive length. Increase length_x or length_extension."
        )

    # The bus stays at y=0. No half-gap rounding is needed, even at odd gaps.
    centre = c << gf.c.coupler_straight(
        gap=gap, length=length_x, cross_section=cross_section
    )
    centre.dmovex(-centre.ports["o4"].dx)
    end = gf.c.coupler90(
        gap=gap,
        radius=radius,
        bend=bend,
        straight=straight,
        length_straight=length_extension,
        cross_section=cross_section,
    )
    left, right = c << end, c << end
    left.connect("o1", centre.ports["o1"], mirror=True)
    right.connect("o1", centre.ports["o4"])
    c.add_port("o1", port=left.ports["o4"])
    c.add_port("o2", port=left.ports["o3"])
    c.add_port("o3", port=right.ports["o3"])
    c.add_port("o4", port=right.ports["o4"])
    c.info["radius"] = radius
    c.flatten()
    return c


def _grating_coupler_elliptical(
    *,
    wavelength: float,
    grating_line_width: float,
    layer_trench: LayerSpec,
    cross_section: CrossSectionSpec,
    gap_min: float,
    design_rules: str,
    trench_min: float,
    taper: ComponentSpec = "taper",
    taper_length: float = 16.6,
    trenches_extra_angle: float = 9.0,
    fiber_angle: float = 15.0,
    neff: float = 2.638,
) -> gf.Component:
    """TE grating with a vertical port on the central etched arc."""
    check_min("grating_line_width", grating_line_width, gap_min, design_rules)
    n_periods = 30
    c = gf.c.grating_coupler_elliptical_trenches(
        polarization="te",
        wavelength=wavelength,
        grating_line_width=grating_line_width,
        layer_trench=layer_trench,
        cross_section=cross_section,
        taper_length=taper_length,
        taper=taper,
        taper_angle=30.0,
        trenches_extra_angle=trenches_extra_angle,
        fiber_angle=fiber_angle,
        neff=neff,
        ncladding=1.443,
        p_start=26,
        n_periods=n_periods,
        end_straight_length=0.2,
    )
    period = c.info["period"]
    trench = period - grating_line_width
    # The two edges snap independently about the centreline. At half a
    # grid unit per side, they can coincide and parts of the trench vanish.
    if trench < c.kcl.dbu or math.isclose(trench, c.kcl.dbu):
        raise ValueError(
            f"grating_line_width={grating_line_width} um must leave a trench "
            f"wider than {c.kcl.dbu} um within the {period} um period"
        )
    check_min("trench width", trench, trench_min, design_rules)

    # Measure along the optical axis. The input taper can start away from
    # x = 0, and the arc vertices have already been snapped to the grid.
    trenches = c.get_region(layer_trench)
    axis = kdb.Region(kdb.Box(0, 0, trenches.bbox().right, 1))
    cuts = (trenches & axis).merged()
    if cuts.count() != n_periods + 1:
        raise ValueError("The grating must have distinct trenches along its axis.")

    # Copy before moving the port so the cached gdsfactory cell is unchanged.
    aligned = c.copy()
    aligned.ports["o2"].ix = cuts.bbox().center().x
    return aligned


def _resolve_profile_defaults(
    bands: Mapping[str, Mapping[str, float]], *, fallback: str | None = None
) -> Callable:
    """Resolve the band before caching so settings record the fabricated dimensions.

    The editor discovers plain cross-section partials. Binding dimensions in
    those partials would also shadow positional arguments on older designs.
    """

    def decorate(factory: Callable) -> Callable:
        signature = inspect.signature(factory)
        default_xs = signature.parameters["cross_section"].default

        @wraps(factory)
        def resolved(*args, **kwargs):
            settings = signature.bind(*args, **kwargs).arguments
            xs = gf.get_cross_section(settings.get("cross_section", default_xs))
            band = _profile_name(xs, bands, fallback)
            for name, value in bands[band].items():
                if settings.get(name) is None:
                    settings[name] = value
            return factory(**settings)

        return resolved

    return decorate


def _profile_name(
    xs: gf.CrossSection, presets: Mapping[str, object], fallback: str | None = None
) -> str:
    """A named core keeps the design band when a width override changes the XS hash."""
    band = xs.sections[0].name
    if band not in presets:
        if fallback is not None:
            return fallback
        raise ValueError(
            f"Unknown grating band for {xs.name}. Use one of {tuple(presets)}."
        )
    return band


def _band_grating_coupler(
    cross_section: CrossSectionSpec, presets: Mapping[str, str]
) -> ComponentSpec:
    """Keep preset names in default netlists and custom widths on array inputs."""
    xs = gf.get_cross_section(cross_section)
    band = _profile_name(xs, presets)
    if xs.name == band:
        return presets[band]
    return gf.get_component(presets[band], cross_section=xs)


def _check_rectangular_teeth(
    starts: np.ndarray,
    tooth: float,
    half_height: float,
    trench_min: float,
    gap_min: float,
    design_rules: str,
    long_limits: tuple[float, float] | None,
) -> None:
    """Check the snapped trench widths and the narrowest gap on the etched mask."""
    height = 2 * gf.snap.snap_to_grid(half_height)
    if long_limits and height > 20.0:
        trench_min, gap_min = long_limits
    check_min("tooth width", min(tooth, height), trench_min, design_rules)
    if len(starts) > 1:
        gap = gf.snap.snap_to_grid(float(np.min(np.diff(starts))) - tooth)
        check_min("gap between teeth", gap, gap_min, design_rules)


class _StudentGrating(NamedTuple):
    """Student MPW 9 rib grating, also used as a proxy for the e-beam event."""

    period: float = 0.670
    fill_factor: float = 0.5
    n_periods: int = 60
    length_taper: float = 350.0
    width_grating: float = 10.0
    length_end: float = 3.828
    cross_section: str = "rib"

    def matches(self, settings: Mapping):
        """Compare the model settings pointwise, including traced geometry sweeps."""
        valid = True
        for key, nominal in self._asdict().items():
            valid = valid & (settings[key] == nominal)
        return valid


def _grating_coupler_rectangular(
    *,
    period: float,
    n_periods: int,
    fill_factor: float,
    length_taper: float,
    width_grating: float,
    length_grating: float | None = None,
    length_end: float = 0.0,
    grating_offset: float,
    teeth_overhang: float,
    wavelength: float,
    cross_section: CrossSectionSpec,
    layer_grating: LayerSpec,
    trench_min: float,
    gap_min: float,
    design_rules: str,
    long_limits: tuple[float, float] | None = None,
    fiber_width: float | None = None,
    fiber_angle: float | None = 10.0,
    polarization: str = "te",
) -> gf.Component:
    """Place uniform etched teeth after a linear taper, with o2 at their centre.

    The fill factor is the etched fraction of a period. A fixed full-width
    section must cover all teeth. Otherwise it ends length_end after the last.
    """
    if not isinstance(n_periods, int | np.integer) or n_periods < 1:
        raise ValueError("n_periods must be a positive integer")
    dimensions = (
        period,
        length_taper,
        width_grating,
        grating_offset,
        teeth_overhang,
        length_end,
        wavelength,
    )
    if not all(math.isfinite(d) for d in dimensions) or (
        length_grating is not None and not math.isfinite(length_grating)
    ):
        raise ValueError("Grating dimensions must be finite")
    if period <= 0 or not 0 < fill_factor < 1:
        raise ValueError("period must be positive and fill_factor between 0 and 1")
    if (
        length_taper <= 0
        or width_grating <= 0
        or width_grating + 2 * teeth_overhang <= 0
    ):
        raise ValueError("Taper length, slab width and tooth width must be positive")
    if grating_offset < 0 or length_end < 0:
        raise ValueError("Grating start and end margins must be non-negative")

    # Snap absolute positions so fractional pitches do not accumulate rounding
    # error. The narrowest drawn ridge can be smaller than period * (1 - fill_factor).
    snap = gf.snap.snap_to_grid
    tooth = snap(period * fill_factor)
    starts = snap(length_taper + grating_offset + np.arange(n_periods) * period)
    y = width_grating / 2 + teeth_overhang
    _check_rectangular_teeth(
        starts, tooth, y, trench_min, gap_min, design_rules, long_limits
    )
    last = float(starts[-1]) + tooth
    if length_grating is None:
        x2 = snap(last + length_end)
    else:
        x2 = snap(length_taper + length_grating)
        if x2 < snap(last):
            raise ValueError("length_grating must cover all etched teeth")

    return _draw_grating(
        cross_section=cross_section,
        length_taper=length_taper,
        width_grating=width_grating,
        x2=x2,
        layer_grating=layer_grating,
        starts=starts,
        widths=np.full_like(starts, tooth),
        y=y,
        wavelength=wavelength,
        polarization=polarization,
        fiber_width=fiber_width,
        fiber_angle=fiber_angle,
    )


def _draw_grating(
    *,
    cross_section: CrossSectionSpec,
    length_taper: float,
    width_grating: float,
    x2: float,
    layer_grating: LayerSpec,
    starts: np.ndarray,
    widths: np.ndarray,
    y: float,
    wavelength: float,
    polarization: str,
    fiber_width: float | None = None,
    fiber_angle: float | None = None,
) -> gf.Component:
    """Draw the taper, etched rectangles and ports for uniform or chirped teeth."""
    last = float(starts[-1] + widths[-1])
    xs = gf.get_cross_section(cross_section)
    w0, w1 = xs.width / 2, width_grating / 2
    x1 = length_taper
    c = gf.Component()
    c.add_polygon(
        [(0, -w0), (x1, -w1), (x2, -w1), (x2, w1), (x1, w1), (0, w0)], layer=xs.layer
    )
    for xmin, tooth in zip(starts, widths, strict=True):
        c.add_polygon(
            [(xmin, -y), (xmin + tooth, -y), (xmin + tooth, y), (xmin, y)],
            layer=layer_grating,
        )
    xs.add_bbox(c)
    c.add_port(
        name="o1",
        center=(0, 0),
        width=xs.width,
        orientation=180,
        layer=xs.layer,
        cross_section=xs,
    )
    c.add_port(
        name="o2",
        port_type=f"vertical_{polarization}",
        center=(gf.snap.snap_to_grid((float(starts[0]) + last) / 2), 0),
        orientation=0,
        width=width_grating if fiber_width is None else fiber_width,
        layer=layer_grating,
    )
    c.info["polarization"] = polarization
    c.info["wavelength"] = wavelength
    if fiber_angle is not None:
        c.info["fiber_angle"] = fiber_angle
    return c


def _template_slab(
    c: gf.Component,
    layer: LayerSpec,
    length_taper: float,
    *,
    margin: float,
    shoulder: float,
    lower: float,
    upper: float,
) -> None:
    """Restore January 2024 rib mask vertices relative to the taper and its input."""
    if length_taper <= shoulder:
        raise ValueError("length_taper must extend beyond the rib mask shoulder")
    core = c.get_region(c.ports["o1"].layer).bbox().to_dtype(c.kcl.dbu)
    x = length_taper - shoulder
    end = core.right + margin
    y = core.top + margin
    w = c.ports["o1"].width / 2
    c.shapes(gf.get_layer(layer)).clear()
    c.add_polygon(
        [(0, -w - lower), (x, -y), (end, -y), (end, y), (x, y), (0, w + upper)],
        layer=layer,
    )


def _heater(
    *,
    width_min: float,
    pad_gap_min: float,
    design_rules: str,
    length: float,
    width: float,
    lead_height: float,
    lead_width: float,
    taper_height: float,
    pad_size: float,
    pad_offset: float,
    layer_heater: LayerSpec,
    layer_pad: LayerSpec,
) -> gf.Component:
    """Mirror a TiN lead and its contact pad at each end of the SiN heater.

    The foundry lead is centred half a filament width from the end, with
    a rounded inner corner. Each square pad is centred pad_offset from its
    end and exposes an electrical port on the top edge.
    """
    check_min("width", width, width_min, design_rules)
    check_min("lead_width", lead_width, width_min, design_rules)
    y0 = width / 2
    # x-bounds of the left lead top (centred on x = width / 2) and left pad.
    lx0, lx1 = y0 - lead_width / 2, y0 + lead_width / 2
    px0, px1 = pad_offset - pad_size / 2, pad_offset + pad_size / 2
    # The lead or the pad can be closest to its mirror across the centre.
    gap = length - 2 * max(lx1, px1)
    check_min("gap between the heater pads", gap, pad_gap_min, design_rules)

    c = gf.Component()
    dbu = c.kcl.dbu
    y1 = y0 + lead_height
    y2 = y1 + taper_height
    y3 = gf.snap.snap_to_grid(y2 + pad_size)

    def region(points: list[tuple[float, float]]) -> kdb.Region:
        return kdb.Region(
            kdb.DPolygon([kdb.DPoint(x, y) for x, y in points]).to_itype(dbu)
        )

    def mirrored(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(length - x, y) for x, y in points]

    lead = [(0, y0), (width, y0), (lx1, y1), (lx0, y1)]
    taper = [(lx0, y1), (lx1, y1), (px1, y2), (px0, y2)]
    pad = [(px0, y2), (px1, y2), (px1, y3), (px0, y3)]
    corner = [
        (width + y0 * math.cos(math.radians(a)), y0 + y0 * math.sin(math.radians(a)))
        for a in np.arange(0, 360, 2.5)
    ]
    filament = region([(0, -y0), (length, -y0), (length, y0), (0, y0)])
    for shape in (lead, corner):
        filament += region(shape) + region(mirrored(shape))
    pads = kdb.Region()
    for shape in (lead, taper, pad):
        pads += region(shape) + region(mirrored(shape))
    c.shapes(gf.get_layer(layer_heater)).insert(filament.merged())
    c.shapes(gf.get_layer(layer_pad)).insert(pads.merged())
    for pin, name, x in (("l", "e1", pad_offset), ("r", "e2", length - pad_offset)):
        port = c.add_port(
            name,
            center=(x, y3),
            width=pad_size,
            orientation=90,
            layer=layer_pad,
            port_type="electrical",
        )
        c.create_pin(name=pin, ports=[port])
    return c


def _photodiode(
    lead_length: float,
    lead_width: float,
    *,
    grating: ComponentSpec | None = None,
    length_taper: float = 0.0,
    input_extension: float = 0.0,
) -> gf.Component:
    """FCI-InGaAs-300B1 package shared by Si220 Run 50 and SiN300 MPW #14.

    The package, 300 um active disk and 250 um clearance are information
    layers. The contact metallisation must align with the flip-chip bumps.
    """
    if lead_length < 0:
        raise ValueError("lead_length must be non-negative")
    lead_length = gf.snap.snap_to_grid(lead_length)
    if not 2 <= lead_width <= 202:
        raise ValueError(
            "lead_width must be between the 2 um PAD minimum and the 202 um cathode width"
        )
    # Both edges of a lead centred at x = 0 must land on the layout grid.
    lead_width = gf.snap.snap_to_grid2x(lead_width)

    c = gf.Component()
    package = kdb.DBox(-287, -416, 287, 416)
    exclusion = package.enlarged(250)
    active = kdb.DPolygon.ellipse(kdb.DBox(-150, -150, 150, 150), 144)
    c.shapes(gf.get_layer("PD_AREA")).insert(package)
    c.shapes(gf.get_layer("PD_EXCLUSION")).insert(exclusion)
    c.shapes(gf.get_layer("PD_ACTIVE")).insert(active)

    if grating is not None:
        length_taper = gf.snap.snap_to_grid(length_taper)
        if length_taper <= 0:
            raise ValueError("length_taper must be positive")
        if input_extension < 0:
            raise ValueError("input_extension must be non-negative")
        gc = gf.get_component(grating, length_taper=length_taper)
        teeth = gc.get_region(gc.ports["o2"].layer).bbox()
        # The Si220 tooth train spans an odd number of grid units. The
        # template rounds its midpoint up, towards the waveguide input.
        offset = c.kcl.to_um((teeth.left + teeth.right + 1) // 2)
        end = gf.snap.snap_to_grid(exclusion.right + input_extension)
        if offset > end:
            raise ValueError("length_taper leaves no room before the requested input")
        ref = c << gc
        ref.drotate(180)
        ref.dmovex(offset)
        port = ref.ports["o1"].copy()
        half_width = port.width / 2
        if offset < end:
            c.shapes(port.layer).insert(kdb.DBox(offset, -half_width, end, half_width))
        port.dx = end
        c.add_port("o1", port=port)
        c.flatten()

    metal = c.shapes(gf.get_layer("PAD"))
    for name, pin, width, inner, outer, direction in (
        ("e1", "cathode", 202, 187, 325, 1),
        ("e2", "anode", 300, -201, -315, -1),
    ):
        metal.insert(kdb.DBox(-width / 2, inner, width / 2, outer))
        end = outer + direction * lead_length
        if lead_length:
            metal.insert(kdb.DBox(-lead_width / 2, outer, lead_width / 2, end))
        contact = c.add_port(
            name,
            center=(0, end),
            orientation=90 if direction > 0 else 270,
            width=lead_width if lead_length else width,
            layer="PAD",
            port_type="electrical",
        )
        c.create_pin(name=pin, ports=[contact])
    return c


def _side_slab(
    x_body: float,
    x_port: float,
    direction: int,
    y_outer: float,
    width: float,
    width_taper: float,
    length_taper: float,
    offset: float,
    dbu: float,
) -> list[tuple[float, float]]:
    """Slab outline next to the access tapers on one side of the MMI body.

    The slab follows the outermost taper edge at ``offset``: the normal offset of
    the edge is taken at the corner of the body slab and continued with the taper
    slope until it meets the slab of the port straight, as the foundry draws it.
    Everything between the outermost tapers is slab.
    """
    slope = (width_taper - width) / 2 / length_taper
    x_corner = x_body + direction * offset
    edge = y_outer + width_taper / 2 - slope * offset
    y_corner = round((edge + offset * math.hypot(1, slope)) / dbu) * dbu
    y_port = y_outer + width / 2 + offset
    if slope:
        x_vertex = (
            round((x_corner + direction * (y_corner - y_port) / slope) / dbu) * dbu
        )
    else:
        x_vertex = x_corner
    if direction * (x_vertex - x_port) > 0:
        x_vertex = x_port
    return [
        (x_port, -y_port),
        (x_port, y_port),
        (x_vertex, y_port),
        (x_corner, y_corner),
        (x_corner, -y_corner),
        (x_vertex, -y_port),
    ]


def _checked_mmi(
    factory: Callable[..., gf.Component],
    *,
    width: float | None,
    width_taper: float,
    length_taper: float,
    length_mmi: float,
    width_mmi: float,
    gap_mmi: float,
    taper: ComponentSpec,
    straight: ComponentSpec,
    cross_section: CrossSectionSpec,
    width_min: float,
    gap_min: float,
    design_rules: str,
) -> gf.Component:
    """Validate the access tapers of a gdsfactory 1x2 or 2x2 MMI."""
    check_min("gap_mmi", gap_mmi, gap_min, design_rules)
    access_width = gf.get_cross_section(cross_section).width if width is None else width
    if min(length_mmi, length_taper, width_taper, access_width) <= 0:
        raise ValueError(
            "MMI length, taper dimensions and port width must be positive."
        )

    check_min("MMI width", access_width, width_min, design_rules)
    check_min("MMI width_taper", width_taper, width_min, design_rules)
    # Both gdsfactory MMI factories snap the gap before placing the tapers.
    pitch = width_taper + gf.snap.snap_to_grid2x(gap_mmi)
    if width_mmi < pitch + width_taper - 1e-9:
        raise ValueError("width_mmi must accommodate both tapers and gap_mmi.")
    check_min("MMI access gap", pitch - access_width, gap_min, design_rules)
    return factory(
        width=width,
        width_taper=width_taper,
        length_taper=length_taper,
        length_mmi=length_mmi,
        width_mmi=width_mmi,
        gap_mmi=gap_mmi,
        taper=taper,
        straight=straight,
        cross_section=cross_section,
    )


def _mmi(
    inputs: int,
    width: float | None,
    width_taper: float,
    length_taper: float,
    length_mmi: float,
    width_mmi: float,
    gap_mmi: float,
    length_straight: float,
    cross_section: CrossSectionSpec,
    wg_layer: LayerSpec,
    *,
    width_min: float,
    gap_min: float,
    design_rules: str,
) -> gf.Component:
    """An MMI with ``inputs`` (1 or 2) input and two output access tapers."""
    xs = gf.get_cross_section(cross_section)
    width = xs.width if width is None else width
    if length_straight < 0:
        raise ValueError("length_straight cannot be negative.")
    if min(length_mmi, length_taper, width_taper, width) <= 0:
        raise ValueError(
            "MMI length, taper dimensions and port width must be positive."
        )
    check_min("MMI width", width, width_min, design_rules)
    check_min("MMI width_taper", width_taper, width_min, design_rules)
    if width_mmi < 2 * width_taper + gap_mmi - 1e-9:
        raise ValueError("width_mmi must accommodate both tapers and gap_mmi.")
    # An odd pitch in database units places the taper centres between grid
    # points. Keep the body edges at the requested gap but centre each access
    # waveguide on its snapped port before drawing either edge.
    check_min("gap_mmi", gap_mmi, gap_min, design_rules)
    y_body = (gap_mmi + width_taper) / 2
    y_port = gf.snap.snap_to_grid(y_body)
    check_min("MMI access gap", 2 * y_port - width, gap_min, design_rules)
    ys_in = (0.0,) if inputs == 1 else (-y_port, y_port)
    ys_out = (y_port, -y_port)
    x_in = -length_taper - length_straight
    x_out = length_mmi + length_taper + length_straight
    # (x of the body edge, x of the ports, direction away from the body, port ys)
    sides = ((0.0, x_in, -1, ys_in), (length_mmi, x_out, 1, ys_out))

    c = gf.Component()
    c.add_polygon(
        [
            (0, -width_mmi / 2),
            (0, width_mmi / 2),
            (length_mmi, width_mmi / 2),
            (length_mmi, -width_mmi / 2),
        ],
        layer=wg_layer,
    )
    for x_body, x_port, direction, ys in sides:
        x_taper = x_body + direction * length_taper
        for y in ys:
            y_base = math.copysign(y_body, y) if y else 0.0
            c.add_polygon(
                [
                    (x_body, y_base - width_taper / 2),
                    (x_body, y_base + width_taper / 2),
                    (x_taper, y + width / 2),
                    (x_taper, y - width / 2),
                ],
                layer=wg_layer,
            )
            if length_straight:
                c.add_polygon(
                    [
                        (x_taper, y - width / 2),
                        (x_taper, y + width / 2),
                        (x_port, y + width / 2),
                        (x_port, y - width / 2),
                    ],
                    layer=wg_layer,
                )

    dbu = c.kcl.dbu
    for layer, offset in zip(xs.bbox_layers or (), xs.bbox_offsets or ()):
        slab = kdb.Region()
        body = kdb.DBox(
            -offset,
            -width_mmi / 2 - offset,
            length_mmi + offset,
            width_mmi / 2 + offset,
        )
        slab.insert(body.to_itype(dbu))
        for x_body, x_port, direction, ys in sides:
            outline = _side_slab(
                x_body,
                x_port,
                direction,
                max(abs(y) for y in ys),
                width,
                width_taper,
                length_taper,
                offset,
                dbu,
            )
            slab.insert(kdb.DPolygon([kdb.DPoint(*p) for p in outline]).to_itype(dbu))
        clip = kdb.DBox(x_in, body.bottom, x_out, body.top).to_itype(dbu)
        c.add_polygon((slab & kdb.Region(clip)).merged(), layer=layer)

    for _, x_port, direction, ys in sides:
        for y in ys:
            c.add_port(
                f"o{len(c.ports) + 1}",
                center=(x_port, y),
                orientation=180 if direction < 0 else 0,
                width=width,
                layer=wg_layer,
                port_type="optical",
            )
    return c


def _crossing(
    profile: tuple[tuple[float, float], ...],
    layer: LayerSpec,
    length_straight: float,
) -> gf.Component:
    """Draw four equal arms from a (distance, half-width) profile, tip first."""
    if length_straight < 0:
        raise ValueError("length_straight must be non-negative")
    end, half_width = profile[0]
    if length_straight:
        end += length_straight
        profile = ((end, half_width), *profile)

    # One quarter: down the left side of the south arm to the corner, then out
    # along the bottom side of the west arm. Rotating it by -90 deg three times
    # gives the other quarters.
    quarter = [(-hw, -d) for d, hw in profile]
    quarter += [(-d, -hw) for d, hw in reversed(profile[:-1])]
    points = []
    for _ in range(4):
        points += quarter
        quarter = [(y, -x) for x, y in quarter]

    c = gf.Component()
    c.add_polygon(points, layer=layer)
    for i, (x, y, orientation) in enumerate(
        ((-end, 0, 180), (0, end, 90), (end, 0, 0), (0, -end, 270)), 1
    ):
        c.add_port(
            f"o{i}",
            center=(x, y),
            orientation=orientation,
            width=2 * half_width,
            layer=layer,
        )
    return c
