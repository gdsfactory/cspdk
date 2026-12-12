"""Private cell bodies shared by several cspdk flavours.

The flavours keep their own decorated public cells (names, defaults and
docstrings) as thin wrappers around these helpers.
"""

from __future__ import annotations

import math

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
from gdsfactory.typings import ComponentSpec, CrossSectionSpec, LayerSpec


def _grating_coupler_rectangular(
    *,
    period: float,
    n_periods: int,
    fill_factor: float,
    length_taper: float,
    width_grating: float,
    length_grating: float,
    grating_offset: float,
    teeth_overhang: float,
    wavelength: float,
    cross_section: CrossSectionSpec,
    layer_grating: LayerSpec,
    fiber_angle: float = 10.0,
) -> gf.Component:
    """Hand-drawn rectangular grating coupler of the Cornerstone SOI platforms.

    A linear taper from the waveguide (o1) to a ``width_grating`` wide
    section of total length ``length_taper + length_grating``, with
    ``n_periods`` etched teeth on ``layer_grating`` that overhang the
    waveguide by ``teeth_overhang`` on each side. The first tooth starts
    ``grating_offset`` after the taper; o2 is the fiber port at the centre of
    the teeth.

    Args:
        period: grating period in um.
        n_periods: number of teeth.
        fill_factor: etched tooth width as a fraction of the period.
        length_taper: length of the taper up to the grating width in um.
        width_grating: waveguide width under the grating in um.
        length_grating: length of the full-width waveguide after the taper.
        grating_offset: distance from the end of the taper to the first tooth.
        teeth_overhang: how far the teeth extend beyond each side of the waveguide.
        wavelength: design centre wavelength in um (stored in info).
        cross_section: cross-section of the waveguide port.
        layer_grating: layer of the etched teeth.
        fiber_angle: fiber angle in degrees (stored in info).
    """
    xs = gf.get_cross_section(cross_section)
    w0, w1 = xs.width / 2, width_grating / 2
    x1 = length_taper
    x2 = length_taper + length_grating
    c = gf.Component()
    c.add_polygon(
        [(0, -w0), (x1, -w1), (x2, -w1), (x2, w1), (x1, w1), (0, w0)], layer=xs.layer
    )
    tooth = gf.snap.snap_to_grid(period * fill_factor)
    y = width_grating / 2 + teeth_overhang
    x0 = length_taper + grating_offset
    for i in range(n_periods):
        xmin = gf.snap.snap_to_grid(x0 + i * period)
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
        port_type="vertical_te",
        center=(gf.snap.snap_to_grid(x0 + ((n_periods - 1) * period + tooth) / 2), 0),
        orientation=0,
        width=width_grating,
        layer=layer_grating,
    )
    c.info["polarization"] = "te"
    c.info["wavelength"] = wavelength
    c.info["fiber_angle"] = fiber_angle
    return c


def _heater_gap(
    *,
    length: float,
    width: float,
    lead_width: float,
    pad_size: float,
    pad_offset: float,
) -> float:
    """Gap in um between the left and right lead/pad structures of ``_heater``.

    Zero or less means the two pads (and the e1/e2 contacts) merge into one.
    """
    left_extent = max(width / 2 + lead_width / 2, pad_offset + pad_size / 2)
    return length - 2 * left_extent


def _heater(
    *,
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
    """Hand-drawn TiN heater of the Cornerstone SiN platforms (``Heater`` cell).

    A ``width`` x ``length`` filament along x, centred on y = 0, from x = 0 to
    ``length``. At each end a lead rises from the filament: a trapezoid
    ``width`` wide at the filament and ``lead_width`` wide ``lead_height``
    above it, centred on x = width / 2 (mirrored at the other end). Its inner
    corner on the filament is rounded by a circle of radius width / 2 centred on
    the corner (2.5 deg vertices), as in the foundry cell. The contact-pad layer
    covers each lead and widens over ``taper_height`` into a square pad of side
    ``pad_size`` centred ``pad_offset`` from the filament end; e1 (left) and e2
    (right) sit on the pad tops.

    Args:
        length: filament length in um.
        width: filament width in um.
        lead_height: height of the leads above the filament edge in um.
        lead_width: width of the leads at the top in um.
        taper_height: height of the pad-layer taper from lead to pad in um.
        pad_size: side of the square contact pads in um.
        pad_offset: x of the left pad centre (and of the right pad centre from
            the right end) in um.
        layer_heater: filament layer.
        layer_pad: contact-pad layer.
    """
    c = gf.Component()
    dbu = c.kcl.dbu
    y0 = width / 2
    y1 = y0 + lead_height
    y2 = y1 + taper_height
    y3 = gf.snap.snap_to_grid(y2 + pad_size)

    def region(points: list[tuple[float, float]]) -> kdb.Region:
        return kdb.Region(
            kdb.DPolygon([kdb.DPoint(x, y) for x, y in points]).to_itype(dbu)
        )

    def mirrored(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(length - x, y) for x, y in points]

    # x-bounds of the left lead top (centred on x = width / 2) and left pad.
    lx0, lx1 = y0 - lead_width / 2, y0 + lead_width / 2
    px0, px1 = pad_offset - pad_size / 2, pad_offset + pad_size / 2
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
    if width_mmi < 2 * width_taper + gap_mmi - 1e-9:
        raise ValueError("width_mmi must accommodate both tapers and gap_mmi.")
    if width >= width_taper + gap_mmi:
        raise ValueError("MMI access waveguides must not touch at the ports.")
    y_port = (gap_mmi + width_taper) / 2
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
            c.add_polygon(
                [
                    (x_body, y - width_taper / 2),
                    (x_body, y + width_taper / 2),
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

    ports = [("o1", x_in, ys_in[0], 180)]
    if inputs == 2:
        ports.append(("o2", x_in, ys_in[1], 180))
    ports += [
        (f"o{len(ports) + 1}", x_out, ys_out[0], 0),
        (f"o{len(ports) + 2}", x_out, ys_out[1], 0),
    ]
    for name, x, y, orientation in ports:
        c.add_port(
            name,
            center=(x, y),
            orientation=orientation,
            width=width,
            layer=wg_layer,
            port_type="optical",
        )
    return c


def _crossing_outline(
    profile: tuple[tuple[float, float], ...],
) -> list[tuple[float, float]]:
    """Closed outline of four arms sharing ``profile``, centred on the origin."""
    # One quarter: down the left side of the south arm to the corner, then out
    # along the bottom side of the west arm. Rotating it by -90 deg three times
    # gives the other quarters.
    quarter = [(-hw, -d) for d, hw in profile]
    quarter += [(-d, -hw) for d, hw in reversed(profile[:-1])]
    points = []
    for _ in range(4):
        points += quarter
        quarter = [(y, -x) for x, y in quarter]
    return points
