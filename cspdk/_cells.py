"""Private cell bodies shared by several cspdk flavours.

The flavours keep their own decorated public cells (names, defaults and
docstrings) as thin wrappers around these helpers.
"""

from __future__ import annotations

import math

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
from gdsfactory.typings import CrossSectionSpec, LayerSpec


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
