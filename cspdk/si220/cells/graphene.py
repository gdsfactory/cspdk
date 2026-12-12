"""Parametric graphene (single-layer graphene, SLG) devices of the Run 50 call.

With default arguments each cell reproduces its Cornerstone MPW Run 50 template
cell exactly (``SOI220_cband_TE_strip_SLG_<Device>[_with_GC]``,
tests/test_si220_run50_fixed.py checks the XOR on every layer).

The curved gate leads use partial Euler bends on layer 164/2. The minimum
radii and sample counts reproduce the original polygons on a 1 nm grid.

A 450 nm strip waveguide runs along y through the device, centred on (0, 0): o1
is its top end and o2 its bottom end. The device sits in a rectangular graphene
field. On the graphene layers 161/2 and 162/2 the template draws the field with
the channel cut out, i.e. the drawn shape is the graphene that is etched away and
the channel is the hole. The Au contacts (163/2, 164/2) are trapezoids from the
channel edge to the pads, and the pads (165/2, 166/2) sit either side of the
waveguide. The graphene exclusion zone (169/1) is the bounding box of the graphene
layers grown by 5 um.

The ``_with_gc`` cells place the device between two rectangular grating couplers:
a straight waveguide continues each end of the device waveguide into a grating, so
o1 and o2 are the fibre ports of the top and bottom gratings, and the device and
its pads stay where they are in the bare cell.

The pads are probed directly: each pad port is on the pad's own layer, on the edge
facing away from the waveguide. The design rules keep PAD (41/0) 50 um away
from the exclusion zone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import gdsfactory as gf
import klayout.db as kdb
from gdsfactory.typings import ComponentSpec, LayerSpec

from cspdk._checks import _TOLERANCE, check_min
from cspdk.si220._ports import _add_fiber_port, _add_optical_port, _add_pad_port
from cspdk.si220.tech import LAYER, TECH

_CROSS_SECTION = "strip_cband"
_EXCLUSION_MARGIN = 5.0  # um, exclusion zone (169/1) around the graphene layers
_CONTACT_PAD_OVERLAP = 2.0  # um, how far a contact trapezoid runs onto its pad

# Gate leads of graphene_pte_metallic (164/2), template values: each gate strip
# runs 0.2 um past the channel end into a 15 um taper that widens it to a 4 um
# lead. The lead climbs to an arm, 32.45-36.45 um above the gate pad's bottom
# edge, that ends 5 um inside the gate pad.
_GATE_STRIP_EXTENSION = 0.2
_GATE_TAPER_LENGTH = 15.0
_GATE_LEAD_WIDTH = 4.0
_GATE_ARM_TOP = 36.45  # above the gate pad's bottom edge
_GATE_PAD_OVERLAP = 5.0

# graphene_bolometer_no_gate removes the 2nd graphene (162/2) across the field
# from 75 um above the field's bottom edge to 10 um past its top edge (the gated
# bolometer's 162/2 shape).
_GRAPHENE2_BOTTOM_INSET = 75.0
_GRAPHENE2_TOP_OVERHANG = 10.0


################
# Shared geometry
################


def _box(x0: float, y0: float, x1: float, y1: float) -> kdb.DBox:
    """The box with corners (x0, y0) and (x1, y1), in any order."""
    return kdb.DBox(x0, y0, x1, y1)


def _add_box(c: gf.Component, box: kdb.DBox, layer: LayerSpec) -> None:
    c.add_polygon(kdb.DPolygon(box), layer=layer)


def _add_waveguide(c: gf.Component, length: float) -> None:
    """Add the strip waveguide along y, centred on the origin, and o1 and o2."""
    xs = gf.get_cross_section(_CROSS_SECTION)
    w = xs.width / 2
    _add_box(c, _box(-w, -length / 2, w, length / 2), xs.layer)
    _add_optical_port(c, "o1", (0, length / 2), 90, _CROSS_SECTION)
    _add_optical_port(c, "o2", (0, -length / 2), 270, _CROSS_SECTION)


def _add_field(
    c: gf.Component,
    layer: LayerSpec,
    length: float,
    field_width: float,
    channels: list[kdb.DBox],
) -> None:
    """Add the graphene field on ``layer`` with the ``channels`` cut out of it."""
    polygon = kdb.DPolygon(
        _box(-field_width / 2, -length / 2, field_width / 2, length / 2)
    )
    for channel in channels:
        polygon.insert_hole(channel)
    c.add_polygon(polygon, layer=layer)


@dataclass(frozen=True)
class _Pads:
    """Dimensions shared by the probe pads and the Au contacts feeding them."""

    width: float
    height: float
    gap: float

    def __post_init__(self) -> None:
        for name, value in (("pad_width", self.width), ("pad_height", self.height)):
            check_min(name, value, TECH.graphene_pad_min, TECH.design_rules)
            if value > TECH.graphene_pad_max:
                raise ValueError(
                    f"{name}={value} um is above the {TECH.graphene_pad_max} um maximum "
                    f"feature length ({TECH.design_rules})"
                )
        check_min("pad_gap", self.gap, TECH.graphene_pad_min, TECH.design_rules)

    def add(
        self, c: gf.Component, name: str, layer: LayerSpec, side: int, y: float = 0
    ) -> None:
        """Place a pad on the west (-1) or east (+1) side with an outward port."""
        inner = side * self.gap / 2
        outer = inner + side * self.width
        _add_box(c, _box(inner, y - self.height / 2, outer, y + self.height / 2), layer)
        _add_pad_port(c, name, (outer, y), 0 if side > 0 else 180, self.height, layer)

    def contact(
        self, c: gf.Component, layer: LayerSpec, side: int, gap: float, length: float
    ) -> None:
        """Taper from the channel to a 2 µm overlap on the signal or ground pad."""
        inner = side * gap / 2
        outer = side * (self.gap / 2 + _CONTACT_PAD_OVERLAP)
        c.add_polygon(
            [
                (inner, -length / 2),
                (outer, -self.height / 2),
                (outer, self.height / 2),
                (inner, length / 2),
            ],
            layer=layer,
        )


def _add_exclusion_zone(c: gf.Component) -> None:
    """Add the exclusion zone: the graphene layers' bounding box grown by 5 um."""
    box = kdb.DBox()
    for layer in (
        LAYER.GRAPHENE1,
        LAYER.GRAPHENE2,
        LAYER.GRAPHENE_CONTACT1,
        LAYER.GRAPHENE_CONTACT2,
        LAYER.GRAPHENE_PAD1,
        LAYER.GRAPHENE_PAD2,
    ):
        box += c.dbbox(gf.get_layer(layer))
    _add_box(c, box.enlarged(_EXCLUSION_MARGIN), LAYER.GRAPHENE_EXCLUSION)


def _check_contacts_on_graphene(contact_gap: float, graphene_width: float) -> None:
    if contact_gap >= graphene_width:
        raise ValueError(
            f"contact_gap={contact_gap} um must be smaller than "
            f"graphene_width={graphene_width} um for the contacts to reach the graphene"
        )


def _check_contacts_reach_pads(
    contact_gap: float, pad_gap: float, minimum: float
) -> None:
    """Check that each contact trapezoid is at least ``minimum`` wide.

    A contact runs from the channel edge, ``contact_gap / 2`` from the waveguide
    axis, to 2 um onto its pad, ``pad_gap / 2 + 2`` from the axis.
    """
    span = pad_gap / 2 + _CONTACT_PAD_OVERLAP - contact_gap / 2
    if span < minimum - _TOLERANCE:
        raise ValueError(
            f"contact_gap={contact_gap} um is too wide for pad_gap={pad_gap} um: "
            f"each contact must span at least {minimum} um from the channel to "
            f"{_CONTACT_PAD_OVERLAP} um onto its pad ({TECH.design_rules})"
        )


def _check_field(
    layer: str,
    length: float,
    field_width: float,
    channels: list[kdb.DBox],
    minimum: float,
) -> None:
    """Check that the field on ``layer`` leaves ``minimum`` around every channel.

    The field is drawn, so the rails between a channel and the field edge are
    features of the layer; this also rejects channels outside the field and
    non-positive ``length`` or ``field_width``.
    """
    for channel in channels:
        margin = min(
            channel.left + field_width / 2,
            field_width / 2 - channel.right,
            channel.bottom + length / 2,
            length / 2 - channel.top,
        )
        if margin < minimum - _TOLERANCE:
            raise ValueError(
                f"length={length} um and field_width={field_width} um must leave at "
                f"least {minimum} um of the {layer} field around each channel "
                f"({TECH.design_rules})"
            )


################
# Devices
################


def _detector(
    length: float,
    field_width: float,
    graphene_length: float,
    graphene_width: float,
    contact_gap: float,
    pads: _Pads,
) -> gf.Component:
    """The common waveguide, graphene channel and two signal contacts."""
    rules = TECH.design_rules
    check_min("graphene_width", graphene_width, TECH.graphene1_min, rules)
    check_min("graphene_length", graphene_length, TECH.graphene1_min, rules)
    check_min("contact_gap", contact_gap, TECH.graphene_contact1_min, rules)
    _check_contacts_on_graphene(contact_gap, graphene_width)
    _check_contacts_reach_pads(contact_gap, pads.gap, TECH.graphene_contact1_min)
    y = graphene_length / 2
    channel = _box(-graphene_width / 2, -y, graphene_width / 2, y)
    _check_field("161/2", length, field_width, [channel], TECH.graphene1_min)

    c = gf.Component()
    _add_waveguide(c, length)
    _add_field(c, LAYER.GRAPHENE1, length, field_width, [channel])
    for side in (-1, 1):
        pads.contact(c, LAYER.GRAPHENE_CONTACT1, side, contact_gap, graphene_length)
    return c


def _check_etch_length(length: float) -> None:
    check_min(
        "length",
        length,
        _GRAPHENE2_BOTTOM_INSET - _GRAPHENE2_TOP_OVERHANG + TECH.graphene2_min,
        TECH.design_rules,
    )


def _etch_second_sheet(c: gf.Component, length: float, field_width: float) -> None:
    """The Run 50 etch window extends 10 µm past the top of the field."""
    _add_box(
        c,
        _box(
            -field_width / 2,
            -length / 2 + _GRAPHENE2_BOTTOM_INSET,
            field_width / 2,
            length / 2 + _GRAPHENE2_TOP_OVERHANG,
        ),
        LAYER.GRAPHENE2,
    )


def _draw_gate_trace(c: gf.Component, path: gf.Path, side: int = 1) -> None:
    """Offset the full centreline before snapping the two edges to the GDS grid."""
    half = _GATE_LEAD_WIDTH / 2
    outer = path.copy().offset(half).points
    inner = path.copy().offset(-half).points
    c.add_polygon(
        [(side * x, y) for x, y in (*outer, *inner[::-1])],
        layer=LAYER.GRAPHENE_CONTACT2,
    )


@gf.cell(tags=["graphene", "detector"])
def graphene_bolometer_no_gate(
    length: float = 300.0,
    field_width: float = 300.0,
    graphene_length: float = 80.0,
    graphene_width: float = 5.5,
    contact_gap: float = 1.5,
    pad_width: float = 60.0,
    pad_height: float = 90.0,
    pad_gap: float = 10.0,
) -> gf.Component:
    """Graphene bolometric photodetector without a gate.

    The default arguments reproduce the Cornerstone Run 50 cell
    ``SOI220_cband_TE_strip_SLG_Bolometer_no_gate`` (310 um x 320 um). A graphene
    channel (161/2) on the waveguide is contacted by two Au strips (163/2) that
    widen into the S (e1, west) and G (e2, east) pads (165/2). The 2nd graphene
    (162/2) is etched away over the device.

    Args:
        length: waveguide length, also the length of the graphene field along it.
        field_width: width of the graphene field across the waveguide.
        graphene_length: length of the graphene channel along the waveguide.
        graphene_width: width of the graphene channel, centred on the waveguide.
        contact_gap: gap between the two contacts (163/2) across the waveguide.
        pad_width: pad size across the waveguide.
        pad_height: pad size along the waveguide; also the port width.
        pad_gap: gap between the two pads across the waveguide.
    """
    _check_etch_length(length)
    pads = _Pads(pad_width, pad_height, pad_gap)
    c = _detector(
        length,
        field_width,
        graphene_length,
        graphene_width,
        contact_gap,
        pads,
    )
    _etch_second_sheet(c, length, field_width)
    pads.add(c, "e1", LAYER.GRAPHENE_PAD1, -1)
    pads.add(c, "e2", LAYER.GRAPHENE_PAD1, 1)
    _add_exclusion_zone(c)
    return c


def _gated_bolometer(
    length: float,
    field_width: float,
    graphene_length: float,
    graphene_width: float,
    contact_gap: float,
    pads: _Pads,
    gate_width: float,
    gate_pad_gap: float,
    *,
    metallic: bool,
) -> gf.Component:
    c = _detector(
        length,
        field_width,
        graphene_length,
        graphene_width,
        contact_gap,
        pads,
    )
    check_min("gate_width", gate_width, TECH.graphene_contact2_min, TECH.design_rules)
    check_min("gate_pad_gap", gate_pad_gap, TECH.graphene_pad_min, TECH.design_rules)
    if gate_width >= contact_gap:
        raise ValueError("gate_width must fit between the contacts")
    y = graphene_length / 2
    w = gate_width / 2
    gate = _box(-w, -y, w, y)
    metal = LAYER.GRAPHENE_CONTACT2
    if metallic:
        _check_field("162/2", length, field_width, [gate], TECH.graphene2_min)
        _add_field(c, LAYER.GRAPHENE2, length, field_width, [gate])
        # The 8 µm taper overlaps the last 2 µm of the channel.
        start = y - 2
        _add_box(c, _box(-w, start, w, y), metal)
        bend = gf.path.euler(radius=8, angle=-90, p=0.5, npoints=50)
    else:
        _check_etch_length(length)
        _etch_second_sheet(c, length, field_width)
        _add_box(c, gate, metal)
        start = y
        bend = gf.path.euler(radius=7.45, angle=-90, p=0.5, npoints=46)

    taper_end = start + 8
    half = _GATE_LEAD_WIDTH / 2
    c.add_polygon(
        [(-w, start), (-half, taper_end), (half, taper_end), (w, start)], layer=metal
    )
    # Enter the gate pad 8 µm above its lower edge and finish on its centreline.
    pad_bottom = pads.height / 2 + gate_pad_gap
    rise = pad_bottom + 8 - bend.info["Reff"]
    run = (pads.gap + pads.width) / 2 - bend.info["Reff"]
    if rise <= taper_end or run <= 0:
        raise ValueError("gate lead does not fit between the taper and gate pad")
    path = gf.Path([(0, taper_end), (0, rise)])
    path.append(bend)
    path.append(gf.path.straight(run))
    _draw_gate_trace(c, path)
    pads.add(c, "e1", LAYER.GRAPHENE_PAD1, -1)
    pads.add(c, "e2", LAYER.GRAPHENE_PAD2, 1, pad_bottom + pads.height / 2)
    pads.add(c, "e3", LAYER.GRAPHENE_PAD1, 1)
    _add_exclusion_zone(c)
    return c


@gf.cell(tags=["graphene", "detector"])
def graphene_bolometer(
    length: float = 300.0,
    field_width: float = 300.0,
    graphene_length: float = 80.0,
    graphene_width: float = 5.5,
    contact_gap: float = 1.5,
    pad_width: float = 60.0,
    pad_height: float = 90.0,
    pad_gap: float = 10.0,
    gate_width: float = 1.35,
    gate_pad_gap: float = 10.0,
) -> gf.Component:
    """Gated graphene bolometer (Run 50).

    Dimensions follow ``graphene_bolometer_no_gate`` in µm. The gate of width
    ``gate_width`` runs along the channel. The gate pad (e2) sits
    ``gate_pad_gap`` above ground (e3), opposite the signal pad (e1).

    Args:
        length: Waveguide length along the graphene field.
        field_width: Field width across the waveguide.
        graphene_length: Channel length along the waveguide.
        graphene_width: Channel width across the waveguide.
        contact_gap: Separation between the two channel contacts.
        pad_width: Pad size across the guide.
        pad_height: Pad size along the guide.
        pad_gap: Spacing between the signal and ground pads.
        gate_width: Width of each gate strip.
        gate_pad_gap: Gap from each gate pad to the pad below it.
    """
    return _gated_bolometer(
        length,
        field_width,
        graphene_length,
        graphene_width,
        contact_gap,
        _Pads(pad_width, pad_height, pad_gap),
        gate_width,
        gate_pad_gap,
        metallic=False,
    )


@gf.cell(tags=["graphene", "detector"])
def graphene_bolometer_metallic(
    length: float = 300.0,
    field_width: float = 300.0,
    graphene_length: float = 80.0,
    graphene_width: float = 5.5,
    contact_gap: float = 1.5,
    pad_width: float = 60.0,
    pad_height: float = 90.0,
    pad_gap: float = 10.0,
    gate_width: float = 1.35,
    gate_pad_gap: float = 10.0,
) -> gf.Component:
    """Graphene bolometer with a metallic gate (Run 50).

    Dimensions follow ``graphene_bolometer_no_gate`` in µm. The gate of width
    ``gate_width`` runs along the channel. The gate pad (e2) sits
    ``gate_pad_gap`` above ground (e3), opposite the signal pad (e1).

    Args:
        length: Waveguide length along the graphene field.
        field_width: Field width across the waveguide.
        graphene_length: Channel length along the waveguide.
        graphene_width: Channel width across the waveguide.
        contact_gap: Separation between the two channel contacts.
        pad_width: Pad size across the guide.
        pad_height: Pad size along the guide.
        pad_gap: Spacing between the signal and ground pads.
        gate_width: Width of each gate strip.
        gate_pad_gap: Gap from each gate pad to the pad below it.
    """
    return _gated_bolometer(
        length,
        field_width,
        graphene_length,
        graphene_width,
        contact_gap,
        _Pads(pad_width, pad_height, pad_gap),
        gate_width,
        gate_pad_gap,
        metallic=True,
    )


@gf.cell(tags=["graphene", "modulator"])
def graphene_eam(
    length: float = 200.0,
    field_width: float = 200.0,
    graphene_length: float = 80.0,
    graphene_width: float = 5.5,
    overlap_width: float = 0.55,
    contact_gap: float = 1.5,
    pad_width: float = 60.0,
    pad_height: float = 90.0,
    pad_gap: float = 10.0,
) -> gf.Component:
    """Double-layer graphene electro-absorption modulator.

    The default arguments reproduce the Cornerstone Run 50 cell
    ``SOI220_cband_TE_strip_SLG_EAM`` (210 um x 210 um). The 1st graphene (161/2)
    runs from under the west contact (163/2) across the waveguide, the 2nd graphene
    (162/2) from under the east contact (164/2); they overlap by ``overlap_width``
    on the waveguide, forming the capacitor. The contacts widen into the S (e1,
    west, 165/2) and G (e2, east, 166/2) pads.

    Args:
        length: waveguide length, also the length of the graphene field along it.
        field_width: width of the graphene field across the waveguide.
        graphene_length: length of the graphene channels along the waveguide.
        graphene_width: span of the two channels across the waveguide, from the
            outer edge of one to the outer edge of the other, centred on it.
        overlap_width: width of the double-layer overlap, centred on the waveguide.
        contact_gap: gap between the two contacts across the waveguide.
        pad_width: pad size across the waveguide.
        pad_height: pad size along the waveguide; also the port width.
        pad_gap: gap between the two pads across the waveguide.
    """
    rules = TECH.design_rules
    pads = _Pads(pad_width, pad_height, pad_gap)
    sheet_width = (graphene_width + overlap_width) / 2
    check_min(
        "(graphene_width + overlap_width) / 2", sheet_width, TECH.graphene1_min, rules
    )
    check_min("graphene_length", graphene_length, TECH.graphene1_min, rules)
    _check_contacts_on_graphene(contact_gap, graphene_width)
    if not 0 < overlap_width < contact_gap:
        raise ValueError(
            f"overlap_width={overlap_width} um must be positive and smaller than "
            f"contact_gap={contact_gap} um"
        )
    # Both contacts span the same width; the 163/2 (west) minimum is the larger.
    _check_contacts_reach_pads(contact_gap, pad_gap, TECH.graphene_contact1_min)
    y = graphene_length / 2
    fields = []
    for layer, name, minimum, side in (
        (LAYER.GRAPHENE1, "161/2", TECH.graphene1_min, -1),
        (LAYER.GRAPHENE2, "162/2", TECH.graphene2_min, 1),
    ):
        x_out = side * graphene_width / 2
        x_in = -side * overlap_width / 2
        channel = _box(x_in, -y, x_out, y)
        _check_field(name, length, field_width, [channel], minimum)
        fields.append((layer, channel))

    c = gf.Component()
    _add_waveguide(c, length)
    for layer, channel in fields:
        _add_field(c, layer, length, field_width, [channel])
    for layer, side in ((LAYER.GRAPHENE_CONTACT1, -1), (LAYER.GRAPHENE_CONTACT2, 1)):
        pads.contact(c, layer, side, contact_gap, graphene_length)
    pads.add(c, "e1", LAYER.GRAPHENE_PAD1, -1)
    pads.add(c, "e2", LAYER.GRAPHENE_PAD2, 1)
    _add_exclusion_zone(c)
    return c


def _add_gate_lead(
    c: gf.Component,
    side: int,
    x_in: float,
    x_out: float,
    y: float,
    taper_top: float,
    arm_top: float,
    pad_gap: float,
) -> None:
    """Add a gate strip of graphene_pte_metallic and its lead to the gate pad.

    The strip spans ``x_in`` to ``x_out`` from the waveguide axis and runs from the
    channel's bottom end (-``y``) 0.2 um past its top end; a taper widens it to the
    4 um lead, which climbs to ``arm_top`` and turns outwards onto the gate pad.
    """
    layer = LAYER.GRAPHENE_CONTACT2
    strip_top = y + _GATE_STRIP_EXTENSION
    x_lead = x_in + _GATE_LEAD_WIDTH
    x_arm = pad_gap / 2 + _GATE_PAD_OVERLAP
    arm_bottom = arm_top - _GATE_LEAD_WIDTH
    _add_box(c, _box(side * x_in, -y, side * x_out, strip_top), layer)
    c.add_polygon(
        [
            (side * x_in, strip_top),
            (side * x_in, taper_top),
            (side * x_lead, taper_top),
            (side * x_out, strip_top),
        ],
        layer=layer,
    )
    c.add_polygon(
        [
            (side * x_in, taper_top),
            (side * x_in, arm_top),
            (side * x_arm, arm_top),
            (side * x_arm, arm_bottom),
            (side * x_lead, arm_bottom),
            (side * x_lead, taper_top),
        ],
        layer=layer,
    )


def _add_split_gate(
    c: gf.Component,
    x_in: float,
    x_out: float,
    y: float,
    pad_gap: float,
    pad_width: float,
    pad_bottom: float,
) -> None:
    """Two mirrored 4 µm traces from the split gate to the gate pads."""
    metal = LAYER.GRAPHENE_CONTACT2
    # The gate overlaps each graphene strip by 200 nm. A 12 µm taper
    # starts 1.8 µm beyond the channel and feeds two quarter turns.
    start = y + 1.8
    end = start + 12
    lead_x = x_in + _GATE_LEAD_WIDTH / 2
    bend = gf.path.euler(radius=2.85, angle=90, p=0.5, npoints=17)
    radius = bend.info["Reff"]
    # Bend back 8 µm above the channel, then enter the pad by 3 µm.
    turn_y = y + 8 + radius
    pad_x = pad_gap / 2 + 10
    run = pad_x - lead_x - 2 * radius
    rise = pad_bottom + 3 - turn_y
    if run <= 0 or rise <= 0 or pad_width < 12:
        raise ValueError(
            "the split gate leads do not fit between the tapers and gate pads"
        )
    trace = gf.Path([(lead_x, end), (lead_x, turn_y)])
    trace.append(bend)
    trace.append(gf.path.straight(run))
    trace.append(bend)
    trace.append(gf.path.straight(rise))
    for side in (-1, 1):
        left, right = side * x_in, side * x_out
        _add_box(c, _box(left, y - 0.2, right, start), metal)
        c.add_polygon(
            [
                (left, start),
                (right, start),
                (side * (x_in + _GATE_LEAD_WIDTH), end),
                (left, end),
            ],
            layer=metal,
        )
        _draw_gate_trace(c, trace, side)


@gf.cell(tags=["graphene", "detector"])
def graphene_pte_metallic(
    length: float = 220.0,
    field_width: float = 200.0,
    graphene_length: float = 50.0,
    graphene_width: float = 5.5,
    contact_gap: float = 1.5,
    gate_width: float = 0.425,
    gate_gap: float = 0.5,
    pad_width: float = 60.0,
    pad_height: float = 60.0,
    pad_gap: float = 10.0,
    gate_pad_gap: float = 10.0,
) -> gf.Component:
    """Metallic split-gate graphene photo-thermoelectric detector.

    The default arguments reproduce the Cornerstone Run 50 cell
    ``SOI220_cband_TE_strip_SLG_PTE_metallic`` (210 um x 230 um). A graphene
    channel (161/2) on the waveguide is contacted by two Au strips (163/2) that
    widen into the S (e1) and G (e4) pads (165/2). Two Au gate strips (164/2), on
    2nd-graphene strips (162/2) of the same footprint, run along the channel
    either side of the waveguide; leads take them to the Gate1 (e2) and Gate2 (e3)
    pads (166/2) above the S and G pads.

    Args:
        length: waveguide length, also the length of the graphene field along it.
        field_width: width of the graphene field across the waveguide.
        graphene_length: length of the graphene channel along the waveguide.
        graphene_width: width of the graphene channel, centred on the waveguide.
        contact_gap: gap between the two contacts (163/2) across the waveguide.
        gate_width: width of each gate strip.
        gate_gap: gap between the two gate strips, centred on the waveguide.
        pad_width: pad size across the waveguide.
        pad_height: pad size along the waveguide; also the port width.
        pad_gap: gap between the pads either side of the waveguide.
        gate_pad_gap: gap between a gate pad and the S or G pad below it.
    """
    return _pte(
        length,
        field_width,
        graphene_length,
        graphene_width,
        contact_gap,
        gate_width,
        gate_gap,
        _Pads(pad_width, pad_height, pad_gap),
        gate_pad_gap,
        metallic=True,
    )


@gf.cell(tags=["graphene", "detector"])
def graphene_pte(
    length: float = 220.0,
    field_width: float = 200.0,
    graphene_length: float = 50.0,
    graphene_width: float = 5.5,
    contact_gap: float = 1.5,
    gate_width: float = 0.425,
    gate_gap: float = 0.5,
    pad_width: float = 60.0,
    pad_height: float = 60.0,
    pad_gap: float = 10.0,
    gate_pad_gap: float = 10.0,
) -> gf.Component:
    """Graphene photo-thermoelectric detector with a split graphene gate.

    Dimensions and port order follow ``graphene_pte_metallic``. Each gate
    contact overlaps the end of one second-sheet strip, leaving the central
    channel uncovered. The curved leads connect to e2 and e3.

    Args:
        length: Waveguide length along the graphene field.
        field_width: Field width across the waveguide.
        graphene_length: Channel length along the waveguide.
        graphene_width: Channel width across the waveguide.
        contact_gap: Separation between the two channel contacts.
        gate_width: Width of each gate strip.
        gate_gap: Gap between split gates.
        pad_width: Pad size across the guide.
        pad_height: Pad size along the guide.
        pad_gap: Spacing between the signal and ground pads.
        gate_pad_gap: Gap from each gate pad to the pad below it.
    """
    return _pte(
        length,
        field_width,
        graphene_length,
        graphene_width,
        contact_gap,
        gate_width,
        gate_gap,
        _Pads(pad_width, pad_height, pad_gap),
        gate_pad_gap,
        metallic=False,
    )


def _pte(
    length: float,
    field_width: float,
    graphene_length: float,
    graphene_width: float,
    contact_gap: float,
    gate_width: float,
    gate_gap: float,
    pads: _Pads,
    gate_pad_gap: float,
    *,
    metallic: bool,
) -> gf.Component:
    c = _detector(
        length,
        field_width,
        graphene_length,
        graphene_width,
        contact_gap,
        pads,
    )
    rules = TECH.design_rules
    check_min("gate_pad_gap", gate_pad_gap, TECH.graphene_pad_min, rules)
    gate_min = max(TECH.graphene2_min, TECH.graphene_contact2_min)
    check_min("gate_width", gate_width, gate_min, rules)
    check_min("gate_gap", gate_gap, gate_min, rules)
    if gate_gap / 2 + gate_width >= contact_gap / 2:
        raise ValueError(
            f"the gate strips (gate_gap={gate_gap}, gate_width={gate_width} um) must "
            f"fit between the contacts (contact_gap={contact_gap} um)"
        )
    gate_pad_y0 = pads.height / 2 + gate_pad_gap
    y = graphene_length / 2
    x_in = gate_gap / 2
    x_out = gate_gap / 2 + gate_width
    gate_channels = [_box(-x_out, -y, -x_in, y), _box(x_in, -y, x_out, y)]
    _check_field("162/2", length, field_width, gate_channels, TECH.graphene2_min)

    _add_field(c, LAYER.GRAPHENE2, length, field_width, gate_channels)
    if metallic:
        arm_top = gate_pad_y0 + _GATE_ARM_TOP
        taper_top = y + _GATE_STRIP_EXTENSION + _GATE_TAPER_LENGTH
        if _GATE_ARM_TOP > pads.height or arm_top - _GATE_LEAD_WIDTH <= taper_top:
            raise ValueError(
                "the gate leads must fit above the tapers and inside the pads"
            )
        for side in (-1, 1):
            _add_gate_lead(c, side, x_in, x_out, y, taper_top, arm_top, pads.gap)
    else:
        _add_split_gate(c, x_in, x_out, y, pads.gap, pads.width, gate_pad_y0)
    pads.add(c, "e1", LAYER.GRAPHENE_PAD1, -1)
    y_gate = gate_pad_y0 + pads.height / 2
    pads.add(c, "e2", LAYER.GRAPHENE_PAD2, -1, y_gate)
    pads.add(c, "e3", LAYER.GRAPHENE_PAD2, 1, y_gate)
    pads.add(c, "e4", LAYER.GRAPHENE_PAD1, 1)
    _add_exclusion_zone(c)
    return c


################
# Devices between two grating couplers
################


def _fiber_centre(gc: gf.ComponentReference) -> tuple[tuple[float, float], float]:
    """The fibre port position of ``gc`` in um, and its orientation.

    The template's fibre ports sit at the centre of the grating teeth (GRA),
    rounded away from the device when the centre falls half-way between two grid
    points; the grating's own vertical_te port may be 1 nm off it. When the port
    is within 1 nm of the teeth centre the teeth centre is used, otherwise the
    port's own position (a grating whose fibre port is elsewhere).
    """
    (fiber,) = gc.ports.filter(port_type="vertical_te")
    angle = math.radians(fiber.orientation)
    direction = (round(math.cos(angle)), round(math.sin(angle)))
    x, y = fiber.center
    teeth_x, teeth_y = _teeth_centre(gc, direction)
    dbu = gc.kcl.dbu
    if abs(teeth_x - x) <= dbu + _TOLERANCE and abs(teeth_y - y) <= dbu + _TOLERANCE:
        return (teeth_x, teeth_y), fiber.orientation
    return (x, y), fiber.orientation


def _teeth_centre(
    gc: gf.ComponentReference, direction: tuple[int, int]
) -> tuple[float, float]:
    """The centre of the grating teeth (GRA) of ``gc``, in um.

    When the centre falls half-way between two grid points it is rounded away
    from the device, along ``direction``, as in the template's fibre ports.
    """
    box = gc.ibbox(gf.get_layer(LAYER.GRA))

    def middle(low: int, high: int, d: int) -> int:
        total = low + high
        return (total + d * (total % 2)) // 2

    dbu = gc.kcl.dbu
    return (
        middle(box.left, box.right, direction[0]) * dbu,
        middle(box.bottom, box.top, direction[1]) * dbu,
    )


def _with_grating_couplers(
    device: ComponentSpec,
    extension: float,
    grating_coupler: ComponentSpec,
    *,
    extra_top: float = 0,
) -> gf.Component:
    """Place ``device`` between two grating couplers.

    A straight of length ``extension`` continues each waveguide port of the device
    (o1 top, o2 bottom) into a grating coupler, whose fibre port becomes o1 or o2.
    The device's pad ports are kept.
    """
    if extension < 0:
        raise ValueError(f"extension={extension} um must not be negative")
    c = gf.Component()
    ref = c.add_ref(gf.get_component(device), name="device")
    for name, end in (("o1", "top"), ("o2", "bottom")):
        port = ref.ports[name]
        lead_length = extension + (extra_top if end == "top" else 0)
        if lead_length > 0:
            straight = c.add_ref(
                gf.get_component(
                    "straight", length=lead_length, cross_section=_CROSS_SECTION
                ),
                name=f"waveguide_{end}",
            )
            straight.connect("o1", port)
            port = straight.ports["o2"]
        gc = c.add_ref(gf.get_component(grating_coupler), name=f"grating_{end}")
        gc.connect("o1", port)
        _add_fiber_port(c, name, *_fiber_centre(gc))
    c.add_ports(ref.ports.filter(port_type="electrical"))
    return c


@gf.cell(tags=["graphene", "detector"])
def graphene_bolometer_no_gate_with_gc(
    device: ComponentSpec = "graphene_bolometer_no_gate",
    extension: float = 55.0,
    grating_coupler: ComponentSpec = "grating_coupler_rectangular",
) -> gf.Component:
    """Ungated graphene bolometer between two grating couplers.

    The default arguments reproduce the Cornerstone Run 50 cell
    ``SOI220_cband_TE_strip_SLG_Bolometer_no_gate_with_GC``.

    Args:
        device: the bolometer, e.g. a ``graphene_bolometer_no_gate`` partial.
        extension: length of the straight between each device end and grating.
        grating_coupler: the grating coupler at each end.
    """
    return _with_grating_couplers(device, extension, grating_coupler)


@gf.cell(tags=["graphene", "modulator"])
def graphene_eam_with_gc(
    device: ComponentSpec = "graphene_eam",
    extension: float = 55.0,
    grating_coupler: ComponentSpec = "grating_coupler_rectangular",
) -> gf.Component:
    """Graphene electro-absorption modulator between two grating couplers.

    The default arguments reproduce the Cornerstone Run 50 cell
    ``SOI220_cband_TE_strip_SLG_EAM_with_GC``.

    Args:
        device: the modulator, e.g. a ``graphene_eam`` partial.
        extension: length of the straight between each device end and grating.
        grating_coupler: the grating coupler at each end.
    """
    return _with_grating_couplers(device, extension, grating_coupler)


@gf.cell(tags=["graphene", "detector"])
def graphene_pte_metallic_with_gc(
    device: ComponentSpec = "graphene_pte_metallic",
    extension: float = 55.0,
    grating_coupler: ComponentSpec = "grating_coupler_rectangular",
) -> gf.Component:
    """Metallic-gate graphene photo-thermoelectric detector between two gratings.

    The default arguments reproduce the Cornerstone Run 50 cell
    ``SOI220_cband_TE_strip_SLG_PTE_metallic_with_GC``.

    Args:
        device: the detector, e.g. a ``graphene_pte_metallic`` partial.
        extension: length of the straight between each device end and grating.
        grating_coupler: the grating coupler at each end.
    """
    return _with_grating_couplers(device, extension, grating_coupler)


@gf.cell(tags=["graphene", "detector"])
def graphene_bolometer_with_gc(
    device: ComponentSpec = "graphene_bolometer",
    extension: float = 55.0,
    grating_coupler: ComponentSpec = "grating_coupler_rectangular",
) -> gf.Component:
    """Gated graphene bolometer between two gratings.

    Args:
        device: Detector cell or configured factory.
        extension: Extra guide length at each end in µm.
        grating_coupler: Fibre coupler at each end.
    """
    detector = gf.get_component(device)
    # The Run 50 second-sheet etch extends past o1 only on some detectors.
    sheet = detector.dbbox(LAYER.GRAPHENE2)
    overhang = 0.0 if sheet.empty() else max(0.0, sheet.top - detector.ports["o1"].y)
    return _with_grating_couplers(
        detector, extension, grating_coupler, extra_top=overhang
    )


@gf.cell(tags=["graphene", "detector"])
def graphene_bolometer_metallic_with_gc(
    device: ComponentSpec = "graphene_bolometer_metallic",
    extension: float = 55.0,
    grating_coupler: ComponentSpec = "grating_coupler_rectangular",
) -> gf.Component:
    """Metallic-gate graphene bolometer between two gratings.

    Args:
        device: Detector cell or configured factory.
        extension: Extra guide length at each end in µm.
        grating_coupler: Fibre coupler at each end.
    """
    return _with_grating_couplers(device, extension, grating_coupler)


@gf.cell(tags=["graphene", "detector"])
def graphene_pte_with_gc(
    device: ComponentSpec = "graphene_pte",
    extension: float = 55.0,
    grating_coupler: ComponentSpec = "grating_coupler_rectangular",
) -> gf.Component:
    """Split-gate graphene photo-thermoelectric detector between two gratings.

    Args:
        device: Detector cell or configured factory.
        extension: Extra guide length at each end in µm.
        grating_coupler: Fibre coupler at each end.
    """
    return _with_grating_couplers(device, extension, grating_coupler)
