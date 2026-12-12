"""Run 50 Shijia Photons DC1550HP01 laser sites on full and half dies.

The laser facet sits on the east edge of the trench. Only the template
defaults have been checked against Run 50.
The contacts are probed directly, so the site exposes optical ports only.
"""

import gdsfactory as gf

from cspdk.si220._ports import _add_optical_port
from cspdk.si220.cells.die_with_pads import die, die_half
from cspdk.si220.cells.grating_couplers import grating_coupler_focusing_apodized
from cspdk.si220.cells.mmis import mmi1x2
from cspdk.si220.tech import LAYER

_TRENCH_LENGTH = 2000.0
_OUTPUT_OFFSET = 278.61  # east edge of the laser exclusion zone, from the facet


def _laser_site(c: gf.Component, facet: float) -> None:
    """Draw the bonded die and bottom contacts, measured from the laser facet."""

    def box(left: float, bottom: float, right: float, top: float, layer: LAYER) -> None:
        c.shapes(layer).insert(gf.kdb.DBox(facet + left, bottom, facet + right, top))

    box(-_TRENCH_LENGTH, -750, 0, 750, LAYER.LASER_TRENCH)
    box(-2275, -1000, _OUTPUT_OFFSET, 1000, LAYER.LASER_EXCLUSION)
    box(-1000, -89.012, 0, 160.988, LAYER.LASER_AREA)
    box(-1000, -1, 0, 1, LAYER.LASER_WG)

    # The lower pad connects to both rails. Its left edge overhangs the
    # vertical feed by 0.487 µm in the foundry drawing.
    contact = LAYER.LASER_CONTACT
    box(-1631.831, 333.702, -300.091, 582.354, contact)
    box(-1631.831, -521.490, -300.091, -272.838, contact)
    box(-1631.344, -272.838, -1530.208, 140, contact)
    box(-1530.208, 20, -50, 140, contact)
    box(-1530.208, -126, -50, -20, contact)
    for letter, y in (("N", 238), ("P", -182)):
        label = c << gf.c.text(letter, size=70, layer=contact)
        label.rotate(-90)
        label.move((facet - 1285, y))


def _combiner(
    c: gf.Component, output: float, grating_height: float, die_top: float
) -> float:
    """Route the test grating into the upper MMI arm. Return the lower arm x."""
    mmi = c << mmi1x2()
    mmi.rotate(180)
    mmi.move((output - mmi.ports["o1"].x, -mmi.ports["o2"].y))
    _add_optical_port(c, "o1", mmi.ports["o1"].center, 0)

    # The grating feeds the upper arm through two 30 µm Euler bends.
    # Use the template's sampling to reproduce the same rounded vertices.
    upper = mmi.ports["o3"]
    radius = 30.0
    span = grating_height - upper.y - 2 * radius
    if span <= 0:
        raise ValueError("grating_height must leave room for both 30 µm bends.")
    grating = c << grating_coupler_focusing_apodized()
    grating.move((upper.x - 2 * radius, grating_height))
    if grating.ymax > die_top:
        raise ValueError("grating_height places the grating outside the die.")
    c.add_port("o2", port=grating.ports["o2"])
    path = gf.Path()
    path.append(gf.path.euler(radius, -90, p=0.5, use_eff=True, npoints=187))
    path.append(gf.path.straight(span))
    path.append(gf.path.euler(radius, 90, p=0.5, use_eff=True, npoints=187))
    route = c << gf.path.extrude(path, cross_section="strip_cband")
    route.connect("o1", grating.ports["o1"])
    return mmi.ports["o2"].x


def _laser_die(
    half: bool,
    tip_length: float,
    *,
    replace_laser: bool = False,
    grating_height: float | None = None,
) -> gf.Component:
    """Build the optical access on the west edge of a centred Run 50 die."""
    if not 0 < tip_length <= _TRENCH_LENGTH:
        raise ValueError("tip_length must be positive and fit inside the trench.")
    c = gf.Component()
    frame = c << (die_half() if half else die())
    facet = frame.xmin + _TRENCH_LENGTH
    _laser_site(c, facet)
    output = facet + _OUTPUT_OFFSET
    if grating_height is None:
        _add_optical_port(c, "o1", (output, 0), 0)
    else:
        output = _combiner(c, output, grating_height, frame.ymax)

    # The 220 nm edge-coupler tip extends west into the trench. The
    # replacement grating feeds the same tip through a reverse taper.
    tip = facet - tip_length
    c.add_polygon(
        [
            (tip, -0.11),
            (tip, 0.11),
            (facet, 0.11),
            (output, 0.225),
            (output, -0.225),
            (facet, -0.11),
        ],
        layer=LAYER.WG,
    )
    if replace_laser:
        grating = c << grating_coupler_focusing_apodized()
        grating.movex(tip - 100)
        if grating.xmin < frame.xmin:
            raise ValueError("tip_length places the grating outside the die.")
        c.add_polygon(
            [(tip - 100, -0.225), (tip - 100, 0.225), (tip, 0.11), (tip, -0.11)],
            layer=LAYER.WG,
        )
        c.add_port("o2", port=grating.ports["o2"])
    c.flatten()
    return c


@gf.cell(tags=["laser"])
def laser_full(tip_length: float = 100.0) -> gf.Component:
    """Full laser die.

    Args:
        tip_length: Length of the 220 nm tip inside the trench in µm.
    """
    return _laser_die(False, tip_length)


@gf.cell(tags=["laser"])
def laser_half(tip_length: float = 100.0) -> gf.Component:
    """Half laser die.

    Args:
        tip_length: Length of the 220 nm tip inside the trench in µm.
    """
    return _laser_die(True, tip_length)


@gf.cell(tags=["laser"])
def laser_full_or_gc(tip_length: float = 100.0) -> gf.Component:
    """Full die with a test grating.

    Args:
        tip_length: Length of the 220 nm tip inside the trench in µm.
    """
    return _laser_die(False, tip_length, replace_laser=True)


@gf.cell(tags=["laser"])
def laser_half_or_gc(tip_length: float = 100.0) -> gf.Component:
    """Half die with a test grating.

    Args:
        tip_length: Length of the 220 nm tip inside the trench in µm.
    """
    return _laser_die(True, tip_length, replace_laser=True)


@gf.cell(tags=["laser"])
def laser_full_with_gc(
    tip_length: float = 100.0, grating_height: float = 800.0
) -> gf.Component:
    """Full die with a laser and test grating feeding a common MMI.

    Args:
        tip_length: Length of the 220 nm tip in the trench, in µm.
        grating_height: Fibre position above the die centre line, in µm.
    """
    return _laser_die(False, tip_length, grating_height=grating_height)


@gf.cell(tags=["laser"])
def laser_half_with_gc(
    tip_length: float = 100.0, grating_height: float = 800.0
) -> gf.Component:
    """Half die with a laser and test grating feeding a common MMI.

    Args:
        tip_length: Length of the 220 nm tip in the trench, in µm.
        grating_height: Fibre position above the die centre line, in µm.
    """
    return _laser_die(True, tip_length, grating_height=grating_height)
