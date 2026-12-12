"""Find a cross-layer bridge that a pad-only check misses.

Si220 has no dedicated via mask. This exercise uses the Run 50 graphene
pad and contact overlap to teach cross-layer connectivity. Shorten the
left contact so that it clears the right pad by 2 µm.
"""

import gdsfactory as gf

from cspdk.si220 import LAYER

PAD = tuple(LAYER.GRAPHENE_PAD1)
CONTACT = tuple(LAYER.GRAPHENE_CONTACT1)
OPTIONS = {"short_layers": [PAD, CONTACT], "connected_layers": [(PAD, CONTACT)]}


@gf.cell
def contact_pad(reach: float) -> gf.Component:
    """Extend a contact from the inner edge of a pad, with a 2 µm overlap."""
    c = gf.Component()
    pad = c << gf.c.pad(size=(90, 90), layer=PAD, port_orientations=())
    c.add_port("pad", port=pad.ports["pad"])
    end = 45 + reach
    c.add_polygon([(43, -5), (end, -5), (end, 5), (43, 5)], layer=CONTACT)
    c.flatten()
    return c


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Leave a 40 µm gap between the pad edges."""
    chip = gf.Component()
    left = chip.add_ref(contact_pad(reach=38 if fixed else 42), name="left")
    right = chip.add_ref(
        gf.c.pad(size=(90, 90), layer=PAD, port_orientations=()), name="right"
    )
    right.dx = 130
    chip.add_port("left", port=left.ports["pad"])
    chip.add_port("right", port=right.ports["pad"])
    expected = {
        "instances": {
            "left": {"component": "contact_pad"},
            "right": {"component": "pad"},
        },
        "ports": {"left": "left,pad", "right": "right,pad"},
        "nets": [],
    }
    return chip, expected
