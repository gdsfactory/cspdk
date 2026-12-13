"""MMIs drawn like the Cornerstone Run-50 foundry MMIs."""

from functools import partial

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec

from cspdk._cells import _mmi
from cspdk.si220._schematic import mmi1x2_schematic, mmi2x2_schematic
from cspdk.si220.tech import LAYER, TECH, get_band, is_rib

# Foundry defaults, keyed by (ports, band, rib): (MMI length, gap between the
# access tapers at the MMI body). From the SOI220_{band}_TE_{kind}_{1x2,2x2}_MMI
# cells of references/october-2026/CORNERSTONE-MPW-Run-50-GDSII-Template.gds and
# the 50th-call Standard Components PDF (pp. 8, 9, 15, 16, 39, 40, 43, 44).
_MMI_DEFAULTS: dict[tuple[str, str, bool], tuple[float, float]] = {
    ("1x2", "cband", False): (31.8, 1.64),
    ("1x2", "cband", True): (32.7, 1.64),
    ("1x2", "oband", False): (40.1, 1.55),
    ("1x2", "oband", True): (40.8, 1.55),
    ("2x2", "cband", False): (42.5, 0.53),
    ("2x2", "cband", True): (44.8, 0.53),
    ("2x2", "oband", False): (53.5, 0.53),
    ("2x2", "oband", True): (55.0, 0.53),
}
# Rib MMIs end in a straight so the ports sit in a full rib cross-section.
_LENGTH_STRAIGHT_RIB = 5.0


def _defaults(
    ports: str,
    cross_section: CrossSectionSpec,
    length_mmi: float | None,
    gap_mmi: float | None,
    length_straight: float | None,
) -> tuple[float, float, float]:
    rib = is_rib(cross_section)
    default_length, default_gap = _MMI_DEFAULTS[ports, get_band(cross_section), rib]
    if length_straight is None:
        length_straight = _LENGTH_STRAIGHT_RIB if rib else 0.0
    return (
        default_length if length_mmi is None else length_mmi,
        default_gap if gap_mmi is None else gap_mmi,
        length_straight,
    )


@gf.cell(tags=["mmis"], schematic_function=mmi1x2_schematic)
def mmi1x2(
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float | None = None,
    width_mmi: float = 6.0,
    gap_mmi: float | None = None,
    length_straight: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> gf.Component:
    """An mmi1x2.

    An mmi1x2 is a splitter that splits a single input to two outputs. The
    defaults reproduce the Cornerstone Run-50 1x2 MMI of the band and type.

    Args:
        width: the width of the waveguides connecting at the mmi ports.
        width_taper: the width at the base of the mmi body.
        length_taper: the length of the tapers going towards the mmi body.
        length_mmi: the length of the mmi body. Defaults to the foundry length.
        width_mmi: the width of the mmi body.
        gap_mmi: the gap between the tapers at the mmi body. Defaults to the
            foundry gap. Both the body and port gaps must be at least 0.2 um.
        length_straight: straight between each taper and its port. Defaults to
            5 um for rib and none for strip.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    length_mmi, gap_mmi, length_straight = _defaults(
        "1x2", cross_section, length_mmi, gap_mmi, length_straight
    )
    return _mmi(
        1,
        width,
        width_taper,
        length_taper,
        length_mmi,
        width_mmi,
        gap_mmi,
        length_straight,
        cross_section,
        LAYER.WG,
        width_min=TECH.width_min,
        gap_min=TECH.gap_min,
        design_rules=TECH.design_rules,
    )


mmi1x2_rib = partial(mmi1x2, cross_section="rib_cband")


@gf.cell(tags=["mmis"], schematic_function=mmi2x2_schematic)
def mmi2x2(
    width: float | None = None,
    width_taper: float = 1.5,
    length_taper: float = 20.0,
    length_mmi: float | None = None,
    width_mmi: float = 6.0,
    gap_mmi: float | None = None,
    length_straight: float | None = None,
    cross_section: CrossSectionSpec = "strip_cband",
) -> gf.Component:
    """An mmi2x2.

    An mmi2x2 is a 2x2 splitter. The defaults reproduce the Cornerstone Run-50
    2x2 MMI of the band and type.

    Args:
        width: the width of the waveguides connecting at the mmi ports
        width_taper: the width at the base of the mmi body
        length_taper: the length of the tapers going towards the mmi body
        length_mmi: the length of the mmi body. Defaults to the foundry length.
        width_mmi: the width of the mmi body
        gap_mmi: the gap between the tapers at the mmi body. Defaults to the
            foundry gap. Both the body and port gaps must be at least 0.2 um.
        length_straight: straight between each taper and its port. Defaults to
            5 um for rib and none for strip.
        cross_section: a cross section or its name or a function generating a cross section.
    """
    length_mmi, gap_mmi, length_straight = _defaults(
        "2x2", cross_section, length_mmi, gap_mmi, length_straight
    )
    return _mmi(
        2,
        width,
        width_taper,
        length_taper,
        length_mmi,
        width_mmi,
        gap_mmi,
        length_straight,
        cross_section,
        LAYER.WG,
        width_min=TECH.width_min,
        gap_min=TECH.gap_min,
        design_rules=TECH.design_rules,
    )


mmi2x2_rib = partial(mmi2x2, cross_section="rib_cband")
