"""Parametric components for CORNERSTONE Student SOI MPW 9."""

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec

from cspdk._cells import _crossing_outline, _mmi
from cspdk._checks import check_min
from cspdk._schematic import _CROSSING, _GRATING, Schematic, sax_model, sax_symbol
from cspdk.si220_student.tech import GRATING_PEAK, GRATING_TEMPLATE, LAYER, RULES

_MODELS = "cspdk.si220_student.models"
_MMI_PARAMS = {
    key: key
    for key in (
        "length_mmi",
        "width_mmi",
        "gap_mmi",
        "length_taper",
        "width_taper",
        "length_straight",
        "cross_section",
    )
}


@gf.cell(
    tags=["cells"],
    schematic_function=sax_symbol(
        _MODELS,
        "straight",
        params={"length": "length", "width": "width", "cross_section": "cross_section"},
    ),
)
def straight(
    length: float = 100.0,
    width: float | None = None,
    cross_section: CrossSectionSpec = "rib",
) -> gf.Component:
    """Single-etch rib. Dimensions are in µm.

    Args:
        length: Straight section length in µm.
        width: Optional rib width in µm.
        cross_section: Rib profile for the optical ports.
    """
    # A short straight may be narrower than a rib used for general routing.
    xs = gf.get_cross_section(cross_section)
    if width is not None:
        xs = xs.copy(width=width)
    check_min("width", xs.width, 0.25 if length <= 20 else 0.30, RULES)
    return gf.c.straight(length=length, cross_section=xs)


@gf.cell(
    tags=["cells"],
    schematic_function=sax_symbol(
        _MODELS,
        "bend_circular",
        params={
            "angle": "angle",
            "radius": "radius",
            "width": "width",
            "cross_section": "cross_section",
        },
    ),
)
def bend_circular(
    radius: float = 25.0,
    angle: float = 90.0,
    width: float | None = None,
    cross_section: CrossSectionSpec = "rib",
) -> gf.Component:
    """Circular rib bend using the library's 25 µm routing radius.

    Args:
        radius: Bend radius in µm.
        angle: Turn angle in degrees.
        width: Optional rib width in µm.
        cross_section: Rib profile for the optical ports.
    """
    check_min("radius", radius, 25.0, "Student rib routing radius")
    check_min("width", width, 0.30, RULES)
    # The reference quarter turn uses approximately 0.63 µm arc segments.
    return gf.c.bend_circular(
        radius=radius,
        angle=angle,
        width=width,
        cross_section=cross_section,
        npoints=max(2, round(abs(angle) * radius / 36) + 1),
    )


@gf.cell(
    tags=["cells"], schematic_function=sax_symbol(_MODELS, "mmi1x2", params=_MMI_PARAMS)
)
def mmi1x2(
    length_mmi: float = 32.7,
    width_mmi: float = 6.0,
    gap_mmi: float = 1.64,
    length_taper: float = 20.0,
    width_taper: float = 1.5,
    length_straight: float = 10.0,
    cross_section: CrossSectionSpec = "rib",
) -> gf.Component:
    """One input on the left, with o2 above o3 on the right.

    Args:
        length_mmi: Multimode section length in µm.
        width_mmi: Multimode section width in µm.
        gap_mmi: Gap between adjacent taper edges in µm.
        length_taper: Taper length in µm.
        width_taper: Taper width at the multimode section in µm.
        length_straight: Straight access length at each port in µm.
        cross_section: Rib profile for the optical ports.
    """
    check_min("gap_mmi", gap_mmi, 0.2, RULES)
    return _mmi(
        1,
        None,
        width_taper,
        length_taper,
        length_mmi,
        width_mmi,
        gap_mmi,
        length_straight,
        cross_section,
        LAYER.WG,
    )


@gf.cell(
    tags=["cells"], schematic_function=sax_symbol(_MODELS, "mmi2x2", params=_MMI_PARAMS)
)
def mmi2x2(
    length_mmi: float = 44.8,
    width_mmi: float = 6.0,
    gap_mmi: float = 0.53,
    length_taper: float = 20.0,
    width_taper: float = 1.5,
    length_straight: float = 10.0,
    cross_section: CrossSectionSpec = "rib",
) -> gf.Component:
    """Two inputs and two outputs, numbered clockwise from the lower left.

    Args:
        length_mmi: Multimode section length in µm.
        width_mmi: Multimode section width in µm.
        gap_mmi: Gap between adjacent taper edges in µm.
        length_taper: Taper length in µm.
        width_taper: Taper width at the multimode section in µm.
        length_straight: Straight access length at each port in µm.
        cross_section: Rib profile for the optical ports.
    """
    check_min("gap_mmi", gap_mmi, 0.2, RULES)
    return _mmi(
        2,
        None,
        width_taper,
        length_taper,
        length_mmi,
        width_mmi,
        gap_mmi,
        length_straight,
        cross_section,
        LAYER.WG,
    )


@gf.cell(
    tags=["cells"],
    schematic_function=Schematic(
        "crossing",
        ["crossing"],
        _CROSSING,
        models=[
            sax_model(
                "crossing",
                _MODELS,
                ["o1", "o2", "o3", "o4"],
                params={"length_straight": "length_straight"},
            )
        ],
    ),
)
def crossing(length_straight: float = 0.0) -> gf.Component:
    """Four-way rib crossing with optional equal straight extensions in µm.

    Args:
        length_straight: Straight access length at each port in µm.
    """
    if length_straight < 0:
        raise ValueError("Crossing extensions cannot be negative.")
    # Distance from the centre and half-width of a single arm in µm.
    profile = (
        (4.62, 0.225),
        (4.235, 0.4),
        (3.85, 0.452),
        (3.465, 0.7),
        (3.08, 0.672),
        (2.695, 0.658),
        (2.31, 0.654),
        (1.925, 0.7),
        (1.54, 0.725),
        (1.155, 0.825),
        (0.845, 0.845),
    )
    end = profile[0][0] + length_straight
    if length_straight:
        profile = ((end, profile[0][1]), *profile)
    c = gf.Component()
    c.add_polygon(_crossing_outline(profile), layer=LAYER.WG)
    for i, (x, y, orientation) in enumerate(
        ((-end, 0, 180), (0, end, 90), (end, 0, 0), (0, -end, 270)), 1
    ):
        c.add_port(
            f"o{i}", center=(x, y), orientation=orientation, width=0.45, layer=LAYER.WG
        )
    return c


@gf.cell(
    tags=["cells"],
    schematic_function=Schematic(
        "grating-coupler",
        ["grating-coupler", "rectangular"],
        _GRATING,
        models=[
            sax_model(
                "grating_coupler",
                _MODELS,
                ["o1", "o2"],
                params={key: key for key in GRATING_TEMPLATE._fields},
            )
        ],
    ),
)
def grating_coupler(
    period: float = GRATING_TEMPLATE.period,
    fill_factor: float = GRATING_TEMPLATE.fill_factor,
    n_periods: int = GRATING_TEMPLATE.n_periods,
    length_taper: float = GRATING_TEMPLATE.length_taper,
    width_grating: float = GRATING_TEMPLATE.width_grating,
    length_end: float = GRATING_TEMPLATE.length_end,
    cross_section: CrossSectionSpec = GRATING_TEMPLATE.cross_section,
) -> gf.Component:
    """Draw protected teeth on WG with an etched gap before each tooth.

    The fill factor is the fraction of each period left unetched. The last
    tooth joins the terminal land. The fibre port marks the periodic region's
    midpoint. The template widens slightly over the first three teeth.

    Args:
        period: Tooth pitch in µm.
        fill_factor: Fraction of each period left unetched.
        n_periods: Number of teeth.
        length_taper: Taper length in µm.
        width_grating: Width of the periodic region in µm.
        length_end: Length of the terminal land in µm.
        cross_section: Rib profile for the optical ports.
    """
    tooth = period * fill_factor
    check_min("tooth", tooth, 0.25 if width_grating <= 20 else 0.30, RULES)
    check_min("gap", period - tooth, 0.20, RULES)
    if n_periods < 1 or length_taper <= 0 or length_end < 0 or width_grating < 0.30:
        raise ValueError(
            "Check the grating width, period count, taper and end lengths."
        )
    xs = gf.get_cross_section(cross_section)
    c = gf.Component()
    # The template fibre axis sits 23 nm below the rib axis.
    y = -0.023
    half = width_grating / 2

    def segment(x1, x2, h1, h2):
        c.add_polygon(
            [(x1, y - h1), (x1, y + h1), (x2, y + h2), (x2, y - h2)], layer=LAYER.WG
        )

    c.add_polygon(
        [
            (0, -xs.width / 2),
            (0, xs.width / 2),
            (length_taper, y + half - 0.023),
            (length_taper, y - half + 0.023),
        ],
        layer=LAYER.WG,
    )
    # Insets at the left and right edges, in µm, from the MPW 9 taper.
    insets = ((0.019, 0.016), (0.012, 0.008), (0.004, 0.0))
    for i in range(n_periods):
        end = length_taper + (i + 1) * period
        left, right = insets[i] if i < len(insets) else (0.0, 0.0)
        segment(
            end - tooth,
            end + (length_end if i == n_periods - 1 else 0),
            half - left,
            half - right,
        )
    c.add_port("o1", center=(0, 0), orientation=180, cross_section=xs)
    c.add_port(
        "o2",
        center=(length_taper + n_periods * period / 2, y),
        orientation=0,
        width=width_grating,
        layer=LAYER.WG,
        port_type="vertical_te",
    )
    c.info.update(
        {"wavelength": GRATING_PEAK, "polarization": "te", "fiber_angle": 10.0}
    )
    return c


@gf.cell(tags=["cells"])
def die() -> gf.Component:
    """The centred 6 × 3 mm student floorplan, with no optical or metal layers."""
    return gf.c.rectangle(
        size=(6000, 3000), centered=True, layer=LAYER.FLOORPLAN, port_type=None
    )
