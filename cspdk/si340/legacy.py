"""Historical Si340 EBL masks for reference only. Excluded from the PDK."""

import warnings
from functools import partial

import gdsfactory as gf
import numpy as np

from cspdk._cells import _draw_grating, _template_slab
from cspdk.si340.tech import LAYER

# January 2024 EBL mask, ordered from the feed. Each pair is (pitch, trench) in nm.
_APODISATION = (
    (548, 33),
    (550, 39),
    (556, 56),
    (560, 68),
    (564, 80),
    (570, 98),
    (574, 110),
    (580, 129),
    (586, 148),
    (593, 174),
    (601, 206),
)


@gf.cell
def grating_coupler_apodised_sc(
    width: float = 0.45,
    length_taper: float = 400.0,
    width_grating: float = 12.0,
    length_grating: float = 100.0,
    grating_offset: float = 20.008,
    teeth_overhang: float = 0.492,
    n_uniform: int = 30,
    period: float = 0.605,
    trench: float = 0.226,
    rib: bool = False,
) -> gf.Component:
    """Archived 1550 nm TE grating on layers 60/61, outside the 49th call.

    Dimensions in µm. Eleven chirped trenches precede the uniform section.
    The 33 nm first trench requires the historical EBL process.
    """
    warnings.warn(
        "Reference only. Layers 60/61 require the historical EBL process.",
        UserWarning,
        stacklevel=2,
    )
    dimensions = (
        width,
        length_taper,
        width_grating,
        length_grating,
        grating_offset,
        teeth_overhang,
        period,
        trench,
    )
    if not np.isfinite(dimensions).all():
        raise ValueError("Grating dimensions must be finite")
    if not isinstance(n_uniform, int) or n_uniform < 1:
        raise ValueError("n_uniform must be a positive integer")
    if (
        min(length_taper, width_grating, trench) <= 0
        or min(grating_offset, teeth_overhang) < 0
    ):
        raise ValueError("Dimensions must be positive and margins non-negative")
    pitch, etched = np.array(_APODISATION).T / 1000
    starts = gf.snap.snap_to_grid(
        length_taper
        + grating_offset
        + np.r_[0, np.cumsum(pitch)[:-1], pitch.sum() + np.arange(n_uniform) * period]
    )
    widths = np.r_[etched, np.full(n_uniform, gf.snap.snap_to_grid(trench))]
    if (
        widths[-1] <= 0
        or gf.snap.snap_to_grid(period) <= widths[-1]
        or np.any(gf.snap.snap_to_grid(np.diff(starts) - widths[:-1]) <= 0)
    ):
        raise ValueError("Each etched trench and gap must span at least one grid unit")
    end = gf.snap.snap_to_grid(length_taper + length_grating)
    if end < gf.snap.snap_to_grid(starts[-1] + widths[-1]):
        raise ValueError("length_grating must cover all etched teeth")
    xs = gf.get_cross_section("xs_rc340" if rib else "xs_sc340", width=width)
    y = width_grating / 2
    c = _draw_grating(
        cross_section=xs,
        length_taper=length_taper,
        width_grating=width_grating,
        x2=end,
        layer_grating=LAYER.GRA_EBL,
        starts=starts,
        widths=widths,
        y=y + teeth_overhang,
        wavelength=1.55,
        polarization="te",
    )
    c.add_polygon(
        [(end, -y), (end + 10, -y), (end + 10, y), (end, y)], layer=LAYER.GRA_END
    )
    if rib:
        _template_slab(
            c,
            LAYER.SLAB,
            length_taper,
            margin=10,
            shoulder=0.075,
            lower=10.001,
            upper=10.002,
        )
    return c


grating_coupler_apodised_rc = partial(grating_coupler_apodised_sc, rib=True)
