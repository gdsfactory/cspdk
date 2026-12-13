"""Flip-chip FCI-InGaAs-300B1 photodiode sites from Cornerstone MPW #14."""

import gdsfactory as gf

from cspdk._cells import _photodiode

from .parametric import grating_coupler_rectangular

__all__ = ["photodiode", "photodiode_integrated"]


@gf.cell(tags=["photodiode", "detector"])
def photodiode(lead_length: float = 0.0, lead_width: float = 10.0) -> gf.Component:
    """Flip-chip site with optional metal leads and no waveguide.

    Defaults reproduce ``SiN300_PD_FCI300B1_Plain``. Leads run north from the
    cathode (e1) and south from the anode (e2). All dimensions in um.

    Args:
        lead_length: Length of each pad extension in µm. Zero omits the leads.
        lead_width: Metal lead width (2–202 µm), rounded to the nearest 2 nm.
    """
    return _photodiode(lead_length, lead_width)


# Identical taper lengths on Si220 and SiN300 need distinct layout cache keys.
@gf.cell(basename="photodiode_integrated_sin300", tags=["photodiode", "detector"])
def photodiode_integrated(
    length_taper: float = 200.0,
    input_extension: float = 0.0,
    lead_length: float = 0.0,
    lead_width: float = 10.0,
) -> gf.Component:
    """Flip-chip site with a C-band grating centred on the active area.

    Defaults reproduce ``SiN300_PD_FCI300B1_Integrated``. The taper joins the
    grating to a ``xs_nc`` input (o1) extending ``input_extension`` beyond
    the east exclusion edge. Optional metal leads run north from the cathode
    (e1) and south from the anode (e2). All dimensions in um.

    Args:
        length_taper: Length of the input taper in µm.
        input_extension: Straight length beyond the east exclusion edge in µm.
        lead_length: Length of each pad extension in µm. Zero omits the leads.
        lead_width: Metal lead width (2–202 µm), rounded to the nearest 2 nm.
    """
    return _photodiode(
        lead_length,
        lead_width,
        grating=grating_coupler_rectangular,
        length_taper=length_taper,
        input_extension=input_extension,
    )
