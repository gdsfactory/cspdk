"""Compatibility imports for the former Run 50 GDS cells.

Use ``cspdk.si220.cells`` in new designs. These names refer to the same
parametric factories as the public cell library.
"""

from .graphene import (
    graphene_bolometer,
    graphene_bolometer_metallic,
    graphene_bolometer_metallic_with_gc,
    graphene_bolometer_with_gc,
    graphene_pte,
    graphene_pte_with_gc,
)
from .grating_couplers import grating_coupler_focusing_apodized
from .lasers import (
    laser_full,
    laser_full_or_gc,
    laser_full_with_gc,
    laser_half,
    laser_half_or_gc,
    laser_half_with_gc,
)
from .photodiodes import photodiode, photodiode_integrated
from .splitters import ysplitter

__all__ = [
    "graphene_bolometer",
    "graphene_bolometer_metallic",
    "graphene_bolometer_metallic_with_gc",
    "graphene_bolometer_with_gc",
    "graphene_pte",
    "graphene_pte_with_gc",
    "grating_coupler_focusing_apodized",
    "laser_full",
    "laser_full_or_gc",
    "laser_full_with_gc",
    "laser_half",
    "laser_half_or_gc",
    "laser_half_with_gc",
    "photodiode",
    "photodiode_integrated",
    "ysplitter",
]
