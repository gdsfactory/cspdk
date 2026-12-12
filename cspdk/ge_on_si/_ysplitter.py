"""Fan-out geometry shared by Ge-on-Si layouts and beam propagation sweeps."""

from cspdk.ge_on_si.tech import TECH

TAPER_LENGTHS = (30.0, 40.0, 50.0)
GAPS = (0.7, 0.8, 0.9, 1.0)
COUPLER_LENGTHS = (60.0, 210.0)
ARM_SPAN = 120.0
OUTPUT_PITCH = 16.0
WAVELENGTHS = (3.68, 3.74, 3.8, 3.86, 3.92)


def arm_center(t: float, gap: float) -> float:
    """Upper rib centre at fractional distance t along the fanout, in um."""
    start = (TECH.width_rib + gap) / 2
    return start + (OUTPUT_PITCH / 2 - start) * t**2 * (3 - 2 * t)
