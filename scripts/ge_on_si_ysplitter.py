"""Reproduce the experimental Ge-on-Si Y-splitter model."""

import numpy as np

from cspdk.ge_on_si._ysplitter import (
    ARM_SPAN,
    GAPS,
    OUTPUT_PITCH,
    TAPER_LENGTHS,
    arm_center,
)
from cspdk.ge_on_si.tech import TECH

if __package__:
    from .ge_on_si_bpm import RibSolver
else:
    from ge_on_si_bpm import RibSolver


def simulate(
    taper_length: float,
    gap: float,
    dx: float = 0.05,
    dy: float = 0.025,
    *,
    wl: float = 3.8,
) -> np.ndarray:
    """Project the output field onto each arm relative to a straight rib."""
    width = TECH.width_rib

    def profile(x: float) -> tuple[tuple[float, float], ...]:
        if x < taper_length:
            return ((width + (width + gap) * x / taper_length, 0),)
        center = arm_center((x - taper_length) / ARM_SPAN, gap)
        return ((width, center), (width, -center))

    solver = RibSolver(dx, dy, wl)
    field = solver.propagate(solver.mode, taper_length + ARM_SPAN, profile)
    return solver.outputs(field, OUTPUT_PITCH)


if __name__ == "__main__":
    print("flare (um), gap (um), total fundamental power, phase vs straight (rad)")
    for length in TAPER_LENGTHS:
        for gap in GAPS:
            arms = simulate(length, gap)
            np.testing.assert_allclose(arms[0], arms[1], atol=1e-8)
            print(
                length,
                gap,
                f"{np.vdot(arms, arms).real:.6f}",
                f"{np.angle(arms[0]):.6f}",
            )

    # Halve both step sizes at the nominal geometry and compare complex amplitudes.
    nominal = simulate(40, 0.8)
    refined = simulate(40, 0.8, dx=0.025, dy=0.0125)
    np.testing.assert_allclose(nominal, refined, atol=0.001)
