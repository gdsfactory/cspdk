"""Simulate the TE Ge-on-Si coupler, including both curved sections."""

import numpy as np

from cspdk.ge_on_si._ysplitter import ARM_SPAN, GAPS, OUTPUT_PITCH, arm_center
from cspdk.ge_on_si.tech import TECH

if __package__:
    from .ge_on_si_bpm import RibSolver
else:
    from ge_on_si_bpm import RibSolver


def section(t: float, gap: float) -> tuple[tuple[float, float], ...]:
    """Two 3.2 um ribs at a fractional distance t along the fan-out."""
    center = arm_center(t, gap)
    return ((TECH.width_rib, center), (TECH.width_rib, -center))


def simulate(
    length: float, gap: float, dx: float = 0.05, dy: float = 0.025, *, wl: float = 3.8
) -> np.ndarray:
    """Full propagation from o2 to o3 and o4, relative to a straight rib."""
    span = length + 2 * ARM_SPAN
    solver = RibSolver(dx, dy, wl)
    launch = np.roll(solver.mode, round(OUTPUT_PITCH / (2 * dy)))

    def profile(x: float) -> tuple[tuple[float, float], ...]:
        t = max(0, 1 - min(x, span - x) / ARM_SPAN)
        return section(t, gap)

    field = solver.propagate(launch, span, profile)
    return solver.outputs(field, OUTPUT_PITCH)


def coefficients(gap: float, dx: float = 0.05, dy: float = 0.025, *, wl: float = 3.8):
    """Return modal phase slopes and through coefficients for both transitions."""
    solver = RibSolver(dx, dy, wl)
    launch = np.roll(solver.mode, round(OUTPUT_PITCH / (2 * dy)))
    field = solver.propagate(launch, ARM_SPAN, lambda x: section(1 - x / ARM_SPAN, gap))
    eigenvalues, modes = solver.guided_modes(section(0, gap))
    # Even and odd supermodes alternate in descending effective index order.
    np.testing.assert_allclose(modes[::-1], modes * [1, -1, 1, -1], atol=1e-9)
    # The reciprocal, mirrored fan-out uses the transpose, not the adjoint.
    # Keep the complex phase of each overlap on both transitions.
    slopes = (eigenvalues - solver.beta**2) / (2 * solver.beta)
    return slopes, (modes.T @ field) ** 2


if __name__ == "__main__":
    print("gap (um), phase slope (rad/um), real and imaginary transition product")
    for gap in GAPS:
        slopes, weights = coefficients(gap)
        for slope, weight in zip(slopes, weights, strict=True):
            print(gap, f"{slope:.10f}", f"{weight.real:.10f}", f"{weight.imag:.10f}")

        # Check the guided-mode reduction against direct propagation through
        # both curved sections, including any radiation recaptured at the exit.
        for length in (60, 110, 155, 210):
            modal = weights * np.exp(1j * slopes * length)
            compact = [modal.sum(), modal @ [1, -1, 1, -1]]
            direct = simulate(length, gap)
            np.testing.assert_allclose(compact, direct, atol=0.0004)
            if (length, gap) in ((155, 1.0), (210, 0.7)):
                fine = simulate(length, gap, dx=0.025, dy=0.0125)
                np.testing.assert_allclose(direct, fine, atol=0.001)
                print(
                    f"Refined field error at {length} um, {gap} um gap: {max(abs(direct - fine)):.6f}"
                )
