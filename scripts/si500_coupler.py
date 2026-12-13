"""Estimate the Si500 gap sweep at 1550 nm with local vectorial FEM.

Run with the femwell extra and OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
Uses the 42nd-call 500 nm stack with vertical walls, a 200 nm slab and
oxide above and below. At 1550 nm take n(Si)=3.4757 (Li, 293 K, see
cspdk/materials.py) and n(SiO2)=1.444 (Malitson fused silica).

Integrate the local straight-guide coupling along the nominal S-bends and
20 um interaction region. This exploratory adiabatic estimate ignores bend
radiation, backreflection, mask rounding and fabrication variation.
Dimensions in um.
"""

import numpy as np
from gdsfactory.components.bends.bend_s import bezier_curve
from scipy.interpolate import PchipInterpolator

WAVELENGTH = 1.55
WIDTH = 0.45
GAPS = (0.20, 0.236, 0.25, 0.275, 0.30, 0.35, 0.40)  # minimum + six die variants
# Include the entire fan-out to 4 um port pitch, where splitting is negligible.
SEPARATIONS = (*GAPS, 0.50, 0.65, 0.85, 1.15, 1.5, 2.0, 2.75, 4 - WIDTH)


def splitting(gap: float, step: float) -> float:
    """Return the even minus odd quasi-TE effective index on a half domain."""
    from femwell.maxwell.waveguide import compute_modes
    from skfem import Basis, ElementTriP0, MeshTri

    def section(start: float, stop: float) -> np.ndarray:
        return np.linspace(
            start, stop, int(np.ceil((stop - start) / step)), endpoint=False
        )

    # Fit all Si interfaces, coarsen in the outer oxide and slab.
    left = gap / 2
    right = left + WIDTH
    pad = np.geomspace(step, 2, 11)
    x = np.r_[section(0, left), section(left, right), right, right + pad]
    y = np.r_[-pad[::-1], section(0, 0.2), section(0.2, 0.5), 0.5, 0.5 + pad]
    mesh = MeshTri.init_tensor(x, y).with_boundaries({"axis": lambda p: p[0] == 0})
    basis = Basis(mesh, ElementTriP0())
    x, y = basis.doflocs
    si = (y > 0) & ((y < 0.2) | ((y < 0.5) & (x > left) & (x < right)))
    epsilon = np.where(si, 3.4757, 1.444) ** 2

    def index(boundary: str | bool) -> float:
        modes = compute_modes(
            basis,
            epsilon,
            wavelength=WAVELENGTH,
            num_modes=2,
            order=2,
            metallic_boundaries=boundary,
            n_guess=3.0,
        )
        return float(max(m.n_eff.real for m in modes if m.te_fraction > 0.95))

    # Ex is even at an electric wall and odd at a magnetic wall.
    return index("axis") - index(False)


def cross_power(gap: float, delta_n: np.ndarray) -> float:
    """Return o1 to o3 power divided by total transmitted power."""
    # Same 99-point centreline and control points as gf.c.bend_s.
    offset = (4 - WIDTH - gap) / 2
    x, y = bezier_curve(
        np.linspace(0, 1, 99), ((0, 0), (7.5, 0), (7.5, offset), (15, offset))
    ).T
    ds = np.hypot(np.diff(x), np.diff(y))
    log_dn = PchipInterpolator(SEPARATIONS, np.log(delta_n), extrapolate=False)
    dn = np.exp(log_dn(gap + 2 * y))
    # Trapezoidal quadrature over both identical approaches.
    integral = 20 * dn[0] + np.dot(dn[:-1] + dn[1:], ds)
    return float(np.sin(np.pi * integral / WAVELENGTH) ** 2)


def sweep(step: float) -> np.ndarray:
    """Solve once per separation and reuse the splittings for every row."""
    dn = np.array([splitting(g, step) for g in SEPARATIONS])
    if not np.all(dn > 0) or not np.all(np.diff(dn) < 0):
        raise ValueError("Check mode selection and resolution of the coupling tail")
    return np.array([cross_power(g, dn) for g in GAPS])


if __name__ == "__main__":
    coarse = sweep(0.05)
    fine = sweep(0.03)
    np.testing.assert_allclose(coarse, fine, atol=0.005, rtol=0, equal_nan=False)
    print("gap (nm), normalized cross power (50 nm mesh, 30 nm mesh)")
    for gap, a, b in zip(GAPS, coarse, fine, strict=True):
        print(f"{gap * 1000:.0f}, {a:.4f}, {b:.4f}")
