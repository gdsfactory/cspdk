"""Reproduce SiN200 and SiN300 TE0 indices with local vector FEM (dimensions in µm).

Run with the femwell extra. The oxide extends 2 µm from the core on all
sides. Both the nitride and the oxide are dispersive.
"""

import argparse
from functools import cache

import numpy as np

from cspdk.materials import MATERIAL_CARDS
from cspdk.sin200 import tech as visible
from cspdk.sin300 import tech as infrared

# Fused silica, Malitson (1965), https://doi.org/10.1364/JOSA.55.001205
_SILICA = ((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161))


def _axis(size: float, step: float) -> np.ndarray:
    """Keep both material interfaces on mesh lines and coarsen into the oxide."""
    edge = size / 2
    oxide = edge + np.geomspace(step, 2.0, 15)
    core = np.linspace(-edge, edge, round(size / step) + 1)
    return np.r_[-oxide[::-1], core, oxide]


def _solve(layer, width: float, wl: float, step: float) -> float:
    """Compute the fundamental TE effective index on a conformal mesh."""
    from femwell.maxwell.waveguide import compute_modes
    from skfem import Basis, ElementTriP0, MeshTri

    height = layer.thickness
    slope = np.tan(np.deg2rad(layer.sidewall_angle))
    reference_y = (layer.width_to_z - 0.5) * height

    # Shear the mesh so the strip width matches the layout at the reference plane.
    mesh = MeshTri.init_tensor(_axis(width, step), _axis(height, step))
    x, y = mesh.p
    shift = (np.clip(y, -height / 2, height / 2) - reference_y) * slope
    x -= np.clip(x / (width / 2), -1, 1) * shift
    basis = Basis(mesh, ElementTriP0())
    x, y = basis.doflocs
    half_width = width / 2 - (y - reference_y) * slope
    core = (np.abs(x) < half_width) & (np.abs(y) < height / 2)
    nitride = MATERIAL_CARDS["SiN"].optical.permittivity.terms

    eps_core = 1 + sum(t.b * wl**2 / (wl**2 - t.c_um**2) for t in nitride)
    eps_clad = 1 + sum(b * wl**2 / (wl**2 - c**2) for b, c in _SILICA)
    modes = compute_modes(
        basis,
        np.where(core, eps_core, eps_clad),
        wavelength=wl,
        num_modes=2,
        order=2,
    )
    return float(max(m.n_eff.real for m in modes if m.te_fraction > 0.9))


def indices(width: float, wl0: float, step: float = 0.03) -> tuple[float, float]:
    """Compute SiN300 TE effective and group indices at wl0."""

    def effective(wl: float) -> float:
        return _solve(infrared.LAYER_STACK.layers["nitride"], width, wl, step)

    delta = 0.005
    neff = effective(wl0)
    derivative = (effective(wl0 + delta) - effective(wl0 - delta)) / (2 * delta)
    return neff, neff - wl0 * derivative


def _sin300():
    for width, wl0 in ((infrared.Tech.width_nc, 1.55), (infrared.Tech.width_no, 1.31)):
        coarse = indices(width, wl0, step=0.05)
        fine = indices(width, wl0)
        np.testing.assert_allclose(coarse, fine, atol=2e-5, rtol=0)
        print(f"{wl0} µm TE0  neff={fine[0]:.4f}  ng={fine[1]:.4f}")


def _sin200():
    """Fit phase indices for the visible guides and their linear transitions."""
    layer = visible.LAYER_STACK.layers["nitride"]

    @cache
    def effective(width, wl):
        return _solve(layer, width, wl, 0.015)

    for wl0, span, widths in [
        (0.78, 0.025, (0.50,)),
        (0.638, 0.020, (0.36,)),
        (0.52, 0.020, (0.27, 0.35, 0.36)),
    ]:
        detuning = np.linspace(-span, span, 5)
        for i, start in enumerate(widths):
            fine = effective(start, wl0)
            coarse = _solve(layer, start, wl0, 0.025)
            np.testing.assert_allclose(coarse, fine, atol=1e-5, rtol=0)
            for stop in widths[i:]:
                # Composite Simpson rule over width, linear in distance.
                x = np.linspace(start, stop, 5).round(6)
                mean = []
                for wl in (wl0 + detuning).round(6):
                    n = [effective(w, wl) for w in x]
                    mean.append(np.average(n, weights=[1, 4, 2, 4, 1]))
                fit = np.polyfit(detuning, mean, 4)
                # At most 25 nm detuning, so higher powers need fewer digits.
                coeffs = tuple(
                    round(float(c), d)
                    for c, d in zip(fit, (5, 6, 7, 9, 10), strict=True)
                )
                print(wl0, (start, stop), coeffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flavour", choices=("sin200", "sin300"))
    args = parser.parse_args()
    if args.flavour == "sin200":
        _sin200()
    else:
        _sin300()
