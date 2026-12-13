"""Reproduce the SiN300 TE0 indices with local vector FEM (dimensions in µm).

Run with the femwell extra. The oxide extends 2 µm from the core on all
sides. Both the nitride and the oxide are dispersive.
"""

import numpy as np

from cspdk.materials import MATERIAL_CARDS
from cspdk.sin300.tech import LAYER_STACK, Tech

# Fused silica, Malitson (1965), https://doi.org/10.1364/JOSA.55.001205
_SILICA = ((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161))


def _axis(size: float, step: float) -> np.ndarray:
    """Keep both material interfaces on mesh lines and coarsen into the oxide."""
    edge = size / 2
    oxide = edge + np.geomspace(step, 2.0, 15)
    core = np.linspace(-edge, edge, round(size / step) + 1)
    return np.r_[-oxide[::-1], core, oxide]


def indices(width: float, wl0: float, step: float = 0.03) -> tuple[float, float]:
    """Compute the fundamental TE effective and group indices at wl0."""
    from femwell.maxwell.waveguide import compute_modes
    from skfem import Basis, ElementTriP0, MeshTri

    layer = LAYER_STACK.layers["nitride"]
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

    def effective(wl: float) -> float:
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

    delta = 0.005
    neff = effective(wl0)
    derivative = (effective(wl0 + delta) - effective(wl0 - delta)) / (2 * delta)
    return neff, neff - wl0 * derivative


if __name__ == "__main__":
    for width, wl0 in ((Tech.width_nc, 1.55), (Tech.width_no, 1.31)):
        coarse = indices(width, wl0, step=0.05)
        fine = indices(width, wl0)
        np.testing.assert_allclose(coarse, fine, atol=2e-5, rtol=0)
        print(f"{wl0} µm TE0  neff={fine[0]:.4f}  ng={fine[1]:.4f}")
