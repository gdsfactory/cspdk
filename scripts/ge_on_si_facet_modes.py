"""Simulate experimental Ge-on-Si facets at 3.8 um with femwell.

Report the fundamental TE effective index and transverse electric-field overlap
with a centred Gaussian (8 um mode-field diameter). This is a mode shape
comparison only. It excludes reflection, taper loss and alignment errors.
"""

import numpy as np
from femwell.maxwell.waveguide import compute_modes
from skfem import Basis, ElementTriP0, MeshTri


def facet_mode(width: float, step: float = 0.15) -> tuple[float, float]:
    """Solve a vertical-wall Ge rib on Si, with air above. Dimensions in um."""
    # Fit the mesh to the Ge interfaces. Truncate inside the 20 um trenches.
    edge = width / 2
    outer = np.geomspace(step, 8, 16)
    x = np.r_[
        -edge - outer[::-1],
        np.linspace(-edge, edge, int(np.ceil(width / step)) + 1),
        edge + outer,
    ]
    y = np.r_[
        -outer[::-1],
        np.linspace(0, 1.2, int(np.ceil(1.2 / step)) + 1)[:-1],
        np.linspace(1.2, 3, int(np.ceil(1.8 / step)) + 1),
        3 + outer,
    ]
    basis = Basis(MeshTri.init_tensor(x, y), ElementTriP0())
    x, y = basis.doflocs
    # Same material indices as cspdk.ge_on_si.models at 3.8 um.
    germanium = (y < 1.2) | ((np.abs(x) < edge) & (y < 3))
    index = np.select([y < 0, germanium], [3.4239, 4.0276], default=1.0)
    modes = compute_modes(basis, index**2, wavelength=3.8, num_modes=2, order=2)
    mode = max((m for m in modes if m.te_fraction > 0.95), key=lambda m: m.n_eff.real)
    (ex, ey), _ = mode.basis.interpolate(mode.E)
    x, y = mode.basis.global_coordinates()
    gaussian = np.exp(-(x**2 + (y - 1.5) ** 2) / 4**2)
    da = mode.basis.dx
    overlap = abs(np.sum(gaussian * ex * da)) ** 2 / (
        np.sum(gaussian**2 * da) * np.sum((abs(ex) ** 2 + abs(ey) ** 2) * da)
    )
    return float(mode.n_eff.real), float(overlap)


def mean_taper_index(width: float) -> float:
    """Average the local TE index along a linear taper by Gaussian quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(4)
    widths = 3.2 + (width - 3.2) * (nodes + 1) / 2
    return float(np.dot(weights, [facet_mode(w)[0] for w in widths]) / 2)


if __name__ == "__main__":
    print("width (um), facet neff, squared overlap, mean taper neff")
    print(3.2, *facet_mode(3.2), "bare rib", flush=True)
    for width in (10.0, 10.5, 11.0):
        print(width, *facet_mode(width), mean_taper_index(width), flush=True)
