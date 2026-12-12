"""Scalar Ge-on-Si rib solver for the Y and directional coupler.

Reduce the air/Ge/Si stack to two TE slab indices and propagate a scalar
forward field in the chip plane. Use the unetched rib index under the mask
and the residual Ge floor index elsewhere, truncating inside the trenches.
This omits reflection, vertical radiation and polarization conversion.
"""

from collections.abc import Callable

import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.optimize import brentq

from cspdk.ge_on_si._ysplitter import WAVELENGTHS
from cspdk.ge_on_si.tech import LAYER_STACK, TECH

# Real indices from Tidy3D 2.11.2 material_library at WAVELENGTHS, using
# sqrt(medium.eps_model(C_0 / wl)).real rounded as for the 3.8 um facet solve.
GE = (4.0294, 4.0285, 4.0276, 4.0268, 4.0260)  # Ge / Icenogle1976
SI = (3.4246, 3.4243, 3.4239, 3.4236, 3.4233)  # cSi / Li1993_293K


def slab_index(thickness: float, wl: float = 3.8) -> float:
    """Solve the asymmetric slab TE0 dispersion relation at wavelength wl in um."""
    if not WAVELENGTHS[0] <= wl <= WAVELENGTHS[-1]:
        raise ValueError("wl must be within the material table")
    ge = np.interp(wl, WAVELENGTHS, GE)
    si = np.interp(wl, WAVELENGTHS, SI)

    def dispersion(n: float) -> float:
        transverse = np.sqrt(ge**2 - n**2)
        air_phase = np.arctan2(np.sqrt(n**2 - 1), transverse)
        si_phase = np.arctan2(np.sqrt(n**2 - si**2), transverse)
        return 2 * np.pi / wl * thickness * transverse - air_phase - si_phase

    return brentq(dispersion, si, ge)


class RibSolver:
    """Paraxial stepper referenced to the isolated rib's fundamental TE mode."""

    def __init__(self, dx: float, dy: float, wl: float = 3.8):
        """Set mesh spacings and free-space wavelength in um."""
        self.dx, self.dy = dx, dy
        self.y = np.arange(-round(26 / dy), round(26 / dy) + 1) * dy
        k = 2 * np.pi / wl
        layers = LAYER_STACK.layers
        self.floor = (k * slab_index(layers["slab"].thickness, wl)) ** 2
        self.contrast = (k * slab_index(layers["core"].thickness, wl)) ** 2 - self.floor
        self.background = self.floor - 2 / dy**2
        eigenvalues, modes = self.guided_modes(((TECH.width_rib, 0),))
        self.beta = np.sqrt(eigenvalues[0])
        self.mode = modes[:, 0]

    def diagonal(self, ribs: tuple[tuple[float, float], ...]) -> np.ndarray:
        """Average the index contrast over each pixel under the rib mask."""
        mask = sum(
            np.clip((width / 2 - abs(self.y - center)) / self.dy + 0.5, 0, 1)
            for width, center in ribs
        )
        return self.background + self.contrast * mask

    def guided_modes(self, ribs: tuple[tuple[float, float], ...]):
        """Return transverse Helmholtz eigenpairs above the trench light line."""
        values, modes = eigh_tridiagonal(
            self.diagonal(ribs),
            np.full(len(self.y) - 1, 1 / self.dy**2),
            select="v",
            select_range=(self.floor, self.floor + self.contrast),
        )
        return values[::-1], modes[:, ::-1]

    def propagate(
        self,
        field: np.ndarray,
        length: float,
        profile: Callable[[float], tuple[tuple[float, float], ...]],
    ) -> np.ndarray:
        """March through successive (width, centre) sections with Crank-Nicolson."""
        # dE/dx = i (d²/dy² + k² n² - beta²) E / (2 beta)
        steps = round(length / self.dx)
        dx = length / steps
        factor = 1j * dx / (4 * self.beta)
        matrix = np.full((3, len(self.y)), -factor / self.dy**2, dtype=complex)
        # Absorb outgoing waves over the outer 9 um on either side.
        absorber = np.exp(-dx * np.maximum(abs(self.y) - 17, 0) ** 2 / 100)
        for i in range(steps):
            diagonal = self.diagonal(profile((i + 0.5) * dx))
            matrix[1] = 1 - factor * (diagonal - self.beta**2)
            field = (2 * solve_banded((1, 1), matrix, field) - field) * absorber
        return field

    def outputs(self, field: np.ndarray, pitch: float) -> np.ndarray:
        """Project onto the isolated upper and lower output rib modes."""
        shift = round(pitch / (2 * self.dy))
        return np.array(
            [np.roll(self.mode, offset) @ field for offset in (shift, -shift)]
        )
