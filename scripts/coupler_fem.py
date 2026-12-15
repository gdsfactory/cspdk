"""Compute SOI and silicon nitride coupler phases with local vectorial FEM.

Use Li silicon at 293 K with vertical walls, Luke nitride with 10° walls
and Malitson silica. The adiabatic approximation ignores radiation, reflections, mask
rounding and fabrication variation. All dimensions are in µm.
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
from gdsfactory.components.bends.bend_s import bezier_curve
from scipy.interpolate import PchipInterpolator

from cspdk.materials import _SI_TABLE, MATERIAL_CARDS

# Malitson (1965), doi:10.1364/JOSA.55.001205
_SILICA = ((0.6961663, 0.0684043), (0.4079426, 0.1162414), (0.8974794, 9.896161))
_GAPS = (0.20, 0.236, 0.25, 0.275, 0.30, 0.35, 0.40)
_SIN300_GAPS = (0.25, 0.275, 0.30, 0.35, 0.40, 0.45, 0.50)


class Profile(NamedTuple):
    """Rib or strip cross-section and the corresponding drawn S-bends."""

    height: float
    slab: float
    width: float
    span: float
    wavelengths: tuple[float, ...]
    guess: float
    nitride: bool = False
    gaps: tuple[float, ...] = _GAPS
    dy: float = 4.0

    @property
    def steps(self) -> tuple[float, float]:
        """Coarse and fine core mesh spacings."""
        if self.nitride:
            return (0.06, 0.04) if self.height == 0.3 else (0.04, 0.025)
        return 0.05, 0.03

    @property
    def separations(self) -> tuple[float, ...]:
        """Include the port pitch as the isolated-guide phase reference."""
        tail = (0.5, 0.65, 0.85, 1.15, 1.5)
        if self.slab:
            tail += (2.0, 2.75)
        elif self.nitride:
            tail = (*tail[1:], 2.0, 2.5) if self.height == 0.3 else (*tail, 2.0)
        return (*self.gaps, *tail, self.dy - self.width)


_C = (1.50, 1.55, 1.60)
_O = (1.26, 1.31, 1.36)
PROFILES = {
    "si340": {
        "xs_sc340": Profile(0.34, 0.0, 0.45, 15, _C, 2.66),
        "xs_so340": Profile(0.34, 0.0, 0.40, 15, _O, 2.82),
        "xs_rc340": Profile(0.34, 0.20, 0.80, 30, _C, 3.02),
    },
    "si500": {
        "xs_rc500": Profile(0.50, 0.20, 0.45, 15, _C, 3.0),
        # Below 236 nm the layout shortens the Bézier handles.
        "xs_ro500": Profile(0.50, 0.20, 0.40, 15, _O, 3.10, gaps=_GAPS[1:]),
    },
    "sin200": {
        "xs_n780": Profile(0.20, 0, 0.50, 25, (0.755, 0.78, 0.805), 1.66, True),
        "xs_n638": Profile(0.20, 0, 0.36, 25, (0.618, 0.638, 0.658), 1.70, True),
        "xs_n520": Profile(0.20, 0, 0.27, 25, (0.50, 0.52, 0.54), 1.74, True),
    },
    "sin300": {
        "xs_nc": Profile(0.30, 0, 1.20, 20, _C, 1.60, True, _SIN300_GAPS),
        "xs_no": Profile(0.30, 0, 0.95, 20, _O, 1.63, True, _SIN300_GAPS),
    },
}


def supermodes(
    profile: Profile, gap: float, step: float, wl: float
) -> tuple[float, float]:
    """Return the even and odd quasi-TE effective indices on a half domain."""
    from femwell.maxwell.waveguide import compute_modes
    from skfem import Basis, ElementTriP0, MeshTri

    def section(start: float, stop: float) -> np.ndarray:
        return np.linspace(
            start, stop, int(np.ceil((stop - start) / step)), endpoint=False
        )

    left = gap / 2
    right = left + profile.width
    slab, height = profile.slab, profile.height
    pad = np.geomspace(step, 2, 15 if profile.nitride else 11)
    x = np.r_[section(0, left), section(left, right), right, right + pad]
    y = np.r_[-pad[::-1], section(0, slab), section(slab, height), height, height + pad]
    mesh = MeshTri.init_tensor(x, y)

    # Shear the nitride interfaces, keeping the symmetry plane fixed.
    # Both nitride layer stacks specify the drawn width at half height.
    slope = np.tan(np.deg2rad(10)) if profile.nitride else 0.0
    x, y = mesh.p
    shift = (np.clip(y, 0, height) - height / 2) * slope
    x += np.interp(x, [0, left, right], [0, 1, -1]) * shift
    mesh = mesh.with_boundaries({"axis": lambda p: p[0] == 0})
    basis = Basis(mesh, ElementTriP0())
    x, y = basis.doflocs
    half_width = profile.width / 2 - (y - height / 2) * slope
    guide = np.abs(x - (left + profile.width / 2)) < half_width
    core = (y > 0) & ((y < slab) | ((y < height) & guide))
    if profile.nitride:
        terms = MATERIAL_CARDS["SiN"].optical.permittivity.terms
        permittivity = 1 + sum(t.b * wl**2 / (wl**2 - t.c_um**2) for t in terms)
    else:
        permittivity = np.interp(wl, *zip(*_SI_TABLE)) ** 2
    oxide = 1 + sum(b * wl**2 / (wl**2 - c**2) for b, c in _SILICA)
    epsilon = np.where(core, permittivity, oxide)

    def index(boundary: str | bool) -> float:
        modes = compute_modes(
            basis,
            epsilon,
            wavelength=wl,
            num_modes=2,
            order=2,
            metallic_boundaries=boundary,
            n_guess=profile.guess,
        )
        return float(max(m.n_eff.real for m in modes if m.te_fraction > 0.95))

    # Ex is even at an electric wall and odd at a magnetic wall.
    return index("axis"), index(False)


def phases(profile: Profile, gap: float, wl: float, modes: np.ndarray) -> np.ndarray:
    """Compute differential and common phase terms for a symmetric coupler."""
    # Same 99-point centreline and control points as gf.c.bend_s.
    span = profile.span
    offset = (profile.dy - profile.width - gap) / 2
    x, y = bezier_curve(
        np.linspace(0, 1, 99),
        ((0, 0), (span / 2, 0), (span / 2, offset), (span, offset)),
    ).T
    ds = np.hypot(np.diff(x), np.diff(y))
    local = gap + 2 * y
    even, odd = modes.T
    # Reference the mean propagation constant to the uncoupled guides at 4 µm pitch.
    mean = (even + odd) / 2
    gaps = np.array(profile.separations)
    shift = PchipInterpolator(gaps, mean - mean[-1])(local)
    splitting = even - odd
    # At the strip ports the two indices can coincide to machine precision.
    # Stop after the last resolved near-field sample, retaining the phase reference.
    if not profile.slab and not (profile.nitride and profile.height == 0.3):
        if np.max(np.abs(splitting[-2:])) > 1e-6:
            raise ValueError("Extend the strip separation sweep")
        gaps, splitting = gaps[:-1], splitting[:-1]
    if not np.all(splitting > 0) or not np.all(np.diff(splitting) < 0):
        raise ValueError("Check mode selection and resolution of the coupling tail")
    log_dn = PchipInterpolator(gaps, np.log(splitting), extrapolate=False)
    dn = np.where(local <= gaps[-1], np.exp(log_dn(local)), 0.0)

    def terms(rate):
        # Trapezoidal quadrature over both identical approaches.
        return rate[0], np.dot(rate[:-1] + rate[1:], ds)

    return np.array([*terms(np.pi * dn / wl), *terms(2 * np.pi * shift / wl)])


def sweep(profile: Profile, step: float) -> np.ndarray:
    """Solve the supermodes once per wavelength and separation."""
    rows = []
    for wl in profile.wavelengths:
        modes = np.array(
            [supermodes(profile, g, step, wl) for g in profile.separations]
        )
        rows.append([phases(profile, g, wl, modes) for g in profile.gaps])
    return np.array(rows)


def write_table(flavour: str, tables: dict[str, np.ndarray]) -> None:
    """Save the fine mesh phase coefficients for the SAX model."""
    path = Path(__file__).resolve().parents[1] / "cspdk" / flavour / "_coupler_data.py"
    lines = [
        f'"""Generated by scripts/coupler_fem.py {flavour} --write. See model_sources.md."""',
        "",
        "# Half difference and mean correction, each as (rad/µm, both ends in rad).",
        "TABLES = {",
    ]
    for name, table in tables.items():
        profile = PROFILES[flavour][name]
        lines.extend(
            [
                f'    "{name}": {{',
                f'        "gaps": {profile.gaps},',
                f'        "width": {profile.width},',
                f'        "span": {float(profile.span)},',
                f'        "dy": {profile.dy},',
                f'        "wavelengths": {profile.wavelengths},',
                '        "phases": (',
            ]
        )
        for wl, rows in zip(profile.wavelengths, table, strict=True):
            lines.append(f"            (  # {wl} µm")
            for row in rows:
                lines.append(
                    "                (" + ", ".join(f"{v:.10f}" for v in row) + "),"
                )
            lines.append("            ),")
        lines.extend(["        ),", "    },"])
    path.write_text("\n".join([*lines, "}", ""]), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flavour", choices=PROFILES)
    parser.add_argument(
        "--write", action="store_true", help="Update the SAX phase table"
    )
    args = parser.parse_args()
    tables = {}
    for name, profile in PROFILES[args.flavour].items():
        coarse, fine = (sweep(profile, step) for step in profile.steps)
        powers = np.sin(np.array([coarse, fine])[..., :2] @ [20, 1]) ** 2
        np.testing.assert_allclose(*powers, atol=0.005, rtol=0, equal_nan=False)
        print(
            name,
            "wavelength (nm), gap (nm), normalized cross power (coarse mesh, fine mesh)",
        )
        for wl, rows in zip(
            profile.wavelengths, powers.transpose(1, 2, 0), strict=True
        ):
            for gap, (a, b) in zip(profile.gaps, rows, strict=True):
                print(f"{wl * 1000:.0f}, {gap * 1000:.0f}, {a:.4f}, {b:.4f}")
        tables[name] = fine
    if args.write:
        write_table(args.flavour, tables)
