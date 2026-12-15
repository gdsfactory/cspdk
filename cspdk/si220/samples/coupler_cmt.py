"""Fit the Si220 supermode splitting used by the coupled-mode models.

1. Mode-solve the even and odd supermodes of two coupled waveguides over a gap sweep.
2. Fit log splitting versus wavelength at each gap and its decay in the access bends.
3. Save the coefficients and simulation provenance for the runtime phase integral.

Raw splittings are cached in coupler_cmt_splitting.json. The fits have not been
validated by the foundry.

Usage:
    python coupler_cmt.py [BAND KIND ...]   # e.g. "oband strip oband rib"
    python coupler_cmt.py --from-cache      # regenerate the fits from cached splittings
"""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
CACHE = HERE / "coupler_cmt_splitting.json"
SLAB = 0.1
CONFIGS = {
    ("cband", "strip"): {"wavelengths": (1.5, 1.55, 1.6), "width": 0.45},
    ("cband", "rib"): {"wavelengths": (1.5, 1.55, 1.6), "width": 0.45},
    ("oband", "strip"): {"wavelengths": (1.26, 1.31, 1.36), "width": 0.40},
    ("oband", "rib"): {"wavelengths": (1.26, 1.31, 1.36), "width": 0.40},
}
GAPS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def _splitting(task: tuple[str, float, float, float]) -> float:
    import gplugins.tidy3d.modes as m

    kind, wl, width, gap = task
    coupler = m.WaveguideCoupler(
        wavelength=wl,
        core_width=(width, width),
        core_thickness=0.22,
        slab_thickness=SLAB if kind == "rib" else 0.0,
        core_material="Si",
        clad_material="SiO2",
        gap=gap,
        num_modes=2,
        grid_resolution=40,
    )
    solver = coupler.waveguide.mode_solver
    n_eff = []
    for symmetry in (1, -1):  # even/odd about the gap centre: no spurious splitting
        data = solver.updated_copy(
            simulation=solver.simulation.updated_copy(symmetry=(symmetry, 0, 0))
        ).solve()
        n = np.real(np.asarray(data.n_eff).squeeze())
        te = np.asarray(data.pol_fraction.te).squeeze()
        n_eff.append(float(np.max(n[te > 0.5])))
    return abs(n_eff[0] - n_eff[1])


def solve_splitting(band: str, kind: str, workers: int = 6) -> dict:
    """Return the raw supermode index splitting {"gaps": [...], "dn": {wl: [...]}}."""
    cfg = CONFIGS[band, kind]
    tasks = [(kind, wl, cfg["width"], g) for wl in cfg["wavelengths"] for g in GAPS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        dn = list(pool.map(_splitting, tasks))
    n = len(GAPS)
    return {
        "gaps": list(GAPS),
        "dn": {
            str(wl): dn[i * n : (i + 1) * n] for i, wl in enumerate(cfg["wavelengths"])
        },
    }


def fit(raw: dict) -> dict:
    """Interpolate all three solved wavelengths at each gap in log space."""
    wls = np.array([float(w) for w in raw["dn"]])
    wl0 = float(np.median(wls))
    log_dn = np.log(list(raw["dn"].values()))
    gaps = raw["gaps"]
    # Use the mean exponential decay over the solved gaps for each approach.
    slope, intercept = np.polyfit(gaps, log_dn.T, 1)
    residual = log_dn - (intercept[:, None] + slope[:, None] * gaps)
    return {
        "wl0": wl0,
        "gaps": gaps,
        "log_dn": np.polyfit(wls - wl0, log_dn, 2).tolist(),
        "decay": np.polyfit(wls - wl0, -slope, 2).tolist(),
        "max_log_residual": float(np.abs(residual).max()),
    }


def _write_atomic(path: Path, write) -> None:
    """Write via a temporary file so an interrupted run never leaves a partial file."""
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    write(tmp)
    tmp.replace(path)


def fit_record(band: str, kind: str, raw: dict) -> dict:
    """Keep the coefficients traceable to the simulated waveguide pair."""
    wavelengths = [float(w) for w in raw["dn"]]
    data = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    return {
        **fit(raw),
        "source": "simulation",
        "method": "Tidy3D TE supermode splitting, log interpolation, exponential approach decay",
        "generator": "cspdk/si220/samples/coupler_cmt.py",
        "input_file": CACHE.name,
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "core_width_um": CONFIGS[band, kind]["width"],
        "core_thickness_um": 0.22,
        "slab_thickness_um": SLAB if kind == "rib" else 0.0,
        "wavelength_min_um": min(wavelengths),
        "wavelength_max_um": max(wavelengths),
        "solved_gap_min_um": min(raw["gaps"]),
        "solved_gap_max_um": max(raw["gaps"]),
    }


if __name__ == "__main__":
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if "--from-cache" not in sys.argv:
        args = sys.argv[1:]
        targets = list(zip(args[::2], args[1::2], strict=True)) or list(CONFIGS)
        for band, kind in targets:
            raw = solve_splitting(band, kind)
            # re-read so results saved by another run since start are kept
            cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
            cache[f"{band},{kind}"] = raw
            text = json.dumps(cache, indent=1)
            _write_atomic(CACHE, lambda path, text=text: path.write_text(text))
    fits = {
        f"{band},{kind}": fit_record(band, kind, cache[f"{band},{kind}"])
        for band, kind in CONFIGS
    }
    _write_atomic(
        MODELS / "coupler_fits.json",
        lambda path: path.write_text(json.dumps(fits, indent=2) + "\n"),
    )
