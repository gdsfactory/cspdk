"""Geometry and optional FEM checks for the SOI and silicon nitride coupler models."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import shapely as sh
from _schematic_checks import schematic_driven_cells

from cspdk import si340, si500, sin200, sin300
from cspdk._models import _fem_coupler
from scripts.coupler_fem import PROFILES, phases, supermodes

GUIDES = {xs: profile for group in PROFILES.values() for xs, profile in group.items()}

PROFILES_TO_CHECK = [
    (si340.PDK, "sc", "xs_sc340"),
    (si340.PDK, "so", "xs_so340"),
    (si340.PDK, "rc", "xs_rc340"),
    (si500.PDK, "rc", "xs_rc500"),
    (si500.PDK, "ro", "xs_ro500"),
    (sin200.PDK, "n780", "xs_n780"),
    (sin200.PDK, "n638", "xs_n638"),
    (sin200.PDK, "n520", "xs_n520"),
    (sin300.PDK, "nc", "xs_nc"),
    (sin300.PDK, "no", "xs_no"),
]


@pytest.mark.parametrize("pdk,band,xs", PROFILES_TO_CHECK)
@pytest.mark.parametrize("index", [0, 1, -1])
def test_both_approaches(pdk, band, xs, index):
    """Compare the nominal integral with independent slices of both drawn guides."""
    pdk.activate()
    profile = GUIDES[xs]
    gap = profile.gaps[index]
    c = pdk.cells[f"coupler_{band}"](gap=gap)
    wl = profile.wavelengths[1]
    (ribs,) = c.get_polygons_points(layers=(c.ports["o1"].layer,)).values()
    x = np.linspace(c.ports["o1"].dx, c.ports["o3"].dx, 501)
    cuts = sh.linestrings(np.column_stack([x, x]), np.tile([-5, 5], (len(x), 1)))
    y1, y2 = [
        sh.get_y(sh.centroid(sh.intersection(sh.Polygon(points), cuts)))
        for points in ribs
    ]
    ds = np.hypot(np.diff(x), np.diff(y1))
    assert ds.sum() == pytest.approx(c.info["path_length"], abs=0.002)

    # Synthetic exponential splitting isolates the geometry from the FEM solver.
    local_gap = np.abs(y1 - y2) - profile.width
    dn = 0.1 * np.exp(-9 * local_gap)
    integral = 0.5 * (dn[1:] + dn[:-1]) @ ds
    expected = np.pi * integral / wl
    half = 0.05 * np.exp(-9 * np.array(profile.separations))
    rates = phases(profile, gap, wl, np.column_stack([half, -half]))
    actual = 20 * rates[0] + rates[1]
    assert actual == pytest.approx(expected, rel=0.001)


@pytest.mark.parametrize("pdk,band,xs", PROFILES_TO_CHECK)
def test_nominal_supermodes(pdk, band, xs):
    """The TE splitting converges under mesh refinement at the default gap."""
    pytest.importorskip("femwell")
    profile = GUIDES[xs]
    wl = profile.wavelengths[1]
    pdk.activate()
    gap = pdk.cells[f"coupler_{band}"]().settings.gap
    coarse_step, fine_step = profile.steps
    even, odd = supermodes(profile, gap, coarse_step, wl)
    coarse = even - odd
    even, odd = supermodes(profile, gap, fine_step, wl)
    assert coarse == pytest.approx(even - odd, rel=0.005)

    # A length increment adds the even and odd modal phases to the two eigenfields.
    isolated = np.mean(supermodes(profile, profile.separations[-1], fine_step, wl))
    model = partial(pdk.models["coupler"], cross_section=xs, wl=wl)
    a, b = model(length=20), model(length=21)
    for sign, index in [(1, even), (-1, odd)]:
        ratio = (b["o1", "o4"] + sign * b["o1", "o3"]) / (
            a["o1", "o4"] + sign * a["o1", "o3"]
        )
        # Replace the FEM isolated-guide index at the ports by the PDK straight.
        expected = pdk.models["straight"](wl=wl, cross_section=xs, length=1, loss=0)[
            "o1", "o2"
        ]
        expected *= np.exp(2j * np.pi * (index - isolated) / wl)
        np.testing.assert_allclose(ratio, expected, atol=1e-8)


@pytest.mark.parametrize("pdk,band,xs", PROFILES_TO_CHECK)
def test_gap_sweep(pdk, band, xs):
    """Compare the schematic sweep to the simulated cross fractions and band alias."""
    pdk.activate()
    (entry,) = dict(schematic_driven_cells(pdk))["coupler"].get_metadata().models
    cell = pdk.cells[f"coupler_{band}"]()
    wl = GUIDES[xs].wavelengths[1]
    settings = {param: cell.settings[k] for k, param in entry["params"].items()}
    assert settings == cell.settings.model_dump()
    gaps = jnp.array(GUIDES[xs].gaps)
    simulate = jax.jit(pdk.models[entry["name"]], static_argnames="cross_section")
    scattering = simulate(wl=wl, **{**settings, "gap": gaps})
    cross = abs(scattering["o1", "o3"]) ** 2
    total = cross + abs(scattering["o1", "o4"]) ** 2
    np.testing.assert_allclose(total, 10 ** (-0.3 / 10))
    expected = {
        "xs_sc340": 0.3581,
        "xs_so340": 0.0957,
        "xs_rc340": 0.7682,
        "xs_rc500": 0.5900,
        "xs_ro500": 0.8364,
        "xs_n780": 0.9956,
        "xs_n638": 0.9506,
        "xs_n520": 0.6436,
        "xs_nc": 0.9942,
        "xs_no": 0.9910,
    }
    i = GUIDES[xs].gaps.index(cell.settings.gap)
    np.testing.assert_allclose((cross / total)[i], expected[xs], atol=0.0005)
    assert np.ptp(cross) > 0.05
    if alias := pdk.models.get(f"coupler_{band}"):
        for pair, field in alias(gap=gaps).items():
            np.testing.assert_allclose(field, scattering[pair], atol=1e-10)
        if xs in {"xs_so340", "xs_no"}:
            np.testing.assert_allclose(
                alias(wl, gap=gaps)["o1", "o3"], scattering["o1", "o3"]
            )


@pytest.mark.parametrize("pdk,band,xs", PROFILES_TO_CHECK)
def test_coupler_limits(pdk, band, xs):
    """Avoid extrapolating the sweep to unsupported layouts and bands."""
    profile = GUIDES[xs]
    low, wl, high = profile.wavelengths
    start, end = profile.gaps[0], profile.gaps[-1]
    model = partial(pdk.models["coupler"], cross_section=xs, wl=wl)
    span = profile.span
    for key, sweep in {
        "wl": [low - 0.001, low, high, high + 0.001],
        "gap": [start - 0.001, start, end, end + 0.001],
        "length": [-1, 10, 30, -0.1],
        "dx": [span - 1, span, span, span + 1],
        "dy": [profile.dy - 0.001, profile.dy, profile.dy, profile.dy + 0.001],
    }.items():
        result = model(**{key: jnp.array(sweep, dtype=jnp.float32)})
        for field in result.values():
            np.testing.assert_array_equal(np.isnan(field), [True, False, False, True])


def test_coupler_table_pitch():
    """Only the pitch specified by the selected table can use its coefficients."""
    xs = "xs_sc340"
    table = {**si340.models.TABLES[xs], "dy": 5.0}
    model = _fem_coupler(si340.models.straight, {xs: table})
    result = model(
        1.55,
        cross_section=xs,
        loss_dB=0,
        length=20,
        gap=0.25,
        dx=None,
        dy=jnp.array([4.0, 5.0]),
    )
    np.testing.assert_array_equal(np.isfinite(result["o1", "o4"]), [False, True])
