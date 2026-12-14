"""Si220 coupler fields against cached mode solves and drawn optical paths."""

import json
from functools import partial

import gdsfactory as gf
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _schematic_checks import schematic_driven_cells
from scipy.integrate import quad

from cspdk.model_sources import model_sources
from cspdk.si220 import PDK, cells, models, tech
from cspdk.si220.samples import coupler_cmt

SPLITTINGS = json.loads(coupler_cmt.CACHE.read_text())


@pytest.mark.parametrize("band,kind", coupler_cmt.CONFIGS)
def test_coupler_fit(band, kind):
    """Reproduce the packaged coefficients and metadata from the mode solves."""
    key = f"{band},{kind}"
    ref = coupler_cmt.fit_record(band, kind, SPLITTINGS[key])
    fit = dict(models.couplers._FITS[key])
    for field in ("log_dn", "decay", "max_log_residual"):
        np.testing.assert_allclose(fit.pop(field), ref.pop(field), atol=1e-12)
    assert fit == ref
    # Increasing the parallel length by 1 µm cancels the two approaches.
    # The even-mode phase increment then recovers each simulated splitting.
    raw = SPLITTINGS[key]
    wl = np.array(list(raw["dn"]), dtype=float)[:, None]

    def even(length):
        s = models.directional_coupler_no_phase(
            wl=wl,
            gap=np.array(raw["gaps"]),
            coupler_length=length,
            cross_section=f"{kind}_{band}",
        )
        return s["o1", "o4"] + s["o1", "o3"]

    dn = np.angle(even(21) / even(20)) * wl / np.pi
    np.testing.assert_allclose(dn, list(raw["dn"].values()), atol=1e-12)
    for name in ("coupler", "coupler_ring"):
        span = model_sources("si220")[name].sweep_nm(ref["wl0"] * 1000)
        assert span == pytest.approx(
            (ref["wavelength_min_um"] * 1000, ref["wavelength_max_um"] * 1000)
        )


@pytest.mark.parametrize("band,kind", coupler_cmt.CONFIGS)
@pytest.mark.parametrize("arms", [1, 2], ids=["ring", "directional"])
def test_signed_coupling(band, kind, arms):
    """Independently integrate the fit across both ends and multiple nulls."""
    raw = SPLITTINGS[f"{band},{kind}"]
    wl = coupler_cmt.CONFIGS[band, kind]["wavelengths"][1]
    xs = f"{kind}_{band}"
    gap, radius = 0.25, 25
    row = raw["dn"][str(wl)]
    decay = -np.polyfit(raw["gaps"], np.log(row), 1)[0]
    rate = np.pi * row[raw["gaps"].index(gap)] / wl
    rise = radius if arms == 1 else 1
    end, _ = quad(
        lambda x: np.exp(-arms * decay * (radius - np.sqrt(radius**2 - x**2))),
        0,
        np.sqrt(radius**2 - (radius - rise) ** 2),
    )
    length = np.array([0, 14.5, 48, 93])
    phi = rate * (length + 2 * end)
    if arms == 1:
        result = models.coupler_ring_coupling_area(
            wl=wl, gap=gap, radius=radius, length_x=length, cross_section=xs
        )
        t = models.straight(wl=wl, length=length, cross_section=xs)["o1", "o2"]
    else:
        result = models.directional_coupler_no_phase(
            wl=wl,
            gap=gap,
            bend_radius=radius,
            offset=5,
            coupler_length=length,
            cross_section=xs,
        )
        t = 1.0
    np.testing.assert_allclose(result["o1", "o4"], t * np.cos(phi), atol=5e-5)
    np.testing.assert_allclose(result["o1", "o3"], t * 1j * np.sin(phi), atol=5e-5)


@pytest.mark.parametrize("band,kind", coupler_cmt.CONFIGS)
def test_coupler_path_length(band, kind):
    """The determinant removes coupling, leaving twice the propagation phase."""
    PDK.activate()
    xs = f"{kind}_{band}"
    wl = 1.31 if band == "oband" else 1.55
    cell = cells.coupler(cross_section=xs)
    s = models.coupler(wl=wl, **cell.settings.model_dump())
    ref = models.straight(wl=wl, length=cell.info["path_length"], cross_section=xs)
    # Each access bend reports length rounded to 1 nm.
    np.testing.assert_allclose(
        s["o1", "o4"] ** 2 - s["o1", "o3"] ** 2, ref["o1", "o2"] ** 2, atol=0.027
    )


def test_coupler_support():
    """Reject unsupported geometry and out-of-band samples without clipping."""
    result = jax.jit(models.coupler)(
        wl=jnp.array([1.5, 1.6, 1.61, 1.55, 1.55]),
        gap=jnp.array([0.2, 0.5, 0.25, 0.51, 0.25]),
        width=jnp.array([np.nextafter(0.45, 1), 0.45, 0.45, 0.45, 0.46]),
    )
    for t in result.values():
        np.testing.assert_array_equal(np.isfinite(t), [True, True, False, False, False])
    for kwargs in ({"offset": 0.0}, {"bend_radius": 0.0}):
        assert np.isnan(models.coupler(**kwargs)["o1", "o4"])
    ring = models.coupler_ring(wl=1.31, wl0=1.31, cross_section="strip_oband")
    assert np.isfinite(ring["o1", "o4"])
    PDK.activate()
    for model in (models.coupler, models.coupler_ring):
        assert np.isnan(model(cross_section=tech.strip_cband(width=0.5))["o1", "o4"])


def test_rib_coupling_null():
    """A field zero must retain the local slope for circuit optimisation."""

    def cross(length):
        return models.directional_coupler_no_phase(
            wl=1.55,
            coupler_length=length,
            gap=0.2,
            offset=5,
            bend_radius=25,
            cross_section="rib_cband",
        )["o1", "o3"].imag

    # First null of the continuous fit at 1550 nm, in µm.
    null = 19.261397897
    assert abs(cross(null)) < 1e-8
    raw = SPLITTINGS["cband,rib"]
    dn = raw["dn"]["1.55"][raw["gaps"].index(0.2)]
    assert jax.grad(cross)(null) == pytest.approx(-np.pi * dn / 1.55)


@pytest.mark.parametrize(
    "factory,p",
    [
        (cells.ring_single, 0),
        (cells.ring_single, 0.7),
        (cells.ring_single, None),
        (cells.ring_double, 0.5),
    ],
)
def test_ring_bend_phase(factory, p):
    """The single ring carries p. The add-drop couplers use default Euler bends."""
    PDK.activate()
    if p is None:
        cell = factory(bend=partial(cells.bend_circular, npoints=48))
    else:
        cell = factory(p=p) if factory is cells.ring_single else factory()
    settings = cell.get_netlist()["instances"]["coupler_ring"]["settings"]
    (binding,) = dict(schematic_driven_cells(PDK))["coupler_ring"].get_metadata().models
    params = {v: settings[k] for k, v in binding["params"].items()}
    result = models.coupler_ring(**params)
    radius = settings["radius"]
    x, y = gf.path.euler(
        radius, angle=90, p=p or 0, use_eff=True, npoints=10001
    ).points.T
    raw = SPLITTINGS["cband,strip"]
    slope = np.polyfit(raw["gaps"], np.log(raw["dn"]["1.55"]), 1)[0]
    log_dn = np.interp(settings["gap"], raw["gaps"], np.log(raw["dn"]["1.55"]))
    ends = 2 * np.trapezoid(
        np.exp(slope * y), np.minimum(x, settings["length_extension"])
    )
    phase = np.pi * np.exp(log_dn) * (settings["length_x"] + ends) / 1.55
    center = models.straight(length=settings["length_x"])["o1", "o2"]
    if p is None:
        field = models.bend_circular(radius=radius)["o1", "o2"]
    else:
        field = models.straight(length=np.hypot(np.diff(x), np.diff(y)).sum())[
            "o1", "o2"
        ]
    np.testing.assert_allclose(
        result["o2", "o3"], center * np.cos(phase) * field**2, atol=5e-5
    )


def test_ring_bend_settings():
    """Only nominal-width quarter turns match the coupling model."""

    def response(**settings):
        spec = {"component": "bend_euler", "settings": settings}
        return models.coupler_ring(bend=spec)["o2", "o3"]

    assert np.isfinite(response(width=np.nextafter(0.45, 0), angle=90))
    assert np.isnan(response(width=0.55))
    assert np.isnan(response(angle=45))


def test_coupler_profile_settings():
    """Radius-only routing overrides preserve both coupling and propagation."""
    for model in (models.coupler, models.coupler_ring):
        xs = {"cross_section": "strip_oband", "settings": {"radius": 20}}
        nominal = model(wl=1.31, cross_section="strip_oband")["o1", "o3"]
        assert np.isfinite(nominal)
        np.testing.assert_allclose(
            model(wl=1.31, cross_section=xs)["o1", "o3"], nominal
        )
        xs["settings"] = {"width": 0.5}
        assert np.isnan(model(wl=1.31, cross_section=xs)["o1", "o3"])
