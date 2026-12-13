"""The shared SAX model helpers (cspdk._models) against gdsfactory."""

from __future__ import annotations

import importlib
import inspect
from functools import partial

import gdsfactory as gf
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sax
import sax.models as sm
from _schematic_checks import schematic_driven_cells
from gdsfactory.components.bends.bend_s import bezier_curve

from cspdk._models import (
    _bend_s_length,
    _euler_length,
    _grating_model,
    _mmi1x2_model,
    _mmi2x2_model,
    _optical_model,
    _sdict_models,
    _straight_model,
)
from cspdk.si340 import PDK
from cspdk.sin200 import models as sin200_models


@pytest.fixture(autouse=True)
def activate_pdk():
    """Draw the reference S-bends with a cspdk cross-section."""
    PDK.activate()


def _polyline_length(points) -> float:
    return float(np.sum(np.hypot(*np.diff(np.asarray(points), axis=0).T)))


@pytest.mark.parametrize("radius", [10.0, 300.0])
@pytest.mark.parametrize("p", np.linspace(0.05, 1.0, 20).round(2).tolist())
def test_euler_length_matches_gdsfactory(radius, p):
    """Exact length of gf.path.euler(use_eff=True) for angles 15..180 degrees."""
    for angle in range(15, 181, 15):
        path = gf.path.euler(
            radius=radius, angle=angle, p=p, use_eff=True, npoints=100_000
        )
        expected = _polyline_length(path.points)
        assert float(_euler_length(radius, angle, p)) == pytest.approx(
            expected, abs=1e-6
        )


@pytest.mark.parametrize("size", [(11.0, 1.8), (20.0, 1.8), (100.0, 5.0), (40.0, 20.0)])
def test_bend_s_length_matches_gdsfactory(size):
    """Length of the 99-point Bezier polyline gf.components.bend_s draws."""
    dx, dy = size
    control_points = ((0, 0), (dx / 2, 0), (dx / 2, dy), (dx, dy))
    expected = _polyline_length(bezier_curve(np.linspace(0, 1, 99), control_points))
    assert float(_bend_s_length(dx, dy)) == pytest.approx(expected, abs=1e-9)
    component = gf.components.bend_s(
        size=size, cross_section="xs_sc340", allow_min_radius_violation=True
    )
    assert float(_bend_s_length(dx, dy)) == pytest.approx(
        component.info["length"], abs=1e-3
    )


def test_lengths_trace_under_jit():
    """Every argument of the length helpers can be a traced value."""
    euler = jax.jit(_euler_length)(30.0, 90.0, 0.5)
    sbend = jax.jit(_bend_s_length)(20.0, 1.8)
    assert float(euler) == pytest.approx(float(_euler_length(30.0, 90.0, 0.5)))
    assert float(sbend) == pytest.approx(float(_bend_s_length(20.0, 1.8)))
    grad = jax.grad(_euler_length)(30.0, 90.0, 0.5)
    assert np.isfinite(float(grad))


def test_euler_length_zero_angle():
    """A zero-angle bend has zero length, and its value and gradients stay finite."""
    assert float(_euler_length(30.0, 0.0, 0.5)) == 0.0
    grads = jax.grad(_euler_length, argnums=(0, 1, 2))(30.0, 0.0, 0.5)
    assert all(np.isfinite(float(g)) for g in grads)
    s = sin200_models.bend_euler(angle=0.0)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in s.values())


@pytest.mark.parametrize(
    "model, upstream, count",
    [
        (_straight_model, sm.straight, 2),
        (_grating_model, sm.grating_coupler, 2),
        (_mmi1x2_model, sm.mmi1x2, 3),
        (_mmi2x2_model, sm.mmi2x2, 4),
    ],
)
def test_optical_model_ports(model, upstream, count):
    """Shared primitives keep SAX settings and expose one-based optical ports."""
    assert inspect.signature(model) == inspect.signature(upstream)
    result = jax.jit(model)(wl=jnp.array([1.54, 1.55]))
    assert set(sax.get_ports(result)) == {f"o{i + 1}" for i in range(count)}


def test_sdict_models_finds_annotated_public_callables():
    """Discovery keeps public ``-> SDict`` callables and partials of them."""

    def model(*, wl: float = 1.55) -> sax.SDict:
        return {}

    def other() -> int:
        return 0

    namespace = {
        "model": model,
        "alias": partial(model, wl=1.31),
        "other": other,
        "_private": model,
        "skipped": model,
    }
    assert set(_sdict_models(namespace, exclude={"skipped"})) == {"model", "alias"}


@pytest.mark.parametrize("shape", ["rectangular", "elliptical"])
@pytest.mark.parametrize(
    ("flavour", "xs", "wl"),
    [
        ("si220", "strip_oband", 1.31),
        ("si340", "xs_so340", 1.31),
        ("si500", "xs_ro500", 1.31),
        ("sin200", "xs_n520", 0.52),
        ("sin200", "xs_n638", 0.638),
        ("sin300", "xs_no", 1.31),
    ],
)
def test_grating_schematic_band(shape, flavour, xs, wl):
    """The editor must select the same non-default band as a direct SAX call."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    name = f"grating_coupler_{shape}"
    settings = pdk.cells[name](cross_section=xs).settings
    (entry,) = dict(schematic_driven_cells(pdk))[name].get_metadata().models
    params = {param: settings[key] for key, param in entry["params"].items()}
    actual = pdk.models[entry["name"]](wl=wl, **params)
    expected = pdk.models[name](wl=wl, cross_section=xs)
    np.testing.assert_allclose(actual["o1", "o2"], expected["o1", "o2"])


@pytest.mark.parametrize(
    "flavour,xs,wl",
    [
        ("si220", "rib_oband", 1.31),
        ("si340", "xs_so340", 1.31),
        ("si500", "xs_ro500", 1.31),
        ("sin200", "xs_n638", 0.638),
        ("sin300", "xs_no", 1.31),
        ("si_sus", "xs_sus", 3.8),
        ("si220_ebeam_event", "rib", 1.55),
    ],
)
@pytest.mark.parametrize(
    "name,settings",
    [
        ("straight", {"length": 50.0}),
        ("bend_euler", {"radius": 300.0, "angle": 90.0, "p": 0.7}),
        ("bend_s", {"size": (130.0, 4.0)}),
    ],
)
def test_schematic_propagation(flavour, xs, wl, name, settings):
    """An edited symbol must give the same phase and loss as the drawn path."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    cell = pdk.cells[name](cross_section=xs, **settings)
    (entry,) = dict(schematic_driven_cells(pdk))[name].get_metadata().models
    params = {param: cell.settings[key] for key, param in entry["params"].items()}
    expected = pdk.models[name](wl=wl, cross_section=xs, **settings)
    actual = pdk.models[entry["name"]](wl=wl, **params)
    assert np.isfinite(actual["o1", "o2"])
    np.testing.assert_allclose(actual["o1", "o2"], expected["o1", "o2"])


@pytest.mark.parametrize(
    "flavour,xs,wl,neff",
    [
        ("si340", "xs_rc340", 1.55, 3.022),
        ("si500", "xs_ro500", 1.31, 3.099),
        ("sin200", "xs_n638", 0.638, 1.6951),
        ("sin300", "xs_no", 1.31, 1.6337),
        ("si_sus", "xs_sus", 3.8, 2.3828),
    ],
)
def test_cross_section_radius_in_layout_netlist(flavour, xs, wl, neff):
    """Recover the drawn phase from a named cross-section with a custom radius."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    spec = {"cross_section": xs, "settings": {"radius": 250.0}}
    circuit = gf.Component()
    lead = circuit << pdk.cells["straight"](length=17, cross_section=spec)
    taper = circuit << pdk.cells["taper"](length=23, cross_section=spec)
    bend = circuit << pdk.cells["bend_euler"](p=0.7, cross_section=spec)
    taper.connect("o1", lead.ports["o2"])
    bend.connect("o1", taper.ports["o2"])
    circuit.add_port("o1", port=lead.ports["o1"])
    circuit.add_port("o2", port=bend.ports["o2"])

    # Exercise settings alone. Some SAX versions also forward the rounded
    # path length from layout metadata, masking a missing cross-section radius.
    netlist = circuit.get_netlist()
    for instance in netlist["instances"].values():
        instance.pop("info", None)
    simulate, _ = sax.circuit(netlist, models=pdk.models, backend="filipsson_gunnar")
    transmission = simulate(wl=wl)["o1", "o2"]
    radius = bend.ports["o2"].dy - bend.ports["o1"].dy
    assert radius == pytest.approx(250)
    path = gf.path.euler(radius, angle=90, p=0.7, use_eff=True, npoints=100_000)
    length = bend.ports["o1"].dx - lead.ports["o1"].dx + _polyline_length(path.points)
    phase = np.exp(2j * np.pi * neff * length / wl)
    np.testing.assert_allclose(transmission / abs(transmission), phase, atol=1e-6)


@pytest.mark.parametrize(
    "flavour,xs,wl,neff",
    [
        ("si340", "xs_so340", 1.31, 2.821),
        ("si500", "xs_ro500", 1.31, 3.099),
        ("sin300", "xs_no", 1.31, 1.6337),
        ("si_sus", "xs_sus", 3.8, 2.3828),
    ],
)
@pytest.mark.parametrize("settings", [{}, {"radius": 300.0}])
def test_circular_radius_precedence(flavour, xs, wl, neff, settings):
    """An explicit radius, including SiN300's 80 µm default, overrides the profile."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    spec = {"cross_section": xs, "settings": {"radius": 250.0}}
    bend = pdk.cells["bend_circular"](cross_section=spec, **settings)
    (entry,) = dict(schematic_driven_cells(pdk))["bend_circular"].get_metadata().models
    params = {param: bend.settings[key] for key, param in entry["params"].items()}
    actual = pdk.models[entry["name"]](wl=wl, **params)["o1", "o2"]
    radius = bend.ports["o2"].dy - bend.ports["o1"].dy
    length = np.pi * radius / 2
    phase = np.exp(2j * np.pi * neff * length / wl)
    np.testing.assert_allclose(actual / abs(actual), phase, atol=1e-8)


def test_suspended_bend_rejects_unknown_profile():
    """An anonymous profile cannot safely imply the default 40.75 µm radius."""
    pdk = importlib.import_module("cspdk.si_sus").PDK
    with pytest.raises(ValueError, match="xs_unrecognised"):
        pdk.models["bend_circular"](cross_section="xs_unrecognised")
    with pytest.raises(ValueError, match="width"):
        pdk.models["bend_euler"](
            cross_section={"cross_section": "xs_sus", "settings": {"width": 2.0}}
        )


@pytest.mark.parametrize("inputs,outputs", [(1, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("convention", ["input_output", "zero_based", "one_based"])
def test_optical_model_cached_port_names(inputs, outputs, convention):
    """Normalize cached keys while preserving each S-parameter's port assignment."""
    count = inputs + outputs
    if convention == "input_output":
        names = [f"in{i}" for i in range(inputs)] + [
            f"out{i}" for i in reversed(range(outputs))
        ]
    else:
        start = 0 if convention == "zero_based" else 1
        names = [f"o{i}" for i in range(start, start + count)]

    @jax.jit
    def cached_model(wl):
        return {
            (p, q): (i * count + j + 1) * jnp.ones_like(wl)
            for i, p in enumerate(names)
            for j, q in enumerate(names)
        }

    wl = jnp.array([1.54, 1.55])
    cached_model(wl)  # Populate the upstream cache before wrapping it.
    result = jax.jit(_optical_model(cached_model, inputs, outputs))(wl)
    assert {p for pair in result for p in pair} == {
        f"o{i}" for i in range(1, count + 1)
    }
    for i in range(count):
        for j in range(count):
            np.testing.assert_array_equal(
                result[f"o{i + 1}", f"o{j + 1}"], (i * count + j + 1) * np.ones(2)
            )
