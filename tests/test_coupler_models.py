"""Check directional and grating couplers from the layout through to the simulator."""

import importlib

import gdsfactory as gf
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sax
from _schematic_checks import schematic_driven_cells
from test_model_contract import BAND_CENTRES


@pytest.mark.parametrize(
    "flavour,band,centre",
    [
        (flavour, band, centre)
        for flavour, bands in BAND_CENTRES.items()
        for band, centre in bands.items()
    ],
)
def test_coupler_estimate(flavour, band, centre):
    """The nominal splitter is a placeholder, never a gap or length sweep."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    name = f"coupler_{band}"
    cell = pdk.cells[name]()
    symbol = dict(schematic_driven_cells(pdk))["coupler"].get_schematic()
    binding = symbol.info["models"][0]
    settings = {param: cell.settings[key] for key, param in binding["params"].items()}
    assert settings["cross_section"] == cell.settings.cross_section
    model = pdk.models[binding["name"]]
    # The Si500 O-band estimate is available only through the dispatcher.
    alias = pdk.models.get(name)
    nominal = model(wl=centre, **settings)
    # The directional coupler remains an estimate even where the MMI has data.
    splitter = pdk.models["mmi2x2"](
        wl=centre, cross_section=cell.settings.cross_section, loss_dB=0.3
    )
    for pair, value in nominal.items():
        np.testing.assert_allclose(value, splitter[pair])
        assert np.isfinite(value)
    if alias is not None:
        for pair, value in alias().items():
            np.testing.assert_allclose(value, nominal[pair])

    simulate = jax.jit(model, static_argnames="cross_section")
    for key in ("gap", "length"):
        sweep = jnp.array([settings[key], settings[key] * 1.1])
        result = simulate(wl=centre, **{**settings, key: sweep})
        for pair, values in result.items():
            np.testing.assert_allclose(values[0], nominal[pair], rtol=1e-6)
            assert np.isnan(values[1])
        if alias is not None:
            assert all(np.isnan(t) for t in alias(**{key: sweep[1]}).values())


@pytest.mark.parametrize("flavour", BAND_CENTRES)
def test_coupler_circuit(flavour):
    """The extracted circuit must not silently discard a custom coupling length."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    circuit = gf.Component()
    ref = circuit << pdk.cells["coupler"](length=19)
    circuit.add_ports(ref.ports)
    simulate, _ = sax.circuit(
        circuit.get_netlist(), models=pdk.models, backend="filipsson_gunnar"
    )
    assert np.isnan(simulate()["o1", "o4"])


@pytest.mark.parametrize("flavour", ["si220", "si220_ebeam_event"])
def test_coupler_symbol_settings(flavour):
    """Pass the coupling region and any bend settings through the symbol."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    cell = pdk.cells["coupler"](length=18.0)
    symbol = dict(schematic_driven_cells(pdk))["coupler"].get_schematic()
    binding = symbol.info["models"][0]
    settings = {param: cell.settings[key] for key, param in binding["params"].items()}
    assert settings == cell.settings.model_dump()
    result = pdk.models[binding["name"]](**settings)
    assert all(np.isfinite(t) for t in result.values())


@pytest.mark.parametrize(
    "flavour,xs,wl",
    [
        ("si220", "strip_cband", 1.55),
        ("si220", "strip_oband", 1.31),
        ("si220_ebeam_event", "rib", 1.55),
    ],
)
def test_ring_bus_extensions(flavour, xs, wl):
    """Moving either bus port contributes precisely its extra propagation."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    (binding,) = dict(schematic_driven_cells(pdk))["coupler_ring"].get_metadata().models
    model = pdk.models[binding["name"]]

    def response(**kwargs):
        cell = pdk.cells["coupler_ring"](cross_section=xs, **kwargs)
        params = {param: cell.settings[key] for key, param in binding["params"].items()}
        span = cell.ports["o4"].dx - cell.ports["o1"].dx
        return span, model(wl=wl, **params)

    span, nominal = response()
    default = model(wl=wl, cross_section=xs)
    longer_span, longer = response(length_extension=45.0)
    extra = pdk.models["straight"](
        wl=wl, length=(longer_span - span) / 2, cross_section=xs
    )["o1", "o2"]
    for pair, value in nominal.items():
        np.testing.assert_allclose(value, default[pair])
        count = len({"o1", "o4"}.intersection(pair))
        np.testing.assert_allclose(longer[pair], value * extra**count)


@pytest.mark.parametrize(
    "flavour,band",
    [
        ("si340", "sc"),
        ("si340", "so"),
        ("si340", "rc"),
        ("si500", "rc"),
        ("si500", "ro"),
    ],
)
def test_soi_grating_template(flavour, band):
    """Schematic and rounded layout settings identify the same etched teeth."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    name = "grating_coupler_rectangular"
    preset = f"{name}_{band}"
    cell = pdk.cells[preset]()
    (entry,) = dict(schematic_driven_cells(pdk))[name].get_metadata().models
    params = {param: cell.settings[key] for key, param in entry["params"].items()}
    assert params == cell.settings.model_dump()

    circuit = gf.Component()
    grating = circuit << cell
    circuit.add_ports(grating.ports)
    simulate, _ = sax.circuit(
        circuit.get_netlist(), models=pdk.models, backend="filipsson_gunnar"
    )
    wl = BAND_CENTRES[flavour][band]
    expected = simulate(wl=wl)["o1", "o2"]
    assert np.isfinite(expected)
    for model in {pdk.models[name], pdk.models.get(preset, pdk.models[name])}:
        np.testing.assert_allclose(model(wl=wl, **params)["o1", "o2"], expected)
        for key, value in params.items():
            if key == "cross_section":
                continue
            modified = model(wl=wl, **{**params, key: value + 0.01})
            assert np.isnan(modified["o1", "o2"]), key
