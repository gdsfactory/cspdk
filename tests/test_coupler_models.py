"""Check directional and grating couplers from the layout through to the simulator."""

import importlib

import gdsfactory as gf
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
def test_coupler_circuit(flavour, band, centre):
    """Extract the selected waveguide and the custom coupling length."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    circuit = gf.Component()
    cell = pdk.cells[f"coupler_{band}"](length=19)
    ref = circuit << cell
    circuit.add_ports(ref.ports)
    simulate, _ = sax.circuit(
        circuit.get_netlist(), models=pdk.models, backend="filipsson_gunnar"
    )
    value = simulate(wl=centre)["o1", "o4"]
    model = pdk.models["coupler"]
    settings = dict(wl=centre, cross_section=cell.settings.cross_section)
    np.testing.assert_allclose(value, model(length=19, **settings)["o1", "o4"])
    assert np.isfinite(value)
    assert not np.isclose(value, model(**settings)["o1", "o4"])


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
    "flavour,band,shape",
    [
        (flavour, band, shape)
        for flavour in ("si340", "si500", "sin300")
        for band in BAND_CENTRES[flavour]
        for shape in ("rectangular", "elliptical")
        if flavour != "sin300" or shape == "elliptical"
    ],
)
def test_grating_template(flavour, band, shape):
    """Schematic and rounded layout settings identify the same etched teeth."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    name = f"grating_coupler_{shape}"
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
    if shape == "elliptical":
        assert cell.settings.wavelength == wl
        if band in {"so", "ro", "no"}:
            generic = pdk.cells[name](cross_section=params["cross_section"])
            assert generic.cell_index() == cell.cell_index()
    expected = simulate(wl=wl)["o1", "o2"]
    assert np.isfinite(expected)
    for model in {pdk.models[name], pdk.models.get(preset, pdk.models[name])}:
        np.testing.assert_allclose(model(wl=wl, **params)["o1", "o2"], expected)
        for key, value in params.items():
            if key == "cross_section":
                continue
            modified = model(wl=wl, **{**params, key: value + 0.01})
            assert np.isnan(modified["o1", "o2"]), key


@pytest.mark.parametrize("name", ["mmi1x2", "mmi2x2"])
@pytest.mark.parametrize(
    "flavour,band,centre",
    [
        (flavour, band, centre)
        for flavour in ("si340", "sin200", "sin300")
        for band, centre in BAND_CENTRES[flavour].items()
    ],
)
def test_mmi_preset(flavour, band, centre, name):
    """Symbols and aliases use the same band mask and reject changed dimensions."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    preset = f"{name}_{band}"
    cell = pdk.cells[preset]()
    (binding,) = dict(schematic_driven_cells(pdk))[name].get_metadata().models
    settings = {param: cell.settings[key] for key, param in binding["params"].items()}
    assert settings == cell.settings.model_dump()
    model = pdk.models[binding["name"]]
    alias = pdk.models[preset]
    expected = alias()
    actual = model(wl=centre, **settings)
    for pair, value in actual.items():
        assert np.isfinite(value)
        np.testing.assert_allclose(value, expected[pair])

    settings["width"] = cell.ports["o1"].dwidth
    for key in settings.keys() - {"cross_section"}:
        nominal = settings[key]
        sweep = jnp.array([nominal, nominal + 0.1])
        response = model(wl=centre, **{**settings, key: sweep})
        for pair, values in response.items():
            np.testing.assert_allclose(values[0], expected[pair])
            assert np.isnan(values[1])
        assert all(np.isnan(t) for t in alias(**{key: sweep[1]}).values())


@pytest.mark.parametrize(
    "flavour, name, losses",
    [
        ("sin200", "mmi1x2_n780", (3.35, 3.08)),
        ("sin200", "mmi1x2_n520", (3.03, 3.19)),
        ("sin300", "mmi1x2_nc", (3.4016, 3.4016)),
        ("sin300", "mmi1x2_no", (3.2388, 3.2388)),
        ("sin300", "mmi2x2_no", (3.194, 3.6328)),
    ],
)
def test_nitride_mmi_cutbacks(flavour, name, losses):
    """The cutback slopes already include the power split, upper output first."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    cell = pdk.cells[name]()
    outputs = sorted((p for p in cell.ports if p.orientation == 0), key=lambda p: -p.dy)
    model = pdk.models[name]
    measured = model()
    ideal = model(loss_dB=0.0)
    for port, loss in zip(outputs, losses, strict=True):
        pair = "o1", port.name
        assert -20 * np.log10(abs(measured[pair])) == pytest.approx(loss)
        assert abs(ideal[pair]) ** 2 == pytest.approx(0.5)
