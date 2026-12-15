"""Contract every SAX model must meet so SAX and circulax (GDSFactory+) can use it.

For every SAX model of every flavour:

* it evaluates with no arguments (SAX fills every parameter from its defaults);
* it accepts an array of wavelengths and works under ``jax.jit``;
* a real circulax DC sweep runs through it: circulax bakes the model's defaults into
  a component, traces every numeric parameter, and ``circuit.dc(wl=...)`` broadcasts
  ``wl`` with ``jnp.full_like`` (this is the path GDSFactory+ uses for its sweeps);
* only parameters that are never broadcast default to ``None``;
* band aliases (``straight_so``, ``mmi1x2_n638``, ...) default ``wl`` to their band.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sax
from circulax import attach_testbench, compile_circuit
from circulax.components.electronic import Resistor
from circulax.components.photonic import OpticalSource
from circulax.s_transforms import sax_component

from cspdk.model_sources import model_sources

FLAVOURS = [
    "si220",
    "si340",
    "si500",
    "sin200",
    "sin300",
    "si_sus",
    "ge_on_si",
    "si220_ebeam_event",
    "si220_student",
]

# None means "take it from the cross-section or band" (bend radius, band loss and
# grating bandwidth, or a path length derived from the geometry); a single concrete
# value would be wrong for the other cross-sections, and none of these is broadcast.
NONE_DEFAULTS_ALLOWED = {"radius", "length", "loss", "bandwidth"}
# sax.models.mmi2x2 itself defaults these to None (derived from loss_dB).
NONE_DEFAULTS_ALLOWED |= {"loss_dB_cross", "loss_dB_thru"}
# si220 couplers derive their geometry from the cross-section, and si220 MMIs use the
# foundry-measured loss of their band and type unless given ``loss_dB``.
NONE_DEFAULTS_ALLOWED_SI220 = {
    "radius",
    "length",
    "offset",
    "bend_radius",
    "loss_dB",
}

# These parameters are resolved by the selected band or drawn geometry, before
# any numeric broadcasting. The entries also cover each family's band aliases.
_SOI_GRATING = {"period", "fill_factor", "grating_offset", "wavelength", "wl0"}
_MMI_GEOMETRY = {
    "width",
    "length_mmi",
    "gap_mmi",
    "width_mmi",
    "length_taper",
    "width_taper",
}
_BAND_DEFAULTS = {
    ("si340", "taper_rib_to_strip"): {"width_rib", "width_strip", "width_slab"},
    ("si220", "taper_mm2sm"): {"width"},
    ("si220", "taper_rib_to_strip"): {"width"},
    ("si340", "grating_coupler_elliptical"): {
        "wavelength",
        "wl0",
        "trenches_extra_angle",
    },
    ("si500", "grating_coupler_elliptical"): {"wavelength", "wl0"},
    ("sin300", "grating_coupler_elliptical"): {
        "wavelength",
        "wl0",
        "grating_line_width",
    },
    ("si340", "mmi1x2"): _MMI_GEOMETRY | {"wl0"},
    ("si340", "mmi2x2"): _MMI_GEOMETRY | {"wl0"},
    ("sin200", "taper"): {"width1", "width2"},
    ("sin200", "mmi1x2"): _MMI_GEOMETRY | {"loss_dB"},
    ("sin200", "mmi2x2"): _MMI_GEOMETRY,
    ("sin300", "mmi1x2"): _MMI_GEOMETRY | {"wl0", "loss_dB"},
    ("sin300", "mmi2x2"): _MMI_GEOMETRY | {"wl0", "loss_dB"},
    ("ge_on_si", "taper"): {"width2"},
    ("si_sus", "taper"): {"width2"},
    ("si220_ebeam_event", "coupler_ring"): {"length_extension"},
    ("si340", "coupler"): {"dx"},
    ("si220", "mmi1x2"): {"width", "length_mmi", "gap_mmi", "length_straight"},
    ("si220", "mmi2x2"): {"width", "length_mmi", "gap_mmi", "length_straight"},
    ("si220", "coupler_ring"): {"p"},
    ("si220", "coupler"): {"width"},
    ("si220", "directional_coupler"): {"width"},
    ("si220", "grating_coupler_rectangular"): {
        "period",
        "n_periods",
        "grating_offset",
        "length_straight",
        "slab_taper_start",
    },
    ("si340", "grating_coupler_rectangular"): _SOI_GRATING,
    ("si500", "grating_coupler_rectangular"): _SOI_GRATING,
    ("si500", "mmi1x2"): {"loss_dB", "width", "wl0"},
    ("si500", "mmi2x2"): {"loss_dB", "width", "wl0"},
    ("sin200", "grating_coupler_rectangular"): {
        "period",
        "fill_factor",
        "width_slab",
        "width_grating",
        "length_start",
        "length_end",
        "wavelength",
        "fiber_angle",
    },
    ("sin200", "grating_coupler_elliptical"): {
        "wavelength",
        "grating_line_width",
        "neff",
        "fiber_angle",
    },
    ("sin300", "grating_coupler_rectangular"): {
        "fiber_angle",
        "wl0",
        "period",
        "length_grating",
        "wavelength",
    },
}

# Band-alias suffix -> band centre wavelength (um). si220 has its own band checks
# (tests/test_si220_unified.py); si_sus, ge_on_si and si220_ebeam_event have a
# single band, no aliases.
BAND_CENTRES = {
    "si340": {"sc": 1.55, "so": 1.31, "rc": 1.55},
    "si500": {"rc": 1.55, "ro": 1.31},
    "sin200": {"n780": 0.78, "n638": 0.638, "n520": 0.52},
    "sin300": {"nc": 1.55, "no": 1.31},
}


def _flavour_models():
    for flavour in FLAVOURS:
        pdk = importlib.import_module(f"cspdk.{flavour}").PDK
        for name, model in sorted(pdk.models.items()):
            if isinstance(model, type):  # circulax-native (active) models
                continue
            yield flavour, name, model


SAX_MODELS = [
    pytest.param(model, id=f"{flavour}-{name}")
    for flavour, name, model in _flavour_models()
]


def _band_aliases():
    for flavour, name, model in _flavour_models():
        centres = BAND_CENTRES.get(flavour, {})
        band = name.rsplit("_", 1)[-1]
        if band in centres:
            yield pytest.param(model, centres[band], id=f"{flavour}-{name}")


def _wl0(model) -> float:
    return inspect.signature(model).parameters["wl"].default


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_model_sources(flavour: str) -> None:
    """Each public model must have an evidence row, possibly shared with its band aliases."""
    module = importlib.import_module(f"cspdk.{flavour}")
    sources = model_sources(flavour)
    assert sources.keys() == module.PDK.models.keys()
    for name, source in sources.items():
        assert source.basis and source.notes, name
        if source.intervals_nm:
            centre = 1000 * _wl0(module.PDK.models[name])
            assert source.sweep_nm(centre) is not None, name
            assert all(0 < low < high for low, high in source.intervals_nm)


def test_source_rejects_foreign_band(monkeypatch):
    """A visible-band suffix cannot borrow evidence from a Si340 model."""
    models = importlib.import_module("cspdk.si340").PDK.models
    monkeypatch.setitem(models, "straight_n520", models["straight"])
    with pytest.raises(ValueError, match=r"si340\.straight_n520"):
        model_sources("si340")


def test_source_bands():
    """Separate measured bands and distinguish single-point data from a sweep."""
    models = model_sources("sin300")
    assert models["grating_coupler_rectangular_no"].sweep_nm(1310) == (1260, 1335)
    assert models["grating_coupler_rectangular_nc"].sweep_nm(1550) == (1530, 1600)
    assert models["grating_coupler_rectangular"].sweep_nm(1400) is None
    assert models["grating_coupler_elliptical"].basis == "Placeholder"
    ge = model_sources("ge_on_si")
    assert ge["coupler"].sweep_nm(3800) == (3680, 3920)
    assert ge["edge_coupler"].sweep_nm(3800) is None


@pytest.mark.parametrize(
    ("flavour", "name", "model"),
    [
        pytest.param(f, n, m, id=f"{f}-{n}")
        for f, n, m in _flavour_models()
        if f in BAND_CENTRES
    ],
)
@pytest.mark.parametrize("sweep", [False, True], ids=["scalar", "sweep"])
def test_band_model_ports_and_shape(flavour, name, model, sweep):
    """Band-specific models keep port names and wavelength shape under JIT."""
    span = model_sources(flavour)[name].sweep_nm(1000 * _wl0(model))
    if span:
        wl = np.linspace(*span, 7) / 1000 if sweep else _wl0(model)
    elif flavour == "sin200":
        wl = np.linspace(0.5, 0.8, 7) if sweep else 0.638
    else:
        wl = np.linspace(1.28, 1.58, 7) if sweep else 1.55
    result = jax.jit(model)(wl=wl)
    prefix = "e" if name == "wire_corner" else "o"
    assert result
    for ports, value in result.items():
        assert isinstance(ports, tuple) and len(ports) == 2
        assert all(port.startswith(prefix) for port in ports)
        assert np.shape(value) == np.shape(wl)
        assert np.isfinite(value).all()


@pytest.mark.parametrize("model", SAX_MODELS)
def test_model_evaluates_with_defaults(model) -> None:
    """Every parameter has a usable default."""
    assert sax.get_ports(model())


@pytest.mark.parametrize("model", SAX_MODELS)
def test_model_takes_wavelength_arrays_under_jit(model) -> None:
    """A wavelength array gives one value per wavelength, also when jitted."""
    wl0 = _wl0(model)
    wl = jnp.array([wl0 - 0.01, wl0, wl0 + 0.01])
    result = jax.jit(lambda wl: model(wl=wl))(wl)
    for value in result.values():
        assert jnp.shape(value) in ((), (3,))


@pytest.mark.parametrize("model", SAX_MODELS)
def test_model_runs_in_a_circulax_dc_sweep(model) -> None:
    """Drive the first port, load the rest, and sweep wl like GDSFactory+ does."""
    first, *rest = sorted(sax.get_ports(model()))
    device = {
        "instances": {"dut": {"component": "dut"}},
        "ports": {port: f"dut,{port}" for port in (first, *rest)},
    }
    netlist = attach_testbench(
        device,
        sources={first: {"component": "source"}},
        loads={port: {"component": "load", "settings": {"R": 1.0}} for port in rest},
    )
    circuit = compile_circuit(
        netlist, {"dut": model, "source": OpticalSource, "load": Resistor}
    )
    wl0 = _wl0(model)
    solution = circuit.dc(wl=jnp.array([wl0 - 0.01, wl0, wl0 + 0.01]))
    assert bool(jnp.all(jnp.isfinite(solution)))


@pytest.mark.parametrize(
    "flavour,name,model",
    [
        pytest.param(flavour, name, model, id=f"{flavour}-{name}")
        for flavour, name, model in _flavour_models()
    ],
)
def test_model_defaults_work_in_circulax(flavour, name, model) -> None:
    """The model wraps as a circulax component; only unbroadcast params are None."""
    component = sax_component(model)
    defaults = {f.name: f.default for f in dataclasses.fields(component)}
    if "wl" in defaults:
        jnp.full_like(defaults["wl"], 1.31)
    allowed = (
        NONE_DEFAULTS_ALLOWED_SI220 if flavour == "si220" else NONE_DEFAULTS_ALLOWED
    )
    if name.startswith(("straight", "bend_")):
        allowed = allowed | {"width"}
    for (platform, family), parameters in _BAND_DEFAULTS.items():
        if flavour == platform and (name == family or name.startswith(f"{family}_")):
            allowed = allowed | parameters
            break
    none_defaults = {k for k, v in defaults.items() if v is None}
    assert none_defaults <= allowed, none_defaults


@pytest.mark.parametrize(("model", "centre"), _band_aliases())
def test_band_alias_defaults_to_band_centre(model, centre) -> None:
    """A band alias evaluated with its defaults runs at its band's centre."""
    assert _wl0(model) == pytest.approx(centre)
