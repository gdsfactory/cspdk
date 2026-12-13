"""Si220 models: JIT and gradients, rib defaults, transition lengths, heater physics."""

from __future__ import annotations

import subprocess
import sys

import gdsfactory as gf
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sax

import cspdk.si220 as si220

MODELS = si220.PDK.models


def test_cached_sax_port_names() -> None:
    """Warm SAX before importing Si220 so its cached ports use in/out names."""
    script = """
import numpy as np
import sax
import sax.models as sm

sax.set_port_naming_strategy("inout")
wl = np.array([1.55])
sm.grating_coupler(wl=wl, wl0=1.565, loss=6.0, bandwidth=0.0607)
sm.straight(wl=wl, wl0=1.55, neff=2.38, ng=4.3, length=10.0, loss_dB_cm=3.0)
sm.mmi1x2(wl=wl, wl0=1.55, fwhm=0.2, loss_dB=0.3)
sm.mmi2x2(wl=wl, wl0=1.55, fwhm=0.2, loss_dB=0.0)

from cspdk.si220 import PDK

assert sax.get_port_naming_strategy() == "inout"
for strategy in ("inout", "optical"):
    sax.set_port_naming_strategy(strategy)
    for band in ("strip_cband", "strip_oband"):
        for name in ("grating_coupler_rectangular", "straight", "mmi1x2"):
            s = PDK.models[name](wl=wl, cross_section=band)
            assert ("o1", "o2") in s, (name, band, s.keys())
    mmi = PDK.models["mmi2x2"](wl=wl)
    bar, cross = mmi["o1", "o4"], mmi["o1", "o3"]
    loss = -20 * np.log10(np.abs([bar[0], cross[0]]))
    np.testing.assert_allclose(loss, [3.3673, 3.3073], atol=1e-5)
    assert sax.get_port_naming_strategy() == strategy
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


@pytest.mark.parametrize("name", ["coupler", "coupler_ring"])
def test_coupler_models_jit_and_differentiate(name: str) -> None:
    """Couplers have no nested circuit, so they JIT over wl and differentiate in gap."""
    jitted = jax.jit(lambda wl: MODELS[name](wl=wl)["o1", "o3"])
    assert np.isfinite(complex(jitted(1.55)))

    grad = jax.grad(
        lambda gap: jnp.abs(MODELS[name](wl=1.55, gap=gap)["o1", "o3"]) ** 2
    )
    assert np.isfinite(float(grad(0.27)))


def _through(model, **settings) -> complex:
    return complex(np.asarray(model(**settings)["o1", "o2"]).ravel()[0])


def test_rib_models_default_to_rib() -> None:
    """``coupler_rib`` with no cross-section is the rib coupler, not the strip one."""
    default = MODELS["coupler_rib"](wl=1.55)["o1", "o3"]
    rib = MODELS["coupler"](wl=1.55, cross_section="rib_cband")["o1", "o3"]
    assert np.allclose(default, rib)


@pytest.mark.parametrize("name", ["bend_euler_rib", "taper_rib"])
def test_rib_models_stay_rib_for_any_cross_section(name: str) -> None:
    """A model named *_rib keeps rib geometry even if handed a strip cross-section."""
    strip = _through(MODELS[name], wl=1.31, cross_section="strip_oband")
    rib = _through(MODELS[name], wl=1.31, cross_section="rib_oband")
    assert np.isclose(strip, rib)


def _two_in_series(cell: str, **settings) -> gf.Component:
    c = gf.Component()
    first = c << gf.get_component(cell, **settings)
    second = c << gf.get_component(cell, **settings)
    second.connect("o1", first.ports["o2"])
    c.add_port("o1", port=first.ports["o1"])
    c.add_port("o2", port=second.ports["o2"])
    return c


@pytest.mark.parametrize(
    ("cell", "cross_section", "wl"),
    [
        ("trans_rib10", "strip_cband", 1.55),
        ("trans_rib50", "strip_cband", 1.55),
        ("trans_rib50", "strip_oband", 1.31),
    ],
)
def test_trans_rib_keeps_its_length_in_a_circuit(
    cell: str, cross_section: str, wl: float
) -> None:
    """Two fixed-length transitions in series act as one taper of twice the length."""
    si220.PDK.activate()
    circuit, _ = sax.circuit(
        _two_in_series(cell, cross_section=cross_section).get_netlist(), MODELS
    )
    result = jax.block_until_ready(circuit(wl=jnp.array([wl])))
    length = 2 * float(cell.removeprefix("trans_rib"))
    expected = MODELS["taper_strip_to_ridge"](
        wl=jnp.array([wl]), length=length, cross_section=cross_section
    )
    assert np.allclose(result["o1", "o2"], expected["o1", "o2"])


@pytest.mark.parametrize(
    "section,wl,rib,strip",
    [
        ("rib_cband", 1.55, (2.54, 3.87), (2.38, 4.30)),
        ("rib_oband", 1.31, (2.72, 3.98), (2.56, 4.34)),
    ],
)
def test_rib_to_strip_lead_phase(section, wl, rib, strip):
    """Check phase and group delay against the drawn slab and the two mode solves."""
    si220.PDK.activate()
    settings = dict(length_rib=2, length_strip=17, cross_section=section)
    cell = si220.cells.taper_rib_to_strip(**settings)
    slab = cell.get_region("SLAB").bbox().width() * cell.kcl.dbu
    lead = cell.ports["o2"].dx - slab
    delta = 1e-6
    wls = jnp.array([wl - delta, wl, wl + delta])
    lo, mid, hi = MODELS["taper_rib_to_strip"](wl=wls, **settings)["o1", "o2"]
    expected = np.exp(2j * np.pi * (rib[0] * slab + strip[0] * lead) / wl)
    np.testing.assert_allclose(mid / abs(mid), expected)
    group_path = -np.angle(hi / lo) * wl**2 / (4 * np.pi * delta)
    assert group_path == pytest.approx(rib[1] * slab + strip[1] * lead)


@pytest.mark.parametrize("name", ["straight_heater_metal", "straight_heater_meander"])
@pytest.mark.parametrize(
    ("cross_section", "wl"), [("strip_cband", 1.55), ("strip_oband", 1.31)]
)
def test_unpowered_heater_is_the_band_strip_waveguide(
    name: str, cross_section: str, wl: float
) -> None:
    """With no voltage, a heater propagates like the band's dispersive strip waveguide."""
    wls = jnp.linspace(wl - 0.02, wl + 0.02, 5)
    si220.PDK.activate()
    length = si220.PDK.cells[name]().settings.length
    heater = MODELS[name](wl=wls, cross_section=cross_section)
    straight = MODELS["straight"](wl=wls, length=length, cross_section=cross_section)
    assert np.allclose(heater["o1", "o2"], straight["o1", "o2"])


@pytest.mark.parametrize(
    ("voltage", "phase"), [(1.0, np.pi), (1 / np.sqrt(2), np.pi / 2), (-1.0, np.pi)]
)
def test_heater_phase_scales_with_power(voltage: float, phase: float) -> None:
    """Heater phase grows with dissipated power (V squared), positive like extra length."""
    off = _through(MODELS["straight_heater_metal"], wl=1.55, voltage=0.0, vpi=1.0)
    on = _through(MODELS["straight_heater_metal"], wl=1.55, voltage=voltage, vpi=1.0)
    assert np.isclose(np.angle(on / off) % (2 * np.pi), phase)
