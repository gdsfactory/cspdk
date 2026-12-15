"""Parametric si220 graphene devices: Run 50 defaults, parameters and rule checks.

tests/test_si220_run50_fixed.py checks the default cells against the template
geometry (XOR on every layer). This module checks
that the defaults keep the ports of the former imported cells, and that the
parameters change the geometry and ports as documented.
"""

from __future__ import annotations

from functools import partial

import gdsfactory as gf
import klayout.db as kdb
import pytest
from _run50 import template_region

from cspdk.si220 import PDK, cells

GRAPHENE1 = (161, 2)
GRAPHENE2 = (162, 2)
CONTACT1 = (163, 2)
CONTACT2 = (164, 2)
PAD1 = (165, 2)
PAD2 = (166, 2)
EXCLUSION = (169, 1)

# Template cell: the parametric cell reproducing it with default arguments.
PARAMETRIC = {
    f"SOI220_cband_TE_strip_SLG_{device}{suffix}": getattr(
        cells, f"graphene_{device.lower()}{suffix.lower()}"
    )
    for device in (
        "Bolometer",
        "Bolometer_metallic",
        "Bolometer_no_gate",
        "EAM",
        "PTE",
        "PTE_metallic",
    )
    for suffix in ("", "_with_GC")
}

_GATED_PADS = {
    "e1": ((-65, 0), 180, 90, "GRAPHENE_PAD1"),
    "e2": ((65, 100), 0, 90, "GRAPHENE_PAD2"),
    "e3": ((65, 0), 0, 90, "GRAPHENE_PAD1"),
}
_BOLOMETER_PADS = {
    "e1": ((-65, 0), 180, 90, "GRAPHENE_PAD1"),
    "e2": ((65, 0), 0, 90, "GRAPHENE_PAD1"),
}
_EAM_PADS = {
    "e1": ((-65, 0), 180, 90, "GRAPHENE_PAD1"),
    "e2": ((65, 0), 0, 90, "GRAPHENE_PAD2"),
}
_PTE_PADS = {
    "e1": ((-65, 0), 180, 60, "GRAPHENE_PAD1"),
    "e2": ((-65, 70), 180, 60, "GRAPHENE_PAD2"),
    "e3": ((65, 70), 0, 60, "GRAPHENE_PAD2"),
    "e4": ((65, 0), 0, 60, "GRAPHENE_PAD1"),
}


def _waveguide_ports(y: float) -> dict:
    return {
        "o1": ((0, y), 90, 0.45, "WG"),
        "o2": ((0, -y), 270, 0.45, "WG"),
    }


def _fiber_ports(y: float) -> dict:
    return {
        "o1": ((0, y), 90, 10, "GRA"),
        "o2": ((0, -y), 270, 10, "GRA"),
    }


# The ports of the former imported cells: centre, orientation, width and layer.
EXPECTED_PORTS = {
    "SOI220_cband_TE_strip_SLG_Bolometer": {**_waveguide_ports(150), **_GATED_PADS},
    "SOI220_cband_TE_strip_SLG_Bolometer_with_GC": {
        **_fiber_ports(574.085),
        "o1": ((0, 584.085), 90, 10, "GRA"),
        **_GATED_PADS,
    },
    "SOI220_cband_TE_strip_SLG_Bolometer_metallic": {
        **_waveguide_ports(150),
        **_GATED_PADS,
    },
    "SOI220_cband_TE_strip_SLG_Bolometer_metallic_with_GC": {
        **_fiber_ports(574.085),
        **_GATED_PADS,
    },
    "SOI220_cband_TE_strip_SLG_PTE": {**_waveguide_ports(110), **_PTE_PADS},
    "SOI220_cband_TE_strip_SLG_PTE_with_GC": {**_fiber_ports(534.085), **_PTE_PADS},
    "SOI220_cband_TE_strip_SLG_Bolometer_no_gate": {
        **_waveguide_ports(150),
        **_BOLOMETER_PADS,
    },
    "SOI220_cband_TE_strip_SLG_Bolometer_no_gate_with_GC": {
        **_fiber_ports(574.085),
        **_BOLOMETER_PADS,
    },
    "SOI220_cband_TE_strip_SLG_EAM": {**_waveguide_ports(100), **_EAM_PADS},
    "SOI220_cband_TE_strip_SLG_EAM_with_GC": {**_fiber_ports(524.085), **_EAM_PADS},
    "SOI220_cband_TE_strip_SLG_PTE_metallic": {**_waveguide_ports(110), **_PTE_PADS},
    "SOI220_cband_TE_strip_SLG_PTE_metallic_with_GC": {
        **_fiber_ports(534.085),
        **_PTE_PADS,
    },
}
PORT_TYPES = {"WG": "optical", "GRA": "vertical_te"}


@pytest.fixture(autouse=True)
def activate_pdk() -> None:
    """Use si220 for every layout built in this module."""
    PDK.activate()


def _region(component: gf.Component, layer: tuple[int, int]) -> kdb.Region:
    return component.get_region(layer).merged()


def _bbox(component: gf.Component, layer: tuple[int, int]) -> kdb.DBox:
    return _region(component, layer).bbox().to_dtype(0.001)


def _channels(component: gf.Component, layer: tuple[int, int]) -> kdb.Region:
    """The graphene channels: the holes cut out of the field drawn on ``layer``."""
    region = _region(component, layer)
    return kdb.Region(region.bbox()) - region


def _ports(component: gf.Component) -> dict:
    return {
        port.name: (
            tuple(port.center),
            port.orientation,
            port.width,
            port.layer_info.name,
            port.port_type,
        )
        for port in component.ports
    }


################
# Defaults
################


@pytest.mark.parametrize("name", sorted(PARAMETRIC))
def test_default_is_the_template_cell(name: str) -> None:
    """With default arguments the XOR with the template cell is empty per layer."""
    component = PARAMETRIC[name]()
    layers = [(3, 0), (6, 0), GRAPHENE1, GRAPHENE2, CONTACT1, CONTACT2, PAD1, PAD2]
    for layer in [*layers, EXCLUSION]:
        assert (_region(component, layer) ^ template_region(name, layer)).is_empty(), (
            name,
            layer,
        )


@pytest.mark.parametrize("name", sorted(PARAMETRIC))
def test_default_ports_are_unchanged(name: str) -> None:
    """The default cells keep the ports of the former imported cells exactly."""
    component = PARAMETRIC[name]()
    expected = {
        port: (center, orientation, width, layer, PORT_TYPES.get(layer, "electrical"))
        for port, (center, orientation, width, layer) in EXPECTED_PORTS[name].items()
    }
    assert _ports(component) == expected
    assert component.info.model_dump() == {}


################
# Parameters
################


@pytest.mark.parametrize(
    "factory", [cells.graphene_bolometer, cells.graphene_bolometer_metallic]
)
def test_gated_bolometer(factory) -> None:
    """The gate reaches its pad when the channel and pad pitch both change."""
    c = factory(
        length=340,
        graphene_length=90,
        gate_width=1.2,
        pad_height=100,
        pad_width=72,
        pad_gap=20,
        gate_pad_gap=15,
    )
    assert c.ports["e2"].center == (82, 115)
    assert c.ports["e3"].center == (82, 0)
    assert c.ports["o1"].center == (0, 170)
    lead = _region(c, CONTACT2)
    assert lead.count() == 1
    assert (lead & _region(c, PAD2)).count() == 1
    channel = kdb.Region(kdb.Box(-600, -45000, 600, 45000))
    if factory is cells.graphene_bolometer_metallic:
        assert (_channels(c, GRAPHENE2) ^ channel).is_empty()
        assert (lead & channel).bbox().height() == 2000
    else:
        assert _channels(c, GRAPHENE2).is_empty()
        assert (channel - lead).is_empty()


def test_split_gate_reaches_both_pads() -> None:
    """Each mirrored gate overlaps its graphene strip by 200 nm."""
    c = cells.graphene_pte(
        graphene_length=54,
        gate_width=0.5,
        gate_gap=0.6,
        contact_gap=2,
        pad_height=70,
        pad_gap=16,
        gate_pad_gap=14,
    )
    assert c.ports["e2"].center == (-68, 84)
    assert c.ports["e3"].center == (68, 84)
    leads = _region(c, CONTACT2)
    assert leads.count() == 2
    assert (leads ^ leads.transformed(kdb.Trans.M90)).is_empty()
    overlaps = leads & _channels(c, GRAPHENE2)
    assert sorted(p.bbox().height() for p in overlaps.each()) == [200, 200]
    assert (leads & _region(c, PAD2)).count() == 2


def test_bolometer_no_gate_parameters() -> None:
    """Channel, waveguide and pad parameters move the shapes and the ports."""
    c = cells.graphene_bolometer_no_gate(
        length=400, graphene_length=120, graphene_width=8, pad_height=100, pad_gap=20
    )
    assert _channels(c, GRAPHENE1).bbox().to_dtype(0.001) == kdb.DBox(-4, -60, 4, 60)
    assert _bbox(c, (3, 0)) == kdb.DBox(-0.225, -200, 0.225, 200)
    assert c.ports["o1"].center == (0, 200)
    assert c.ports["o2"].center == (0, -200)
    # The contacts run from the channel to 2 um onto the pads.
    assert _bbox(c, CONTACT1) == kdb.DBox(-12, -60, 12, 60)
    assert _bbox(c, PAD1) == kdb.DBox(-70, -50, 70, 50)
    assert c.ports["e1"].center == (-70, 0)
    assert c.ports["e1"].width == 100
    assert c.ports["e2"].center == (70, 0)
    # The exclusion zone follows the field and the 2nd-graphene etch.
    assert _bbox(c, EXCLUSION) == kdb.DBox(-155, -205, 155, 215)


def test_eam_overlap_width() -> None:
    """The two graphene channels overlap by ``overlap_width`` on the waveguide."""
    c = cells.graphene_eam(overlap_width=1.0, graphene_length=60)
    overlap = _channels(c, GRAPHENE1) & _channels(c, GRAPHENE2)
    assert overlap.bbox().to_dtype(0.001) == kdb.DBox(-0.5, -30, 0.5, 30)
    assert _channels(c, GRAPHENE1).bbox().to_dtype(0.001).left == -2.75
    assert _channels(c, GRAPHENE2).bbox().to_dtype(0.001).right == 2.75


def test_pte_metallic_gates_and_pads() -> None:
    """The split gates follow gate_gap/gate_width; the gate pads follow pad_height."""
    c = cells.graphene_pte_metallic(
        contact_gap=2.5, gate_gap=0.8, gate_width=0.5, pad_height=50
    )
    gates = _channels(c, GRAPHENE2)
    assert gates.count() == 2
    assert gates.bbox().to_dtype(0.001) == kdb.DBox(-0.9, -25, 0.9, 25)
    assert (gates & kdb.Region(kdb.Box(-399, -25000, 399, 25000))).is_empty()
    # The gate strips (164/2) lie on the 2nd-graphene strips along the channel.
    strips = _region(c, CONTACT2) & kdb.Region(kdb.Box(-5000, -25000, 5000, 25000))
    assert (strips ^ gates).is_empty()
    # S/G pads 50 um high, gate pads 10 um above them.
    assert c.ports["e1"].center == (-65, 0)
    assert c.ports["e2"].center == (-65, 60)
    assert c.ports["e3"].center == (65, 60)
    assert all(c.ports[name].width == 50 for name in ("e1", "e2", "e3", "e4"))
    # Each gate lead ends inside its gate pad.
    pads = _region(c, PAD2)
    leads = _region(c, CONTACT2)
    assert (leads & pads).count() == 2


@pytest.mark.parametrize(
    ("factory", "device", "y_port"),
    [
        (cells.graphene_bolometer_with_gc, "graphene_bolometer", 150),
        (cells.graphene_bolometer_metallic_with_gc, "graphene_bolometer_metallic", 150),
        (cells.graphene_pte_with_gc, "graphene_pte", 110),
        (cells.graphene_bolometer_no_gate_with_gc, "graphene_bolometer_no_gate", 150),
        (cells.graphene_eam_with_gc, "graphene_eam", 100),
        (cells.graphene_pte_metallic_with_gc, "graphene_pte_metallic", 110),
    ],
)
def test_with_gc_follows_the_device(factory, device: str, y_port: float) -> None:
    """The gratings move with ``extension`` and the device's waveguide ends."""
    default = factory()
    longer = factory(extension=100)
    assert longer.ports["o1"].center[1] == pytest.approx(
        default.ports["o1"].center[1] + 45
    )
    assert longer.ports["o2"].center[1] == pytest.approx(
        default.ports["o2"].center[1] - 45
    )
    stretched = factory(device=partial(getattr(cells, device), length=2 * y_port + 100))
    assert stretched.ports["o1"].center[1] == pytest.approx(
        default.ports["o1"].center[1] + 50
    )
    # The pads are those of the device.
    electrical = {p.name for p in stretched.ports.filter(port_type="electrical")}
    assert electrical == {p.name for p in default.ports.filter(port_type="electrical")}
    assert not _region(longer, (6, 0)).is_empty()


def test_gated_grating_leads_follow_the_selected_detector() -> None:
    """A metallic gate needs no extra lead for a second-sheet overhang."""
    c = cells.graphene_bolometer_with_gc(device="graphene_bolometer_metallic")
    reference = cells.graphene_bolometer_metallic_with_gc()
    for name in ("o1", "o2"):
        assert c.ports[name].center == reference.ports[name].center
    assert (_region(c, (3, 0)) ^ _region(reference, (3, 0))).is_empty()


def test_with_gc_without_extension() -> None:
    """``extension=0`` butts the gratings onto the device waveguide."""
    c = cells.graphene_eam_with_gc(extension=0)
    assert c.ports["o1"].center == pytest.approx((0, 100 + 369.085))
    assert _bbox(c, (3, 0)).top == 100 + 350 + 42


@gf.cell
def _grating_with_offset_fiber_port() -> gf.Component:
    """The default grating with its fibre port 10 um nearer its waveguide port."""
    c = gf.Component()
    ref = c.add_ref(gf.get_component("grating_coupler_rectangular"))
    c.add_port("o1", port=ref.ports["o1"])
    fiber = ref.ports["o2"]
    c.add_port(
        "o2",
        center=(fiber.center[0] - 10, fiber.center[1]),
        width=fiber.width,
        orientation=fiber.orientation,
        layer=fiber.layer,
        port_type="vertical_te",
    )
    return c


def test_with_gc_uses_a_custom_grating_fiber_port() -> None:
    """A grating whose fibre port is off its teeth centre keeps that port."""
    default = cells.graphene_eam_with_gc()
    custom = cells.graphene_eam_with_gc(
        grating_coupler=_grating_with_offset_fiber_port()
    )
    # 100 (device) + 55 (extension) + 369.084 (the grating's own fibre port) - 10.
    assert custom.ports["o1"].center == pytest.approx((0, 514.084))
    assert custom.ports["o2"].center == pytest.approx((0, -514.084))
    assert default.ports["o1"].center == pytest.approx((0, 524.085))


################
# Design rules
################


@pytest.mark.parametrize(
    ("factory", "kwargs", "match"),
    [
        (cells.graphene_bolometer, {"gate_width": 1.5}, "between the contacts"),
        (cells.graphene_bolometer, {"gate_pad_gap": 8}, "10.0 um minimum"),
        (cells.graphene_bolometer_metallic, {"graphene_length": 120}, "gate lead"),
        (cells.graphene_pte, {"graphene_length": 70}, "split gate leads"),
        (cells.graphene_pte, {"gate_gap": 0.4}, "0.425 um minimum"),
        (cells.graphene_bolometer_no_gate, {"graphene_width": 2.9}, "3.0 um minimum"),
        (cells.graphene_bolometer_no_gate, {"contact_gap": 1.4}, "1.5 um minimum"),
        (cells.graphene_bolometer_no_gate, {"pad_gap": 9}, "10.0 um minimum"),
        (cells.graphene_bolometer_no_gate, {"pad_height": 201}, "200.0 um maximum"),
        (cells.graphene_eam, {"graphene_width": 5.4}, "3.0 um minimum"),
        (cells.graphene_eam, {"overlap_width": 1.5}, "smaller than contact_gap"),
        (cells.graphene_pte_metallic, {"gate_gap": 0.42}, "0.425 um minimum"),
        (cells.graphene_pte_metallic, {"gate_width": 0.42}, "0.425 um minimum"),
        (cells.graphene_pte_metallic, {"pad_width": 9}, "10.0 um minimum"),
        (cells.graphene_pte_metallic, {"gate_width": 0.6}, "between the contacts"),
        (cells.graphene_pte_metallic, {"graphene_length": 120}, "gate leads"),
        (cells.graphene_pte_metallic, {"pad_height": 30}, "gate leads"),
        (
            cells.graphene_bolometer_no_gate,
            {"contact_gap": 6},
            "contacts to reach the graphene",
        ),
        (cells.graphene_eam_with_gc, {"extension": -1}, "must not be negative"),
        (cells.graphene_bolometer_no_gate, {"graphene_length": 2.9}, "3.0 um min"),
        (cells.graphene_eam, {"graphene_length": 2.9}, "3.0 um minimum"),
        (cells.graphene_pte_metallic, {"graphene_length": 2.9}, "3.0 um minimum"),
        (cells.graphene_bolometer_no_gate, {"length": 65}, "65.4 um minimum"),
        # The channel must sit inside its field with a rail of the layer minimum.
        (cells.graphene_bolometer_no_gate, {"field_width": 11}, "around each"),
        (cells.graphene_bolometer_no_gate, {"graphene_length": 296}, "around each"),
        (cells.graphene_bolometer_no_gate, {"graphene_length": 400}, "around each"),
        (cells.graphene_eam, {"length": -200}, "around each channel"),
        (cells.graphene_eam, {"field_width": 5.6}, "161/2 field around each"),
        (cells.graphene_pte_metallic, {"length": 55}, "161/2 field around each"),
        (cells.graphene_pte_metallic, {"field_width": -200}, "around each channel"),
        # Each contact must span the contact minimum from the channel to its pad.
        (
            cells.graphene_bolometer_no_gate,
            {"graphene_width": 20, "contact_gap": 15},
            "too wide for pad_gap",
        ),
        (
            cells.graphene_eam,
            {"graphene_width": 20, "contact_gap": 12},
            "too wide for pad_gap",
        ),
        # This also keeps the gate leads short of the end of their arms.
        (
            cells.graphene_pte_metallic,
            {"graphene_width": 20, "contact_gap": 15, "gate_gap": 12},
            "too wide for pad_gap",
        ),
    ],
)
def test_rule_violations_are_rejected(factory, kwargs: dict, match: str) -> None:
    """Values below the 50th-call graphene minimums (Table 6) raise ValueError."""
    with pytest.raises(ValueError, match=match):
        factory(**kwargs)


def test_minimums_pass() -> None:
    """Values at the Table 6 minimums are accepted."""
    cells.graphene_bolometer_no_gate(graphene_width=3, contact_gap=1.5, pad_gap=10)
    cells.graphene_pte_metallic(gate_gap=0.425, gate_width=0.425)
    # Contacts 1.5 um wide; fields leaving a 3 um rail around the channel.
    cells.graphene_bolometer_no_gate(graphene_width=20, contact_gap=11, pad_gap=10)
    cells.graphene_eam(graphene_width=20, contact_gap=11, pad_gap=10)
    cells.graphene_bolometer_no_gate(field_width=11.5, graphene_length=294)
    cells.graphene_bolometer_no_gate(length=65.4, graphene_length=59.4)
