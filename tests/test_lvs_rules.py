"""Smoke tests for the gflvs LVS rules in cspdk.lvs.rules (skipped without gflvs)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

gflvs = pytest.importorskip("gflvs")

import gdsfactory as gf  # noqa: E402
from gflvs import (  # noqa: E402
    DEVICE_TEMPLATE_BLACKBOX_PROPERTY,
    DEVICE_TEMPLATE_PASSTHROUGH_PROPERTY,
    LvsRunMode,
    ReferenceDeviceMapping,
)
from gfschema import LayerBooleanOperation  # noqa: E402

from cspdk.lvs import rules  # noqa: E402


def _device_names(config: Any) -> set[str]:
    """Names of the config's device templates, passthroughs left out."""
    return {
        t.device_name
        for t in config.device_templates
        if DEVICE_TEMPLATE_PASSTHROUGH_PROPERTY not in t.properties
    }


def _layout_to_netlist(component: gf.Component, tmp_path: Path, config: Any) -> Any:
    """LayoutToNetlist and report of ``component`` as the top cell."""
    library = gflvs.layout_component_to_gdstk_library(component, tmp_path)
    _, layout_to_netlist, report = gflvs.layout_to_netlist(library, config)
    return layout_to_netlist, report


def test_default_config_builds() -> None:
    """The default config is a gflvs LvsConfig."""
    assert isinstance(rules.DEFAULT_LVS_CONFIG, gflvs.LvsConfig)


def test_connectivity_symmetric() -> None:
    """Every tracer connection goes both ways."""
    assert all(
        a in rules.LAYER_CONNECTIVITY[b]
        for a, bs in rules.LAYER_CONNECTIVITY.items()
        for b in bs
    )


@pytest.mark.parametrize("process", rules.PROCESSES)
def test_template_layers_in_pdk(process: str) -> None:
    """Every layer used by templates and tracers is a layer of the sub-PDK."""
    r = rules.process_rules(process)
    pdk_layers = {(layer.layer, layer.datatype) for layer in r.layer_map}
    used = (
        rules.template_layers(r.heater_templates)
        | set(r.connectivity)
        | r.galvanic_layers
        | r.waveguide_layers
    )
    assert used <= pdk_layers


@pytest.mark.parametrize("process", rules.PROCESSES)
def test_terminals_use_markers(process: str) -> None:
    """Every terminal op ANDs in a device marker layer."""
    r = rules.process_rules(process)
    for template in r.heater_templates:
        if template.device_name in rules.NO_MARKER_TEMPLATES:
            continue
        for terminal in template.device_terminal_template:
            assert _positive_leaves(terminal.computed_layer) & r.marker_layers, (
                template.device_name,
                terminal.terminal_name,
            )


def _positive_leaves(op: Any) -> set[tuple[int, int]]:
    """Leaf layers every point of the region lies on.

    AND adds both sides, OR keeps the layers common to both, NOT and sizing keep
    the left side only.
    """

    def leaves(side: str) -> set[tuple[int, int]]:
        if op.WhichOneof(f"layer_{side}") == f"layer_ref_{side}":
            ref = getattr(op, f"layer_ref_{side}")
            return {(ref.layer.layer, ref.layer.datatype)}
        return _positive_leaves(getattr(op, f"computed_layer_{side}"))

    left = leaves("left")
    if op.WhichOneof("operation") != "bool_op":
        return left
    if op.bool_op == LayerBooleanOperation.LAYER_BOOLEAN_OPERATION_AND:
        return left | leaves("right")
    if op.bool_op == LayerBooleanOperation.LAYER_BOOLEAN_OPERATION_OR:
        return left & leaves("right")
    return left


def test_unknown_process_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A PROCESS outside PROCESSES is rejected."""
    monkeypatch.setattr(rules, "PROCESS", "si999")
    with pytest.raises(ValueError, match="si999"):
        rules.build_lvs_config()


def test_flags_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each flag switches its piece of the config."""
    default = rules.build_lvs_config()
    assert default.electrical_connectivity_policies.galvanic_layers
    assert default.waveguide_connectivity_policies.waveguide_layers
    # no pin layer in cspdk (TODO(gflvs#216) in rules.py); optical ports from kfactory
    assert default.electrical_connectivity_policies.pin_layers == ()
    assert default.waveguide_connectivity_policies.port_layers == ()
    assert default.run_mode == LvsRunMode.LVS_RUN_MODE_FLAT
    heater_names = {t.device_name for t in rules.HEATER_TEMPLATES}
    waveguide_names = {t.device_name for t in rules.WAVEGUIDE_TEMPLATES}
    assert _device_names(default) == heater_names | waveguide_names

    with monkeypatch.context() as m:
        m.setattr(rules, "ENABLE_ELECTRICAL_TRACING", False)
        cfg = rules.build_lvs_config()
        assert not cfg.electrical_connectivity_policies.galvanic_layers

    with monkeypatch.context() as m:
        m.setattr(rules, "ENABLE_WAVEGUIDE_TRACING", False)
        cfg = rules.build_lvs_config()
        assert not cfg.waveguide_connectivity_policies.waveguide_layers

    with monkeypatch.context() as m:
        m.setattr(rules, "ENABLE_DEVICE_EXTRACTION", False)
        assert _device_names(rules.build_lvs_config()) == set()

    with monkeypatch.context() as m:
        m.setattr(rules, "ENABLE_PARAMETER_CHECK", False)
        cfg = rules.build_lvs_config()
        templates = [
            t
            for t in cfg.device_templates
            if DEVICE_TEMPLATE_PASSTHROUGH_PROPERTY not in t.properties
        ]
        assert templates
        assert all(
            t.properties[DEVICE_TEMPLATE_BLACKBOX_PROPERTY] == "true" for t in templates
        )
    assert all(
        DEVICE_TEMPLATE_BLACKBOX_PROPERTY not in t.properties
        for t in rules.DEVICE_TEMPLATES
    )

    with monkeypatch.context() as m:
        m.setattr(rules, "ENABLE_HEATER_TEMPLATES", False)
        assert _device_names(rules.build_lvs_config()) == waveguide_names

    with monkeypatch.context() as m:
        m.setattr(rules, "ENABLE_WAVEGUIDE_DEVICE_TEMPLATES", False)
        assert _device_names(rules.build_lvs_config()) == heater_names

    with monkeypatch.context() as m:
        m.setattr(rules, "HIERARCHICAL_RUN", True)
        assert rules.build_lvs_config().run_mode == LvsRunMode.LVS_RUN_MODE_HIERARCHICAL

    with monkeypatch.context() as m:
        m.setattr(rules, "PROCESS", "sin300")
        cfg = rules.build_lvs_config()
        assert cfg.waveguide_connectivity_policies.waveguide_layers == {(203, 0)}


# pcell -> why its PIN terminal names differ from its logical pins (TODO in rules.py)
PIN_NAME_MISMATCH = {
    "heater": "no logical pins; ports e1/e2",
    "spiral_racetrack_heater": "pins top/bot",
}


@pytest.mark.parametrize(
    "pcell, kwargs, n_terminals, params",
    [
        ("straight_heater_metal", {"length": 320}, 3, {"length": 320.0}),
        ("straight_heater_metal", {"length": 100}, 3, {"length": 100.0}),
        ("heater", {"length": 150}, 2, {"length": 150.0}),
        ("spiral_racetrack_heater", {}, 3, {}),
    ],
)
def test_pcell_extracts(
    pcell: str,
    kwargs: dict[str, Any],
    n_terminals: int,
    params: dict[str, float],
    tmp_path: Path,
) -> None:
    """A heater PCell extracts exactly one device with the verified terminals and parameters."""
    cfg = rules.build_lvs_config()  # si220_cband
    rules.process_rules(
        rules.PROCESS
    ).pdk.activate()  # build_lvs_config() has no side effects
    component = gf.get_component(pcell, **kwargs)
    assert component.function_name not in rules.PASSTHROUGH_CLASS_NAMES
    layout_to_netlist, report = _layout_to_netlist(component, tmp_path, cfg)
    assert report.summary.ok, report.items
    devices = [
        d for d in layout_to_netlist.devices if d.class_name == "straight_heater"
    ]
    assert len(devices) == 1, layout_to_netlist.devices
    (extracted,) = devices
    assert len(extracted.terminals) == n_terminals
    values = {p.name: p.value for p in extracted.parameters}
    for name, expected in params.items():
        assert math.isclose(values[name], expected, rel_tol=1e-3), values
    if pcell not in PIN_NAME_MISMATCH:  # pins: terminal names are the logical pin names
        assert {
            t.name for t in extracted.terminals if t.terminal_type == rules.PIN
        } == (
            {p.name for p in component.pins}
            or {p.name for p in component.ports if p.port_type == "electrical"}
        )


@pytest.mark.parametrize("shorted", [False, True])
def test_heater_terminals_on_traced_nets(shorted: bool, tmp_path: Path) -> None:
    """Tracer plus extraction: PAD drawn on the heater pads joins its pins to PAD nets.

    A box on each pad gives two nets; one box over both pads shorts them.
    """
    cfg = rules.build_lvs_config()
    rules.process_rules(rules.PROCESS).pdk.activate()
    component = gf.Component()
    heater = component.add_ref(gf.get_component("straight_heater_metal"))
    left, right = heater.ports["l_e2"].center, heater.ports["r_e2"].center
    for (x0, y0), (x1, y1) in (
        [(left, right)] if shorted else [(left, left), (right, right)]
    ):
        component.add_polygon(
            [(x0 - 5, y0 - 5), (x1 + 5, y0 - 5), (x1 + 5, y1 + 5), (x0 - 5, y1 + 5)],
            layer=rules.LAYER.PAD,
        )
    layout_to_netlist, report = _layout_to_netlist(component, tmp_path, cfg)
    assert report.summary.ok, report.items
    (heater_device,) = [
        d for d in layout_to_netlist.devices if d.class_name == "straight_heater"
    ]
    pins = [t for t in heater_device.terminals if t.terminal_type == rules.PIN]
    assert [t.name for t in pins] == ["l", "r"]  # the PCell's electrical pin names
    pin_nets = {t.parent_net.net_name for t in pins}
    assert len(pin_nets) == (1 if shorted else 2), pin_nets
    # a floating terminal (leftmost layer not traced) gets a shapeless Net$ net
    pad = rules.key(rules.LAYER.PAD)
    traced = {
        net.name
        for net in layout_to_netlist.nets
        for shape in net.connected_shapes
        if (shape.polygon.layer.layer, shape.polygon.layer.datatype) == pad
    }
    assert pin_nets <= traced, (pin_nets, traced)


@pytest.mark.parametrize(
    "process, device_name",
    [
        (process, template.device_name)
        for process in rules.PROCESSES
        for template in rules.process_rules(process).waveguide_templates
    ],
)
def test_waveguide_black_box(
    process: str, device_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A placed photonic PCell extracts as one black box with its declared ports."""
    monkeypatch.setattr(rules, "PROCESS", process)
    cfg = rules.build_lvs_config()
    r = rules.process_rules(process)
    r.pdk.activate()
    (template,) = [t for t in r.waveguide_templates if t.device_name == device_name]
    declared = [t.terminal_name for t in template.device_terminal_template]
    component = gf.Component()
    reference = component.add_ref(gf.get_component(device_name))
    for name in declared:
        component.add_port(name, port=reference.ports[name])
    layout_to_netlist, report = _layout_to_netlist(component, tmp_path, cfg)
    assert report.summary.ok, report.items
    (device,) = [d for d in layout_to_netlist.devices if d.class_name == device_name]
    assert [t.name for t in device.terminals] == declared


def _heater_terminal(port_name: str) -> str | None:
    if port_name.startswith("l_e"):
        return "l"
    if port_name.startswith("r_e"):
        return "r"
    return "o" if port_name.startswith("o") else None


REFERENCE_DEVICES = (
    ReferenceDeviceMapping(
        "mmi1x2", "mmi1x2", (), lambda p: p if p.startswith("o") else None
    ),
    ReferenceDeviceMapping(
        "straight_heater_metal", "straight_heater", ("length",), _heater_terminal
    ),
)


@gf.cell
def splitter_heaters(
    open_route: bool = False,
    heater_length: float = 320,
    electrical_port: bool = False,
) -> gf.Component:
    """mmi1x2 feeding a heater on each arm; optical ports only, as cspdk has no pin layer.

    Each heater output runs through a straight: a top port on the heater itself lies
    inside a device cell, on no traced waveguide net.
    """
    c = gf.Component()
    mmi = c.add_ref(gf.get_component("mmi1x2"), name="mmi")
    c.add_port("o1", port=mmi.ports["o1"])
    for index, (mmi_port, y, length) in enumerate(
        [("o2", 150, 320), ("o3", -150, heater_length)]
    ):
        heater = c.add_ref(
            gf.get_component("straight_heater_metal", length=length), name=f"h{index}"
        )
        heater.move((100, y))
        if not (open_route and mmi_port == "o3"):
            gf.routing.route_single(
                c, mmi.ports[mmi_port], heater.ports["o1"], cross_section="strip_cband"
            )
        out = c.add_ref(
            gf.get_component("straight", length=10, cross_section="strip_cband")
        )
        out.connect("o1", heater.ports["o2"])
        c.add_port(f"o{index + 2}", port=out.ports["o2"])
        if electrical_port and index == 0:
            c.add_port("e1", port=heater.ports["l_e2"])
    return c


@pytest.mark.parametrize(
    "layout_kwargs, reference_kwargs, expected_ok, expected_category",
    [
        ({}, {}, True, None),
        ({"open_route": True}, {}, False, "LVS/terminal_name_mismatch"),
        ({"heater_length": 200}, {}, False, "LVS/parameter_mismatch"),
        # no pin layer (TODO(gflvs#216)): an electrical top port has no layout pin
        (
            {"electrical_port": True},
            {"electrical_port": True},
            False,
            "LVS/missing_pin",
        ),
    ],
)
def test_run_lvs(
    layout_kwargs: dict[str, Any],
    reference_kwargs: dict[str, Any],
    expected_ok: bool,
    expected_category: str | None,
    tmp_path: Path,
) -> None:
    """run_lvs on an mmi1x2 + heater circuit: clean, open, parameter and pin errors."""
    cfg = rules.build_lvs_config()
    rules.process_rules(rules.PROCESS).pdk.activate()
    reference = gflvs.netlist_reference_from_component(
        splitter_heaters(**reference_kwargs), REFERENCE_DEVICES
    )
    library = gflvs.layout_component_to_gdstk_library(
        splitter_heaters(**layout_kwargs), tmp_path
    )
    is_clean, _, _, report = gflvs.run_lvs(reference, library, cfg)
    categories = {
        item.category
        for item in report.items
        if item.severity == gflvs.gflvs_schema.LvsErrorSeverity.LVS_ERROR_SEVERITY_ERROR
    }
    assert is_clean == expected_ok, report.items
    if expected_category is None:
        assert not categories, categories
    else:
        assert expected_category in categories, categories
