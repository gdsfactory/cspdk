"""Schematic annotation tests for cspdk.si220."""

from __future__ import annotations

import pytest
from _schematic_checks import (
    check_all_ports_match_gds,
    check_bend_ports_left_top,
    check_circulax_model_refs,
    check_ports_clockwise_from_left,
    check_ports_subset_of_component,
    check_sax_model_refs,
    check_sax_port_order_matches_sdict,
    check_symbol_present,
    schematic_driven_cells,
)

from cspdk.si220 import PDK


@pytest.fixture(autouse=True)
def _activate_pdk() -> None:
    PDK.activate()


def test_symbol_present() -> None:
    """Every schematic-driven cell exposes a non-empty symbol."""
    check_symbol_present(PDK)


def test_all_ports_match_gds() -> None:
    """Every declared schematic port side matches the GDS port orientation."""
    check_all_ports_match_gds(PDK)


def test_ports_clockwise_from_left() -> None:
    """Schematic ports are listed clockwise-from-left within each side."""
    check_ports_clockwise_from_left(PDK)


def test_bend_ports_left_top() -> None:
    """90-degree bend schematics declare o1 left, o2 top (matches GDS)."""
    check_bend_ports_left_top(PDK)


def test_ports_subset_of_component() -> None:
    """Schematic port names are a subset of each Component's ports."""
    check_ports_subset_of_component(PDK)


def test_sax_model_refs() -> None:
    """Every SAX model entry resolves to PDK.models and its python module."""
    check_sax_model_refs(PDK, has_models=True)


def test_sax_port_order_matches_sdict() -> None:
    """Each SAX model's SDict keys are drawn from the declared port_order."""
    check_sax_port_order_matches_sdict(PDK)


def test_circulax_model_refs() -> None:
    """Every circulax model entry resolves to a class in its python module."""
    check_circulax_model_refs(PDK)


@pytest.mark.parametrize("cell", ["straight_heater_metal", "straight_heater_meander"])
def test_heater_schematics_use_thermal_phase_shifter(cell: str) -> None:
    """GDSFactory+ finds the heaters' circulax model through the schematic."""
    factory = dict(schematic_driven_cells(PDK))[cell]
    entries = factory.get_schematic().info["models"]
    assert [e["qualname"] for e in entries if e["language"] == "circulax"] == [
        "ThermalPhaseShifter"
    ]


def test_metadata_isolation() -> None:
    """Repeated discovery and edits to a returned binding must leave the PDK intact."""
    from cspdk._schematic import get_cells_with_models
    from cspdk.si220 import cells

    get_cells_with_models(cells)
    factory = dict(schematic_driven_cells(PDK))["straight"]
    (entry,) = factory.get_metadata().models
    original = entry["params"].copy()
    assert original
    entry["params"].clear()
    factory.get_schematic().info["models"][0]["port_order"].reverse()
    (fresh,) = factory.get_metadata().models
    assert fresh["params"] == original
    assert fresh["port_order"] == ["o1", "o2"]


def test_schematic_identity():
    """Identical symbol declarations remain distinct, hashable factory callbacks."""
    from dataclasses import replace

    from cspdk.si220._schematic import straight_schematic

    other = replace(straight_schematic)
    assert len({straight_schematic, other}) == 2
