"""Share SAX and Circulax bindings between KFactory and GDSFactory+ v2.

KFactory reads model metadata directly from the cell factory. The v2
schematic also exposes those bindings through ``s.info["models"]``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from types import ModuleType

import kfactory as kf
from gdsfactory.get_factories import get_cells
from kfactory.schematic import DSchematic

try:
    from gdsfactoryplus import symbol_for
except ImportError:  # GF+ absent: no editor reads symbol overrides
    symbol_for = None


def _numbered_ports(
    *sides: str, electric: bool = False, per_side: int = 1
) -> list[dict]:
    """Number the ports in layout order, starting at o1 or e1."""
    prefix, kind = ("e", "electric") if electric else ("o", "photonic")
    ordered = (side for side in sides for _ in range(per_side))
    return [
        {"name": f"{prefix}{i}", "side": side, "type": kind}
        for i, side in enumerate(ordered, 1)
    ]


_LEFT_RIGHT = _numbered_ports("left", "right")
_LEFT_TOP = _numbered_ports("left", "top")
_1X2 = _numbered_ports("left", "right", "right")
_2X2 = _numbered_ports("left", "left", "right", "right")
_RING_COUPLER = _numbered_ports("left", "top", "top", "right")
_CROSSING = _numbered_ports("left", "top", "right", "bottom")
_GRATING = _LEFT_RIGHT
_SOI_GRATING_PARAMS = {
    name: name
    for name in (
        "period",
        "n_periods",
        "fill_factor",
        "length_taper",
        "width_grating",
        "length_grating",
        "grating_offset",
        "teeth_overhang",
        "wavelength",
        "cross_section",
    )
}

# The layout numbers ports by bus. Mosaic expects clockwise order from the left.
_RING_DOUBLE = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o3", "side": "left", "type": "photonic"},
    {"name": "o4", "side": "right", "type": "photonic"},
    {"name": "o2", "side": "right", "type": "photonic"},
]

_PAD = _numbered_ports("left", "top", "right", "bottom", electric=True)
_WIRE_BEND = _numbered_ports("left", "top", electric=True)
_WIRE_STRAIGHT = _numbered_ports("left", "right", electric=True)

_HEATER_TOP = [
    *_numbered_ports("left", "right"),
    {"name": "l_e2", "side": "top", "type": "electric"},
    {"name": "r_e2", "side": "top", "type": "electric"},
]
_HEATER_FULL = _numbered_ports("left", "right") + [
    {**port, "name": f"{end}_{port['name']}"} for end in ("l", "r") for port in _PAD
]


def _die_ports(
    ngratings: int = 14,
    npads: int = 31,
    with_loopback: bool = True,
    grating_coupler: object = "grating_coupler_rectangular",
    **_ignored: object,
) -> list[dict]:
    """A loopback consumes the two outer gratings on each optical edge."""
    ports = []
    if grating_coupler:
        n = ngratings - 2 if with_loopback else ngratings
        ports = _numbered_ports("left", "right", per_side=n)
    return ports + _numbered_ports("top", "bottom", electric=True, per_side=npads)


_SIDE_XY = {
    "left": (-1, 0, 180),
    "right": (1, 0, 0),
    "top": (0, 1, 90),
    "bottom": (0, -1, 270),
}


def _add_ports(s: DSchematic, symbol: str, ports: list[dict]) -> None:
    """Centre each side's ports on the symbol in declaration order."""
    side_counts = Counter(port["side"] for port in ports)
    seen_sides: Counter[str] = Counter()
    spacing = 0.5
    for port in ports:
        side = port["side"]
        try:
            bx, by, orientation = _SIDE_XY[side]
        except KeyError as exc:
            raise ValueError(
                f"schematic {symbol!r} port {port['name']!r}: unknown side "
                f"{side!r} (expected one of {sorted(_SIDE_XY)})"
            ) from exc
        idx = seen_sides[side]
        seen_sides[side] += 1
        total = side_counts[side]
        offset = (idx - (total - 1) / 2) * spacing
        # Clockwise port order descends on the right and runs right to left
        # along the bottom in KFactory's Cartesian coordinates.
        if side in ("right", "bottom"):
            offset = -offset
        if side in ("left", "right"):
            x, y = bx, by + offset
        else:
            x, y = bx + offset, by

        xs = "metal_routing" if port["type"] == "electric" else "strip"
        s.create_port(
            name=port["name"],
            cross_section=xs,
            x=x,
            y=y,
            orientation=orientation,
        )


@dataclass(frozen=True, eq=False)
class Schematic:
    """One model declaration shared by the v2 symbol and KFactory metadata."""

    symbol: str
    tags: list[str]
    ports: list[dict] | Callable[..., list[dict]]
    models: list[dict] | None = None

    def __call__(self, **settings: object) -> DSchematic:
        ports = self.ports(**settings) if callable(self.ports) else self.ports
        s = DSchematic()
        # Mosaic has no native renderer for these electrical symbols.
        if self.symbol in {"pad", "wire", "wire-bend", "wire-corner", "wire-sbend"}:
            s.info["symbol"] = "ckt"
            s.info["display"] = {"symbol": f"cspdk:symbols/{self.symbol}.svg"}
        else:
            s.info["symbol"] = self.symbol
        # Give each editor its own mutable copy of the shared declaration.
        s.info["tags"] = list(self.tags)
        s.info["ports"] = [dict(p) for p in ports]
        s.info["models"] = self.model_entries()
        _add_ports(s, self.symbol, ports)
        return s

    def model_entries(self) -> list[dict]:
        """Resolve the model bindings without building a symbol or layout."""
        return deepcopy(self.models or [])


# Composite and layout-only symbols have no independent SAX bindings.
mzi_schematic = Schematic("mzi-1x2", ["mzi"], _1X2)
pad_schematic = Schematic("pad", ["pad"], _PAD)
coupler_straight_schematic = Schematic("coupler", ["coupler", "straight"], _2X2)


# GDSFactory+ uses the full import path for presets, even though they share
# their base factory's layout and model. Keep icons independent of port metadata.
_ARTWORK = {
    "ysplitter": "y_branch",
    "heater": "filament",
    "straight_heater_metal": "heater",
    "straight_heater_meander": "heater",
    "mzi_heater_loop": "interferometer",
    "mzi_lattice": "interferometer",
    "photodiode_integrated": "photodiode",
    "pack_doe": "array",
    "pack_doe_grid": "array",
    "add_fiber_array": "grating-coupler",
    "add_fiber_single": "grating-coupler",
    "add_pads_top": "pads",
    "text_rectangular": "text",
    "text_rectangular_multi_layer": "text",
    "die_frame": "die",
    "die_half": "die",
}


def _artwork(name: str, schematic: Schematic | None) -> str | None:
    if name in {"edge_coupler", "photodiode", "die", "array", "rectangle", "compass"}:
        return name
    if name in _ARTWORK:
        return _ARTWORK[name]
    if name.startswith("grating_coupler"):
        return "grating-coupler"
    if name.startswith("laser_"):
        return "laser"
    if name.startswith("graphene_"):
        return "modulator" if name.startswith("graphene_eam") else "detector"
    if isinstance(schematic, Schematic):
        return schematic.symbol
    return None


def get_cells_with_models(module: ModuleType) -> dict[str, Callable]:
    """Register model bindings on factories and symbols on their editor names."""
    cells = get_cells(module)
    for key, cell in cells.items():
        base = cell.func if isinstance(cell, partial) else cell
        # Short names like straight are shared by multiple platforms.
        name = f"{base.__module__}.{base.__name__}"
        factory = kf.kcl.factories.get_by_qualified_name(name)
        symbol = getattr(factory, "_f_schematic", None)
        # Only the base factory owns model bindings. A plain schematic
        # without a model already declares how Mosaic should render it.
        if cell is base and isinstance(symbol, Schematic):
            if not symbol.models:
                continue
            provider = symbol.model_entries
            if not any(p.provider == provider for p in factory.metadata_providers()):
                kf.kcl.model_for(factory, provider)

        # Presets share their base model but need artwork under their own name.
        artwork = _artwork(base.__name__, symbol)
        if artwork and symbol_for is not None:
            symbol_for(f"{base.__module__}.{key}", f"cspdk:symbols/{artwork}.svg")
    return cells


def sax_model(
    name: str,
    module: str,
    port_order: list[str],
    qualname: str | None = None,
    params: dict[str, str] | None = None,
) -> dict:
    """Build a SAX model entry for ``s.info["models"]``."""
    return {
        "language": "sax",
        "name": name,
        "module": module,
        "qualname": qualname or name,
        "port_order": port_order,
        "params": params or {},
    }


# The symbol geometry and terminal order are common to these model families.
# Each platform explicitly selects the symbols it supports and its own module.
_MMI_SETTINGS = (
    "width",
    "width_taper",
    "length_taper",
    "length_mmi",
    "width_mmi",
    "gap_mmi",
    "cross_section",
)
_SAX_SYMBOLS = {
    "straight": (
        "straight",
        ["waveguide"],
        _LEFT_RIGHT,
        ("length", "width", "cross_section"),
    ),
    "bend_euler": (
        "bend",
        ["bend", "euler"],
        _LEFT_TOP,
        ("radius", "angle", "p", "width", "cross_section"),
    ),
    "bend_circular": (
        "bend",
        ["bend", "circular"],
        _LEFT_TOP,
        ("radius", "angle", "width", "cross_section"),
    ),
    "bend_s": ("sbend", ["bend", "s"], _LEFT_RIGHT, ("size", "width", "cross_section")),
    "wire_corner": ("wire-corner", ["wire", "corner"], _WIRE_BEND, ()),
    "taper": ("taper", ["taper"], _LEFT_RIGHT, ("length", "cross_section")),
    "mmi1x2": ("mmi-1x2", ["mmi", "1x2"], _1X2, _MMI_SETTINGS),
    "mmi2x2": ("mmi-2x2", ["mmi", "2x2"], _2X2, _MMI_SETTINGS),
    "coupler": (
        "coupler",
        ["coupler"],
        _2X2,
        ("gap", "length", "dx", "dy", "cross_section"),
    ),
    "crossing": (
        "crossing",
        ["crossing"],
        _CROSSING,
        ("cross_section", "length_straight"),
    ),
    "coupler_ring": (
        "coupler-ring",
        ["coupler", "ring"],
        _RING_COUPLER,
        ("radius", "length_x", "length_extension", "cross_section"),
    ),
    "grating_coupler_rectangular": (
        "grating-coupler",
        ["grating-coupler", "rectangular"],
        _GRATING,
        ("cross_section",),
    ),
    "grating_coupler_elliptical": (
        "grating-coupler",
        ["grating-coupler", "elliptical"],
        _GRATING,
        ("cross_section", "wavelength", "grating_line_width"),
    ),
}


def sax_symbol(
    module: str, name: str, *, params: dict[str, str] | None = None
) -> Schematic:
    """Link a standard symbol to its SAX model, forwarding the common layout settings."""
    symbol, tags, ports, settings = _SAX_SYMBOLS[name]
    if params is None:
        params = {key: key for key in settings}
    model = sax_model(name, module, [p["name"] for p in ports], params=params)
    return Schematic(symbol, tags, ports, models=[model])


def circulax_model(
    name: str,
    module: str,
    port_order: list[str],
    qualname: str | None = None,
    params: dict[str, str] | None = None,
    port_map: dict[str, str] | None = None,
    defaults: dict[str, float] | None = None,
) -> dict:
    """Bind a Circulax component, optionally renaming parameters and ports.

    Both mappings run from layout names to model names. Defaults supply
    cell-specific calibration values to the model constructor.
    """
    entry: dict = {
        "language": "circulax",
        "name": name,
        "module": module,
        "qualname": qualname or name,
        "port_order": port_order,
        "params": params or {},
    }
    if port_map is not None:
        entry["port_map"] = port_map
    if defaults is not None:
        entry["defaults"] = defaults
    return entry
