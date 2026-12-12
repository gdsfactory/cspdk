"""Share SAX and Circulax bindings between KFactory and GDSFactory+ v2.

KFactory reads model metadata directly from the cell factory. The v2
schematic also exposes those bindings through ``s.info["models"]``.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from types import ModuleType

import kfactory as kf
from gdsfactory.get_factories import get_cells
from kfactory.schematic import DSchematic

# ---------------------------------------------------------------------------
# Port patterns
# ---------------------------------------------------------------------------

# 2-port horizontal (straight, taper, transition)
_LEFT_RIGHT = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "right", "type": "photonic"},
]

# 2-port 90-degree bend (o1 left/180°, o2 top/90°) — matches bend_euler GDS
_LEFT_TOP = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "top", "type": "photonic"},
]

# 1x2 splitter (mmi1x2)
_1X2 = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "right", "type": "photonic"},
    {"name": "o3", "side": "right", "type": "photonic"},
]

# 2x2 coupler / mmi2x2 / mzi (with 2x2 splitter)
_2X2 = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "left", "type": "photonic"},
    {"name": "o3", "side": "right", "type": "photonic"},
    {"name": "o4", "side": "right", "type": "photonic"},
]

# ring_double: two parallel through-buses with the GDS port naming
# o1=bottom-left, o2=bottom-right, o3=top-left, o4=top-right. Ports are listed
# clockwise-from-left within each side (left bottom->top: o1, o3; right
# top->bottom: o4, o2) so the nyanlib->Mosaic bridge places them to match the
# layout. (gdsfactory names these by bus-pair, not clockwise, so the list order
# here is deliberately o1, o3, o4, o2.)
_RING_DOUBLE = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o3", "side": "left", "type": "photonic"},
    {"name": "o4", "side": "right", "type": "photonic"},
    {"name": "o2", "side": "right", "type": "photonic"},
]

# ring coupler element: bus (o1 left, o4 right) with two ports up to the ring
# (o2, o3 on top). Matches the GDS (o2/o3 at 90°). No dedicated Mosaic symbol;
# renders as a generic box.
_RING_COUPLER = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "top", "type": "photonic"},
    {"name": "o3", "side": "top", "type": "photonic"},
    {"name": "o4", "side": "right", "type": "photonic"},
]

# 1x2 MZI (mmi1x2 splitter + mmi1x2 combiner), 3 ports
_MZI_1X2 = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "right", "type": "photonic"},
    {"name": "o3", "side": "right", "type": "photonic"},
]

# 4-port crossing (o1 left/180°, o2 top/90°, o3 right/0°, o4 bottom/270°) —
# matches the GDS port orientations and the symmetric Mosaic crossing symbol.
_CROSSING = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "top", "type": "photonic"},
    {"name": "o3", "side": "right", "type": "photonic"},
    {"name": "o4", "side": "bottom", "type": "photonic"},
]

# Grating coupler: bus o1 left/180°, fiber port o2 right/0° — matches the GDS
# (o2 at 0°) and the Mosaic grating-coupler symbol, whose fan radiates right.
_GRATING = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "right", "type": "photonic"},
]

# Pad with 4 electrical edges
_PAD = [
    {"name": "e1", "side": "left", "type": "electric"},
    {"name": "e2", "side": "top", "type": "electric"},
    {"name": "e3", "side": "right", "type": "electric"},
    {"name": "e4", "side": "bottom", "type": "electric"},
]

# Wire bend / corner (electrical 90° turn): e1 left/180°, e2 top/90° — matches
# the GDS (wire_corner/bend_metal e2 at 90°), mirroring the photonic bend.
_WIRE_BEND = [
    {"name": "e1", "side": "left", "type": "electric"},
    {"name": "e2", "side": "top", "type": "electric"},
]

# Wire straight (electrical)
_WIRE_STRAIGHT = [
    {"name": "e1", "side": "left", "type": "electric"},
    {"name": "e2", "side": "right", "type": "electric"},
]

# Heater with top-only electrical ports (cband straight_heater_metal)
_HEATER_TOP = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "right", "type": "photonic"},
    {"name": "l_e2", "side": "top", "type": "electric"},
    {"name": "r_e2", "side": "top", "type": "electric"},
]

# Heater with full via-stack electrical ports (oband straight_heater_metal)
_HEATER_FULL = [
    {"name": "o1", "side": "left", "type": "photonic"},
    {"name": "o2", "side": "right", "type": "photonic"},
    {"name": "l_e1", "side": "left", "type": "electric"},
    {"name": "l_e2", "side": "top", "type": "electric"},
    {"name": "l_e3", "side": "right", "type": "electric"},
    {"name": "l_e4", "side": "bottom", "type": "electric"},
    {"name": "r_e1", "side": "left", "type": "electric"},
    {"name": "r_e2", "side": "top", "type": "electric"},
    {"name": "r_e3", "side": "right", "type": "electric"},
    {"name": "r_e4", "side": "bottom", "type": "electric"},
]


def _die_ports(
    ngratings: int = 14,
    npads: int = 31,
    with_loopback: bool = True,
    grating_coupler: object = "grating_coupler_rectangular",
    **_ignored: object,
) -> list[dict]:
    """Symbol ports for ``die_with_pads``, derived from its kwargs.

    Side follows the GDS port orientation. Within each side the order follows the
    nyanlib->Mosaic bridge convention (left bottom->top, right top->bottom,
    top left->right, bottom right->left) so symbol labels match the layout.

    The loopback absorbs the two edge gratings, so ngratings-2 ports are
    exposed per W/E edge when ``with_loopback`` is set; ``npads`` pads per
    N/S edge.
    """
    ports: list[dict] = []
    if grating_coupler:
        n = ngratings - 2 if with_loopback else ngratings
        if n > 0:
            # o1..o(n) point left, o(n+1)..o(2n) point right.
            ports += [
                {"name": f"o{i}", "side": "left", "type": "photonic"}
                for i in range(1, n + 1)
            ]
            ports += [
                {"name": f"o{i}", "side": "right", "type": "photonic"}
                for i in range(n + 1, 2 * n + 1)
            ]
    ports += [
        {"name": f"e{i}", "side": "top", "type": "electric"}
        for i in range(1, npads + 1)
    ]
    ports += [
        {"name": f"e{i}", "side": "bottom", "type": "electric"}
        for i in range(npads + 1, 2 * npads + 1)
    ]
    return ports


# ---------------------------------------------------------------------------
# Schematic builder
# ---------------------------------------------------------------------------

_SIDE_XY = {
    "left": (-1, 0, 180),
    "right": (1, 0, 0),
    "top": (0, 1, 90),
    "bottom": (0, -1, 270),
}


def _make_schematic(
    symbol: str,
    tags: list[str],
    ports: list[dict],
    models: list[dict] | None,
) -> DSchematic:
    # Deep-copy ports and models: both are lists of dicts shared across all
    # calls via module-level constants (_LEFT_RIGHT, _1X2, ...) and closure
    # variables. A downstream consumer mutating s.info would otherwise
    # corrupt every future schematic built from the same pattern.
    s = DSchematic()
    s.info["symbol"] = symbol
    s.info["tags"] = list(tags)
    s.info["ports"] = [dict(p) for p in ports]
    s.info["models"] = deepcopy(models or [])

    side_counts: dict[str, int] = {}
    for port in ports:
        side_counts[port["side"]] = side_counts.get(port["side"], 0) + 1

    seen_sides: dict[str, int] = {}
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
        idx = seen_sides.get(side, 0)
        seen_sides[side] = idx + 1
        total = side_counts[side]
        offset = (idx - (total - 1) / 2) * spacing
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

    return s


@dataclass(frozen=True, eq=False)
class Schematic:
    """One model declaration shared by the v2 symbol and KFactory metadata."""

    symbol: str
    tags: list[str]
    ports: list[dict] | Callable[..., list[dict]]
    models: list[dict] | None = None

    def __call__(self, **settings: object) -> DSchematic:
        ports = self.ports(**settings) if callable(self.ports) else self.ports
        return _make_schematic(self.symbol, self.tags, ports, self.models)

    def model_entries(self) -> list[dict]:
        """Resolve the model bindings without building a symbol or layout."""
        return deepcopy(self.models or [])


def get_cells_with_models(module: ModuleType) -> dict[str, Callable]:
    """Register model metadata once per factory, including its band aliases."""
    cells = get_cells(module)
    for cell in cells.values():
        if isinstance(cell, partial):
            continue  # Aliases use the same factory with different settings.
        # Short names like straight are shared by multiple platforms.
        name = f"{cell.__module__}.{cell.__name__}"
        factory = kf.kcl.factories.get_by_qualified_name(name)
        symbol = getattr(factory, "_f_schematic", None)
        if not isinstance(symbol, Schematic) or not symbol.models:
            continue
        # Re-importing a PDK in a notebook can reuse the existing cell modules.
        if not any(
            p.provider == symbol.model_entries for p in factory.metadata_providers()
        ):
            kf.kcl.model_for(factory, symbol.model_entries)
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
_SAX_SYMBOLS = {
    "straight": ("straight", ["waveguide"], _LEFT_RIGHT),
    "bend_euler": ("bend", ["bend", "euler"], _LEFT_TOP),
    "bend_circular": ("bend", ["bend", "circular"], _LEFT_TOP),
    "bend_s": ("sbend", ["bend", "s"], _LEFT_RIGHT),
    "wire_corner": ("wire-corner", ["wire", "corner"], _WIRE_BEND),
    "taper": ("taper", ["taper"], _LEFT_RIGHT),
    "mmi1x2": ("mmi-1x2", ["mmi", "1x2"], _1X2),
    "mmi2x2": ("mmi-2x2", ["mmi", "2x2"], _2X2),
    "coupler": ("coupler", ["coupler"], _2X2),
    "coupler_ring": ("coupler-ring", ["coupler", "ring"], _RING_COUPLER),
    "grating_coupler_rectangular": (
        "grating-coupler",
        ["grating-coupler", "rectangular"],
        _GRATING,
    ),
    "grating_coupler_elliptical": (
        "grating-coupler",
        ["grating-coupler", "elliptical"],
        _GRATING,
    ),
}


def sax_symbol(
    module: str, name: str, *, params: dict[str, str] | None = None
) -> Schematic:
    """Link a standard symbol to the model with the same name on this platform."""
    symbol, tags, ports = _SAX_SYMBOLS[name]
    # The grating models select their spectral band from the input waveguide.
    if symbol == "grating-coupler" and params is None:
        params = {"cross_section": "cross_section"}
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
    """Build a circulax model entry for ``s.info["models"]``.

    Args:
        name: Model name (must match a circulax ``@component`` class name in
            *module*).
        module: Dotted Python module path containing the model.
        port_order: Cell port names in the order the model expects them.
        qualname: Qualified name within *module* (defaults to *name*).
        params: Mapping of cell setting names to model parameter names. Used
            by the consumer to rename parameters before passing them to the
            model constructor.
        port_map: Mapping of cell port names to generic model port names.
            Used when a PDK-specific cell wraps a reusable model whose ports
            have different names. ``None`` means ports match the model as-is.
        defaults: Literal parameter values to pass to the model constructor.
            Used when a generic model is reused across cells that each need
            different calibrated defaults.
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
