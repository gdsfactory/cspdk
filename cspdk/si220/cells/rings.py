"""Ring Resonators."""

import inspect
from functools import partial

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec, CrossSectionSpec

from cspdk._checks import check_min
from cspdk.si220._schematic import ring_double_schematic, ring_single_schematic
from cspdk.si220.tech import TECH, get_band


@gf.cell(tags=["rings"], schematic_function=ring_single_schematic)
def ring_single(
    gap: float = TECH.gap_strip,
    radius: float = 10.0,
    length_x: float = 4.0,
    length_y: float = 0.6,
    cross_section: CrossSectionSpec = "strip_cband",
    length_extension: float | None = None,
    bend: ComponentSpec = "bend_euler",
    p: float = 0,
) -> gf.Component:
    """Returns a single ring.

    ring coupler (cb: bottom) connects to two vertical straights (sl: left, sr: right),
    two bends (bl, br) and horizontal straight (wg: top)

    Args:
        gap: Gap between the bus and the ring in µm.
        radius: for the bend and coupler.
        length_x: ring coupler length.
        length_y: vertical straight length.
        cross_section: cross_section spec.
        length_extension: straight length extension at the end of the coupler bottom ports.
        bend: quarter-turn cell for the ring, e.g. "bend_euler" or "bend_circular".
        p: Euler fraction of each bend. Use 0 with "bend_circular".

    ```
                    xxxxxxxxxxxxx
                xxxxx           xxxx
              xxx                   xxx
            xxx                       xxx
           xx                           xxx
           x                             xxx
          xx                              xx▲
          xx                              xx│length_y
          xx                              xx▼
          xx                             xx
           xx          length_x          x
            xx     ◄───────────────►    x
             xx                       xxx
               xx                   xxx
                xxx──────▲─────────xxx
                         │gap
                 o1──────▼─────────o2
    ```
    """
    check_min("gap", gap, TECH.gap_min, TECH.design_rules)
    if length_extension is None and get_band(cross_section) == "cband":
        length_extension = 10.0
    # The Euler factory defaults to p=0.5, whereas a circular bend takes no p.
    if isinstance(bend, partial) and not bend.args:
        for name in ("bend_euler", "bend_circular"):
            if bend.func is gf.get_cell(name):
                bend = {"component": name, "settings": bend.keywords}
                break
    factory = bend
    if isinstance(bend, dict):
        factory = bend.get("component") or bend.get("function")
    if isinstance(factory, str):
        factory = gf.get_cell(factory)
    bend_settings = {"p": p}
    if callable(factory):
        params = inspect.signature(factory).parameters
        if "p" not in params and not any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        ):
            if p:
                raise ValueError("Choose an Euler bend to set a nonzero p.")
            bend_settings = {}
    # Keep the Euler fraction in extracted coupler settings. A prebuilt bend
    # would be serialised as a generated GDS name, losing its parameters.
    if factory is gf.get_cell("bend_euler"):
        settings = bend.get("settings", {}) if isinstance(bend, dict) else {}
        bend = {"component": "bend_euler", "settings": {**settings, "p": p}}
    elif factory is not gf.get_cell("bend_circular"):
        bend = gf.get_component(
            bend, radius=radius, cross_section=cross_section, **bend_settings
        )
    return gf.c.ring_single(
        gap=gap,
        radius=radius,
        length_x=length_x,
        length_y=length_y,
        bend=bend,
        straight="straight",
        coupler_ring="coupler_ring",
        cross_section=cross_section,
        length_extension=length_extension,
    )


@gf.cell(tags=["rings"], schematic_function=ring_double_schematic)
def ring_double(
    gap: float = TECH.gap_strip,
    gap_top: float | None = None,
    gap_bot: float | None = None,
    radius: float = 10.0,
    length_x: float = 0.01,
    length_y: float = 0.01,
    cross_section: CrossSectionSpec = "strip_cband",
    length_extension: float | None = None,
) -> gf.Component:
    """An add-drop ring with independently adjustable bus gaps.

    Args:
        gap: Default bus-to-ring gap in µm.
        gap_top: Override for the upper bus gap in µm.
        gap_bot: Override for the lower bus gap in µm.
        radius: Bend radius in µm.
        length_x: Straight coupling length along each bus in µm.
        length_y: Length of each vertical straight in µm.
        cross_section: Waveguide cross-section for the ring and buses.
        length_extension: Straight extension at each bus end in µm.
    """
    check_min("gap", gap, TECH.gap_min, TECH.design_rules)
    if length_y < 0:
        raise ValueError("length_y must be non-negative.")
    check_min("gap_top", gap_top, TECH.gap_min, TECH.design_rules)
    check_min("gap_bot", gap_bot, TECH.gap_min, TECH.design_rules)
    if length_extension is None and get_band(cross_section) == "cband":
        length_extension = 10.0
    return gf.c.ring_double(
        gap=gap,
        gap_top=gap_top,
        gap_bot=gap_bot,
        radius=radius,
        length_x=length_x,
        length_y=length_y,
        bend="bend_euler",
        straight="straight",
        coupler_ring="coupler_ring",
        cross_section=cross_section,
        length_extension=length_extension,
    )
