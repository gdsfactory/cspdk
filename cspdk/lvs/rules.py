"""gflvs LVS rules for the Cornerstone PDK (cspdk), all sub-PDKs.

Usage::

    import gflvs
    from cspdk.lvs import rules

    library = gflvs.layout_component_to_gdstk_library(component, build_dir)
    is_clean, extracted, layout_to_netlist, report = gflvs.run_lvs(
        reference_netlist, library, rules.DEFAULT_LVS_CONFIG
    )  # si220, C-band

    rules.PROCESS = "sin300"  # any of rules.PROCESSES
    gflvs.run_lvs(reference_netlist, library, rules.build_lvs_config())

``build_lvs_config()`` reads the flags below at call time and has no side effects.

Targets gflvs 0.3 (``LvsConfig``, ``NetlistTracerConfig``,
``ElectricalConnectivityPolicies``, ``WaveguideConnectivityPolicies``,
``ElectricalDeviceExtractionConfig``) with gfschema messages (``ComputedLayer``,
``LayerRef``, ``DeviceTemplate``).

Photonic PCells (MMIs, couplers, grating couplers) are waveguide black boxes,
matched by their kfactory function name and declared by their optical port names;
their parameters are not compared. The heater is an electrical template: gflvs
extracts it from a cell's own polygons only (depth=0), so heater PCells must be
flat; ``spiral_racetrack_heater`` is flattened for this.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from typing import Any, NamedTuple

import shapely
from gdsfactory.pdk import Pdk
from gflvs import (
    DEVICE_TEMPLATE_BLACKBOX_PROPERTY,
    ElectricalConnectivityPolicies,
    ElectricalDeviceExtractionConfig,
    LvsConfig,
    LvsRunMode,
    NetlistTracerConfig,
    WaveguideConnectivityPolicies,
    passthrough_template_from_name,
    port_template_from_names,
)
from gflvs.geometry import geometry_computed_layer_leaf_layers
from gfschema import (
    ComputedLayer,
    DeviceParameterTemplate,
    DeviceTemplate,
    DeviceTerminalTemplate,
    DeviceTerminalType,
    LayerGds,
    LayerOffsetOperation,
    LayerRef,
)

LayerKey = tuple[int, int]
Polygons = list[shapely.Polygon]  # gflvs hands extractors Shapely polygons in dbu
Region = LayerRef | ComputedLayer

# ── Flags ───────────────────────────────────────────────────────────
# si220_cband | si220_oband | si340 | si500 | sin200 | sin300 | si_sus | ge_on_si | si220_ebeam_event
PROCESS = "si220_cband"
ENABLE_ELECTRICAL_TRACING = True  # trace PAD nets; False → galvanic layers empty
ENABLE_WAVEGUIDE_TRACING = True  # trace waveguide nets; False → waveguide layers empty
ENABLE_DEVICE_EXTRACTION = True  # use the templates; False → connectivity-only LVS
ENABLE_HEATER_TEMPLATES = True  # straight_heater template; False → no heaters
ENABLE_WAVEGUIDE_DEVICE_TEMPLATES = True  # photonic black boxes; False → none
ENABLE_PARAMETER_CHECK = True  # False → every template blackboxed (topology only)
HIERARCHICAL_RUN = False  # True → LVS_RUN_MODE_HIERARCHICAL, else FLAT
PARAMETER_RELATIVE_TOLERANCE = 1e-3  # relative tolerance for parameter comparison

PROCESSES: tuple[str, ...] = (
    "si220_cband",
    "si220_oband",
    "si340",
    "si500",
    "sin200",
    "sin300",
    "si_sus",
    "ge_on_si",
    "si220_ebeam_event",
)

PIN = DeviceTerminalType.DEVICE_TERMINAL_TYPE_PIN
PORT = DeviceTerminalType.DEVICE_TERMINAL_TYPE_PORT


# ── Helpers ─────────────────────────────────────────────────────────
# ponytail: duplicated per PDK repo; move to gflvs when it ships helpers
def key(layer: Any) -> LayerKey:
    """(layer, datatype) of a PDK LAYER member."""
    return int(layer.layer), int(layer.datatype)


def L(layer: Any) -> LayerRef:
    """LayerRef of a PDK LAYER member."""
    return LayerRef(layer=LayerGds(layer=layer.layer, datatype=layer.datatype))


def computed(region: Region) -> ComputedLayer:
    """Wrap a bare LayerRef as a ComputedLayer."""
    if isinstance(region, ComputedLayer):
        return region
    return ComputedLayer(layer_ref_left=region)


def grow(region: Region, distance: float) -> ComputedLayer:
    """Isotropic sizing of ``region`` by ``distance`` µm."""
    return ComputedLayer(
        computed_layer_left=computed(region),
        offset_op=LayerOffsetOperation(offset_x=distance, offset_y=distance),
    )


def pin(name: str, region: Region) -> DeviceTerminalTemplate:
    """Electrical terminal; the leftmost layer is the routing metal."""
    return DeviceTerminalTemplate(
        terminal_name=name, terminal_type=PIN, computed_layer=computed(region)
    )


def port(name: str, region: Region) -> DeviceTerminalTemplate:
    """Optical terminal; the leftmost layer is the waveguide layer."""
    return DeviceTerminalTemplate(
        terminal_name=name, terminal_type=PORT, computed_layer=computed(region)
    )


def par(name: str, region: Region) -> DeviceParameterTemplate:
    """Parameter region, measured by its PARAMETER_EXTRACTORS entry."""
    return DeviceParameterTemplate(name=name, computed_layer=computed(region))


def tpl(
    name: str,
    terms: Sequence[DeviceTerminalTemplate],
    params: Sequence[DeviceParameterTemplate] = (),
) -> DeviceTemplate:
    """Electrical template; ``name`` is the device class (the schematic model)."""
    return DeviceTemplate(
        device_name=name,
        device_terminal_template=list(terms),
        device_parameter_template=list(params),
    )


def bbox_long(polygons: Polygons, dbu: float) -> float:
    """Long side (µm) of the region's bounding box; nan when empty."""
    if not polygons:
        return float("nan")
    min_x, min_y, max_x, max_y = shapely.total_bounds(polygons)
    return float(max(max_x - min_x, max_y - min_y)) * dbu


def template_layers(templates: Iterable[DeviceTemplate]) -> frozenset[LayerKey]:
    """Every layer read by any terminal or parameter expression of ``templates``."""
    return frozenset(
        layer
        for template in templates
        for item in (
            *template.device_terminal_template,
            *template.device_parameter_template,
        )
        if item.HasField("computed_layer")
        for layer in geometry_computed_layer_leaf_layers(item.computed_layer)
    )


# ── Per-process rules ───────────────────────────────────────────────
# ponytail: tuned on PCell geometry; re-measure if PCell rules change.
# Farthest HEATER - PAD point from the waveguide: 10.0 um (spiral_racetrack_heater),
# 5.0 um (straight_heater_metal, both bands, with/without undercut), 3.0 um (meander).
HEATER_WG_REACH = 15.0

# kfactory function name -> optical port names, read from every variant of each
# sub-PDK; a grating coupler's vertical fiber port (o2) is no waveguide port.
# CONFIDENCE: HIGH
MMI_AND_COUPLER_PORTS: dict[str, tuple[str, ...]] = {
    "mmi1x2": ("o1", "o2", "o3"),
    "mmi2x2": ("o1", "o2", "o3", "o4"),
    "coupler": ("o1", "o2", "o3", "o4"),
}
GRATING_COUPLER_PORTS: dict[str, tuple[str, ...]] = {
    "grating_coupler_elliptical": ("o1",),
    "grating_coupler_rectangular": ("o1",),
}
WAVEGUIDE_DEVICE_PORTS: dict[str, dict[str, tuple[str, ...]]] = {
    # the *_rib MMIs are mmi1x2/mmi2x2 cells; coupler_rib is a function of its own
    "si220": MMI_AND_COUPLER_PORTS
    | GRATING_COUPLER_PORTS
    | {
        "coupler_rib": ("o1", "o2", "o3", "o4"),
        "coupler_ring": ("o1", "o2", "o3", "o4"),
    },
    **dict.fromkeys(
        ("si340", "si500", "sin200", "sin300"),
        MMI_AND_COUPLER_PORTS | GRATING_COUPLER_PORTS,
    ),
    # a fixed foundry GDS
    "si_sus": {"grating_coupler_rectangular": ("o1",)},
    # ge_on_si: passthrough cells only; si220_ebeam_event: event-only PDK, not
    # covered by the swarm reports.
}

# kfactory function names of the routing cells traced through, never extracted
PASSTHROUGH_CLASS_NAMES: tuple[str, ...] = (
    "straight",
    "straight_rib",
    "straight_strip",
    "straight_metal",
    "bend_circular",
    "bend_euler",
    "bend_metal",
    "bend_s",
    "bend_s_metal",
    "taper",
    "taper_metal",
    "taper_mm2sm",
    "taper_rib_to_strip",
    "taper_strip_to_ridge",
    "via",
    "via_stack",
    "via_stack_heater_mtop",
    "wire_straight",
    "wire_corner",
    "wire_corner45",
    "wire_corner45_straight",
    "pad",  # PAD is also the routing metal, so pads can't be templated
    "compass",
    "rectangle",
)
PASSTHROUGH_TEMPLATES: list[DeviceTemplate] = [
    passthrough_template_from_name(name) for name in PASSTHROUGH_CLASS_NAMES
]


class ProcessRules(NamedTuple):
    """Everything PROCESS selects."""

    pdk: Pdk
    layer_map: Any
    heater_templates: list[DeviceTemplate]
    waveguide_templates: list[DeviceTemplate]
    marker_layers: frozenset[LayerKey]
    connectivity: dict[LayerKey, list[LayerKey]]
    galvanic_layers: frozenset[LayerKey]
    waveguide_layers: frozenset[LayerKey]


# the unified si220 sub-PDK serves both bands
_SI220_BANDS = {"si220_cband": "si220", "si220_oband": "si220"}


@cache
def process_rules(process: str) -> ProcessRules:
    """Layers and templates of one PROCESS (sub-PDK, band)."""
    if process not in PROCESSES:
        raise ValueError(f"PROCESS={process!r}; valid: {', '.join(PROCESSES)}")
    module_name = _SI220_BANDS.get(process, process)
    module = importlib.import_module(f"cspdk.{module_name}")
    LAYER = module.LAYER
    core = LAYER.NITRIDE if hasattr(LAYER, "NITRIDE") else LAYER.WG  # xs core

    heater_templates: list[DeviceTemplate] = []
    connectivity: dict[LayerKey, list[LayerKey]] = {}
    if hasattr(LAYER, "HEATER"):
        WG, HEATER, PAD = L(core), L(LAYER.HEATER), L(LAYER.PAD)
        # CONFIDENCE: HIGH for straight_heater_metal (L=320 → length 320) and heater()
        # (length=150 → 150, no waveguide: the filament span); MEDIUM for the meander/spiral.
        # TODO: straight_heater_meander/spiral_racetrack_heater length is a bounding box
        # (166.358 / 156.302), not the length kwarg; needs a path-length extractor
        # TODO(https://github.com/gdsfactory/cspdk/issues/460): terminal ↔ pin name mismatch: heater() has no logical pins (ports e1/e2) and
        # spiral_racetrack_heater's pins are top/bot; one "l/r" name can't follow all three PCells.
        heater_templates = [
            tpl(
                "straight_heater",
                # PAD leftmost: the terminal lands on the traced PAD net.
                # "l/r" are the electrical pins of straight_heater_metal/_meander (their
                # ports l_e*/r_e* vary with band); left pad first, as gflvs orders pieces
                # along x. heater() calls them e1/e2, the flat spiral top/bot.
                # "o": one WG & HEATER piece spans the PCell's o1..o2, so no port name fits.
                [pin("l/r", PAD & HEATER), port("o", WG & HEATER)],
                [
                    # heater over the waveguide; a waveguide-less heater() falls back to
                    # its filament (HEATER - PAD beyond HEATER_WG_REACH of any WG)
                    par(
                        "length", HEATER & WG | HEATER - PAD - grow(WG, HEATER_WG_REACH)
                    ),
                    # filament between the pads: glues l, o and r into one device;
                    # gflvs compares only parameters the reference netlist names
                    par("span", HEATER - PAD),
                ],
            )
        ]
        # PAD only: the PDK's ("HEATER", "HEATER", "PAD") would short every heater pad to pad
        # TODO(https://github.com/gdsfactory/cspdk/issues/460): tech.CONNECTIVITY ("HEATER", "HEATER", "PAD") shorts every heater
        connectivity = {key(LAYER.PAD): []}

    tracing_layer = LAYER.WG_MARK if module_name == "si_sus" else core  # the xs layer
    return ProcessRules(
        pdk=module.get_pdk(),
        layer_map=LAYER,
        heater_templates=heater_templates,
        waveguide_templates=[
            port_template_from_names(name, *ports)
            for name, ports in WAVEGUIDE_DEVICE_PORTS.get(module_name, {}).items()
        ],
        marker_layers=frozenset({key(LAYER.HEATER)} if heater_templates else ()),
        connectivity=connectivity,
        galvanic_layers=frozenset(connectivity),
        waveguide_layers=frozenset({key(tracing_layer)}),
    )


# ── Default-PROCESS exports ─────────────────────────────────────────
_DEFAULT = process_rules(PROCESS)
LAYER = _DEFAULT.layer_map
LAYER_CONNECTIVITY = _DEFAULT.connectivity
HEATER_TEMPLATES = _DEFAULT.heater_templates
WAVEGUIDE_TEMPLATES = _DEFAULT.waveguide_templates
DEVICE_TEMPLATES = HEATER_TEMPLATES + WAVEGUIDE_TEMPLATES
MARKER_LAYERS = _DEFAULT.marker_layers
NO_MARKER_TEMPLATES: frozenset[str] = frozenset()  # the heater uses HEATER
PARAMETER_EXTRACTORS: dict[tuple[str, str], Callable[[Polygons, float], float]] = {
    ("straight_heater", "length"): bbox_long,
    ("straight_heater", "span"): bbox_long,
}


def _blackboxed(template: DeviceTemplate) -> DeviceTemplate:
    copy = DeviceTemplate()
    copy.CopyFrom(template)
    copy.properties[DEVICE_TEMPLATE_BLACKBOX_PROPERTY] = "true"
    return copy


def build_lvs_config() -> LvsConfig:
    """LvsConfig for PROCESS from the module flags, read at call time."""
    rules = process_rules(PROCESS)
    templates: list[DeviceTemplate] = []
    if ENABLE_DEVICE_EXTRACTION:
        if ENABLE_HEATER_TEMPLATES:
            templates += rules.heater_templates
        if ENABLE_WAVEGUIDE_DEVICE_TEMPLATES:
            templates += rules.waveguide_templates
    if not ENABLE_PARAMETER_CHECK:
        templates = [_blackboxed(template) for template in templates]
    return LvsConfig(
        device_templates=(*templates, *PASSTHROUGH_TEMPLATES),
        netlist_tracer_config=NetlistTracerConfig(
            layer_connectivity=rules.connectivity
        ),
        electrical_connectivity_policies=ElectricalConnectivityPolicies(
            galvanic_layers=rules.galvanic_layers
            if ENABLE_ELECTRICAL_TRACING
            else frozenset(),
            layer_connectivity=rules.connectivity,
            # TODO(gflvs#216): no pin rows. cspdk has no pin layer and PAD (41, 0) is
            # also the routing metal, so a PAD row would make every unlabelled top-cell
            # PAD polygon a pin error. Every sub-PDK LayerMap needs a PAD pin datatype
            # on layer 41 (e.g. PAD_PIN = (41, 2)); then declare
            # pin_layers=(PdkLayer(41, 2, LayerPurpose.PIN),), gated on
            # ENABLE_ELECTRICAL_TRACING like galvanic_layers.
        ),
        # no port rows: the top cell's optical kfactory ports are the top-level ports
        waveguide_connectivity_policies=WaveguideConnectivityPolicies(
            waveguide_layers=rules.waveguide_layers
            if ENABLE_WAVEGUIDE_TRACING
            else frozenset()
        ),
        electrical_device_extraction_config=ElectricalDeviceExtractionConfig(
            galvanic_drawing_layers=template_layers(templates),
            parameter_extractors=PARAMETER_EXTRACTORS,
        ),
        parameter_relative_tolerance=PARAMETER_RELATIVE_TOLERANCE,
        run_mode=LvsRunMode.LVS_RUN_MODE_HIERARCHICAL
        if HIERARCHICAL_RUN
        else LvsRunMode.LVS_RUN_MODE_FLAT,
    )


DEFAULT_LVS_CONFIG = build_lvs_config()
