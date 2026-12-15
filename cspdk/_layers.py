"""Register all CORNERSTONE layer maps before activating any one platform.

KFactory assigns layout indices when each map class is defined. Activating
another PDK frees unused indices. A later class definition could then bind an
existing index to a different GDS layer and redirect geometry on reactivation.
Keep these declarations together so switching platforms preserves the mapping.
"""

import kfactory as kf
from gdsfactory.pdk import Pdk
from gdsfactory.technology import LayerMap
from gdsfactory.typings import Layer


class CornerstonePdk(Pdk):
    """Protect mask assignments when imported geometry occupies a reused index."""

    def activate(self, force: bool = False) -> None:
        """Reject live layer conflicts before changing the active PDK."""
        layout = kf.kcl.layout
        empty_conflicts = {}
        for layer in self.layers or ():
            index = int(layer)
            if not layout.is_valid_layer(index):
                continue
            info = layout.get_info(index)
            if (info.layer, info.datatype) == tuple(layer):
                continue
            if any(not cell.shapes(index).is_empty() for cell in layout.each_cell()):
                raise RuntimeError(
                    f"Cannot activate {self.name}. {layer.name} "
                    f"({layer.layer}/{layer.datatype}) would use layout index {index}, "
                    f"which contains geometry on {info.layer}/{info.datatype}. "
                    "Activate the PDK in a fresh process before importing geometry."
                )
            empty_conflicts[index] = layer

        # GDSFactory cannot restore two occupied indices swapped within the
        # same map. Only reassign empty slots, without duplicating any mask.
        for layer in empty_conflicts.values():
            existing = layout.find_layer(*layer)
            if existing is not None and existing not in empty_conflicts:
                raise RuntimeError(
                    f"Cannot activate {self.name}. {layer.name} "
                    f"({layer.layer}/{layer.datatype}) already exists at index "
                    f"{existing}. Activate the PDK in a fresh process."
                )
        for index in empty_conflicts:
            layout.set_info(index, kf.kdb.LayerInfo())
        for index, layer in empty_conflicts.items():
            layout.set_info(index, kf.kdb.LayerInfo(*layer, layer.name))
        super().activate(force=force)


def register_layers(layers: type[LayerMap]) -> None:
    """Restore pruned layer slots before the platform builds its stack and views."""
    layout = kf.kcl.layout
    for layer in layers:
        index = int(layer)
        if not layout.is_valid_layer(index) and layout.find_layer(*layer) is None:
            layout.insert_layer_at(index, kf.kdb.LayerInfo(*layer, layer.name))


class Si220Layers(LayerMap):
    """Layer map for Cornerstone technology."""

    WG: Layer = (3, 0)  # type: ignore
    WG_DF: Layer = (4, 0)  # type: ignore
    SLAB: Layer = (5, 0)  # type: ignore
    FLOORPLAN: Layer = (99, 0)  # type: ignore
    HEATER: Layer = (39, 0)  # type: ignore
    GRA: Layer = (6, 0)  # type: ignore
    GRA_EBL: Layer = (60, 0)  # type: ignore
    LBL: Layer = (100, 0)  # type: ignore
    PAD: Layer = (41, 0)  # type: ignore

    # Integration layers of the Run 50 template, named after the CORNERSTONE 50th
    # call design guideline, section 5.2 (pp. 19-20) and Table 6 (pp. 21-22).
    # Integrated laser die (DC1550HP01)
    LASER_CONTACT: Layer = (43, 2)  # type: ignore  # laser bottom contacts (Ti/Pt/Au)
    LASER_TRENCH: Layer = (47, 2)  # type: ignore  # laser trench etch
    # Table 6 labels 143/1 "Physical PD Area"; section 5.2 and the template use it
    # for the physical laser area (the laser top n-contact).
    LASER_AREA: Layer = (143, 1)  # type: ignore  # information only
    LASER_WG: Layer = (144, 1)  # type: ignore  # laser waveguide, information only
    LASER_EXCLUSION: Layer = (151, 1)  # type: ignore  # laser exclusion zone
    # Flip-chip photodiode (FCI-InGaAs-300B1), information only
    PD_AREA: Layer = (140, 1)  # type: ignore  # physical PD area
    PD_ACTIVE: Layer = (147, 1)  # type: ignore  # PD active area
    PD_EXCLUSION: Layer = (150, 1)  # type: ignore  # PD exclusion zone
    # Graphene (single-layer graphene, SLG). The names of 163/2-166/2 follow
    # Table 6, which matches the template geometry: 163/2 and 164/2 are the narrow
    # Au strips on the 1st and 2nd graphene, 165/2 and 166/2 the Au/Ti pads that
    # feed them. Section 5.2 calls them "Au/Ti Metallization", "Au/Graphene
    # Metallization", "1st SLG Contact Pad" and "2nd SLG Contact Pad".
    GRAPHENE1: Layer = (161, 2)  # type: ignore  # 1st graphene channel formation
    GRAPHENE2: Layer = (162, 2)  # type: ignore  # 2nd graphene channel formation
    GRAPHENE_CONTACT1: Layer = (163, 2)  # type: ignore  # 1st Au/graphene contacts
    GRAPHENE_CONTACT2: Layer = (164, 2)  # type: ignore  # 2nd Au/graphene contacts
    GRAPHENE_PAD1: Layer = (165, 2)  # type: ignore  # 1st Au/Ti metallization (pads)
    GRAPHENE_PAD2: Layer = (166, 2)  # type: ignore  # 2nd Au/Ti metallization (pads)
    GRAPHENE_EXCLUSION: Layer = (169, 1)  # type: ignore  # graphene exclusion zone

    # labels for gdsfactory
    LABEL_SETTINGS: Layer = (100, 0)  # type: ignore
    LABEL_INSTANCE: Layer = (101, 0)  # type: ignore
    routing_error_marker: Layer = (1000, 0)  # type: ignore


class Si220EbeamEventLayers(LayerMap):
    """Layer map. Design layers are WG, EXPOSURE and GRA."""

    WG: Layer = (3, 0)  # waveguide cores, light field
    TRENCH_TMP: Layer = (3, 1)  # foundry temporary layer: do not draw
    EXPOSURE: Layer = (4, 0)  # e-beam exposure, dark field (extra etch allowed)
    GRA: Layer = (6, 0)  # grating teeth
    FLOORPLAN: Layer = (99, 0)

    # labels for gdsfactory
    LABEL_SETTINGS: Layer = (100, 0)
    LABEL_INSTANCE: Layer = (101, 0)
    routing_error_marker: Layer = (1000, 0)


class Si220StudentLayers(LayerMap):
    """Draw protected ribs on WG and additional etch on ETCH or LBL."""

    WG: Layer = (3, 0)
    ETCH: Layer = (4, 0)
    FLOORPLAN: Layer = (99, 0)
    LBL: Layer = (100, 0)
    routing_error_marker: Layer = (1000, 0)


class Si340Layers(LayerMap):
    """Layer mapping for Cornerstone Si340 technology."""

    WG: Layer = (3, 0)  # type: ignore
    WG_DF: Layer = (4, 0)  # type: ignore
    SLAB: Layer = (5, 0)  # type: ignore
    GRA: Layer = (6, 0)  # type: ignore
    GRA_EBL: Layer = (60, 0)  # type: ignore
    GRA_END: Layer = (61, 0)  # type: ignore
    HEATER: Layer = (39, 0)  # type: ignore
    PAD: Layer = (41, 0)  # type: ignore
    ISOLATION: Layer = (46, 0)  # type: ignore
    FLOORPLAN: Layer = (99, 0)  # type: ignore
    LBL: Layer = (100, 0)  # type: ignore

    # labels for gdsfactory
    LABEL_SETTINGS: Layer = (100, 0)  # type: ignore
    LABEL_INSTANCE: Layer = (101, 0)  # type: ignore
    routing_error_marker: Layer = (1000, 0)  # type: ignore


class Si500Layers(LayerMap):
    """Layer mapping for Cornerstone technology."""

    WG: Layer = (3, 0)  # type: ignore
    SLAB: Layer = (5, 0)  # type: ignore
    FLOORPLAN: Layer = (99, 0)  # type: ignore
    HEATER: Layer = (39, 0)  # type: ignore
    GRA: Layer = (6, 0)  # type: ignore
    LBL: Layer = (100, 0)  # type: ignore
    PAD: Layer = (41, 0)  # type: ignore

    # labels for gdsfactory
    LABEL_SETTINGS: Layer = (100, 0)  # type: ignore
    LABEL_INSTANCE: Layer = (101, 0)  # type: ignore
    routing_error_marker: Layer = (1000, 0)  # type: ignore


class SuspendedSiLayers(LayerMap):
    """Layer mapping for Cornerstone Suspended Si technology."""

    WG: Layer = (404, 0)
    SLAB: Layer = (405, 0)
    # abstract marker layer (not a foundry mask layer, datatype 10 is ignored
    # by mask prep): marks where the suspended waveguide core lies, since the
    # core itself is the UN-drawn Si between the etch windows on (404, 0)
    WG_MARK: Layer = (404, 10)
    FLOORPLAN: Layer = (99, 0)
    LBL: Layer = (100, 0)

    LABEL_SETTINGS: Layer = (100, 0)
    LABEL_INSTANCE: Layer = (101, 0)
    routing_error_marker: Layer = (1000, 0)


class SiN200Layers(LayerMap):
    """Layer map for Cornerstone SiN200 technology."""

    NITRIDE: Layer = (203, 0)  # type: ignore
    NITRIDE_ETCH: Layer = (204, 0)  # type: ignore
    FLOORPLAN: Layer = (99, 0)  # type: ignore
    HEATER: Layer = (39, 0)  # type: ignore
    LBL: Layer = (100, 0)  # type: ignore
    PAD: Layer = (41, 0)  # type: ignore
    CLAD_OPEN: Layer = (22, 0)  # type: ignore

    # labels for gdsfactory
    LABEL_SETTINGS: Layer = (100, 0)  # type: ignore
    LABEL_INSTANCE: Layer = (101, 0)  # type: ignore
    routing_error_marker: Layer = (1000, 0)  # type: ignore


class SiN300Layers(LayerMap):
    """Layer map for Cornerstone technology."""

    NITRIDE: Layer = (203, 0)  # type: ignore
    NITRIDE_ETCH: Layer = (204, 0)  # type: ignore
    FLOORPLAN: Layer = (99, 0)  # type: ignore
    HEATER: Layer = (39, 0)  # type: ignore
    LBL: Layer = (100, 0)  # type: ignore
    PAD: Layer = (41, 0)  # type: ignore
    CLAD_OPEN: Layer = (22, 0)  # type: ignore

    # Flip-chip photodiode (FCI-InGaAs-300B1), information only: not processed
    # and not DRC-checked (MPW #14 design guidelines 6.2 and 6.3).
    PD_AREA: Layer = (140, 1)  # type: ignore  # physical PD area
    PD_ACTIVE: Layer = (147, 1)  # type: ignore  # PD active area
    PD_EXCLUSION: Layer = (150, 1)  # type: ignore  # PD exclusion zone

    # labels for gdsfactory
    LABEL_SETTINGS: Layer = (100, 0)  # type: ignore
    LABEL_INSTANCE: Layer = (101, 0)  # type: ignore
    routing_error_marker: Layer = (1000, 0)  # type: ignore


class GeOnSiLayers(LayerMap):
    """Layer mapping for Cornerstone Ge-on-Si technology."""

    WG: Layer = (303, 0)
    WG_DF: Layer = (304, 0)
    BLEED: Layer = (98, 0)
    FLOORPLAN: Layer = (99, 0)
    LBL: Layer = (100, 0)

    LABEL_SETTINGS: Layer = (100, 0)
    LABEL_INSTANCE: Layer = (101, 0)
    routing_error_marker: Layer = (1000, 0)
