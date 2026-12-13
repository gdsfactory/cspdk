"""Check the layer names seen when opening exported GDS in KLayout."""

import subprocess
import sys
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import pytest
from klayout.lay import LayoutView

from cspdk import (
    ge_on_si,
    si220,
    si220_ebeam_event,
    si220_student,
    si340,
    si500,
    si_sus,
    sin200,
    sin300,
)

SHIPPED_TECH = (si220, si340, si500, sin300)
YAML_ONLY = (ge_on_si, si_sus, si220_ebeam_event, si220_student, sin200)


@pytest.mark.parametrize("platform", SHIPPED_TECH + YAML_ONLY, ids=lambda p: p.__name__)
def test_exported_layer_names(platform, tmp_path):
    """Resolve the layers of a real straight through the platform's viewer properties."""
    gf.clear_cache()
    pdk = platform.PDK
    pdk.activate()
    views = pdk.get_layer_views()
    paths = platform.PATH
    if platform in SHIPPED_TECH:
        technology = kdb.Technology()
        technology.load(str(paths.lyt))
        lyp = Path(technology.eff_layer_properties_file())
        assert lyp == paths.lyp
    else:
        lyp = views.to_lyp(tmp_path / "layers.lyp")

    gds = pdk.cells["straight"]().write_gds(gdspath=tmp_path / "straight.gds")
    viewer = LayoutView()
    viewer.load_layout(str(gds))
    viewer.load_layer_props(str(lyp))
    names = {}
    for node in viewer.each_layer():
        layer, datatype = node.source_layer, node.source_datatype
        names[layer, datatype] = node.name.removesuffix(f" {layer}/{datatype}")
    assert names == {v.layer: name for name, v in views.layer_views.items()}
    assert {tuple(layer) for layer in pdk.layers} <= names.keys()

    drawn = viewer.active_cellview().layout().layer_infos()
    assert drawn
    for layer in drawn:
        pair = (layer.layer, layer.datatype)
        assert names[pair] == pdk.get_layer_name(pair)


@pytest.mark.parametrize("platform", (*SHIPPED_TECH, si_sus), ids=lambda p: p.__name__)
def test_technology_output_paths(platform):
    """The public paths match the filenames written by the technology generator."""
    paths = platform.PATH
    assert paths.tech == paths.klayout
    assert paths.lyt == paths.klayout / "tech.lyt"
    assert paths.lyp == paths.klayout / "layers.lyp"


def test_late_pdk_import_preserves_si340_masks(tmp_path):
    """A late import must not reuse a layer index from an inactive platform."""
    # Import order matters. Pytest collection has already loaded all nine PDKs.
    script = """
import sys
from cspdk import si340, si500, sin300
si340.PDK.activate()
from cspdk import sin200
for platform in (si340, si500, sin200, sin300):
    platform.PDK.activate()
    platform.cells.coupler()

from cspdk import si220
si220.PDK.activate()
from cspdk import si220_ebeam_event
si220_ebeam_event.PDK.activate()
from cspdk import ge_on_si, si220_student, si_sus
import kfactory as kf

for platform in (si_sus, ge_on_si, si220_student, si340):
    platform.PDK.activate()
    for layer in platform.PDK.layers:
        info = kf.kcl.layout.get_info(int(layer))
        assert (info.layer, info.datatype) == tuple(layer), (layer, info)
        assert info.name == layer.name, (layer, info)

grating = si340.cells.grating_coupler_rectangular()
grating.write_gds(sys.argv[1])
assert grating.to_dict(with_ports=True)["ports"]["o2"]["layer"] == "GRA"

# A switch that retains these live masks must still restore empty slots,
# even when another layout has registered them in the opposite order.
si220_student.PDK.activate()
layout = kf.kcl.layout
first, second = si220.LAYER.GRAPHENE1, si220.LAYER.GRAPHENE2
for slot, mask in ((first, second), (second, first)):
    assert not layout.is_valid_layer(int(slot))
    layout.insert_layer_at(int(slot), kf.kdb.LayerInfo(*mask))
si220.PDK.activate()
for layer in (first, second):
    info = layout.get_info(int(layer))
    assert (info.layer, info.datatype) == tuple(layer)
assert set(grating.layers) == {(3, 0), (5, 0), (6, 0)}
"""
    path = tmp_path / "grating.gds"
    subprocess.run([sys.executable, "-c", script, str(path)], check=True)
    layout = kdb.Layout()
    layout.read(str(path))
    top = layout.top_cell()
    masks = {
        (info.layer, info.datatype): kdb.Region(
            top.begin_shapes_rec(layout.layer(info))
        )
        for info in layout.layer_infos()
    }
    assert {pair for pair, region in masks.items() if not region.is_empty()} == {
        (3, 0),
        (5, 0),
        (6, 0),
    }
    assert masks[6, 0].count() == 60


def test_imported_geometry_protects_occupied_layer():
    """An imported SiN300 cell can occupy the index reserved for Si220 WG."""
    script = """
import sys
import gdsfactory as gf
import pytest
from cspdk import ge_on_si

ge_on_si.PDK.activate()
reference = gf.import_gds(sys.argv[1])
original = reference.get_region((204, 0)).merged()
assert not original.is_empty()
from cspdk import si220

with pytest.raises(RuntimeError, match=r"WG .*3/0.*204/0"):
    si220.PDK.activate()
assert gf.get_active_pdk() is ge_on_si.PDK
assert (reference.get_region((204, 0)) ^ original).is_empty()
"""
    fixture = (
        Path(__file__).parent
        / "fixtures/foundry/sin300/SiN300_PD_FCI300B1_Integrated.gds"
    )
    subprocess.run([sys.executable, "-c", script, str(fixture)], check=True)
