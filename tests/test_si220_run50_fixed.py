"""Run 50 (October 2026) foundry layers and template cells of the si220 PDK."""

from __future__ import annotations

import math
import tomllib
from functools import partial

import gdsfactory as gf
import jax
import jax.numpy as jnp
import klayout.db as kdb
import numpy as np
import pytest
import sax
from _run50 import template, template_region
from _schematic_checks import schematic_driven_cells

from cspdk.si220 import LAYER, LAYER_VIEWS, PDK, cells, models
from cspdk.si220.config import PATH

# Map each Run 50 template cell to the cspdk call that reproduces it.
YSPLITTERS = {
    f"SOI220_{band}_TE_strip_1x2_Ysplitter": partial(
        cells.ysplitter, cross_section=f"strip_{band}"
    )
    for band in ("cband", "oband")
}
# Number of probe pads (S, G and gates) of each graphene device.
GRAPHENE_PADS = {
    "Bolometer": 3,
    "Bolometer_metallic": 3,
    "Bolometer_no_gate": 2,
    "EAM": 2,
    "PTE": 4,
    "PTE_metallic": 4,
}
GRAPHENE = {
    f"SOI220_cband_TE_strip_SLG_{device}{suffix}": getattr(
        cells, f"graphene_{device.lower()}{suffix.lower()}"
    )
    for device in GRAPHENE_PADS
    for suffix in ("", "_with_GC")
}
GRAPHENE_PAD_LAYERS = [(165, 2), (166, 2)]  # GRAPHENE_PAD1, GRAPHENE_PAD2
PHOTODIODES = {
    "SOI220_PD_FCI300B1_Integrated": cells.photodiode_integrated,
    "SOI220_PD_FCI300B1_Plain": cells.photodiode,
}
LASERS = {
    f"SOI220_{size}_LD_DC1550HP01_Integrated{suffix}": getattr(
        cells, f"laser_{size.lower()}{suffix.lower()}"
    )
    for size in ("Full", "Half")
    for suffix in ("", "_or_GC", "_with_GC")
}
RUN50_CELLS = {
    **YSPLITTERS,
    "SOI220_cband_TE_strip_apodized_GC_focusing_v1p0": (
        cells.grating_coupler_focusing_apodized
    ),
    **GRAPHENE,
    **PHOTODIODES,
    **LASERS,
}

# Template cell: (number of waveguide ports, fibre ports, pad ports).
PORT_COUNTS = {
    **dict.fromkeys(YSPLITTERS, (3, 0, 0)),
    "SOI220_cband_TE_strip_apodized_GC_focusing_v1p0": (1, 1, 0),
    **{
        f"SOI220_cband_TE_strip_SLG_{device}{suffix}": (*optical, pads)
        for device, pads in GRAPHENE_PADS.items()
        for suffix, optical in (("", (2, 0)), ("_with_GC", (0, 2)))
    },
    "SOI220_PD_FCI300B1_Integrated": (1, 0, 2),
    "SOI220_PD_FCI300B1_Plain": (0, 0, 2),
    **{
        name: (1, 0, 0) if name.endswith("Integrated") else (1, 1, 0) for name in LASERS
    },
}


def _cell_name(factory) -> str:
    """The cspdk cell name of ``factory`` (a cell function or a partial of one)."""
    return getattr(factory, "func", factory).__name__


@pytest.fixture(autouse=True)
def activate_pdk() -> None:
    """Use si220 for every layout built in this module."""
    PDK.activate()


def _template_layers(cell: kdb.Cell) -> set[tuple[int, int]]:
    layout = cell.layout()
    return {
        (layout.get_info(index).layer, layout.get_info(index).datatype)
        for index in layout.layer_indexes()
        if not cell.bbox_per_layer(index).empty()
    }


def _component_region(component: gf.Component, layer: tuple[int, int]) -> kdb.Region:
    return component.get_region(layer).merged()


def _point(x: float, y: float) -> kdb.Point:
    return kdb.DPoint(x, y).to_itype(0.001)


def _marker(x: float, y: float) -> kdb.Region:
    """A 2 nm box around (x, y)."""
    return kdb.Region(kdb.Box(_point(x, y), _point(x, y)).enlarged(1))


def _inside(region: kdb.Region, x: float, y: float) -> bool:
    return any(polygon.inside(_point(x, y)) for polygon in region.each())


################
# Layers
################


def test_every_template_layer_is_named() -> None:
    """Every layer drawn in the Run 50 template has a name and a layer view."""
    used = set()
    for cell in template().each_cell():
        used |= _template_layers(cell)
    named = {(layer.layer, layer.datatype) for layer in LAYER}
    viewed = {tuple(view.layer) for view in LAYER_VIEWS.layer_views.values()}
    assert used - named == set()
    assert used - viewed == set()


@pytest.mark.parametrize(
    ("name", "layer"),
    [
        ("LASER_CONTACT", (43, 2)),
        ("LASER_TRENCH", (47, 2)),
        ("PD_AREA", (140, 1)),
        ("LASER_AREA", (143, 1)),
        ("LASER_WG", (144, 1)),
        ("PD_ACTIVE", (147, 1)),
        ("PD_EXCLUSION", (150, 1)),
        ("LASER_EXCLUSION", (151, 1)),
        ("GRAPHENE1", (161, 2)),
        ("GRAPHENE2", (162, 2)),
        ("GRAPHENE_CONTACT1", (163, 2)),
        ("GRAPHENE_CONTACT2", (164, 2)),
        ("GRAPHENE_PAD1", (165, 2)),
        ("GRAPHENE_PAD2", (166, 2)),
        ("GRAPHENE_EXCLUSION", (169, 1)),
        ("GRA_EBL", (60, 0)),
    ],
)
def test_layer_names(name: str, layer: tuple[int, int]) -> None:
    """The Run 50 integration layers use the guideline's layer numbers."""
    assert tuple(getattr(LAYER, name)) == layer
    assert tuple(LAYER_VIEWS.layer_views[name].layer) == layer


def test_lyp_lists_every_layer_view() -> None:
    """The KLayout layer properties are generated from layers.yaml."""
    lyp = (PATH.klayout / "layers.lyp").read_text()
    for name, view in LAYER_VIEWS.layer_views.items():
        layer, datatype = view.layer
        assert f"<source>{layer}/{datatype}@1</source>" in lyp
        label = f"{name} {layer}/{datatype}" if view.layer_in_name else name
        assert f"<name>{label}</name>" in lyp


################
# Template cells
################


def test_run50_cells_are_in_the_pdk() -> None:
    """Each template cell has a public PDK name.

    The written GDS cell is named by gdsfactory after the cspdk cell.
    """
    for name in cells.fixed.__all__:
        assert getattr(cells.fixed, name) is PDK.cells[name]
    for name, factory in RUN50_CELLS.items():
        assert template().cell(name) is not None, name
        cell_name = _cell_name(factory)
        assert cell_name in PDK.cells, cell_name
        assert name not in PDK.cells, name
        component = factory()
        assert component.name.startswith(cell_name), (name, component.name)
        assert "SOI220" not in component.name, (name, component.name)


def test_template_cell_names() -> None:
    """The 22 cell functions reproducing the 23 template cells."""
    assert sorted({_cell_name(f) for f in RUN50_CELLS.values()}) == sorted(
        [
            "ysplitter",
            "grating_coupler_focusing_apodized",
            *(
                f"graphene_{device}{suffix}"
                for device in (
                    "bolometer",
                    "bolometer_metallic",
                    "bolometer_no_gate",
                    "eam",
                    "pte",
                    "pte_metallic",
                )
                for suffix in ("", "_with_gc")
            ),
            "photodiode",
            "photodiode_integrated",
            *(
                f"laser_{size}{suffix}"
                for size in ("full", "half")
                for suffix in ("", "_or_gc", "_with_gc")
            ),
        ]
    )


@pytest.mark.parametrize("factory", LASERS.values())
def test_laser_tip_length(factory) -> None:
    """Extending the tip west leaves the bonded site and output unchanged."""
    nominal = factory()
    longer = factory(tip_length=130)
    assert longer.ports["o1"].center == nominal.ports["o1"].center
    for layer in (LAYER.FLOORPLAN, LAYER.LASER_TRENCH, LAYER.LASER_CONTACT):
        assert (nominal.get_region(layer) ^ longer.get_region(layer)).is_empty()
    wg = longer.get_region(LAYER.WG, merge=True)
    assert wg.count() == 1
    if factory.__name__.endswith("_or_gc"):
        assert longer.ports["o2"].x == pytest.approx(nominal.ports["o2"].x - 30)
    else:
        tip = nominal.get_region(LAYER.WG).bbox().left
        added = kdb.Region(kdb.Box(tip - 30000, -110, tip, 110))
        assert (wg ^ nominal.get_region(LAYER.WG) ^ added).is_empty()


@pytest.mark.parametrize(
    "factory", [cells.laser_full_with_gc, cells.laser_half_with_gc]
)
def test_laser_grating_height(factory) -> None:
    """Changing the fibre row lengthens the straight between the two bends."""
    c = factory(grating_height=925)
    assert c.ports["o2"].y == 925
    assert c.ports["o1"].center == factory().ports["o1"].center
    assert c.get_region(LAYER.WG, merge=True).count() == 1
    assert (
        c.get_region(LAYER.GRA) ^ factory().get_region(LAYER.GRA).moved(0, 125000)
    ).is_empty()


def test_laser_grating_follows_frame_height(monkeypatch) -> None:
    """A shorter frame must constrain the grating even below the usual die edge."""
    from cspdk.si220.cells import lasers

    frame = gf.Component()
    frame.shapes(LAYER.FLOORPLAN).insert(kdb.DBox(-2750, -1200, 2750, 1200))
    monkeypatch.setattr(lasers, "die_half", lambda: frame)
    with pytest.raises(ValueError, match="outside the die"):
        lasers._laser_die(True, 100, grating_height=1190)


def test_laser_access_must_fit() -> None:
    """Keep the tip in the trench and the test grating on the die."""
    with pytest.raises(ValueError, match="tip_length"):
        cells.laser_full(tip_length=0)
    with pytest.raises(ValueError, match="outside the die"):
        cells.laser_half_or_gc(tip_length=1900)
    with pytest.raises(ValueError, match="both 30"):
        cells.laser_full_with_gc(grating_height=50)
    with pytest.raises(ValueError, match="outside the die"):
        cells.laser_half_with_gc(grating_height=2450)


def test_ysplitter_selects_the_band() -> None:
    """The input strip width follows the band and rib geometry is unsupported."""
    assert cells.ysplitter().ports["o1"].width == 0.45
    assert cells.ysplitter(cross_section="strip_oband").ports["o1"].width == 0.4
    with pytest.raises(ValueError, match="strip"):
        cells.ysplitter(cross_section="rib_cband")


@pytest.mark.parametrize("cross_section", ["strip_cband", "strip_oband"])
def test_ysplitter_resized_arms(cross_section: str) -> None:
    """The two arms form one symmetric polygon with ports on its three ends."""
    c = cells.ysplitter(cross_section, length=55, output_pitch=24)
    wg = c.get_region(LAYER.WG, merge=True)
    assert wg.count() == 1
    assert (wg ^ wg.transformed(kdb.Trans.M0)).is_empty()
    assert not c.insts
    for name, y in (("o1", 0), ("o2", 12), ("o3", -12)):
        x = 0 if name == "o1" else 55
        assert c.ports[name].center == (x, y)
        (face,) = wg.edges().interacting(_marker(x, y)).each()
        assert face.length() * c.kcl.dbu == pytest.approx(c.ports[name].width)

    # A resized splitter is drawable, but has no Run 50 cutback data.
    s = models.ysplitter(**c.settings.model_dump())
    assert all(np.isnan(t) for t in s.values())
    circuit = gf.Component()
    splitter = circuit << c
    circuit.add_ports(splitter.ports)
    simulate, _ = sax.circuit(circuit.get_netlist(), models=PDK.models)
    assert np.isnan(simulate()["o1", "o2"])


@pytest.mark.parametrize("cross_section", ["strip_cband", "strip_oband"])
def test_ysplitter_odd_pitch(cross_section: str) -> None:
    """Both edges of the output face must snap with the port centre."""
    c = cells.ysplitter(cross_section, output_pitch=19.999)
    edges = c.get_region(LAYER.WG).edges()
    for name in ("o2", "o3"):
        port = c.ports[name]
        (face,) = edges.interacting(_marker(port.dx, port.dy)).each()
        assert face.length() == port.iwidth
        assert face.bbox().center().y == port.iy


def test_ysplitter_rejects_invalid_geometry() -> None:
    """Keep the outputs separate and respect the strip bend radius."""
    with pytest.raises(ValueError, match="length"):
        cells.ysplitter(length=0)
    with pytest.raises(ValueError, match="output gap"):
        cells.ysplitter(output_pitch=0.64)
    with pytest.raises(ValueError, match="radius"):
        cells.ysplitter(length=5)


@pytest.mark.parametrize("name", sorted(RUN50_CELLS))
def test_cell_matches_template(name: str) -> None:
    """The cell is the template cell: the XOR on every layer is empty."""
    component = RUN50_CELLS[name]()
    assert component.kcl.dbu == template().dbu
    layers = _template_layers(template().cell(name))
    layers |= {
        (info.layer, info.datatype)
        for info in (component.kcl.get_info(i) for i in component.kcl.layer_indexes())
        if not component.bbox(component.kcl.layer(info)).empty()
    }
    for layer in sorted(layers):
        xor = _component_region(component, layer) ^ template_region(name, layer)
        assert xor.is_empty(), (name, layer)


@pytest.mark.parametrize("name", sorted(RUN50_CELLS))
def test_port_counts_and_names(name: str) -> None:
    """Waveguide ports, then fibre ports, are o1, o2, ...; pad ports are e1, ...

    Within each kind the ports are numbered clockwise from the west.
    """
    component = RUN50_CELLS[name]()
    optical = [p for p in component.ports if p.port_type == "optical"]
    fiber = [p for p in component.ports if p.port_type == "vertical_te"]
    electrical = [p for p in component.ports if p.port_type == "electrical"]
    assert (len(optical), len(fiber), len(electrical)) == PORT_COUNTS[name]
    assert len(component.ports) == sum(PORT_COUNTS[name])

    def names(ports):
        return [p.name for p in gf.port.sort_ports_clockwise(ports)]

    assert names(optical) + names(fiber) == [
        f"o{i}" for i in range(1, len(optical) + len(fiber) + 1)
    ]
    assert names(electrical) == [f"e{i}" for i in range(1, len(electrical) + 1)]


@pytest.mark.parametrize("name", sorted(RUN50_CELLS))
def test_waveguide_ports_sit_on_waveguide_ends(name: str) -> None:
    """Each waveguide port is the centre of a waveguide end of the port's width."""
    component = RUN50_CELLS[name]()
    band = "oband" if "_oband_" in name else "cband"
    waveguide = template_region(name, (3, 0))
    edges = waveguide.edges()
    for port in component.ports:
        if port.port_type != "optical":
            continue
        assert port.info["cross_section"] == f"strip_{band}"
        assert port.width == gf.get_cross_section(f"strip_{band}").width
        assert (port.layer_info.layer, port.layer_info.datatype) == (3, 0)
        x, y = port.center
        angle = math.radians(port.orientation)
        dx, dy = round(math.cos(angle)), round(math.sin(angle))
        # The waveguide end: an edge across the port, centred on it, of its width.
        end = [e.to_dtype(0.001) for e in edges.interacting(_marker(x, y))]
        assert len(end) == 1, (name, port.name, end)
        edge = end[0]
        assert edge.length() == pytest.approx(port.width, abs=1e-6)
        assert ((edge.p1.x + edge.p2.x) / 2, (edge.p1.y + edge.p2.y) / 2) == (
            pytest.approx(x, abs=1e-6),
            pytest.approx(y, abs=1e-6),
        )
        assert edge.dx() * dx + edge.dy() * dy == 0  # across the port direction
        # Silicon just behind the port, none just in front of it.
        assert _inside(waveguide, x - dx * 0.001, y - dy * 0.001), (name, port.name)
        assert not _inside(waveguide, x + dx * 0.001, y + dy * 0.001), (name, port.name)


@pytest.mark.parametrize("name", sorted(RUN50_CELLS))
def test_fiber_ports_sit_on_grating_centres(name: str) -> None:
    """A fibre port is at the centre of a grating's teeth, facing away from it."""
    component = RUN50_CELLS[name]()
    teeth = template_region(name, (6, 0))
    gratings = list(teeth.sized(2000).merged().each())
    for port in component.ports:
        if port.port_type != "vertical_te":
            continue
        point = _point(*port.center)
        grating = [g for g in gratings if g.inside(point)]
        assert len(grating) == 1, (name, port.name)
        box = (teeth & kdb.Region(grating[0])).bbox().to_dtype(0.001)
        assert port.center == (
            pytest.approx(box.center().x, abs=0.001),
            pytest.approx(box.center().y, abs=0.001),
        )
        assert (port.layer_info.layer, port.layer_info.datatype) == (6, 0)


def _pad_layers(name: str) -> list[tuple[int, int]]:
    """The layers of the probe pads of cell ``name``."""
    return GRAPHENE_PAD_LAYERS if name in GRAPHENE else [(41, 0)]


@pytest.mark.parametrize("name", sorted(PHOTODIODES.keys() | GRAPHENE.keys()))
def test_pad_ports_sit_on_pad_edges(name: str) -> None:
    """Each pad port spans the outer edge of a pad on its own layer.

    Every pad has exactly one port: the pads are found from the template geometry.
    """
    component = RUN50_CELLS[name]()
    ports = list(component.ports.filter(port_type="electrical"))
    pads_with_ports = set()
    for port in ports:
        layer = (port.layer_info.layer, port.layer_info.datatype)
        assert layer in _pad_layers(name), (name, port.name)
        pads = template_region(name, layer)
        x, y = port.center
        edge = [e.to_dtype(0.001) for e in pads.edges().interacting(_marker(x, y))]
        assert len(edge) == 1, (name, port.name)
        assert edge[0].length() == pytest.approx(port.width), (name, port.name)
        angle = math.radians(port.orientation)
        dx, dy = round(math.cos(angle)), round(math.sin(angle))
        assert edge[0].dx() * dx + edge[0].dy() * dy == 0  # across the port
        assert _inside(pads, x - dx, y - dy), (name, port.name)
        assert not _inside(pads, x + dx, y + dy), (name, port.name)
        (pad,) = (p for p in pads.each() if p.inside(_point(x - dx, y - dy)))
        pads_with_ports.add((layer, pad.bbox().to_s()))
    n_pads = sum(template_region(name, layer).count() for layer in _pad_layers(name))
    assert len(pads_with_ports) == len(ports) == n_pads, name


@pytest.mark.parametrize("name", sorted(PHOTODIODES))
def test_photodiode_pad_ports(name: str) -> None:
    """e1 (cathode) is above e2 (anode)."""
    component = RUN50_CELLS[name]()
    assert component.ports["e1"].center[1] > component.ports["e2"].center[1]


@pytest.mark.parametrize("name", sorted(GRAPHENE))
def test_graphene_pad_ports_face_away_from_the_waveguide(name: str) -> None:
    """The pads beside the waveguide (x = 0) have their port on the far edge.

    Nothing is drawn on PAD: the design rules keep it 50 um from the graphene
    exclusion zone, so the ports stay on GRAPHENE_PAD1/2.
    """
    component = RUN50_CELLS[name]()
    for port in component.ports.filter(port_type="electrical"):
        x, _ = port.center
        assert port.orientation == (180 if x < 0 else 0), (name, port.name)
    assert template_region(name, (41, 0)).is_empty()


def test_graphene_pad_ports_route_on_their_own_layer() -> None:
    """A route on the pad's layer connects to a graphene pad port in the netlist."""
    c = gf.Component()
    device = c.add_ref(cells.graphene_eam(), name="eam")
    for name, dx in (("e1", -200), ("e2", 200)):
        port = device.ports[name]
        xs = gf.get_cross_section(
            "metal_routing", layer=port.layer_info.name, width=port.width
        )
        lead = c << gf.components.straight(length=10, cross_section=xs)
        lead.move((port.center[0] + dx, port.center[1]))
        end = lead.ports["e2"] if dx < 0 else lead.ports["e1"]
        gf.routing.route_bundle_electrical(c, [port], [end], cross_section=xs)
    connected = {p for net in c.get_netlist()["nets"] for p in net.values()}
    assert {"eam,e1", "eam,e2"} <= connected


def test_no_model_cells_are_listed_in_pyproject() -> None:
    """GDSFactory+ expects no model only for the cells listed in pyproject.toml."""
    with (PATH.repo / "pyproject.toml").open("rb") as f:
        expected = set(
            tomllib.load(f)["tool"]["gdsfactoryplus"]["pdk"]["cells_no_model_expected"]
        )
    for factory in RUN50_CELLS.values():
        name = _cell_name(factory)
        assert (name in PDK.models) != (name in expected), name


################
# Y-splitter models
################


@pytest.mark.parametrize(
    ("cross_section", "wl", "loss_per_unit_dB"),
    [("strip_cband", 1.55, 4.0123), ("strip_oband", 1.31, 4.5006)],
)
def test_ysplitter_model_matches_measured_loss(
    cross_section: str, wl: float, loss_per_unit_dB: float
) -> None:
    """Each output carries the measured cut-back loss per splitter, flat in wl."""
    model = PDK.models["ysplitter"]
    assert model is models.ysplitter
    s = model(wl=jnp.array([wl - 0.05, wl, wl + 0.05]), cross_section=cross_section)
    for out in ("o2", "o3"):
        loss = -10 * np.log10(np.abs(np.asarray(s["o1", out])) ** 2)
        assert loss == pytest.approx(np.full(3, loss_per_unit_dB), abs=1e-4)
        assert np.allclose(s["o1", out], s[out, "o1"])
    assert np.allclose(s["o1", "o2"], s["o1", "o3"])
    assert set(model(cross_section=cross_section).keys()) == {
        ("o1", "o2"),
        ("o1", "o3"),
        ("o2", "o1"),
        ("o3", "o1"),
    }


@pytest.mark.parametrize("cross_section", ["strip_cband", "strip_oband"])
def test_ysplitter_geometry_sweep(cross_section: str) -> None:
    """A JIT sweep uses the measured loss only at the template dimensions."""
    model = jax.jit(partial(models.ysplitter, cross_section=cross_section))
    settings = {
        "length": jnp.array([40.0, 55.0, 40.0]),
        "output_pitch": jnp.array([20.0, 20.0, 24.0]),
    }
    for value in model(**settings).values():
        np.testing.assert_array_equal(np.isnan(value), [False, True, True])
    # A supplied excess loss allows an ideal split for all three geometries.
    for value in model(**settings, loss_dB=0.0).values():
        np.testing.assert_allclose(np.abs(value) ** 2, np.full(3, 0.5))


def test_ysplitter_custom_strip() -> None:
    """A wider strip is outside the measured template even at nominal pitch."""
    nominal = {"cross_section": "strip_oband", "settings": {}}
    expected = models.ysplitter(cross_section="strip_oband")["o1", "o2"]
    for spec in (nominal, gf.get_cross_section("strip_oband")):
        result = models.ysplitter(wl=[1.30, 1.31], cross_section=spec)
        np.testing.assert_allclose(result["o1", "o2"], [expected, expected])

    xs = gf.get_cross_section("strip_cband", width=0.5)
    c = cells.ysplitter(cross_section=xs)
    for spec in (xs, c.settings.cross_section, "rib_cband"):
        assert np.isnan(models.ysplitter(cross_section=spec)["o1", "o2"])


@pytest.mark.parametrize("name", sorted(YSPLITTERS))
def test_ysplitter_schematic_links_its_model(name: str) -> None:
    """The splitter schematic points GDSFactory+ to the splitter's SAX model."""
    component = YSPLITTERS[name]()
    # Ge-on-Si also registers a ysplitter in kfactory's global namespace.
    schematic = dict(schematic_driven_cells(PDK))["ysplitter"].get_schematic()
    (entry,) = schematic.info["models"]
    assert entry["name"] == "ysplitter"
    assert entry["module"] == "cspdk.si220.models"
    assert entry["port_order"] == [p.name for p in component.ports]
    assert entry["params"] == {
        "cross_section": "cross_section",
        "length": "length",
        "output_pitch": "output_pitch",
    }
    model = PDK.models[entry["name"]]
    settings = {param: component.settings[k] for k, param in entry["params"].items()}
    assert np.isfinite(model(**settings)["o1", "o2"])
    for key in ("length", "output_pitch"):
        assert np.isnan(model(**{**settings, key: 50.0})["o1", "o2"])
