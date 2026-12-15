"""Foundry geometry, layer-404 DRC and circuit regressions for the si_sus repair."""

from __future__ import annotations

import inspect

import gdsfactory as gf
import jax
import klayout.db as kdb
import numpy as np
import pytest
import sax
from _foundry import FOUNDRY
from _schematic_checks import schematic_driven_cells

from cspdk.si_sus import PDK, cells, models
from cspdk.si_sus.tech import LAYER, TECH

GDS = FOUNDRY / "si_sus"

MIN_GAP = 180  # nm, MPW #7 Table 2, 'CORNERSTONE to bias', layer 404
MIN_FEATURE = 270  # nm


@pytest.fixture(autouse=True)
def activate_pdk():
    """Use si_sus for every layout built in this module."""
    PDK.activate()


def _foundry(name: str) -> kdb.Region:
    layout = kdb.Layout()
    layout.read(str(GDS / f"Suspendedsilicon500nm_3800nm_TE_{name}.gds"))
    return _flat(layout.top_cell().begin_shapes_rec(layout.find_layer(404, 0)))


def _flat(shapes: kdb.RecursiveShapeIterator) -> kdb.Region:
    """Copy the shapes, so the region outlives its layout."""
    region = kdb.Region()
    region.insert(shapes)
    return region


def _etch(component: gf.Component) -> kdb.Region:
    return _flat(component.begin_shapes_rec(gf.get_layer(LAYER.WG)))


def _check_404(region: kdb.Region) -> None:
    """Separate slots, all gaps >= 180nm and all slots >= 270nm wide."""
    assert region.merged().count() == region.count()
    euclid = kdb.Metrics.Euclidian  # codespell:ignore
    gaps = [e.distance() for e in region.space_check(MIN_GAP, False, euclid, 30).each()]
    assert not gaps, f"layer-404 gap {min(gaps)}nm < {MIN_GAP}nm"
    widths = list(region.width_check(MIN_FEATURE, False, euclid, 30).each())
    assert not widths, f"layer-404 feature {widths[0].distance()}nm < {MIN_FEATURE}nm"


def _polar(region: kdb.Region, center: tuple[float, float]) -> np.ndarray:
    """Return (start angle, end angle, r_min, r_max) per slot, sorted by angle."""
    rows = []
    for polygon in region.each():
        pts = np.array([(p.x, p.y) for p in polygon.each_point_hull()]) / 1000
        d = pts - center
        theta = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi)
        r = np.hypot(d[:, 0], d[:, 1])
        rows.append((theta.min(), theta.max(), r.min(), r.max()))
    return np.array(sorted(rows))


def test_straight_matches_foundry():
    """straight(500) has exactly the foundry waveguide's 909 slot pairs."""
    actual = _etch(cells.straight(length=500)).merged()
    reference = _foundry("Waveguide").merged()
    for region in (actual, reference):
        region.move(-region.bbox().left, -region.bbox().bottom)
    assert (actual ^ reference).is_empty()


@pytest.mark.parametrize("width", [1.5, 3.0])
def test_straight_windows_follow_width(width):
    """The 3.5um windows start at the core edges for any core width."""
    for c in (cells.straight(length=20, width=width), cells.taper(width1=width)):
        bbox = _etch(c).bbox()
        assert bbox.top / 1000 == pytest.approx(width / 2 + 3.5)
        assert bbox.bottom / 1000 == pytest.approx(-width / 2 - 3.5)
        inner = _etch(c) & kdb.Region(
            kdb.Box(-(10**6), -500 * width, 10**6, 500 * width)
        )
        assert inner.is_empty()


def test_bend_circular_matches_foundry_wedges():
    """Polar wedges of 0.0075 rad at 0.01375 rad pitch, like the foundry bend."""
    foundry = _polar(_foundry("90_DegreeBend"), (45.0, 0.189))
    bend = _polar(_etch(cells.bend_circular()), (0.0, TECH.radius_sus))
    for slots in (foundry, bend):
        inner = slots[slots[:, 2] < TECH.radius_sus]
        # 1nm vertex snapping is up to 1e-4 rad at the 36.5um inner radius
        np.testing.assert_allclose(inner[:, 1] - inner[:, 0], 0.0075, atol=1e-4)
        np.testing.assert_allclose(np.diff(inner[:, :2].mean(1)), 0.01375, atol=1e-4)
        np.testing.assert_allclose(inner[:, 2:] - [36.5, 40.0], 0, atol=3e-3)
        outer = slots[slots[:, 2] > TECH.radius_sus]
        np.testing.assert_allclose(outer[:, 2:] - [41.5, 45.0], 0, atol=3e-3)
        np.testing.assert_allclose(outer[:, :2], inner[:, :2], atol=1e-4)
    # the foundry's 115th wedge overhangs its port plane; ours stay inside
    assert len(foundry) == 230
    assert len(bend) == 228
    assert bend[:, 0].min() > 3 * np.pi / 2 and bend[:, 1].max() < 2 * np.pi


def test_bend_s_matches_foundry():
    """Same slot count, x-pitch and core-edge curve as the foundry S-bend."""
    reference = _foundry("SBend")
    reference.move(0, -4250)  # foundry o1 center line is at y=4.25
    actual = _etch(cells.bend_s())
    boxes = [sorted(p.bbox() for p in r.each()) for r in (actual, reference)]
    assert len(boxes[0]) == len(boxes[1]) == 144
    for b in boxes:
        lefts = sorted({box.left for box in b})
        np.testing.assert_allclose(np.diff(lefts), 550)
        assert {box.width() for box in b} == {300}

    # Compare both core edges and both outside edges at each slot corner.
    # The foundry starts its first slot at x=0. Our centred pattern leaves
    # 325 nm free at each end, so interpolate in the original coordinates.
    def corners(region: kdb.Region) -> tuple[np.ndarray, np.ndarray]:
        by_x: dict[int, list[int]] = {}
        for polygon in region.each():
            for point in polygon.each_point_hull():
                by_x.setdefault(point.x, []).append(point.y)
        xs = np.array(sorted(by_x))
        edges = np.array([sorted(by_x[x]) for x in xs])
        assert edges.shape == (144, 4)
        return xs, edges

    xs, edges = corners(actual)
    ref_xs, ref_edges = corners(reference)
    np.testing.assert_array_equal(xs, ref_xs + 325)
    for ours, theirs in zip(edges.T, ref_edges.T, strict=True):
        np.testing.assert_allclose(ours, np.interp(xs, ref_xs, theirs), atol=15)


def _boxes(region: kdb.Region) -> list[tuple[int, int, int, int]]:
    return sorted(
        (b.left, b.bottom, b.right, b.top) for b in map(kdb.Polygon.bbox, region.each())
    )


def _gc_ports(c: gf.Component) -> dict:
    return {
        p.name: (p.center, p.width, p.orientation, p.port_type, p.layer)
        for p in c.ports
    }


GC_PORTS = {
    "o1": ((-0.125, 0.0), 1.5, 180.0, "optical", LAYER.WG_MARK),
    "o2": ((331.169, 0.0), 15.0, 0.0, "vertical_te", LAYER.WG_MARK),
}


def test_grating_coupler_matches_foundry():
    """The default parametric grating coupler is the foundry GDS, in place."""
    c = cells.grating_coupler_rectangular()
    ours, theirs = _etch(c), _foundry("GratingCoupler")
    assert (ours ^ theirs).is_empty()
    assert _boxes(ours) == _boxes(theirs)  # same 1552 rectangles, not just area
    assert ours.count() == 1552
    assert _gc_ports(c) == GC_PORTS
    assert c.info.model_dump() == {
        "fiber_angle": 19.0,
        "polarization": "te",
        "wavelength": 3.8,
    }


def _holes(c: gf.Component) -> list[tuple[int, int, int, int]]:
    return [b for b in _boxes(_etch(c)) if b[2] - b[0] == 1150]


def test_grating_coupler_parameters():
    """Changing a parameter changes the drawn geometry, and only that."""
    default = cells.grating_coupler_rectangular()
    fewer = cells.grating_coupler_rectangular(n_holes=(18, 11))
    holes = _holes(fewer)
    assert len(holes) == 18 * 11
    assert len({b[0] for b in holes}) == 18 and len({b[1] for b in holes}) == 11
    # the slots are unchanged; only the hole array differs
    slots = [b for b in _boxes(_etch(fewer)) if b[2] - b[0] == 300]
    assert slots == [b for b in _boxes(_etch(default)) if b[2] - b[0] == 300]
    # the array still starts 4.574um after the taper end; o2 follows its center
    assert min(b[0] for b in holes) == 308744
    center = (308744 + max(b[2] for b in holes)) / 2000
    o2 = fewer.ports["o2"]
    assert o2.center == (center, 0) and o2.width == 15
    assert _gc_ports(fewer)["o1"] == GC_PORTS["o1"]

    wide = cells.grating_coupler_rectangular(hole_size=(1.0, 0.6))
    assert {
        (b[2] - b[0], b[3] - b[1]) for b in _boxes(_etch(wide)) if b[2] - b[0] == 1000
    } == {(1000, 599), (1000, 598)}

    ideal = cells.grating_coupler_rectangular(foundry_artifacts=False)
    assert {b[3] - b[1] for b in _holes(ideal)} == {540}
    assert _etch(ideal).count() == 1552
    assert not (_etch(ideal) ^ _foundry("GratingCoupler")).is_empty()
    _check_404(_etch(fewer))
    _check_404(_etch(ideal))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width_grating": 17.0},
        {"n_holes": (25, 13)},
        {"n_holes": (20, 15)},
        {"n_holes": (0, 13)},
        {"n_holes": (20, 0)},
        {"slot_pitch": 0.0},
        {"slot_pitch": 0.0004},  # rounds to 0nm
        {"slot_pitch": 0.4},  # 100nm tethers
        {"slot_pitch": 0.3},  # slots touch
        {"slot_length": 0.2},  # 200nm slots
        {"slot_width_taper": 0.0},
        {"hole_size": (1.15, 0.2)},  # 198nm holes with the 1nm artefacts
        {"hole_period": (1.2, 1.1)},  # 50nm between hole columns
        {"hole_period": (2.3, 0.5)},  # overlapping hole rows
        {"hole_period": (2.3, 1.19)},  # outer rows 91nm from the grating slots
        {"hole_size": (1.15, 0.545)},  # odd nm, 13 rows: no centered center row
        {"width_grating": 14.0},  # outer holes 131nm from the grating slots
    ],
)
def test_grating_coupler_rejects_invalid(kwargs):
    """Out-of-core holes and (404, 0) rule violations are rejected up front."""
    n_cells = gf.kcl.layout.cells()
    with pytest.raises(ValueError):
        cells.grating_coupler_rectangular(**kwargs)
    assert gf.kcl.layout.cells() == n_cells  # no partial cell left behind


def test_grating_coupler_hole_rows_symmetric():
    """Odd-nm hole heights stay mirror-symmetric with an even number of rows."""
    for artifacts in (True, False):
        c = cells.grating_coupler_rectangular(
            hole_size=(1.15, 0.545), n_holes=(20, 12), foundry_artifacts=artifacts
        )
        holes = set(_holes(c))
        assert len(holes) == 20 * 12
        assert holes == {(x0, -y1, x1, -y0) for x0, y0, x1, y1 in holes}
    holes = _holes(cells.grating_coupler_rectangular())
    assert set(holes) == {(x0, -y1, x1, -y0) for x0, y0, x1, y1 in holes}


def _slots(c: gf.Component) -> set[tuple[int, int, int, int]]:
    return {b for b in _boxes(_etch(c)) if b[2] - b[0] == 300}


@pytest.mark.parametrize(
    "kwargs,n_artifact_slots",
    [
        ({}, 4),  # the first taper pair and the foundry pair at x=136.95um
        ({"length_taper": 290.0}, 2),  # only the first taper pair
        ({"width_grating": 15.5}, 2),
        ({"length_input": 4.72}, 2),
    ],
)
def test_grating_coupler_slot_artifact_only_on_foundry_taper(kwargs, n_artifact_slots):
    """The 1nm slot artefact at x=136.95um is not copied onto other tapers."""
    real = _slots(cells.grating_coupler_rectangular(**kwargs))
    ideal = _slots(cells.grating_coupler_rectangular(foundry_artifacts=False, **kwargs))
    assert len(real - ideal) == len(ideal - real) == n_artifact_slots


def test_grating_coupler_optical_targets():
    """Wavelength and fiber_angle are recorded in info and leave geometry alone."""
    c = cells.grating_coupler_rectangular(wavelength=3.5, fiber_angle=15.0)
    assert c.info["wavelength"] == 3.5 and c.info["fiber_angle"] == 15.0
    assert (_etch(c) ^ _etch(cells.grating_coupler_rectangular())).is_empty()


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("straight", {"length": 37.3}),
        ("bend_circular", {}),
        ("bend_circular", {"radius": TECH.radius_min_sus}),
        ("bend_circular", {"angle": -90}),
        ("bend_euler", {}),
        ("bend_s", {}),
        ("bend_s", {"size": (20.0, -1.8)}),
        ("taper", {"width1": 1.5, "width2": 6.0, "length": 20.0}),
        ("grating_coupler_rectangular", {}),
    ],
)
def test_cell_404_rules(name, kwargs):
    """Every cell meets the layer-404 gap and feature minima."""
    _check_404(_etch(getattr(cells, name)(**kwargs)))


def _junction(first: gf.Component, second: gf.Component) -> kdb.Region:
    c = gf.Component()
    a = c << first
    b = c << second
    optical = [p for p in a.ports if p.port_type == "optical"]
    b.connect("o1", optical[-1])
    return _etch(c)


LENGTHS = np.r_[np.linspace(0.3, 3.0, 28), [9.99, 10.0, 37.3, 123.456, 500.0]]


@pytest.mark.parametrize("length", LENGTHS)
def test_junction_gaps(length):
    """Abutting cells keep >= 180nm between their slots for any straight length."""
    s = cells.straight(length=float(length))
    taper = cells.taper(length=float(length) + 1, width2=3.0)
    pairs = [
        (s, s),
        (s, cells.straight(length=float(length) + 0.137)),
        (s, taper),
        (taper, cells.straight(length=float(length), width=3.0)),
        (cells.grating_coupler_rectangular(), s),
        (cells.bend_circular(), cells.bend_circular()),
    ]
    for other in (cells.bend_circular(), cells.bend_euler(), cells.bend_s()):
        pairs += [(s, other), (other, s)]
    for first, second in pairs:
        _check_404(_junction(first, second))


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("straight", {"length": 30.0}),
        ("taper", {"length": 30.0, "width2": 8.0}),
        ("bend_s", {}),
    ],
)
def test_no_unslotted_window(name, kwargs):
    """Inside the 3.5um windows, only tether-sized Si (< 0.7um) is left."""
    c = getattr(cells, name)(**kwargs)
    core = kdb.Region(c.begin_shapes_rec(gf.get_layer(LAYER.WG_MARK))).merged()
    xmax = c.ports["o2"].center[0] * 1000
    clip = kdb.Region(kdb.Box(0, -(10**6), int(xmax), 10**6))
    windows = (core.sized(3300) & clip) - core.sized(50)
    leftover = (windows - _etch(c)).merged()
    assert not leftover.is_empty()
    assert max(p.bbox().width() for p in leftover.each()) < 700


def test_bend_euler_checks_local_radius():
    """A nominal-20um euler bend dips to ~14um and violates radius_min."""
    with pytest.raises(ValueError, match="radius_min"):
        cells.bend_euler(radius=TECH.radius_min_sus)


@pytest.mark.parametrize("width", [0.178, 16.002])
def test_suspended_width_limits(width):
    """The core sets the gap between the windows and must also fit the undercut."""
    xs = gf.get_cross_section("xs_sus", width=width)
    for kwargs in ({"width": width}, {"cross_section": xs}):
        with pytest.raises(ValueError, match="suspended width"):
            cells.straight(**kwargs)
    for kwargs in ({"width1": width}, {"width2": width}):
        with pytest.raises(ValueError, match="suspended width"):
            cells.taper(**kwargs)


@pytest.mark.parametrize("width", [0.18, 16.0])
def test_suspended_width_boundaries(width):
    """Both limits are inclusive and a matching straight and taper join cleanly."""
    xs = gf.get_cross_section("xs_sus", width=width)
    straight = cells.straight(length=20, cross_section=xs)
    taper = cells.taper(width1=width, width2=1.5, length=50)
    assert straight.ports["o2"].width == pytest.approx(width)
    _check_404(_junction(straight, taper))


def test_routing_defaults():
    """Routes use circular bends and the 75um suspended-waveguide spacing."""
    route_bundle = PDK.routing_strategies["route_bundle"]
    route_single = PDK.routing_strategies["route_single"]
    assert inspect.signature(route_bundle).parameters["separation"].default == 75
    for f in (route_bundle, route_single):
        assert inspect.signature(f).parameters["bend"].default == "bend_circular"
    assert PDK.layer_transitions == {LAYER.WG_MARK: cells.taper}


def test_route_bundle_and_auto_taper_layouts():
    """Bundles (with long-straight tapers) and width auto-tapers stay DRC clean."""
    c = gf.Component()
    starts, ends = [], []
    for i in range(2):
        a = c << cells.straight(length=20)
        b = c << cells.straight(length=20)
        a.dmove((0, 100 * i))
        b.dmove((700, 500 + 100 * i))
        starts.append(a.ports["o2"])
        ends.append(b.ports["o1"])
    routes = PDK.routing_strategies["route_bundle"](c, starts, ends)
    assert len(routes) == 2
    _check_404(_etch(c))

    c = gf.Component()
    wide = c << cells.straight(length=20, width=3.0)
    narrow = c << cells.straight(length=20)
    narrow.dmove((300, 200))
    gf.routing.route_single(
        c,
        wide.ports["o2"],
        narrow.ports["o1"],
        cross_section="xs_sus",
        bend="bend_circular",
        auto_taper=True,
    )
    assert any(inst.cell.name.startswith("taper") for inst in c.insts)
    _check_404(_etch(c))


@pytest.mark.parametrize("name", sorted(PDK.models))
@pytest.mark.parametrize("wl", [3.8, np.linspace(3.7, 3.9, 7)])
def test_registered_models_evaluate(name, wl):
    """Every model supports scalar and swept wavelengths under JIT."""
    result = jax.jit(PDK.models[name])(wl=wl)
    assert {p for pair in result for p in pair} == {"o1", "o2"}
    for value in result.values():
        assert np.shape(value) == np.shape(wl)
        assert np.isfinite(value).all()


def test_model_registry():
    """Every cell with a schematic model has a registered SAX model."""
    assert set(PDK.models) == {
        "straight",
        "taper",
        "bend_circular",
        "bend_euler",
        "bend_s",
        "grating_coupler_rectangular",
    }


def test_waveguide_phase_and_loss():
    """Straights use the mode-solved index and the 5 dB/cm loss target."""
    length = 1234.0
    s21 = models.straight(wl=models.WL0, length=length)["o1", "o2"]
    expected = 10 ** (-5 * length * 1e-4 / 20) * np.exp(
        2j * np.pi * models.NEFF * length / models.WL0
    )
    np.testing.assert_allclose(s21, expected, atol=1e-10)
    bend = models.bend_circular(wl=3.8)["o1", "o2"]
    straight = models.straight(wl=3.8, length=np.pi / 2 * TECH.radius_sus)["o1", "o2"]
    np.testing.assert_allclose(bend, straight)


def test_routed_circuit():
    """A routed grating-to-grating link simulates from its layout netlist."""
    c = gf.Component()
    g1 = c << cells.grating_coupler_rectangular()
    g2 = c << cells.grating_coupler_rectangular()
    g1.dmirror_x()
    g2.drotate(90)
    g2.dmove((600, 400))
    route = PDK.routing_strategies["route_single"](c, g1.ports["o1"], g2.ports["o1"])
    c.add_port("o1", port=g1.ports["o2"])
    c.add_port("o2", port=g2.ports["o2"])
    names = {inst.cell.name.split("_")[0] for inst in route.instances}
    assert "bend" in names

    _check_404(_etch(c))

    netlist = c.get_netlist()
    components = {i["component"] for i in netlist["instances"].values()}
    assert "bend_circular" in components
    circuit, _ = sax.circuit(netlist, models=PDK.models)
    wl = np.linspace(3.7, 3.9, 21)
    s21 = np.abs(np.asarray(circuit(wl=wl)["o1", "o2"])) ** 2

    length = sum(
        inst.cell.info["length"]
        for inst in c.insts
        if not inst.cell.name.startswith("grating")
    )
    gc = np.abs(np.asarray(models.grating_coupler_rectangular(wl=wl)["o1", "o2"])) ** 2
    expected = gc**2 * 10 ** (-5 * length * 1e-4 / 10)
    np.testing.assert_allclose(s21, expected, rtol=1e-5)
    assert np.argmax(s21) == 10


@pytest.mark.parametrize(
    "width,neff,ng", [(1.4, 2.355762, 3.746388), (1.6, 2.405874, 3.718995)]
)
def test_width_dependent_delay(width, neff, ng):
    """The selected core width sets the phase and group delay in a layout netlist."""
    c = gf.Component()
    lead = c << cells.straight(length=20, width=width)
    turn = c << cells.bend_circular(width=width)
    turn.connect("o1", lead.ports["o2"])
    c.add_port("o1", port=lead.ports["o1"])
    c.add_port("o2", port=turn.ports["o2"])
    circuit, _ = sax.circuit(c.get_netlist(), models=PDK.models)
    wl = np.linspace(3.79, 3.81, 5)
    length = 20 + np.pi * TECH.radius_sus / 2
    index = neff + (neff - ng) * (wl - 3.8) / 3.8
    expected = 10 ** (-5 * length / 2e5) * np.exp(2j * np.pi * index * length / wl)
    np.testing.assert_allclose(circuit(wl=wl)["o1", "o2"], expected, atol=1e-9)


def test_taper_phase():
    """A linear transition across all four interpolation intervals is reciprocal."""
    indices = [2.355762, 2.369793, 2.3828, 2.394871, 2.405874]
    mean = np.trapezoid(indices, dx=0.25)
    expected = np.exp(2j * np.pi * mean * 100 / 3.8)
    for widths in [(1.4, 1.6), (1.6, 1.4)]:
        field = models.taper(width1=widths[0], width2=widths[1], length=100, loss=0)[
            "o1", "o2"
        ]
        np.testing.assert_allclose(field, expected, atol=1e-9)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_width_limits(dtype):
    """Resolve rounded endpoints and reject extrapolation."""
    widths = np.asarray([1.399, 1.4, 1.6, 1.601], dtype=dtype)
    response = jax.jit(models.straight)(width=widths)["o1", "o2"]
    np.testing.assert_array_equal(np.isfinite(response), [False, True, True, False])
    assert np.isnan(models.taper(width2=1.601)["o1", "o2"])
    assert np.isnan(models.straight(loss=-1)["o1", "o2"])


@pytest.mark.parametrize(
    "edit",
    [{}, {"hole_period": (2.31, 1.1)}, {"n_holes": (18, 13)}, {"fiber_angle": 20}],
)
def test_grating_model_geometry(edit):
    """Edited gratings must not silently keep the nominal placeholder."""
    name = "grating_coupler_rectangular"
    cell = PDK.cells[name](**edit)
    (entry,) = dict(schematic_driven_cells(PDK))[name].get_metadata().models
    settings = {
        param: cell.settings[source] for source, param in entry["params"].items()
    }
    field = PDK.models[name](**settings)["o1", "o2"]
    if edit:
        assert np.isnan(field)
    else:
        np.testing.assert_allclose(abs(field) ** 2, 10 ** (-0.6))
