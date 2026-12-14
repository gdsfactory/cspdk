"""Student MPW 9 experiments on matched pairs of 1550 nm TE gratings."""

import gdsfactory as gf
import numpy as np
import sax
from cspdk.si220_student import LAYER, PDK, cells, tech

from mycspdk.samples.mzi_die import student_mzi

SPAN = 685.4  # µm between grating tapers, equal to the student_mzi span
DELAYS = (0, 50, 100)
HEIGHTS = (90, 160, 230)
RUNS = (100, 350, 600)


def _grating(c: gf.Component, name: str, left: bool, y: float = 0) -> gf.Port:
    """Place the fibre centre on the specified y coordinate."""
    gc = c.add_ref(cells.grating_coupler(), name=f"gc_{name}")
    if left:
        gc.dmirror_x()
    x = -SPAN / 2 if left else SPAN / 2
    gc.dmove(gc.ports["o1"].dcenter, (x, y - gc.ports["o2"].dy))
    c.add_port(name, port=gc.ports["o2"])
    return gc.ports["o1"]


def _route(c: gf.Component, source: gf.Port, target: gf.Port, **kwargs) -> None:
    tech.route_single(c, source, target, on_placer_error="error", **kwargs)


@gf.cell
def splitter_test(two_inputs: bool = False) -> gf.Component:
    """Fan out both outputs to a 250 µm pitch with equal-length paths."""
    c = gf.Component()
    mmi = c << (cells.mmi2x2() if two_inputs else cells.mmi1x2())
    mmi.dx = 0
    mmi.dy = -cells.grating_coupler().ports["o2"].dy
    if two_inputs:
        _route(c, _grating(c, "in", True, -125), mmi.ports["o1"])
        _route(c, _grating(c, "in_top", True, 125), mmi.ports["o2"])
        upper, lower = "o3", "o4"
    else:
        _route(c, _grating(c, "in", True), mmi.ports["o1"])
        upper, lower = "o2", "o3"
    _route(c, mmi.ports[upper], _grating(c, "upper", False, 125))
    _route(c, mmi.ports[lower], _grating(c, "lower", False, -125))
    return c


@gf.cell
def ring_test(height: float = 90) -> gf.Component:
    """Close the upper pair of a standard 2×2 MMI through a four-bend path."""
    c = gf.Component()
    mmi = c << cells.mmi2x2()
    mmi.dx = 0
    source = _grating(c, "in", True)
    mmi.dmovey(source.dy - mmi.ports["o1"].dy)
    _route(c, source, mmi.ports["o1"])
    _route(c, mmi.ports["o4"], _grating(c, "out", False))
    y = mmi.ports["o3"].dy
    _route(
        c,
        mmi.ports["o3"],
        mmi.ports["o2"],
        waypoints=[(120, y), (120, y + height), (-120, y + height), (-120, y)],
    )
    return c


@gf.cell
def cutback_test(run: float = 350) -> gf.Component:
    """Change six horizontal traversals while retaining twelve 25 µm bends."""
    c = gf.Component()
    source = _grating(c, "in", True, -210)
    corners = []
    for turn in range(6):
        x = run / 2 if turn % 2 == 0 else -run / 2
        y = source.dy + turn * 70
        corners.extend(((x, y), (x, y + 70)))
    _route(c, source, _grating(c, "out", False, 210), waypoints=corners)
    c.info["straight_um"] = sum(
        ref.cell.info["length"]
        for ref in c.insts
        if ref.cell.function_name == "straight"
    )
    return c


@gf.cell
def fringe_test(delay: float | None = None) -> gf.Component:
    """Use the reference guide or one of the interferometers from the first lab."""
    c = gf.Component()
    source = _grating(c, "in", True)
    target = _grating(c, "out", False)
    if delay is None:
        _route(c, source, target)
    else:
        mzi = c << student_mzi(delay=delay)
        mzi.connect("o1", source)
    return c


@gf.cell
def lab_die() -> gf.Component:
    """Four exercises with three measurement stations per row."""
    die = gf.Component()
    die.absorb(die << cells.die())

    def label(text: str, x: float, y: float, size: float = 9) -> None:
        ref = die << gf.c.text_rectangular(text=text, size=size, layer=LAYER.LBL)
        ref.dcenter = (x, y)
        die.absorb(ref)

    label("MPW 9   TE   1550 NM", 0, 1310, 16)
    for x in (-2730, 2730):
        for y in (-1300, 1300):
            cross = die << gf.c.cross(length=120, width=12, layer=LAYER.LBL)
            cross.dcenter = (x, y)
            die.absorb(cross)

    splitters = (fringe_test(), splitter_test(), splitter_test(two_inputs=True))
    for index, x in enumerate((-1850, 0, 1850)):
        stations = (
            ("A", 910, 680, ("REF", "1X2", "2X2")[index], splitters[index]),
            ("B", 365, 135, f"MZI  D{DELAYS[index]}", fringe_test(delay=DELAYS[index])),
            (
                "C",
                -290,
                -480,
                f"RING  H{HEIGHTS[index]}",
                ring_test(height=HEIGHTS[index]),
            ),
            ("D", -945, -1280, f"LOSS  L{RUNS[index]}", cutback_test(run=RUNS[index])),
        )
        for row, y, label_y, description, device in stations:
            name = f"{row}{index + 1}"
            ref = die.add_ref(device, name=name)
            ref.dmove((x, y))
            die.add_ports(ref.ports, prefix=f"{name}_")
            label(f"{name}   {description}", x, label_y)
    return die


def lab_spectra(die: gf.Component, wavelength_nm: np.ndarray) -> dict[str, np.ndarray]:
    """Solve each exposed transfer on the routed die with the Student models."""
    circuit, _ = sax.circuit(
        die.get_netlist(recursive=True, on_dangling_port="error"),
        models=PDK.models,
        backend="filipsson_gunnar",
    )
    s = circuit(wl=wavelength_nm / 1000)
    powers = {}
    for port in die.ports:
        name, end = port.name.split("_", 1)
        if end not in ("out", "upper", "lower"):
            continue
        powers[port.name] = np.abs(np.asarray(s[f"{name}_in", port.name])) ** 2
    return powers


def analyse_lab(
    die: gf.Component, powers: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Reduce linear power ratios, including measured data on a common grid."""
    results = {}
    for name in ("A2", "A3"):
        upper, lower = powers[f"{name}_upper"], powers[f"{name}_lower"]
        results[f"{name}_upper_share"] = upper / (upper + lower)
    for name in ("B1", "B2", "B3", "C1", "C2", "C3"):
        results[f"{name}_relative"] = powers[f"{name}_out"] / powers["A1_out"]
    paths = ("D1", "D2", "D3")
    length_cm = (
        np.array([die.insts[name].cell.info["straight_um"] for name in paths]) / 1e4
    )
    loss_db = -10 * np.log10([powers[f"{name}_out"] for name in paths])
    results["loss_db_cm"] = np.polyfit(length_cm, loss_db, deg=1)[0]
    return results
