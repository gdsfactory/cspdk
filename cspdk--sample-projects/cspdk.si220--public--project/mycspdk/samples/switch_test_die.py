"""Si220 switch, channel monitors and calibration structures on one half die."""

import gdsfactory as gf
from cspdk.si220 import LAYER, cells

from mycspdk.sample_route_python import sample_route_python
from mycspdk.samples.sample_lidar import sample_lidar
from mycspdk.samples.switch_tree import switch_tree
from mycspdk.samples.transceiver_mzi import transceiver_mzi


@gf.cell
def switch_test_die() -> gf.Component:
    """Place independently probed circuits on a 5500 × 4900 µm half die.

    The switch occupies the centre. Four-channel reference links flank the
    phased array in the north. The south row compares four heater lengths
    with identical fibre and probe pitches. Coordinates refer to die centre.
    """
    chip = gf.Component()
    chip << cells.die_half()

    def label(text: str, x: float, y: float) -> None:
        mark = chip << gf.c.text_rectangular(text, size=16, layer=LAYER.LBL)
        mark.dcenter = (x, y)
        mark.flatten()

    def place(device: gf.Component, name: str, x: float, y: float) -> None:
        ref = chip.add_ref(device, name=name)
        ref.dcenter = (x, y)
        chip.add_ports(ref.ports, prefix=f"{name}_")

    target = gf.c.cross(length=120, width=10, layer=LAYER.LBL)
    for x in (-2550, 2550):
        for y in (-2250, 2250):
            mark = chip << target
            mark.dcenter = (x, y)
            mark.flatten()

    place(switch_tree(), "SW", 0, 0)
    label("IN", -2350, 0)
    for index in (1, 16):
        label(str(index), 2350, chip.ports[f"SW_out_{index}"].dy)

    place(sample_lidar(output_pitch=127), "ARRAY", 0, 1800)
    label("ARRAY", 0, 2260)
    for band, x in (("C", -1750), ("O", 1750)):
        links = sample_route_python(cross_section=f"strip_{band.lower()}band")
        place(links, f"REF{band}", x, 1800)
        label(f"REF{band}", x, 2260)

    # Eight fibre pitches between neighbouring MZI centres keeps all four
    # gratings on a common 127 µm grid as the heater and its leads change.
    for i, length in enumerate((100, 200, 300, 400)):
        x = (i - 1.5) * 8 * 127
        name = f"H{length}"
        place(transceiver_mzi(length_heater=length), name, x, -1860)
        label(name, x, -1410)
    return chip
