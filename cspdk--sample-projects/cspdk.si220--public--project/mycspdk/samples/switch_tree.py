"""Binary C-band switch tree with a separate pair of probe pads per MZI."""

import gdsfactory as gf
from cspdk.si220 import LAYER, PDK, cells

from mycspdk._probes import add_probe


def _probe_pair(
    chip: gf.Component, switch: gf.ComponentReference, name: str, pad_y: float
) -> None:
    """Connect each heater straight out to the closest edge of the array."""
    for pin, side in (("e1", "L"), ("e2", "R")):
        contact = switch.ports[pin]
        add_probe(chip, contact, f"{name}_{side}", (contact.dx, pad_y))

    # Leave clear metal on both sides of a three-character label.
    label = chip << gf.c.text_rectangular(name, size=5, layer=LAYER.LBL)
    label.dcenter = ((switch.ports["e1"].dx + switch.ports["e2"].dx) / 2, pad_y)
    label.flatten()


@gf.cell
def switch_tree(stages: int = 4, output_pitch: float = 127) -> gf.Component:
    """Route one west grating to 2**stages east gratings on a vertical fibre array.

    Number the switches from S1 at the root. The south and north children
    of S<n> are S<2n> and S<2n+1>. Probe each switch at its L and R pads.
    The balanced arms use a C-band 1×2 splitter and a 2×2 combiner.

    Args:
        stages: Number of splitting stages, from 1 to 5.
        output_pitch: Fibre pitch in µm, at least 100.
    """
    if not 1 <= stages <= 5:
        raise ValueError("Choose 1 to 5 stages.")
    if output_pitch < 100:
        raise ValueError("Choose an output pitch of at least 100 µm.")

    chip = gf.Component()
    # The contacts extend 14.9 µm beyond each end of the heated straight.
    # With 200 µm between contacts each switch gets two 200 µm probe sites.
    mzi = gf.c.mzi1x2_2x2(
        length_x=200 - 2 * 14.9,
        length_y=10,
        delta_length=0,
        splitter=cells.mmi1x2,
        combiner=cells.mmi2x2,
        straight_x_top=cells.straight_heater_metal,
        straight=cells.straight,
        bend=cells.bend_euler,
        cross_section="strip_cband",
    )
    grating = cells.grating_coupler_rectangular()
    launch = chip.add_ref(grating, name="G_in")
    launch.drotate(180)
    launch.dxmax = -100
    chip.add_port("in", port=launch.ports["o2"])

    def route(start: gf.Port, end: gf.Port) -> None:
        gf.routing.route_single(
            chip, start, end, cross_section="strip_cband", on_placer_error="error"
        )

    # Each stage begins with the preceding outputs ordered south to north.
    # Opposite halves can share x coordinates since they use opposite pad rows.
    pad_y = 2 ** (stages - 1) * output_pitch + 120
    feeds = [launch.ports["o1"]]
    x = 0
    for stage in range(stages):
        pitch = output_pitch * 2 ** (stages - stage)
        columns = max(1, len(feeds) // 2)
        outputs = []
        for i, feed in enumerate(feeds):
            y = (i - (len(feeds) - 1) / 2) * pitch
            name = f"S{len(feeds) + i}"
            switch = chip.add_ref(mzi, name=name)
            if y < 0:
                switch.dmirror_y()
            switch.dmove((x + (i % columns) * 400, y))
            route(feed, switch.ports["o1"])
            _probe_pair(chip, switch, name, -pad_y if y < 0 else pad_y)
            pair = switch.ports["o2"], switch.ports["o3"]
            outputs.extend(sorted(pair, key=lambda port: port.dy))
        feeds = outputs
        x += columns * 400

    for i, feed in enumerate(feeds):
        receive = chip.add_ref(grating, name=f"G_out_{i + 1}")
        receive.dmove((x + 100, (i - (len(feeds) - 1) / 2) * output_pitch))
        route(feed, receive.ports["o1"])
        chip.add_port(f"out_{i + 1}", port=receive.ports["o2"])
    return chip


if __name__ == "__main__":
    PDK.activate()
    switch_tree().show()
