"""A four-channel Si220 phased-array layout for exploring thermal control."""

import gdsfactory as gf
from cspdk.si220 import PDK, cells

from mycspdk._probes import add_probe


def _split(
    chip: gf.Component, source: gf.Port, pitch: float, name: str
) -> list[gf.Port]:
    """Spread an MMI's outputs symmetrically, returning south before north."""
    splitter = chip.add_ref(cells.mmi1x2(), name=name)
    splitter.connect("o1", source)
    outputs = []
    for port, side in (("o3", -1), ("o2", 1)):
        start = splitter.ports[port]
        rise = source.dy + side * pitch / 2 - start.dy
        bend = chip << cells.bend_s(size=(100, rise))
        bend.connect("o1", start)
        outputs.append(bend.ports["o2"])
    return outputs


@gf.cell
def sample_lidar(output_pitch: float = 40.0) -> gf.Component:
    """Feed four grating emitters through a balanced tree and four heaters.

    Launch C-band TE light at `in`. The emitters run from `out_1` in the
    south to `out_4` in the north. Pads `e1_l` and `e1_r` drive channel 1,
    and likewise for the remaining channels. This layout does not model
    far-field steering or thermal crosstalk.

    Args:
        output_pitch: grating centre spacing in µm. The 10 µm heater
            contacts require another 10 µm of clearance.
    """
    if output_pitch < 20:
        raise ValueError("output_pitch must be at least 20 µm for heater clearance")

    c = gf.Component()
    grating = cells.grating_coupler_rectangular()
    launch = c.add_ref(grating, name="G_in")
    launch.drotate(180)
    c.add_port("in", port=launch.ports["o2"])
    south, north = _split(c, launch.ports["o1"], 2 * output_pitch, "root")
    feeds = _split(c, south, output_pitch, "south") + _split(
        c, north, output_pitch, "north"
    )

    # The PDK places each contact centre 14.9 µm beyond the heated section.
    # A 97.2 µm heater therefore connects directly to a 127 µm probe pitch.
    heater = cells.straight_heater_metal(length=97.2)
    short = cells.straight(length=50)
    long = cells.straight(length=50 + 2 * 127)
    for channel, feed in enumerate(feeds, start=1):
        # Stagger the heaters to clear the inner channels' metal leads.
        # Swapping the straights preserves equal optical path lengths.
        before, after = (short, long) if channel in (1, 4) else (long, short)
        lead = c << before
        lead.connect("o1", feed)
        shifter = c.add_ref(heater, name=f"heater_{channel}")
        shifter.connect("o1", lead.ports["o2"], mirror=feed.dy < 0)
        tail = c << after
        tail.connect("o1", shifter.ports["o2"])
        emitter = c.add_ref(grating, name=f"G_out_{channel}")
        emitter.connect("o1", tail.ports["o2"])
        c.add_port(f"out_{channel}", port=emitter.ports["o2"])

        for side in ("l", "r"):
            contact = shifter.ports[f"{side}_e2"]
            pad_y = 1.5 * output_pitch + 125
            add_probe(
                c,
                contact,
                f"e{channel}_{side}",
                (contact.dx, -pad_y if feed.dy < 0 else pad_y),
            )
    return c


if __name__ == "__main__":
    PDK.activate()
    sample_lidar().show()
