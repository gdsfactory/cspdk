"""Compare the outputs of a balanced 520 nm splitter tree."""

from math import isfinite

import gdsfactory as gf
from cspdk.sin200 import LAYER, PDK, cells


@gf.cell
def splitter_tree(stages: int = 3, output_pitch: float = 127.0) -> gf.Component:
    """Connect one west grating to 2**stages east gratings in equal-length paths.

    Args:
        stages: Number of 1×2 MMI stages, from one to five.
        output_pitch: Output fibre spacing in µm, at least 100 µm.
    """
    if not isinstance(stages, int) or not 1 <= stages <= 5:
        raise ValueError("Choose one to five splitter stages.")
    if not isfinite(output_pitch) or output_pitch < 100:
        raise ValueError("Choose an output pitch of at least 100 µm.")

    c = gf.Component()
    splitter = cells.mmi1x2_n520()
    grating = cells.grating_coupler_rectangular_n520()
    taper = cells.taper_n520(length=10, width1=0.27, width2=0.36)
    launch = c << grating
    launch.drotate(180)
    c.add_port("in", port=launch.ports["o2"])

    feeds = [launch.ports["o1"]]
    for stage in range(stages):
        # Mirror the same curve on both branches. Each stage halves the pitch.
        offset = output_pitch * 2 ** (stages - stage - 2)
        bend = cells.bend_s(
            size=(max(180.0, offset), offset - splitter.ports["o2"].dy),
            width=0.36,
            cross_section="xs_n520",
            allow_min_radius_violation=False,
        )
        outputs = []
        for feed in feeds:
            mmi = c << splitter
            mmi.connect("o1", feed)
            for port in ("o3", "o2"):
                wide = c << taper
                wide.connect("o1", mmi.ports[port])
                branch = c << bend
                branch.connect("o1", wide.ports["o2"], mirror=port == "o3")
                narrow = c << taper
                narrow.connect("o2", branch.ports["o2"])
                outputs.append(narrow.ports["o1"])
        feeds = outputs

    for i, feed in enumerate(feeds, start=1):
        receive = c << grating
        receive.connect("o1", feed)
        fibre = receive.ports["o2"]
        c.add_port(f"out_{i}", port=fibre)
        label = c << gf.c.text_rectangular(str(i), size=4, layer=LAYER.LBL)
        label.dcenter = (fibre.dx, fibre.dy + 20)
    return c


if __name__ == "__main__":
    PDK.activate()
    splitter_tree().show()
