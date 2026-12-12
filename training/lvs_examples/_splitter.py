"""A labelled, grating-fed splitter and its independent reference circuit."""

import gdsfactory as gf

from cspdk.si220 import cells


def layout(*, label: bool = True, gap: float = 0.0) -> gf.Component:
    """Place the grating west of the splitter, with an optional gap in µm."""
    c = gf.Component()
    splitter = c.add_ref(cells.mmi1x2(), name="splitter")
    launch = c.add_ref(cells.grating_coupler_rectangular(), name="launch")
    launch.connect("o1", splitter.ports["o1"])
    launch.movex(-gap)
    if label:
        mark = c.add_ref(cells.text_rectangular(text="A1"), name="label")
        mark.movey(20)
    c.add_port("fibre", port=launch.ports["o2"])
    c.add_port("upper", port=splitter.ports["o2"])
    c.add_port("lower", port=splitter.ports["o3"])
    return c


def schematic(*, label: bool = True, connected: bool = True) -> dict:
    """Describe the intended instances, internal connection and external ports."""
    instances: dict[str, dict] = {
        "launch": {"component": "grating_coupler_rectangular"},
        "splitter": {"component": "mmi1x2"},
    }
    if label:
        instances["label"] = {
            "component": "text_rectangular",
            "settings": {"text": "A1"},
        }
    link = {"p1": "launch,o1", "p2": "splitter,o1"}
    return {
        "instances": instances,
        "nets": [link] if connected else [],
        "ports": {"fibre": "launch,o2", "upper": "splitter,o2", "lower": "splitter,o3"},
    }
