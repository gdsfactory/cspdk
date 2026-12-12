"""Route two SiN300 MZIs in series and plot the power at all three outputs."""

import gdsfactory as gf

from cspdk.sin300 import PDK, cells, tech


@gf.cell
def cascaded_mzis() -> gf.Component:
    """Tap one output of the first MZI and send the other to the second MZI."""
    c = gf.Component()
    first = c << cells.mzi_nc(delta_length=10)
    second = c << cells.mzi_nc(delta_length=100)
    second.dxmin = first.dxmax + 150
    second.dymin = first.dymax + 50
    tech.route_single(c, first.ports["o2"], second.ports["o1"])
    c.add_port("in", port=first.ports["o1"])
    c.add_port("tap", port=first.ports["o3"])
    c.add_port("out1", port=second.ports["o2"])
    c.add_port("out2", port=second.ports["o3"])
    return c


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    import sax

    PDK.activate()
    chip = cascaded_mzis()
    circuit, _ = sax.circuit(chip.get_netlist(recursive=True), models=PDK.models)
    wl = np.linspace(1.50, 1.60, 1001)
    s = circuit(wl=wl)

    chip.show()
    fig, ax = plt.subplots()
    for port in ("tap", "out1", "out2"):
        ax.plot(wl * 1000, np.abs(s["in", port]) ** 2, label=port)
    ax.set(
        xlabel="Wavelength (nm)",
        ylabel="Power relative to input",
        title="Cascaded MZIs",
    )
    ax.legend()
    plt.show()
