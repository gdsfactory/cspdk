"""Compare both outputs of a C-band SiN300 interferometer."""

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    import sax

    from cspdk.sin300 import PDK, cells

    PDK.activate()
    mzi = cells.mzi_nc(delta_length=100)
    circuit, _ = sax.circuit(mzi.get_netlist(), models=PDK.models)
    wl = np.linspace(1.50, 1.60, 1001)
    s = circuit(wl=wl)

    mzi.show()
    fig, ax = plt.subplots()
    for port in ("o2", "o3"):
        ax.plot(wl * 1000, np.abs(s["o1", port]) ** 2, label=port)
    ax.set(
        xlabel="Wavelength (nm)",
        ylabel="Power relative to input",
        title="100 µm path imbalance",
    )
    ax.legend()
    plt.show()
