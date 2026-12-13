"""Compare SAX and Circulax on the same Si220 thermal MZI.

The laser and receivers are external. The DC simulation includes both MMIs
and the routed arms, excluding the grating couplers, fanout and probe leads.
The heater parameters are illustrative. They give no device drive rating,
thermal transient response or data rate.
"""

import csv
from pathlib import Path

import gdsfactory as gf
import jax.numpy as jnp
import sax
from circulax import attach_testbench, compile_circuit
from circulax.components.electronic import Resistor, VoltageSource
from circulax.components.photonic import OpticalSource
from cspdk.si220 import PDK
from cspdk.si220.active_models import ThermalPhaseShifter
from jax import Array
from jax.typing import ArrayLike

from mycspdk.mzi_heater_python import mzi_heater_python, mzi_heater_with_pads

DEFAULT_HEATER_LENGTH = 100.0


@gf.cell
def transceiver_mzi(
    dL: float = 10, length_heater: float = DEFAULT_HEATER_LENGTH
) -> gf.Component:
    """Route four south-facing fibres and two north probe pads to a thermal MZI.

    Launch at o1 and read o4 and o3. From left to right the fibres are o2,
    o1, o4, o3. Pads e1 and e2 drive the upper arm. Both lengths are in µm.
    """
    return mzi_heater_with_pads(dL=dL, length_heater=length_heater)


def simulate_transceiver_mzi(
    voltage: ArrayLike,
    wl: float = 1.55,
    dL: float = 10,
    length_heater: float = DEFAULT_HEATER_LENGTH,
) -> dict[str, dict[str, Array]]:
    """Launch at o1 and return power fractions indexed by solver and output.

    For example, ``result["sax"]["o3"]`` and ``result["circulax"]["o3"]``
    both give the fraction of the launched power arriving at o3.

    Args:
        voltage: Scalar or vector of ideal DC voltages across the heater in V.
        wl: Vacuum wavelength in µm.
        dL: Total length of the two vertical delay segments in µm.
        length_heater: Length of the heated straight in µm.
    """
    core = mzi_heater_python(dL=dL, length_heater=length_heater)
    netlist = core.get_netlist(on_dangling_port="error")
    for instance in netlist["instances"].values():
        if instance["component"] == "bend_euler":
            # Circulax reads settings. SAX also reads the drawn length from info.
            instance["settings"]["length"] = instance["info"]["length"]

    # Match the SAX phase π(V/Vπ)² to the heater model's πηV²/R.
    heater = ThermalPhaseShifter(length=length_heater)
    vpi = (heater.ohms_per_um * heater.length / heater.eta_pi_per_W) ** 0.5
    ports = netlist["ports"]
    optical = {name: ref for name, ref in ports.items() if name.startswith("o")}
    model, _ = sax.circuit({**netlist, "ports": optical}, models=PDK.models)
    voltage = jnp.asarray(voltage, dtype=float)
    s = model(wl=wl, voltage=voltage, vpi=vpi)

    # Unit incident power at o1 and matched optical terminations (Z0 = 1).
    bench = attach_testbench(
        netlist,
        sources={"o1": {"component": "laser"}, "l_e2": {"component": "bias"}},
        gnd=["r_e2"],
        loads={
            p: {"component": "load", "settings": {"R": 1.0}} for p in ("o2", "o3", "o4")
        },
    )
    circuit = compile_circuit(
        bench,
        {
            **PDK.models,
            "straight_heater_metal": ThermalPhaseShifter,
            "laser": OpticalSource,
            "bias": VoltageSource,
            "load": Resistor,
        },
    )
    solution = circuit.dc(wl=wl, V=voltage)
    outputs = ("o3", "o4")
    return {
        "sax": {p: abs(s[p, "o1"]) ** 2 for p in outputs},
        "circulax": {p: abs(circuit.port(solution, ports[p])) ** 2 for p in outputs},
    }


def write_sweep(output: Path, *, length_heater: float = DEFAULT_HEATER_LENGTH) -> None:
    """Save the 1550 nm DC sweep as a power table and a plot."""
    import matplotlib.pyplot as plt

    volts = jnp.linspace(0, 2.5, 51)
    power = simulate_transceiver_mzi(volts, length_heater=length_heater)
    with (output / "transfer.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("voltage_V", "sax_o3", "sax_o4", "circulax_o3", "circulax_o4"))
        curves = [
            power[solver][p] for solver in ("sax", "circulax") for p in ("o3", "o4")
        ]
        writer.writerows(zip(volts, *curves, strict=True))
    fig, ax = plt.subplots()
    for port, color in (("o3", "C0"), ("o4", "C1")):
        ax.plot(volts, power["sax"][port], color=color, label=f"{port} SAX")
        ax.plot(
            volts[::5],
            power["circulax"][port][::5],
            "o",
            color=color,
            fillstyle="none",
            label=f"{port} Circulax",
        )
    ax.set_xlabel("Heater voltage (V)")
    ax.set_ylabel("Fraction of input power")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "transceiver_mzi.png")
    plt.close(fig)


if __name__ == "__main__":
    PDK.activate()
    transceiver_mzi().write_gds("transceiver_mzi.gds")
    write_sweep(Path.cwd())
