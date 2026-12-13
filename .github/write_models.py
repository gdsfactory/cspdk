"""Write a flavour's SAX model docs as Markdown, with a transmission plot per model.

Usage: python .github/write_models.py <flavour>, e.g. si220 or sin300.
"""

import importlib
import inspect
import shutil
import sys
from functools import partial

import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from cspdk.model_sources import model_sources

matplotlib.use("Agg")

TITLES = {
    "si220": "Models Si SOI 220nm C-band and O-band",
    "si340": "Models Si SOI 340nm",
    "si500": "Models Si SOI 500nm",
    "sin200": "Models SiN200 visible",
    "sin300": "Models SiN300",
    "si_sus": "Models suspended Si",
    "ge_on_si": "Models Ge-on-Si",
    "si220_student": "Models Student SOI MPW 9",
    "si220_ebeam_event": "Models Si SOI 220nm e-beam (EVENT-ONLY)",
}


def _summary(model) -> str:
    """First paragraph of the docstring, on one line."""
    # functools.partial shares a generic Python docstring across all band aliases.
    if isinstance(model, partial):
        return ""
    doc = inspect.getdoc(model) or ""
    return " ".join(doc.split("\n\n")[0].split())


def _parameters(model) -> list[tuple[str, str]]:
    return [
        (name, repr(p.default))
        for name, p in inspect.signature(model).parameters.items()
        if p.default is not inspect.Parameter.empty
    ]


def _power_label(power: float) -> str:
    if power == 0:
        return "0% (no output)"
    db = 10 * np.log10(power)
    gain = "0" if abs(db) < 1e-9 else f"{db:.4g}"
    return f"{100 * power:.5g}%  ({gain} dB)"


def _response(ax, wavelength_nm: np.ndarray, scattering: dict) -> None:
    """Show power spectra, or phase and absolute power for flat responses."""
    # Reciprocal paths share a trace. Keep the port names for each equal split.
    traces = []
    for (i, j), value in sorted(scattering.items()):
        if not (i < j and i.startswith("o") and j.startswith("o")):
            continue
        field = np.broadcast_to(np.asarray(value), wavelength_nm.shape)
        power = np.abs(field) ** 2
        if not np.isfinite(power).all():
            raise ValueError(f"Non-finite transmission between {i} and {j}")
        traces.append((f"{i} ↔ {j}", field, power))
    if not traces:
        return

    # Compare relative variation so weak signals still show their full spectrum.
    if any(
        not np.allclose(power, power[0], rtol=1e-6, atol=0) for _, _, power in traces
    ):
        # Combine overlapping curves so the legend matches the visible lines.
        groups = []
        for label, _, power in traces:
            for labels, other in groups:
                if np.allclose(power, other, atol=0, rtol=1e-9):
                    labels.append(label)
                    break
            else:
                groups.append(([label], power))
        for labels, power in groups:
            db = 10 * np.log10(np.where(power > 0, power, np.nan))
            ax.plot(wavelength_nm, db, label=", ".join(labels), lw=2)
        ax.set_ylabel("Transmission (dB)")
        ax.legend(fontsize=8)
    else:
        # Autoscaling the round-off in |exp(iφ)|² can look like spectral ripple.
        label, field, power = traces[0]
        phase = np.unwrap(np.angle(field)) / (2 * np.pi)
        if len(traces) == 1 and np.ptp(phase) > 1e-6:
            phase -= phase[len(phase) // 2]
            ax.plot(wavelength_nm, phase, color="#166b83", lw=2)
            ax.set_ylabel("Relative phase (cycles)")
            ax.set_title(
                f"{label}     Constant power   {_power_label(power[0])}", fontsize=10
            )
        else:
            labels = [name for name, _, _ in traces]
            powers = [power[0] for _, _, power in traces]
            ax.barh(labels, np.array(powers) * 100, color="#166b83", height=0.45)
            for i, power in enumerate(powers):
                inside = power >= 0.55
                ax.text(
                    100 * power + (-2 if inside else 2),
                    i,
                    _power_label(power),
                    color="white" if inside else "#14384b",
                    va="center",
                    ha="right" if inside else "left",
                    fontsize=9,
                )
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("Transmitted power per path (%)")
            ax.set_title(
                f"Constant power from {wavelength_nm[0]:g} to {wavelength_nm[-1]:g} nm",
                fontsize=10,
            )
            return

    ax.set_xlabel("Wavelength (nm)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.grid(alpha=0.25)


def _plot(name, model, source, plot_dir) -> bool:
    """Use the documented sweep when available and label illustrative sweeps."""
    centre = 1000 * inspect.signature(model).parameters["wl"].default
    span = source.sweep_nm(centre)
    low, high = span or (0.97 * centre, 1.03 * centre)
    # Resolve phase turns even on long, low-loss paths.
    wl = jnp.linspace(low / 1000, high / 1000, 1001)
    scattering = model(wl=wl)
    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
    try:
        _response(ax, np.asarray(wl) * 1000, scattering)
        if not ax.has_data():
            return False
        fig.suptitle(
            source.basis + ("" if span else " · illustrative sweep"),
            fontsize=10,
            color="#455566",
        )
        fig.savefig(plot_dir / f"{name}.png", dpi=125)
    finally:
        plt.close(fig)
    return True


def main(flavour: str) -> None:
    """Build a platform reference page and its model plots."""
    if flavour not in TITLES:
        sys.exit(f"unknown flavour {flavour!r}; expected one of {sorted(TITLES)}")

    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    sources = model_sources(flavour)
    paths = importlib.import_module(f"cspdk.{flavour}.config").PATH
    page = paths.repo / "docs" / f"models_{flavour}.md"
    # One folder per flavour: model names repeat across flavours. Rebuilt from
    # scratch so plots of removed or renamed models don't linger in the site.
    plot_dir = paths.repo / "docs" / "models" / flavour
    shutil.rmtree(plot_dir, ignore_errors=True)
    plot_dir.mkdir(parents=True)

    lines = [
        f"# {TITLES[flavour]}\n",
        "SAX models registered in `PDK.models`, evaluated at their default parameters. "
        "Band-specific names share the source of their model family. "
        "Plots use the available sweep data for the selected band. A dash means no "
        "spectral interval is documented. Those plots illustrate the model over ±3% "
        "around its default wavelength. A transmission of 0 dB means 100% of the input "
        "power reaches that output. For constant power, the plots show the split by path "
        "or the phase change in cycles relative to the middle of the sweep.\n",
        (paths.module / "model_sources.md").read_text(encoding="utf-8"),
    ]
    for name, model in sorted(pdk.models.items()):
        if isinstance(model, type):  # circulax-native (active) models
            continue
        lines.append(f"## {name}\n")
        if summary := _summary(model):
            lines.append(f"{summary}\n")
        if parameters := _parameters(model):
            lines.append("| Parameter | Default |\n|---|---|")
            lines.extend(f"| `{p}` | `{d}` |" for p, d in parameters)
            lines.append("")
        if _plot(name, model, sources[name], plot_dir):
            lines.append(f"![{name}](models/{flavour}/{name}.png)\n")

    page.write_text("\n".join(lines))
    print(f"Wrote {page}")


if __name__ == "__main__":
    main(sys.argv[1])
