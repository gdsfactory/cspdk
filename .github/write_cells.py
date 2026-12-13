"""Write a flavour's cell docs as Markdown with kwasm viewers.

Usage: python .github/write_cells.py <flavour>, e.g. si220 or sin300.
"""

import importlib
import inspect
import shutil
import sys
import tempfile
from functools import partial
from importlib.resources import files
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from gdsfactory.serialization import clean_value_json
from gdsfactory.technology import LayerViews

TITLES = {
    "si220": "Cells Si SOI 220nm C-band and O-band",
    "si340": "Cells Si SOI 340nm",
    "si500": "Cells Si SOI 500nm",
    "sin200": "Cells SiN200 visible",
    "sin300": "Cells SiN300",
    "si_sus": "Cells suspended Si",
    "ge_on_si": "Cells Ge-on-Si",
    "si220_student": "Cells Student SOI MPW 9",
    "si220_ebeam_event": "Cells Si SOI 220nm e-beam (EVENT-ONLY)",
}

# The cross-section registry also contains metal routes and generic factories.
# Select the optical guides here and read their dimensions from the active PDK.
PROCESSES = {
    "si220": (
        "Run 50 uses 220 nm silicon on insulator for C-band (1550 nm) and "
        "O-band (1310 nm) circuits. Choose a strip for a full etch or a rib "
        "for a 100 nm slab.",
        {
            "strip_cband": "C-band strip",
            "rib_cband": "C-band rib",
            "strip_oband": "O-band strip",
            "rib_oband": "O-band rib",
        },
    ),
    "si340": (
        "The 340 nm silicon layer supports fully etched strips at 1550 nm "
        "and 1310 nm. A 140 nm etch leaves a 200 nm slab for the 1550 nm rib. "
        "The TM gratings reproduce January 2024 layouts without a transmission model. "
        "The archived apodised gratings in `cspdk.si340.legacy` require the historical "
        "e-beam process on 60/0 and 61/0. Their first trench is only 33 nm.",
        {
            "xs_sc340": "1550 nm strip",
            "xs_so340": "1310 nm strip",
            "xs_rc340": "1550 nm rib",
        },
    ),
    "si500": (
        "The 500 nm silicon process uses a 300 nm rib etch. The foundry "
        "library covers 1550 nm. The 1310 nm layouts are experimental. "
        "The TM grating reproduces the January 2024 layout without a transmission model.",
        {"xs_rc500": "1550 nm rib", "xs_ro500": "1310 nm rib"},
    ),
    "sin200": (
        "Choose a 200 nm silicon nitride strip for visible light at 520, 638 "
        "or 780 nm. The core width and bend radius change with wavelength.",
        {
            "xs_n520": "520 nm strip",
            "xs_n638": "638 nm strip",
            "xs_n780": "780 nm strip",
        },
    ),
    "sin300": (
        "MPW 14 uses 300 nm silicon nitride strips at 1550 nm and 1310 nm. "
        "The heater template has a 0.9 µm filament. CORNERSTONE recommends "
        "2 µm for high-load use.",
        {"xs_nc": "1550 nm strip", "xs_no": "1310 nm strip"},
    ),
    "si_sus": (
        "At 3.8 µm the suspended silicon core lies between two rows of "
        "etch slots. The silicon left between neighbouring slots supports the core.",
        {"xs_sus": "Suspended silicon"},
    ),
    "ge_on_si": (
        "The 3.8 µm rib uses a 3 µm germanium film on silicon. A 1.8 µm "
        "etch leaves a 1.2 µm slab. The edge coupler, Y-splitter and directional "
        "coupler are experimental.",
        {"xs_rib": "Germanium rib"},
    ),
    "si220_student": (
        "Student MPW 9 uses a single 120 nm etch on 220 nm SOI. Draw the "
        "rib and protected grating teeth on 3/0. The design area is 6 × 3 mm.",
        {"rib": "1550 nm rib"},
    ),
    "si220_ebeam_event": (
        "**Workshop only.** The 1550 nm rib and grating share a 120 nm etch "
        "in 220 nm silicon. Use the [event submission checks](https://github.com/gdsfactory/cspdk/blob/main/cspdk/si220_ebeam_event/README.md#tapeout) "
        "to measure the merged exposure area.",
        {"rib": "1550 nm rib"},
    ),
}

# Host page: fetch the GDS named by ?url=, then mount kwasm with the layer
# properties (the same options kwasm.embed builds for a single component).
VIEWER_HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>kwasm</title><style>html,body,#viewer{height:100%;margin:0}</style>
</head><body><div id="viewer"></div>
<script src="KWASM_SCRIPT"></script>
<script>
const lyp = KWASM_LYP;
const url = new URLSearchParams(location.search).get("url");
fetch(url)
  .then((response) => {
    if (!response.ok) throw new Error(url + ": HTTP " + response.status);
    return response.arrayBuffer();
  })
  .then((buffer) => {
    const bytes = new Uint8Array(buffer);
    let binary = "";
    for (let i = 0; i < bytes.length; i += 0x8000) {
      binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    }
    const options = { gds: btoa(binary), layers: true, lyp };
    Kwasm.mount(document.getElementById("viewer"), options);
  });
</script></body></html>
"""


def _setup_kwasm_viewer(kwasm_dir: Path, viewer_name: str, paths) -> None:
    """Write the kwasm script and this flavour's viewer page.

    The page embeds the flavour's klayout/layers.lyp, or, for flavours without
    one, layer properties built from its layers.yaml.
    """
    import kwasm.embed  # noqa: PLC0415

    kwasm_script = f"kwasm-{kwasm.__version__}.js"
    lyp_path = paths.module / "klayout" / "layers.lyp"
    # The standalone viewer includes HTML. The shared script tag needs only JS.
    script = files("kwasm").joinpath(kwasm_script)
    (kwasm_dir / kwasm_script).write_bytes(script.read_bytes())
    if lyp_path.is_file():
        lyp = lyp_path.read_text()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            lyp = (
                LayerViews(paths.lyp_yaml).to_lyp(Path(tmp) / "layers.lyp").read_text()
            )
    page = VIEWER_HTML.replace("KWASM_SCRIPT", kwasm_script).replace(
        "KWASM_LYP", kwasm.embed._json_script(lyp)
    )
    (kwasm_dir / viewer_name).write_text(page)


def _simple_defaults(factory) -> dict:
    """Parameter defaults that can be written as Python literals."""
    params = inspect.signature(factory).parameters
    return {
        p: v.default
        for p, v in params.items()
        if isinstance(v.default, int | float | str | tuple)
    }


def _write_gds(factory, defaults: dict, path: Path) -> None:
    try:
        c = factory(**defaults)
        c.write(str(path))
        c.plot()
        plt.savefig(str(path.with_suffix(".png")), dpi=150, bbox_inches="tight")
    finally:
        plt.close("all")


def _groups(pdk_module) -> dict[str, list[str]]:
    """Distinguish fixed GDS imports from Python factories and their presets."""
    groups = {"Parametric cells": [], "Presets": [], "Fixed foundry cells": []}
    fixed_module = f"{pdk_module.cells.__name__}.fixed"
    for name, factory in sorted(pdk_module._cells.items()):
        if name.startswith("_"):
            continue
        original = factory.func if isinstance(factory, partial) else factory
        if getattr(original, "__module__", None) == fixed_module:
            groups["Fixed foundry cells"].append(name)
        elif inspect.signature(factory).parameters:
            groups["Parametric cells"].append(name)
        else:
            groups["Presets"].append(name)
    if not groups["Presets"]:
        del groups["Presets"]
    return groups


def _overview(flavour: str, pdk_module, groups: dict[str, list[str]]) -> str:
    """Show routing defaults and the main drawing layers for this process."""
    note, guides = PROCESSES[flavour]
    links = []
    for title, names in groups.items():
        anchor = title.lower().replace(" ", "-")
        if names:
            links.append(f"[{title} ({len(names)})](#{anchor})")
        else:
            # Preserve bookmarks without adding an empty section to the contents.
            links.append(f'<span id="{anchor}">{title} (0)</span>')
    links.append(f"[Model sources and limits](models_{flavour}.md#sources-and-limits)")
    links.append("[Layer stack](layer_stack.md)")
    lines = [
        "## Process overview",
        "",
        note,
        "",
        " · ".join(links),
        "",
        "### Waveguides",
        "",
        f'After `PDK.activate()`, try `cells.straight(cross_section="{next(iter(guides))}")`. '
        "The radii below are cross-section defaults. Individual bends can override them.",
        "",
        "| Waveguide | Cross-section | Core width (µm) | Radius (µm) |",
        "| --- | --- | ---: | ---: |",
    ]
    for name, guide in guides.items():
        xs = pdk_module.PDK.get_cross_section(name)
        lines.append(f"| {guide} | `{name}` | {xs.width:g} | {xs.radius:g} |")

    uses = {
        "WG": "Waveguide core",
        "WG_DF": "Additional waveguide etch",
        "SLAB": "Rib slab",
        "GRA": "Grating etch",
        "NITRIDE": "Silicon nitride core",
        "NITRIDE_ETCH": "Nitride etch, including grating trenches",
        "CLAD_OPEN": "Cladding opening",
        "HEATER": "Heater filament",
        "PAD": "Metal traces and contact pads",
        "ISOLATION": "Thermal isolation trench",
        "EXPOSURE": "E-beam exposure and extra etch",
        "TRENCH_TMP": "Reserved for mask preparation",
        "BLEED": "Die edge bleed strips",
        "FLOORPLAN": "Design area outline",
    }
    if flavour == "si220_student":
        uses.update(ETCH="Additional 120 nm etch", LBL="Etched labels")
    if flavour == "si_sus":
        uses["WG"] = "Etch slots on either side of the core"
        uses["WG_MARK"] = "Core marker for layout and routing only"
        del uses["SLAB"]
    lines.extend(
        [
            "",
            "### Key layers",
            "",
            "| Layer | GDS layer/datatype | Use |",
            "| --- | --- | --- |",
        ]
    )
    for layer in pdk_module.LAYER:
        if layer.name in uses:
            lines.append(
                f"| `{layer.name}` | {layer.layer}/{layer.datatype} | {uses[layer.name]} |"
            )
    return "\n".join(lines) + "\n\n"


def main(flavour: str) -> None:
    """Build the process overview, cell examples and their layout previews."""
    if flavour not in TITLES:
        sys.exit(f"unknown flavour {flavour!r}; expected one of {sorted(TITLES)}")

    pdk_module = importlib.import_module(f"cspdk.{flavour}")
    pdk_module.PDK.activate()
    paths = pdk_module.config.PATH
    groups = _groups(pdk_module)
    filepath = paths.repo / "docs" / f"cells_{flavour}.md"
    kwasm_dir = filepath.parent / "kwasm"
    gds_dir = kwasm_dir / "gds" / flavour
    # Only current factories should appear in the layout browser.
    if gds_dir.exists():
        shutil.rmtree(gds_dir)
    gds_dir.mkdir(parents=True, exist_ok=True)
    viewer_name = f"viewer_{flavour}.html"
    _setup_kwasm_viewer(kwasm_dir, viewer_name, paths)

    with filepath.open("w", encoding="utf-8") as f:
        f.write(f"# {TITLES[flavour]}\n\n")
        f.write(_overview(flavour, pdk_module, groups))
        for heading, names in groups.items():
            if not names:
                continue
            f.write(f"## {heading}\n\n")
            if heading == "Presets":
                f.write("These Python factories take no arguments.\n\n")
            for name in names:
                print(name)
                factory = pdk_module._cells[name]
                defaults = _simple_defaults(factory)
                kwargs = ", ".join(
                    f"{p}={clean_value_json(v)!r}" for p, v in defaults.items()
                )
                f.write(f"### {name}\n\n")
                f.write(f"::: cspdk.{flavour}.cells.{name}\n   :noindex:\n\n")
                _write_gds(factory, defaults, gds_dir / f"{name}.gds")
                f.write('=== "Static"\n\n')
                f.write(f"    ![{name}](kwasm/gds/{flavour}/{name}.png)\n\n")
                f.write('=== "Dynamic"\n\n')
                f.write(
                    f'    <iframe src="kwasm/{viewer_name}?url=gds/{flavour}/{name}.gds"'
                    f' loading="lazy" width="100%" height="400"'
                    f' style="border:none"></iframe>\n\n'
                )
                f.write("```python\n")
                f.write(f"from cspdk.{flavour} import cells, PDK\n\n")
                f.write("PDK.activate()\n\n")
                f.write(f"c = cells.{name}({kwargs})\n")
                f.write("c.draw_ports()\n")
                f.write("c.plot()\n")
                f.write("```\n\n")

    print(f"Wrote {filepath}")


if __name__ == "__main__":
    matplotlib.use("Agg")
    main(sys.argv[1])
