"""Export Si220 teaching layouts and check every expected LVS diagnostic."""

import argparse
from collections import Counter
from importlib import import_module
from inspect import getdoc
from pathlib import Path

import elvis

from cspdk.si220 import LAYER, PDK

# KLayout category paths below LVS, in teaching order. Multiple entries
# capture the distinct consequences of a single mistake.
CASES = {
    "reference": (),
    "reversed_ports": ("port.mismatch", "port.mismatch"),
    "open_port": ("port.missing_in_layout", "open"),
    "array_instances": ("port.mismatch", "port.mismatch"),
    "instance_missing_in_layout": ("instance.missing_in_layout",),
    "instance_missing_in_schematic": ("instance.missing_in_schematic",),
    "net_missing_in_layout": ("net.missing_in_layout", "open", "open"),
    "net_missing_in_schematic": ("net.missing_in_schematic",),
    "optical_short": ("short",),
    "electrical_short": ("short", "short", "net.missing_in_schematic"),
    "hierarchical_short": ("short", "net.missing_in_schematic"),
    "wire_crossing": ("short", "net.missing_in_schematic"),
    "same_net": (),
    "via_short": ("short", "net.missing_in_schematic"),
}


def run_case(name: str, output: Path) -> str:
    """Check the initial report and require a clean repair for each fault."""
    lesson = import_module(f"{__package__}.{name}")
    options = {"short_layers": [tuple(LAYER.PAD)], "use_pins": True}
    options.update(getattr(lesson, "OPTIONS", {}))
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    lines = [f"## {name}", "", getdoc(lesson), ""]
    variants = ("initial", "repair") if CASES[name] else ("initial",)
    for version in variants:
        fixed = version == "repair"
        layout, schematic = lesson.example(fixed=fixed)
        # Elvis uses the file stem as the report's top cell. KLayout needs
        # that name to match the actual cell to position its markers.
        layout.name = f"{name}_{version}"
        path = layout.write_gds(directory / f"{layout.name}.gds")
        layout.delete()  # Release the temporary top cell for another run.
        report = elvis.lvs_rdb(str(path), schematic, **options)
        report.save(str(path.with_suffix(".lyrdb")))
        found = Counter(
            report.category_by_id(item.category_id()).path().removeprefix("LVS.")
            for item in report.each_item()
        )
        expected = Counter() if fixed else Counter(CASES[name])
        if found != expected:
            raise RuntimeError(
                f"{path}: expected {dict(expected)}, found {dict(found)}"
            )
        status = f"{report.num_items()} expected markers" if found else "clean"
        if report.num_items() == 1:
            status = "1 expected marker"
        print(f"{name}/{version} — {status}")
        lines.extend(
            [
                f"**{version.title()}** · [{path.name}]({name}/{path.name}) · "
                f"[KLayout report]({name}/{path.stem}.lyrdb) · {status}",
                "",
            ]
        )
        if found:
            lines.extend([elvis.error_summary(report), ""])
    return "\n".join(lines)


def main() -> None:
    """Run a single exercise or the complete set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("--output", type=Path, default=Path("build/lvs"))
    args = parser.parse_args()
    PDK.activate()
    names = [args.case] if args.case else CASES
    sections = [run_case(name, args.output) for name in names]
    index = args.output / f"{args.case or 'README'}.md"
    heading = "# Si220 LVS exercises\n\nThese layouts contain deliberate faults. Keep them out of fabrication submissions.\n\n"
    index.write_text(heading + "\n".join(sections), encoding="utf-8")
    print(index)


if __name__ == "__main__":
    main()
