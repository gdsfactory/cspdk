"""Run inside a temporary copy of a sample project for the layout browser."""

import json
import sys
from pathlib import Path

from gdsfactoryplus.compile import build_nyancir_gds
from gdsfactoryplus.schematic_netlist import model_key
from mycspdk.__main__ import main


def export(flavour: str) -> None:
    """Run the sample and compile the editor layouts locally."""
    if flavour == "si220":
        main(all_examples=True)
    else:
        main()

    # Supply the same local model index as the editor, without a library server.
    sources = sorted(Path("mycspdk").glob("*.gsch"))
    library = {
        model_key(symbol["model"]): {"name": symbol["model"].split(".")[-1]}
        for source in sources
        for symbol in json.loads(source.read_text(encoding="utf-8")).values()
        if "model" in symbol
    }
    Path("build/models.nyanlib").write_text(json.dumps(library), encoding="utf-8")
    Path("schematics").mkdir()
    for source in sources:
        gds = Path("schematics") / source.with_suffix(".gds").name
        result = build_nyancir_gds(
            str(source.resolve()),
            str(gds.resolve()),
            f"cspdk.{flavour}",
            str(gds.with_suffix(".dschematic")),
        )
        if result["warnings"]:
            raise RuntimeError(f"{source}: {result['warnings']}")


if __name__ == "__main__":
    export(sys.argv[1])
