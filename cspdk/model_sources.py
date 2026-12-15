"""Look up evidence for the registered SAX models in a CORNERSTONE flavour."""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

# Only aliases from the same platform can inherit a model family's evidence.
_ALIAS_SUFFIXES = {
    "si220": {"rib", "strip"},
    "si340": {"sc", "so", "rc"},
    "si500": {"rc", "ro"},
    "sin200": {"n520", "n638", "n780"},
    "sin300": {"nc", "no"},
}


@dataclass(frozen=True)
class ModelSource:
    """Evidence for a model family. Sweep intervals are in nm, inclusive."""

    basis: str
    intervals_nm: tuple[tuple[int, int], ...]
    notes: str

    def sweep_nm(self, centre_nm: float) -> tuple[int, int] | None:
        """Return the measured or simulated interval containing the band centre."""
        for low, high in self.intervals_nm:
            if low <= centre_nm <= high:
                return low, high
        return None


def model_sources(flavour: str) -> dict[str, ModelSource]:
    """Index the published family table by registered model name, including aliases."""
    module = import_module(f"cspdk.{flavour}")
    path = Path(module.__file__).with_name("model_sources.md")
    blocks = path.read_text(encoding="utf-8").split("\n\n")
    table = next((b for b in blocks if b.startswith("| Model family |")), None)
    if table is None:
        raise ValueError(f"Missing model family table in {path}")
    families = {}
    for row in table.splitlines()[2:]:
        names, basis, spans, notes = (
            field.strip() for field in row.strip("|").split("|")
        )
        intervals = []
        if spans != "—":
            for span in spans.split(","):
                low, high = span.split("–")
                intervals.append((int(low), int(high)))
        source = ModelSource(basis, tuple(intervals), notes)
        for name in re.findall(r"`(\w+)`", names):
            if name in families:
                raise ValueError(f"Duplicate model source for {flavour}.{name}")
            families[name] = source

    sources = {}
    used = set()
    suffixes = _ALIAS_SUFFIXES.get(flavour, ())
    for name in module.PDK.models:
        base, _, suffix = name.rpartition("_")
        family = base if name not in families and suffix in suffixes else name
        if family not in families:
            raise ValueError(f"Missing model source for {flavour}.{name}")
        sources[name] = families[family]
        used.add(family)
    if unused := families.keys() - used:
        raise ValueError(f"Unused model sources in {flavour}: {sorted(unused)}")
    return sources
