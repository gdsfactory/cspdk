"""Parameter checks shared by the flavours' cells."""

from __future__ import annotations

import math

from gdsfactory.snap import snap_to_grid

NITRIDE_LONG_WIDTH = 0.35

# Equality passes, as in the design-rule tables; the tolerance absorbs float noise.
_TOLERANCE = 1e-9


def check_min(name: str, value: float | None, minimum: float, source: str) -> None:
    """Check a dimension in um. None selects the cell's default geometry."""
    if value is None:
        return
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < minimum - _TOLERANCE:
        raise ValueError(
            f"{name}={value} um is below the {minimum} um minimum ({source})"
        )


def check_radius(radius: float | None) -> None:
    """Only None selects the cross-section default, even if the backend accepts zero."""
    if radius is not None and (not math.isfinite(radius) or radius <= 0):
        raise ValueError("Bend radius must be positive and finite")


def check_nitride_run(
    length: float, width: float, source: str, *, gap: float | None = None
) -> None:
    """Layer 203 has the same long-run limits on both nitride platforms."""
    if snap_to_grid(length) > 20:
        rule = f"{source}, runs over 20 um"
        check_min("width", width, NITRIDE_LONG_WIDTH, rule)
        check_min("gap", gap, 0.25, rule)
