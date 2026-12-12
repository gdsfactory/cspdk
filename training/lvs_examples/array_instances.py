"""Check port numbering on a GDS array reference.

Elvis identifies each element as ``splitters<column.row>``. Numbering the
inputs north to south while numbering outputs south to north swaps the
two outer inputs. Use the same zero-based row index on both sides.
"""

import gdsfactory as gf

from cspdk.si220 import cells


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Expose all nine ports on a three-row array of Si220 splitters."""
    layout = gf.Component()
    bank = layout.add_ref(cells.mmi1x2(), name="splitters", rows=3, row_pitch=40)
    for row in range(3):
        input_row = row if fixed else 2 - row
        layout.add_port(f"in_{row}", port=bank.ports["o1", 0, input_row])
        layout.add_port(f"upper_{row}", port=bank.ports["o2", 0, row])
        layout.add_port(f"lower_{row}", port=bank.ports["o3", 0, row])

    expected = {
        "instances": {
            f"splitters<0.{row}>": {"component": "mmi1x2"} for row in range(3)
        },
        "nets": [],
        "ports": {
            f"{name}_{row}": f"splitters<0.{row}>,{port}"
            for row in range(3)
            for name, port in (("in", "o1"), ("upper", "o2"), ("lower", "o3"))
        },
    }
    return layout, expected
