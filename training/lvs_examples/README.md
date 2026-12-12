# Find a wiring mistake with Si220 LVS

From the CSPDK repository root, run one example with Elvis.

```bash
uv run --extra dev python -m training.lvs_examples wire_crossing
```

Open `build/lvs/wire_crossing/wire_crossing_initial.gds` in KLayout. In the
Marker Database Browser, load the matching `.lyrdb` file. Follow the two
metal traces to their crossing, then compare the `_repair` layout and report.
[See how the route changes](wire_crossing.py).

![PAD nets before and after correcting the crossing](../../docs/images/wire-crossing.png)

Try `open_port` for a missing optical connection or `reversed_ports` for a
labelling mistake. These layouts contain deliberate faults and must stay
out of fabrication submissions.

## All exercises

Omit the exercise name to build the full set and its index at
`build/lvs/README.md`. The runner checks the exact initial marker counts
and requires a clean report for every repair.

| Exercise | Expected initial report | What to investigate |
| --- | --- | --- |
| [Reference](reference.py) | Clean | Trace launch to readout through a straight. |
| [Reversed ports](reversed_ports.py) | 2 port mismatches | Compare the fibre names with the reference. The masks are identical. |
| [Open port](open_port.py) | 1 missing port and 1 open | Export the splitter's lower output. |
| [Array instances](array_instances.py) | 2 port mismatches | Match input and output row numbering on the array. |
| [Instance missing in layout](instance_missing_in_layout.py) | 1 missing layout instance | Restore the A1 label. |
| [Instance missing in schematic](instance_missing_in_schematic.py) | 1 missing schematic instance | Declare the label in the instance list. |
| [Net missing in layout](net_missing_in_layout.py) | 1 missing layout net and 2 opens | Close the 5 µm gap at the splitter input. |
| [Net missing in schematic](net_missing_in_schematic.py) | 1 missing schematic net | Declare the physical grating-to-splitter link. |
| [Optical short](optical_short.py) | 1 short | Inspect where the two S-bends overlap on silicon. |
| [Electrical short](electrical_short.py) | 2 shorts and 1 extra net | Remove the bridge touching both traces at the top level. |
| [Hierarchical short](hierarchical_short.py) | 1 short and 1 extra net | Inspect the spur inside the lower trace. |
| [Wire crossing](wire_crossing.py) | 1 short and 1 extra net | Route the vertical wire around the east pad. |
| [Same net](same_net.py) | Clean | Both crossing segments belong to one pad pair. |
| [Cross-layer short](via_short.py) | 1 short and 1 extra net | Shorten the contact that reaches the neighbouring pad. |

Each `example()` returns a layout and an independent Python netlist. Read
`missing_in_schematic` as a connection or instance present in the layout
but absent from that netlist. In the two missing-schematic exercises the
repair changes the reference and leaves the layout alone.

Compare **wire crossing** with **same net** before moving any metal.
Only the first joins two independent circuits. Then try **cross-layer short**.
Si220 has no separate via mask. This exercise uses the overlap of the Run 50
graphene pad (165/2) and contact (163/2) to illustrate a via-like fault.
The contact extends 2 µm onto a second pad. Checking only 165/2 misses it.
The lesson enables this layer pair locally and leaves the PDK's heater
connectivity unchanged.
