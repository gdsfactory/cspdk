# Student SOI MPW 9

This process defines ribs and gratings in one 120 nm etch of a 220 nm
silicon film. The remaining slab is 100 nm thick. The buried oxide is
2 µm thick and the top cladding is 1 µm. There is no metal step.

Start with the [MZI die](../../cspdk--sample-projects/cspdk.si220_student--public--project/README.md)
to compare two path imbalances with a straight reference. To try one device
from the repository checkout, run the following in Python.

```python
from cspdk.si220_student import PDK, cells, tech

PDK.activate()
grating = cells.grating_coupler()
print(grating.ports["o2"].center)
etch = tech.etch_region(grating)
```

## Drawn layers

| GDS | Name | Purpose |
| --- | --- | --- |
| 3/0 | WG | Silicon to protect, including the grating teeth |
| 4/0 | ETCH | Additional openings |
| 99/0 | FLOORPLAN | Centred 6 × 3 mm design area |
| 100/0 | LBL | Etched labels |

The MPW 9 guidelines, §5, specify 5 µm trenches around WG. Mask preparation
subtracts WG from the expanded region and adds ETCH and LBL. The preview
returns this etch as a KLayout region in database units. Keep the original
drawn layers for review. The separate e-beam workshop has a different
grating layer, trench width and exposure budget.

## Geometry and measurements

The [student library](../../references/Standard-Components-Library.pdf)
describes the 1550 nm TE components. The rib is 450 nm wide, the nominal
bend radius is 25 µm and both MMIs have 10 µm port extensions. For the
60-period grating, start with a fibre angle of 10°.

After alignment against the MPW 9 template, the default straight, both MMIs
and the grating match exactly. The crossing uses four symmetric arms and
differs by 1 nm at one corner. The bend uses a sampled circular path and
agrees within 3 nm. The [model notes](model_sources.md) describe measured
and assumed values.

Use the call-specific design rules and pre-DRC before submission. The
example GDS is for layout review. MPW 9 requires a 1 nm grid and a top cell
named `Cell0_[Name of Institution]`.
