# SiN200 visible waveguide measurements

## Measure waveguide loss

Use a pair of fibres at 250 µm pitch on the west side of the MPW #4 die.
Each group has five U-shaped paths. From south to north the labelled distances
to the turn are 1, 3, 5, 7 and 9 mm. The first pair is the reference.
For example, inject at `n638_0_in` and collect at `n638_0_out`.

| Group | Wavelength | Grating angle | Test width |
| --- | --- | --- | --- |
| South | 520 nm | 17° | 360 nm |
| Centre | 638 nm | 18° | 360 nm |
| North | 780 nm | 22° | 500 nm |

The 520 nm gratings have 270 nm ports. A 10 µm taper widens each to 360 nm
because MPW #4 limits long, narrow runs on layer 203. This group measures the
wider guide. The 520 nm model assumes 5 dB/cm at both widths until a
measurement is available.

Use `build/visible_cutback_paths.csv` to pair the ports in `visible_cutback.csv`.
The `arm_mm` column matches the die label. The uniform guide length
(`route_length_um`) includes both Euler bends. The length between grating
waveguide ports (`path_length_um`) also includes the two 10 µm transitions at
520 nm. To fit loss in dB/cm directly, regress insertion loss against
`extra_length_um / 10000` within each band. This distance is relative to the
shortest path in that band.

Within one group, each step adds 4 mm of straight waveguide and keeps the
same two bends and gratings. Record positive insertion loss in dB and fit
each group separately. This example uses synthetic measurements.

```python
from mycspdk.samples.visible_cutback import propagation_loss_db_cm

loss = propagation_loss_db_cm((1, 3, 5, 7, 9), (18, 19.2, 20.4, 21.6, 22.8))
print(f"{loss:.2f} dB/cm")  # 3.00 dB/cm
```

## Check the extracted circuit

Use the updated CSPDK checkout for the 360 nm guide and taper models.
CSPDK 2.2.0 predates them. Run this example from the sample
project with the checkout's environment.

```python
import numpy as np
import sax
from cspdk.sin200 import PDK
from mycspdk.samples.visible_cutback import visible_cutback

PDK.activate()
simulate, _ = sax.circuit(
    visible_cutback().get_netlist(), models=PDK.models, backend="filipsson_gunnar"
)
s = simulate(wl=0.52)
for i in range(5):
    t = s[f"n520_{i}_in", f"n520_{i}_out"]
    print(f"{-20 * np.log10(abs(t)):.2f} dB")
```

The three wavelength groups are disconnected. This backend keeps out-of-band
NaNs in the other groups from invalidating the chosen path. Each step adds
4 mm of guide, giving 2 dB more loss at the assumed propagation rate.
