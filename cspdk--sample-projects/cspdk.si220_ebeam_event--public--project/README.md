# CORNERSTONE 220 nm SOI e-beam workshop

**Event only.** This example uses the provisional `cspdk.si220_ebeam_event`
process. Use `cspdk.si220` for regular MPW designs.

## First run

The December dry run requires a 3 µm trench bias and a 1.5 mm² exposure
limit. CSPDK 2.2.0 uses the October rules, so the export stops on that
version. To use the checkout, run these commands with Python 3.12 and uv
from this project directory inside the repository.

```bash
uv run --project ../.. python -m mycspdk
uv run --project ../.. --extra dev python -m pytest -q
```

The `--project ../..` option selects the repository's environment while
keeping the sample directory as the working directory. Add `--help` after
`mycspdk` to list options or `--output build/trial` to save a separate run.

The local checks and simulation run without a viewer. Only the optional
`uv run gfp test` command requires a [GDSFactory+](https://gdsfactory.com)
subscription.

## Read the outputs

- `build/ring_die.gds` contains the drawn 6 × 3 mm design. Measure the ring
  on the bottom I/O row and the loopback one row above. Divide the ring
  power by the loopback power at each wavelength to normalise the grating response.
- `build/ring_transmission.csv` gives wavelength in nm and the simulated
  through-port power fraction of the ring alone. The SAX sweep uses a
  placeholder coupling fraction. Use the resonance spacing to explore the
  group index assumption of 3.85. The dip depth needs calibration.

## Check the event rules

The exporter requires the 11 December 2026 settings of 3 µm bias and
1.5 mm² maximum merged exposure on 4/0. It stops before writing files
if the installed settings differ or the design fails a check.

Confirm the designated PDK release with the workshop organisers before
submission. To check the written GDS and inspect the exposure separately, run

```bash
uv run --project ../.. python -m cspdk.si220_ebeam_event.tapeout build/ring_die.gds -o build/
```

Keep `ring_die_exposure.gds` for inspection. Use the original drawn design
as the input to the event checks. See [ring_die.py](mycspdk/samples/ring_die.py)
for the layout and SAX sweep.

In GDSFactory+ v2, open [ring_through.gsch](mycspdk/ring_through.gsch)
and sweep transmission from o1 to o2. Compare the dips with the CSV.
Use [ring_die.gsch](mycspdk/ring_die.gsch) to edit the full layout.
Its grating connections are internal to the die, so it has no external
simulation ports.
