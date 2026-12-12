# References

CORNERSTONE process documents and layout templates. The [manifest](manifest.json) records the revision and provenance of each file.

## Contents

- **`CORNERSTONE-GDSII-Template_All-Platforms_Jan_2024-1.gds`** — GDSII template for all Cornerstone platforms.
- **`CORNERSTONE-SOI-Standard-Components-Library-Mar-2023.pdf`** — SOI standard components library.
- **`CORNERSTONE-SiN-Standard-Components-Library-Feb-2022.pdf`** — SiN standard components library.
- **`CORNERSTONE-Suspended-Si-Standard-Components-Library-Feb-2022.pdf`** — Suspended Si standard components library.
- **`components.md`** — Component notes.

## Heater and pad thicknesses

The published process overviews for
[SOI220P](https://github.com/cornerstone-uos/cornerstone-pdk/blob/5ec39c6d679509a47766c0d3b75c3df68e52ded8/SOI220P/process_overview.yaml),
[SOI340](https://github.com/cornerstone-uos/cornerstone-pdk/blob/5ec39c6d679509a47766c0d3b75c3df68e52ded8/SOI340/process_overview.yaml),
[SOI500](https://github.com/cornerstone-uos/cornerstone-pdk/blob/5ec39c6d679509a47766c0d3b75c3df68e52ded8/SOI500/process_overview.yaml),
[SiN200](https://github.com/cornerstone-uos/cornerstone-pdk/blob/5ec39c6d679509a47766c0d3b75c3df68e52ded8/SiN200/process_overview.yaml) and
[SiN300](https://github.com/cornerstone-uos/cornerstone-pdk/blob/5ec39c6d679509a47766c0d3b75c3df68e52ded8/SiN300/process_overview.yaml)
specify 150 ± 10 nm TiN filaments and 220 ± 10 nm Al contacts. The PDKs use
the nominal thicknesses. Electrical extraction still needs sheet and contact
resistances for the actual films.

Use the call-specific oxide thicknesses for the die being modelled. For example,
the SOI220P overview gives 3 µm buried oxide and 2 µm top cladding. The
[Run 50 process flow](october-2026/CORNERSTONE-50th-Call-Design-Guideline.pdf)
on pp. 5–9 gives 2 µm and 1 µm respectively. The Si220 layer stack follows
Run 50. The [SiN300 MPW 14 flow](december-2026/CORNERSTONE-Silicon-Nitride-MPW-14-Design-Guidelines.pdf)
on pp. 4–6 gives 2 µm of top cladding. Both stacks use flat contact planes
and omit the local steps in the oxide.

Si220, Si340 and SiN300 place the bottom of the pad at the top of the
heater. Si500 and SiN200 reference both films to the oxide surface. Their
flat layer volumes overlap at a contact. For extraction, account for the
step over the heater before calculating the pad height.

![Heater and pad contact heights on Si220 and SiN300](../docs/images/heater-stacks.png)

## October 2026 (MPW Run 50, SOI 220 nm)

In `october-2026/`:

- **`CORNERSTONE-50th-Call-Design-Guideline.pdf`** and **`CORNERSTONE-50th-Call-Standard-Components.pdf`** — 220 nm SOI only. Versus the 48th call they add hybrid graphene integration (layers 161–169); the silicon, heater, label and die rules are unchanged.
- **`CORNERSTONE-MPW-Run-50-GDSII-Template.gds`** — SOI 220 template with the full standard-component library (`SOI220_cband/oband_*`, laser, photodiode and graphene cells). Die outlines are unchanged; the packaging-template grating couplers moved 25 um down.

For the original Si220 cells, open the [Run 50 template](october-2026/CORNERSTONE-MPW-Run-50-GDSII-Template.gds)
in KLayout. The PDK draws the layouts in Python and the geometry tests
compare them directly with the named cells in this template.

Keep `CORNERSTONE-GDSII-Template_All-Platforms_Jan_2024-1.gds`: Run 50 only covers SOI 220, and the other platforms' tests read the older template.

## December 2026 (SiN 300 nm MPW #14, SiN 200 nm Visible MPW #4)

In `december-2026/`:

- **`CORNERSTONE-Silicon-Nitride-MPW-14-Design-Guidelines.pdf`**: SiN 300 nm. The rules table is unchanged from MPW #13. The undercut warning for cladding openings (GDS 22) now applies to gaps under 600 nm (it was 400 nm). There is new advice to keep heater filaments 2 um wide for high-load use. The template's own `Heater` filament is still 0.9 um wide, so it does not follow that advice; widen it for high-load use.
- **`CORNERSTONE-Silicon-Nitride-MPW-14-Standard-Components.pdf`**: byte-identical to the MPW #13 PDF.
- **`CORNERSTONE-Silicon-Nitride-MPW-14-GDS-Template.gds`**: renames the library cells (`SiN300_<band>_TE_strip_*`) and adds the flip-chip photodiode cells (`SiN300_PD_FCI300B1_Plain`/`_Integrated`). The grating couplers now have 30 periods, as the PDF says (the old library had 22 at 1550 nm and 36 at 1310 nm). The 1550 nm 1x2 MMI outputs are 2.9 um off-axis, as the PDF says (the old library had 2.95 um). The heater has 100 um pads.
- **`CORNERSTONE-Silicon-Nitride-Visible-MPW-4-Design-Guidelines.pdf`**: SiN 200 nm. The rules table is unchanged from MPW #3. It adds an undercut warning for GDS 204 overlapping GDS 22 under 600 nm.
- **`CORNERSTONE-Silicon-Nitride-Visible-MPW4-Standard-Components.pdf`**: new grating-coupler figures: 638 nm insertion loss -8.34 dB (was -15.06), 520 nm -10.4 dB at 17 degrees (was -13.25 dB at 22), and a 780 nm simulated fibre angle of 24 degrees (was 18).
- **`CORNERSTONE-Silicon-Nitride-Visible-MPW-4-GDS-Template.gds`**: the 638 nm and 520 nm grating couplers have a 200 um taper (520 nm: 30 periods). The 638 nm trench is 0.266 um, so the PDF's "filling factor 0.47" is the unetched tooth. The 638 nm 2x2 MMI is 73.2 um long, as the PDF says (the old library had 81.6 um). The 780 nm MMI outputs are 2.15 um apart, as the PDF says (the old library had 2.25 um). The heater has 100 um pads.

The [SiN300](../tests/fixtures/foundry/sin300) and [SiN200](../tests/fixtures/foundry/sin200) test fixtures include the changed cells, with grating couplers mirrored so the waveguide port is at x = 0. The SiN pre-DRC decks (SiN300 v4.1, SiN200 v2.1) and the refractive-index spreadsheet are Cornerstone-proprietary and stay out of this public repository.

## Ge-on-Si MPW #7 template

In `ge-on-si-mpw7/`:

- **`CORNERSTONE-Ge-on-Si-MPW-7-GDSII-Template.gds`**: the Ge-on-Si MPW #7 GDSII template. It holds the two standard cells (`Ge_on_Si_3800nm_TE_RIB_Waveguide` and `Ge_on_Si_3800nm_TE_RIB_90_Degree_Bend`, the same as the [Ge-on-Si test fixtures](../tests/fixtures/foundry/ge_on_si)), the layer designations and the `Cell0_Ge_on_Si_Institution_Name` outline: 11.47 x 15.45 mm with 35 um bleed strips on 98/0 along the east and west edges. The MPW #7 guideline and components PDFs sit one level up: `../CORNERSTONE-GeonSi-MPW-7-Design-Guidelines.pdf` and `../CORNERSTONE-Ge-on-Si-7-Call-Standard-Components.pdf`.

## si220 cells from before Run 50

`si220-pre-run50/` keeps the old si220 GDS files that exist in no other reference (old MZIs, modulators, defect detector, EBL apodised grating, the older SOI 220 template). See its README.

## Manifest

Keep each delivery in its own directory so earlier revisions remain available. For each PDF, GDS or OAS file, use its path relative to `references/` as the key in [manifest.json](manifest.json).

| Field | Meaning |
| --- | --- |
| `sha256`, `bytes` | File digest and size from `sha256sum "$file"` and `wc -c < "$file"`. |
| `revision` | Foundry call, document version or best known release period. |
| `source_url` | Recorded download, catalogue or source repository URL. |
| `retrieved` | Date the file was obtained, in YYYY-MM-DD format. |
| `added`, `commit` | Author date and commit on the main branch that introduced this version of the file, including earlier paths. |

Use `null` for an unverified source URL or retrieval date. The original four files came from [doplaydo/pdk-reference-files](https://github.com/doplaydo/pdk-reference-files) (`d822010`). Commit `973acec` and the [Run 50 submission guide](../docs/mpw50_submission.md) identify the [live calls page](https://cornerstone.sotonfab.co.uk/mpw/live-calls/) for the June PDFs and Run 50 design guideline. That listing changes over time. The repository records no exact retrieval dates for these deliveries, so the Git dates are kept separately.

Run `uv run pytest -q tests/test_reference_manifest.py` from the repository root to check tracked paths, file contents and metadata.
