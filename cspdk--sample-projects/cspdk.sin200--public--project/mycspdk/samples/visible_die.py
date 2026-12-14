"""SiN200 characterisation die with propagation and distribution references."""

import gdsfactory as gf
from cspdk.sin200 import LAYER, cells

from mycspdk.samples.phased_array import phased_array
from mycspdk.samples.splitter_tree import splitter_tree
from mycspdk.samples.visible_cutback import visible_cutback


@gf.cell
def visible_die() -> gf.Component:
    """Group 520, 638 and 780 nm circuits in horizontal bands, south to north."""
    c = gf.Component()
    c.absorb(c << cells.die_frame())
    cross = gf.c.cross(length=140, width=16, layer=LAYER.LBL, port_type=None)
    for x in (-5420, 5420):
        for y in (-7470, 7470):
            mark = c << cross
            mark.dcenter = (x, y)
            c.absorb(mark)

    def label(text: str, x: float, y: float, size: int = 9) -> None:
        ref = c << gf.c.text_rectangular(text, size=size, layer=LAYER.LBL)
        ref.dcenter = (x, y)
        c.absorb(ref)

    # The same west-side cutbacks set the reference for every wavelength.
    bank = visible_cutback(with_frame=False)
    cutbacks = c.add_ref(bank, name="cutbacks")
    cutbacks.dmovey(-1100)
    c.add_ports(cutbacks.ports)
    sites = []
    for path in bank.info["paths"]:
        name = path["input_port"].removesuffix("_in")
        sites.append(
            dict(
                site=name,
                kind="cutback",
                wavelength_nm=path["wavelength_nm"],
                fiber_angle_deg=path["fiber_angle_deg"],
                input_port=path["input_port"],
                output_count=1,
                pitch_um=250,
                phase_step_deg="",
                arm_mm=path["arm_mm"],
                path_length_um=path["path_length_um"],
                extra_length_um=path["extra_length_um"],
            )
        )

    def place(
        device: gf.Component,
        name: str,
        x: float,
        y: float,
        nm: int,
        pitch: int,
        phase: int | None = None,
    ) -> None:
        ref = c.add_ref(device, name=name)
        ref.dx = x
        ref.dmovey(y)
        c.add_ports(ref.ports, prefix=f"{name}_")
        label(name, x, y + (1090 if phase is None else 220))
        sites.append(
            dict(
                site=name,
                kind="splitter" if phase is None else "array",
                wavelength_nm=nm,
                fiber_angle_deg=angles[nm],
                input_port=f"{name}_in",
                output_count=len(ref.ports) - 1,
                pitch_um=pitch,
                phase_step_deg="" if phase is None else phase,
                arm_mm="",
                path_length_um="",
                extra_length_um="",
            )
        )

    angles = {520: 17, 638: 18, 780: 22}
    for nm, y in ((520, -6100), (638, -1100), (780, 3900)):
        label(f"{nm} NM", 4650, y + 350, 28)
        label(f"TE {angles[nm]} DEG", 4650, y, 18)
        label("1 TO 9 MM", 4650, y - 300, 14)

    # Compare each common split ratio at two collection pitches.
    x = -5190.0
    for depth, pitch in (
        (1, 127),
        (2, 127),
        (3, 127),
        (4, 127),
        (3, 250),
        (2, 250),
        (1, 250),
    ):
        tree = splitter_tree(stages=depth, output_pitch=pitch)
        place(tree, f"S{2**depth}-P{pitch}", x + tree.dxsize / 2, -3740, 520, pitch)
        x += tree.dxsize + 245

    # Hold pitch fixed along each row and phase step fixed down each column.
    for nm, base in ((638, 0), (780, 5000)):
        for row, pitch in enumerate((10, 15, 20)):
            for col, phase in enumerate(range(-135, 136, 45)):
                sign = "M" if phase < 0 else "P"
                name = f"A{nm}-{pitch}-{sign}{abs(phase)}"
                device = phased_array(
                    wavelength_nm=nm, pitch=pitch, phase_step_deg=phase
                )
                place(
                    device,
                    name,
                    (col - 3) * 1500,
                    base + 500 + row * 700,
                    nm,
                    pitch,
                    phase,
                )
    c.info["sites"] = sites
    return c
