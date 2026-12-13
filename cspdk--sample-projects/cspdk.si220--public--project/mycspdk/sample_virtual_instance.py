import gdsfactory as gf


@gf.cell
def sample_virtual_instance() -> gf.Component:
    """Connect two 4 µm strip sections at 30° using virtual instances."""
    c = gf.Component()
    w = gf.components.straight(length=4.0, cross_section="strip_cband")
    w1 = c.add_ref_off_grid(w)
    w1.rotate(30)

    w2 = c.add_ref_off_grid(w)
    w2.connect("o1", w1["o2"])
    return c


@gf.cell(check_instances=False)
def sample_virtual_instance_bad() -> gf.Component:
    """Show the same off-grid connection with ordinary references for comparison."""
    c = gf.Component()
    w = gf.components.straight(length=4.0, cross_section="strip_cband")
    w1 = c.add_ref(w)
    w1.rotate(30)

    w2 = c.add_ref(w)
    w2.connect("o1", w1["o2"])
    return c
