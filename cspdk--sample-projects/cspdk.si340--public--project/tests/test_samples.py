"""Tests for the Si SOI 340 nm sample cells and their circuit simulation."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from mycspdk.samples.mzi_with_gratings import mzi_spectrum, mzi_with_gratings


@pytest.mark.parametrize("cross_section", ["xs_sc340", "xs_so340", "xs_rc340"])
@pytest.mark.parametrize("pitch", [127, 250, 500])
def test_mzi_with_gratings_builds(cross_section: str, pitch: float) -> None:
    """After the combiner, the two outputs must stay separate on the mask."""
    c = mzi_with_gratings(cross_section=cross_section, grating_pitch=pitch)
    assert {p.name for p in c.ports} == {"in", "out1", "out2"}
    assert c.ports["out2"].dy - c.ports["out1"].dy == pytest.approx(pitch)
    # The two arms enclose one loop. A crossing in the fanout closes another.
    layer = c.insts["mzi"].ports["o2"].layer
    (core,) = c.get_region(layer, merge=True).each()
    assert core.holes() == 1
    if cross_section == "xs_rc340":
        slab = c.get_region("SLAB", merge=True)
        assert slab.space_check(c.kcl.to_dbu(0.2), ignore_angle=45).is_empty()


def test_grating_pitch():
    """Overlapping output gratings cannot be measured independently."""
    with pytest.raises(ValueError, match="grating_pitch"):
        mzi_with_gratings(grating_pitch=5)
    with pytest.raises(ValueError, match="grating_pitch"):
        mzi_with_gratings(cross_section="xs_rc340", grating_pitch=20.1)


@pytest.mark.parametrize("cross_section", ["xs_sc340", "xs_so340", "xs_rc340"])
def test_mzi_outputs_interfere(cross_section: str) -> None:
    """The outputs are complementary: out1's share of the light swings from 0 to 1."""
    _, t = mzi_spectrum(cross_section=cross_section, points=201)
    share = t["out1"] / (t["out1"] + t["out2"])
    assert float(jnp.min(share)) < 0.01
    assert float(jnp.max(share)) > 0.99
