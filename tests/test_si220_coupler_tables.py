"""The Si220 coupling tables should be traceable to their simulated inputs."""

import json

import pytest
import xarray as xr

from cspdk.model_sources import model_sources
from cspdk.si220.samples import coupler_cmt

SPLITTINGS = json.loads(coupler_cmt.CACHE.read_text())


@pytest.mark.parametrize(
    "path", sorted(coupler_cmt.MODELS.glob("*.nc")), ids=lambda p: p.stem
)
def test_table_provenance(path) -> None:
    """Link each table to the matching band, geometry and cached mode solves."""
    with xr.open_dataarray(path) as table:
        attrs = table.attrs
        assert attrs["source"] == "simulation"
        band, kind = attrs["input_key"].split(",")
        suffix = "" if band == "cband" else f"_{band}"
        assert path.stem in {f"{name}_{kind}{suffix}" for name in coupler_cmt.GRIDS}
        raw = SPLITTINGS[attrs["input_key"]]
        assert attrs == coupler_cmt.table_metadata(band, kind, raw)
        assert table.wavelength.min().item() == attrs["wavelength_min_um"]
        assert table.wavelength.max().item() == attrs["wavelength_max_um"]
        model = (
            "coupler_ring" if path.stem.startswith("coupler_racetrack") else "coupler"
        )
        span = model_sources("si220")[model].sweep_nm(
            1000 * table.wavelength.mean().item()
        )
        assert span == pytest.approx(
            (1000 * attrs["wavelength_min_um"], 1000 * attrs["wavelength_max_um"])
        )
        # Check a solved gap against the cached mode splitting, including the bends.
        fit = coupler_cmt.fit(raw)
        ring = path.stem.startswith("coupler_racetrack")
        kappa = coupler_cmt.ring_kappa if ring else coupler_cmt.dc_kappa
        point = table.sel(wavelength=fit["wl0"], gap=0.25, method="nearest")
        point = point.isel({dim: size // 2 for dim, size in point.sizes.items()})
        geometry = {dim: point[dim].item() for dim in table.dims if dim != "wavelength"}
        expected = kappa(fit, point.wavelength.item(), **geometry)
        assert point.item() == pytest.approx(expected, rel=1e-8)
