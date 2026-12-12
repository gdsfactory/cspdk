"""File locations for the student SOI process."""

from pathlib import Path


class PATH:
    """Paths consumed by the cell and model catalogue generators."""

    module = Path(__file__).resolve().parent
    repo = module.parent.parent
    lyp_yaml = module / "layers.yaml"
