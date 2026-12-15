"""gflvs LVS rules for cspdk: ``gflvs.run_lvs(netlist, library, DEFAULT_LVS_CONFIG)``.

Importing this package imports gflvs; ``import cspdk`` never does.
"""

from cspdk.lvs.rules import (
    DEFAULT_LVS_CONFIG,
    DEVICE_TEMPLATES,
    LAYER_CONNECTIVITY,
    PARAMETER_EXTRACTORS,
    build_lvs_config,
)

__all__ = [
    "DEFAULT_LVS_CONFIG",
    "DEVICE_TEMPLATES",
    "LAYER_CONNECTIVITY",
    "PARAMETER_EXTRACTORS",
    "build_lvs_config",
]
