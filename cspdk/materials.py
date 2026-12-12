"""Reference materials for CORNERSTONE layer stacks.

Optical data come from the CC0 refractiveindex.info database. The RF cards
are provisional estimates for extraction, pending foundry values (#458).
Selecting a card here does not change the circuit models.
"""

from pdk_schema import (
    Index,
    MaterialCard,
    Regime,
    ScalarValue,
    Sellmeier,
    SellmeierPoleSquared,
    Validity,
    declare,
)

_DATABASE = "https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main"

# Li's 293 K table, (vacuum wavelength in µm, real refractive index).
_SI_TABLE = (
    (1.20, 3.5167),
    (1.22, 3.5133),
    (1.24, 3.5102),
    (1.26, 3.5072),
    (1.28, 3.5043),
    (1.30, 3.5016),
    (1.32, 3.4990),
    (1.34, 3.4965),
    (1.36, 3.4941),
    (1.38, 3.4918),
    (1.40, 3.4896),
    (1.45, 3.4845),
    (1.50, 3.4799),
    (1.55, 3.4757),
    (1.60, 3.4719),
    (1.65, 3.4684),
    (1.70, 3.4653),
    (1.80, 3.4597),
    (1.90, 3.4550),
    (2.00, 3.4510),
    (2.25, 3.4431),
    (2.50, 3.4375),
    (2.75, 3.4334),
    (3.00, 3.4302),
    (4.00, 3.4229),
    (5.00, 3.4195),
    (6.00, 3.4177),
    (7.00, 3.4165),
    (8.00, 3.4158),
    (9.00, 3.4153),
    (10.0, 3.4150),
    (11.0, 3.4147),
    (12.0, 3.4145),
    (13.0, 3.4144),
    (14.0, 3.4142),
)


def _wavelength_range(low: float, high: float) -> Validity:
    return declare(
        Validity,
        over={"wavelength": {"min": low, "max": high, "unit": "um"}},
        on_out_of_range="raise",
    )


def _conductor(name: str, resistivity_ohm_m: float) -> MaterialCard:
    return declare(
        MaterialCard,
        name=name,
        rf=declare(
            Regime,
            temperature_ref=None,
            provenance={
                "source": "gdsfactory",
                "label": f"Assumed {name} thin-film resistivity",
                "maturity": "toy_model",
                "comment": "Provisional DC extraction estimate. No foundry measurements.",
                "url": "https://github.com/gdsfactory/cspdk/pull/459",
            },
            conductivity=ScalarValue(unit="S/m", value=1 / resistivity_ohm_m),
            permittivity=None,
            permeability=None,
        ),
    )


def _optical(
    name: str,
    *,
    temperature: float | None,
    label: str,
    data_file: str,
    citations: list[dict[str, str]],
    permittivity: Index | Sellmeier | SellmeierPoleSquared,
) -> MaterialCard:
    return declare(
        MaterialCard,
        name=name,
        optical=declare(
            Regime,
            temperature_ref=temperature,
            provenance={
                "source": "literature",
                "label": label,
                "maturity": "empirical",
                "citations": citations,
                "data_url": f"{_DATABASE}/{data_file}",
            },
            permittivity=permittivity,
            conductivity=None,
            permeability=None,
        ),
    )


MATERIAL_CARDS = {
    "Si": _optical(
        "Si",
        temperature=293.0,
        label="Li, crystalline silicon at 293 K",
        data_file="Si/nk/Li-293K.yml",
        citations=[{"role": "data", "doi": "10.1063/1.555624"}],
        permittivity=declare(
            Index,
            validity=_wavelength_range(_SI_TABLE[0][0], _SI_TABLE[-1][0]),
            n={
                "type": "tabulated",
                "unit": "",
                "data": {
                    "dims": ["wavelength"],
                    "coords": {
                        "wavelength": {
                            "values": [wl for wl, _ in _SI_TABLE],
                            "unit": "um",
                        }
                    },
                    "values": [n for _, n in _SI_TABLE],
                    "interp": "linear",
                },
            },
            k=None,
            conductivity=None,
        ),
    ),
    "SiN": _optical(
        "SiN",
        temperature=None,
        label="Luke et al., 340 nm silicon nitride film",
        data_file="Si3N4/nk/Luke.yml",
        citations=[{"role": "fit", "doi": "10.1364/OL.40.004823"}],
        permittivity=declare(
            Sellmeier,
            validity=_wavelength_range(0.310, 5.504),
            offset=0,
            terms=[
                {"b": 3.0249, "c_um": 0.1353406},
                {"b": 40314, "c_um": 1239.842},
            ],
            conductivity=None,
        ),
    ),
    "Ge": _optical(
        "Ge",
        temperature=293.0,
        label="Barnes and Piltch fit to Icenogle et al., germanium at 293 K",
        data_file="Ge/nk/Icenogle.yml",
        citations=[
            {"role": "data", "doi": "10.1364/AO.15.002348"},
            {"role": "fit", "doi": "10.1364/JOSA.69.000178"},
        ],
        permittivity=declare(
            SellmeierPoleSquared,
            validity=_wavelength_range(2.5, 12),
            offset=8.28156,
            terms=[
                {"b": 6.7288, "c_um2": 0.44105},
                {"b": 0.21307, "c_um2": 3870.1},
            ],
            conductivity=None,
        ),
    ),
    "Al": _conductor("Al", resistivity_ohm_m=2.8e-8),
    "TiN": _conductor("TiN", resistivity_ohm_m=1e-6),
}
