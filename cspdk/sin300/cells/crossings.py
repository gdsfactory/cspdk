"""Legacy SiN300 crossings from the two TE strip crossing masks."""

from functools import partial

import gdsfactory as gf

from cspdk._cells import _crossing
from cspdk.sin300._schematic import crossing_schematic
from cspdk.sin300.tech import LAYER

# One eighth of each 9 µm crossing, from the port to the diagonal.
# (distance from centre, half-width) in nm from the archived
# SiN300nm_{1310,1550}nm_TE_STRIP_Crossing.gds masks in tests/fixtures/foundry.
# fmt: off
_PROFILE_NM = {
    "xs_no": (
        (4500, 475), (4455, 500), (4409, 527), (4364, 555), (4318, 583),
        (4273, 612), (4227, 640), (4182, 668), (4136, 694), (4091, 719),
        (4045, 742), (4000, 762), (3955, 780), (3909, 794), (3864, 804),
        (3818, 810), (3773, 811), (3727, 807), (3682, 799), (3636, 787),
        (3591, 774), (3545, 761), (3500, 749), (3455, 740), (3409, 736),
        (3364, 737), (3318, 744), (3273, 756), (3227, 772), (3182, 789),
        (3136, 806), (3091, 821), (3045, 833), (3000, 840), (2955, 841),
        (2909, 837), (2864, 829), (2818, 820), (2773, 812), (2727, 804),
        (2682, 801), (2636, 802), (2591, 811), (2545, 825), (2500, 842),
        (2455, 862), (2409, 882), (2364, 900), (2318, 914), (2273, 922),
        (2227, 923), (2182, 916), (2136, 904), (2091, 888), (2045, 872),
        (2000, 857), (1955, 845), (1909, 840), (1864, 842), (1818, 852),
        (1773, 866), (1727, 881), (1682, 892), (1636, 894), (1591, 884),
        (1570, 872), (1391, 909), (1162, 955), (990, 990),
    ),
    "xs_nc": (
        (4500, 600), (4455, 838), (4409, 1057), (4364, 1259), (4318, 1442),
        (4273, 1606), (4227, 1750), (4182, 1874), (4136, 1977), (4091, 2060),
        (4045, 2121), (4000, 2160), (3955, 2177), (3909, 2171), (3864, 2142),
        (3818, 2089), (3773, 2012), (3727, 1911), (3682, 1788), (3636, 1651),
        (3591, 1506), (3545, 1360), (3500, 1221), (3455, 1094), (3409, 988),
        (3364, 909), (3318, 859), (3273, 835), (3227, 831), (3182, 843),
        (3136, 864), (3091, 890), (3045, 916), (3000, 935), (2955, 946),
        (2909, 947), (2864, 942), (2818, 933), (2773, 922), (2727, 911),
        (2682, 904), (2636, 901), (2591, 905), (2545, 915), (2500, 930),
        (2455, 946), (2409, 962), (2364, 975), (2318, 984), (2273, 986),
        (2227, 979), (2182, 963), (2136, 942), (2091, 918), (2045, 894),
        (2000, 874), (1955, 860), (1909, 856), (1864, 864), (1818, 884),
        (1773, 913), (1727, 945), (1682, 974), (1636, 996), (1591, 1005),
        (1545, 997), (1500, 965), (1455, 908), (1452, 904), (1429, 909),
        (1223, 955), (1024, 1000), (1005, 1005),
    ),
}
# fmt: on


@gf.cell(tags=["crossings"], schematic_function=crossing_schematic)
def crossing(
    cross_section: str = "xs_nc", length_straight: float = 0.0
) -> gf.Component:
    """Legacy four-port crossing, absent from the MPW 14 template.

    Args:
        cross_section: xs_nc for 1550 nm or xs_no for 1310 nm.
        length_straight: additional straight length in µm on each arm.
    """
    if cross_section not in _PROFILE_NM:
        raise ValueError("SiN300 crossings require xs_nc or xs_no")
    profile = tuple((d / 1000, w / 1000) for d, w in _PROFILE_NM[cross_section])
    return _crossing(profile, LAYER.NITRIDE, length_straight)


crossing_nc = partial(crossing, cross_section="xs_nc")
crossing_no = partial(crossing, cross_section="xs_no")
