"""Connect two C-band splitters with a pair of 30 µm Euler bends."""

import gdsfactory as gf

from cspdk.sin300 import PDK, cells, tech

if __name__ == "__main__":
    PDK.activate()
    c = gf.Component()
    first = c << cells.mmi1x2_nc()
    second = c << cells.mmi1x2_nc()
    second.dmove((500, 100))
    tech.route_single(c, first.ports["o3"], second.ports["o1"])
    c.show()
