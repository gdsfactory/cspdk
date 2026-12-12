"""Compare the C- and O-band couplers and their optical ports in KLayout."""

import gdsfactory as gf

from cspdk.sin300 import PDK, cells

if __name__ == "__main__":
    PDK.activate()
    gf.grid([cells.coupler_nc(), cells.coupler_no()], shape=(2, 1)).show()
