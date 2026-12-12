"""Generate example imports for user-supplied files in the current directory's gds/."""

import gdsfactory as gf

if __name__ == "__main__":
    print(gf.write_cells.get_import_gds_script("gds", module="cspdk.sin300.cells"))
