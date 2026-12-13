# Si220 tutorials

From the project root, run `uv sync --extra notebooks` and select the
project's Python environment in your notebook editor. Run each notebook from
the first cell. The notebooks use local solvers and need no cloud simulations.
The Femwell installation requires a platform with a Gmsh wheel.

| Notebook | What to check |
| --- | --- |
| [Inside the PDK](00_inside_the_pdk.ipynb) | Compare the masks, stack heights and strip and rib cross-sections. |
| [Layout](10_layout.ipynb) | Route a splitter to 30 µm output pitch and read the exported GDS back. |
| [Optical modes](20_modesolver_fem.ipynb) | Refine the mesh and compare the fundamental TE effective index. |
| [Heater FEM](22_heater_fem.ipynb) | Check energy balance and the temperature rise for an illustrative heat load. |
| [MZI](30_mzi.ipynb) | Double the path difference and measure the change in fringe spacing. |
| [Ring](31_ring.ipynb) | Compare the simulated free spectral range with the round-trip estimate. |
| [MZI optimisation](4_circuit_optimization.ipynb) | Minimise o4 transmission at 1552.4 nm and verify the redrawn layout. |
| [Ring optimisation](5_ring_optimization.ipynb) | Choose a radius for 5 nm resonance spacing on a 0.1 µm search grid. |

Run `uv run --extra notebooks pytest -q notebooks/test_notebooks.py` for a headless
check. The FEM exercises use simplified materials and boundary conditions.
The heater exercise cannot establish safe drive currents.
