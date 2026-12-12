FLAVOURS = si220 si340 si500 sin200 sin300 si_sus ge_on_si si220_ebeam_event si220_student

# Gmsh has no Linux ARM64 wheel. Keep the base contributor install usable there.
SOLVER_EXTRAS = --extra femwell --extra tidy3d
ifeq ($(shell uname -sm),Linux aarch64)
SOLVER_EXTRAS =
endif

install:
	uv venv --python 3.12
	uv sync --extra docs --extra dev $(SOLVER_EXTRAS)

dev: install
	curl -sf https://raw.githubusercontent.com/doplaydo/pdk-ci-workflow-public/main/templates/.pre-commit-config.yaml -o .pre-commit-config.yaml
	uv run pre-commit clean
	uv run pre-commit install

rm-samples:
	rm -rf cspdk/si220/samples cspdk/sin300/samples cspdk/si500/samples

gf-main:
	uv pip install "gdsfactory @ git+https://github.com/gdsfactory/gdsfactory.git@main"

test:
	uv run pytest -s

test-pex:
	uv run --no-sync python -c "import gfpex.gfpex"  # fail here, not skip in pytest, if gfpex or a dependency is missing
	uv run --no-sync pytest tests/test_pex_cspdk.py -v

test-ports:
	uv run pytest -s tests/test_si220_unified_regressions.py::test_optical_port_positions tests/test_si500.py::test_optical_port_positions tests/test_sin300.py::test_optical_port_positions

test-force: install
	uv run pytest -s --update-gds-refs --force-regen

test-fail-fast:
	uv run pytest -s -x

update-pre:
	pre-commit autoupdate

git-rm-merged:
	git branch -D `git branch --merged | grep -v \* | xargs`

build:
	rm -rf dist
	uv build

jupytext:
	jupytext docs/**/*.ipynb --to py

notebooks:
	jupytext docs/**/*.py --to ipynb

docs-pdf:
	for f in $(FLAVOURS); do uv run python .github/write_cells.py $$f || exit 1; done
	for f in $(FLAVOURS); do uv run python .github/write_models.py $$f || exit 1; done
	uv run --extra docs python .github/write_notebooks.py
	uv run python .github/write_layer_stack.py
	cp CHANGELOG.md docs/changelog.md
	cp README.md docs/index.md
	uv run mkdocs build -f mkdocs-pdf.yml

docs:
	for f in $(FLAVOURS); do uv run python .github/write_cells.py $$f || exit 1; done
	for f in $(FLAVOURS); do uv run python .github/write_models.py $$f || exit 1; done
	uv run --extra docs python .github/write_notebooks.py
	uv run python .github/write_layer_stack.py
	cp CHANGELOG.md docs/changelog.md
	cp README.md docs/index.md
	uv run --extra docs zensical build -f docs/zensical.toml

docs-serve:
	for f in $(FLAVOURS); do uv run python .github/write_cells.py $$f || exit 1; done
	for f in $(FLAVOURS); do uv run python .github/write_models.py $$f || exit 1; done
	uv run --extra docs python .github/write_notebooks.py
	uv run python .github/write_layer_stack.py
	cp CHANGELOG.md docs/changelog.md
	cp README.md docs/index.md
	uv run --extra docs zensical serve -f docs/zensical.toml -a localhost:8080

update-changelog:
	claude -p "remove links and make a user friendly changelog from @CHANGELOG.md to @docs/changelog.md"

.PHONY: drc drc-sample doc docs docs-pdf build update-changelog test-pex
