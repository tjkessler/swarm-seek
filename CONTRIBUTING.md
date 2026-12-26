# Contributing to Swarm Seek

Bug reports, documentation improvements, tests, and carefully cited variants are welcome.
Please open an issue before starting on larger API or algorithm changes.

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). Report security
issues privately, as described in [SECURITY.md](SECURITY.md).

## Development environment

Swarm Seek supports Python 3.10 to 3.14.

```bash
git clone https://github.com/tjkessler/swarm-seek.git
cd swarm-seek
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,docs,numba,jax,sklearn,optuna]"
pre-commit install
```

Tests for an optional extra are skipped when it is not installed. The reasons behind the
architecture are recorded in [docs/design/DESIGN.md](docs/design/DESIGN.md).

## Checks

CI runs these commands, along with a few checks of the scripts, `CITATION.cff`, and
the built package:

```bash
pre-commit run --all-files
mypy
pytest -m "not slow" --cov
sphinx-build -b html -W --keep-going docs/source docs/build/html
pytest --nbmake examples
```

- Coverage must stay at or above 95%.
- Tests marked `slow` rerun complete published experiments and take several minutes. CI
  runs them weekly and before each release. Run `pytest -m slow` yourself when you change
  the engine or a variant.
- If results change, regenerate the table in the documentation and update the numbers
  quoted in `README.md` and `docs/source/validation.rst`. Check the advice on variants,
  population size, and budgets in the other pages and in the docstrings as well, with
  `scripts/compare_methods.py`. The table takes about half an hour on 9 processes:

  ```bash
  python scripts/reproduce_published_results.py --runs 1000 --jobs 9 \
      --output docs/source/published_results.csv
  ```

- The figures in the documentation and `README.md` show real runs. If results change, make
  them again with `python scripts/make_hero.py` and `python scripts/make_figures.py`, which
  need Matplotlib and Pillow, and check the numbers in their descriptions. Figures in
  `README.md` need relative paths, so that every branch shows its own. The release workflow
  turns them into full addresses for PyPI.
- To refresh the stored notebook outputs, run `pytest --nbmake --overwrite examples`.

## Adding a variant

Subclass `BaseStrategy` in a new module under `src/swarm_seek/variants/`. A variant needs:

1. **A primary citation** in the module docstring, with the equations it implements and
   any deviation from the paper, and a short one with its DOI in the `citation` attribute.
2. **An equation test** in `tests/variants/test_equations.py` that recomputes every
   proposal with scalar arithmetic.
3. **A comparison with published results** as a `LiteratureOracle`. If no usable numbers
   are published, add the variant to `tests/reference_abc.py` and to `VARIANTS` in
   `tests/variants/test_convergence.py` instead. New oracles also need changes to
   `test_oracle_metadata` in `tests/benchmarks/test_oracles.py`, a new results table, and
   new counts (see [Checks](#checks)). The results script expects locators of the form
   `Table 2, Sphere, row limit=10`.
4. **Registration:** call `register_variant` at the end of the module, import the class in
   `variants/__init__.py`, and add the name to `VariantName` in `types/_aliases.py`.
5. **Documentation** in `variants.rst`, `validation.rst`, `limitations.rst`, and `api.rst`
   in `docs/source/`, in the list and the table in `README.md`, and in the docstring of
   `ABC`, plus a changelog entry.

## Pull requests

Keep each pull request to one topic, make sure the checks pass, and fill in the template.
By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).

## Releasing (maintainers)

Publishing a GitHub Release runs `.github/workflows/release.yml`. It builds the package and
runs all checks, including the slow tests. If everything passes, it uploads the package to
PyPI through trusted publishing (environment `pypi`). No PyPI token is stored anywhere.

1. Set `__version__` in `src/swarm_seek/__init__.py` to `X.Y.Z`.
2. In `CHANGELOG.md`, turn `[Unreleased]` into a dated section and update the links at the
   end of the file.
3. In `CITATION.cff`, set `version` and `date-released` to match, and remove the whole
   `identifiers` block, whose DOI belongs to the previous version. Check that the title
   and abstract still describe the package.
4. In `README.md`, replace the note about the development version, if there is one, with the
   commands `pip install swarm-seek` and `pip install "swarm-seek[sklearn]"`. The one in the
   documentation disappears by itself.
5. Merge, then start the CI workflow by hand on `main`. Unlike a normal push, this
   includes the slow tests.
6. When it has passed, publish a GitHub Release with the tag `vX.Y.Z` and the changelog
   section as its text. The workflow stops if the tag does not match `__version__`. Once its
   checks have passed, approve the deployment to `pypi` on the page of the workflow run.
7. Check `pip install swarm-seek==X.Y.Z` and the documentation site. On Read the Docs,
   `stable` has to be active and the default version, because the links in `README.md` lead
   to the default version. Then add the DOI of the new Zenodo record to `CITATION.cff`:

   ```yaml
   identifiers:
     - type: doi
       value: 10.5281/zenodo.NNNNNNNN
       description: This version (vX.Y.Z)
   ```

8. Set `__version__` to the next `.dev0` version, start a new `[Unreleased]` section in
   `CHANGELOG.md`, and put a note about the development version back into `README.md`. Write
   the same into `docs/source/_development_note.txt`, `docs/source/installation.rst`, and the
   start of `docs/source/quickstart.rst`, where the old one names the previous versions.
