## [Unreleased](https://github.com/pace-neutrons/resins/compare/0.1.0...HEAD)

### Requirements

- Removed the `typing_extensions` dependency. (Python 3.11 is sufficient.)

### Added

- Added Lagrange model `AbINS_v2` (via the new `floored_polynomial` model form), matching Abins
  in Mantid 6.15+: Cu(220) uses a 0.8 meV (2σ) floor instead of a step at 25 meV, and is now valid
  below 1.6 meV.
- Added support for `os.PathLike[str]` paths (such as `pathlib.Path`) in `Instrument.from_file()`.

### Changed

- **Breaking:** changed 1D models' `get_kernel()`, `get_peak()`, and `broaden()` to take `*meshes`
  instead of `mesh` (only breaks `mesh=` keyword calls; still expects a single mesh array).
- **Breaking:** renamed the instrument YAML model key `function` to `form`, and the corresponding
  `ModelData.function` attribute to `ModelData.form`, because the value names a model's mathematical
  form rather than a Python function or a resolution function.
- **Breaking:** reject unknown keyword arguments to `Instrument.get_resolution_function()` and
  `Instrument.get_model_data()`. An invalid configuration name or value now raises
  `InvalidConfigurationError`, and an unknown setting now raises `UnknownModelArgumentError`.
- **Breaking:** removed the `**_` catch-all from `InstrumentModel.__init__` and its subclasses, so a
  custom model must take only its own settings and forward only appropriate arguments to
  `super().__init__`.
- **Breaking:** changed the Lagrange default model and `AbINS` alias from `AbINS_v1` to `AbINS_v2`,
  changing Cu(220) widths below 34.5 meV.
- **Breaking:** changed `DiscontinuousPolynomialModel1D` (`discontinuous_polynomial`) to take `fit`
  and cutoff resolutions directly as σ rather than 2σ, matching the other polynomial models.
  (Lagrange `AbINS_v1` data was adjusted accordingly, so its results are unchanged.)

### Removed

- **Breaking:** removed the `INSTRUMENT_DATA_PATH` variable from `resins.instrument`. Instrument
  data files are now located with `importlib.resources`.
  ([#65](https://github.com/pace-neutrons/resins/pull/65))

### Fixed

- Fixed `GenericBoxcar1DModel.get_characteristics()` passing `self.width` and `len(points)` to
  `np.full()` in the wrong order, and added unit test.
- Fixed `PyChopModelNonFermi._get_chop_times()` raising `KeyError` on single-frequency
  configurations due to missing `default_phase` and `is_phase_independent` keys in the
  synthetic source chopper.

### Documentation

- Added a developer docs page on testing and on regenerating the reference data.
- Fixed ambiguous cross-references to `data_class` and `polynomial` in the PyChop API docs.
  (`PyChopModelCNCS` and `PyChopModelLET` now declare `data_class` themselves;
  `PyChopModelNonFermi` no longer lists inherited members.)

### Maintenance

- Comparison tests
  - Reworked the tests to read reference values committed in `tests/reference_data/`, instead of
    running Mantid, Abins and PyChop. (They now run with plain `pytest`, without conda.)
  - Generated the reference data with locked pixi environments in `dev/reference/`. (Manual only,
    never part of routine CI; see its README.)
  - Made the Abins TOSCA test assert agreement with Abins. (It could not fail before.)
  - Replaced the identical TOSCA "forward" and "backward" fixtures with one resolution function.
  - Converted energies with Abins' `MILLI_EV_TO_WAVENUMBER` in both directions, not a slightly
    different inverse constant.
- Developer tools
  - Removed obsolete developer scratch scripts (`dev/design.md`, `dev/developer_utils.py`,
    `dev/plotting/plot_pychop.py`, `dev/convert_units.py` and `dev/test_convert_units.py`).
- Unit testing
  - Patched `importlib.resources.files()` in the `Instrument` tests, in place of the removed
    `INSTRUMENT_DATA_PATH`. ([#65](https://github.com/pace-neutrons/resins/pull/65))
  - Set pytest `testpaths` to `tests/`, so `pytest` skips the developer scripts in `dev/`.
- Type checking
  - Corrected static type annotations across `src/resins/`.
  - Added `ty check` to the GitHub Actions `lint` workflow.
- Dependencies
  - Added static type checking packages to the `lint` dependency group: `ty ~= 1.4`,
    `jaxtyping ~= 0.3.11`, `scipy-stubs ~= 1.17`, and `types-PyYAML ~= 6.0`.
  - Moved the documentation requirements from `docs/requirements.txt` to a `doc` dependency group
    in `pyproject.toml`. (Possible now that `sphinx_parsed_codeblock` is on PyPI.)
    ([#66](https://github.com/pace-neutrons/resins/pull/66))
  - Pinned `pygments < 2.21` in the `doc` group. (`sphinx_parsed_codeblock` imports `escape_html`,
    which Pygments 2.21 removed.)
  - Added a `test` dependency group, installed with `pip install --group test`.
  - Removed `tox`, `tox-conda` and the git dependency on mducle/pychop.
  - Removed `Pint` from the `dev` extra now that `dev/convert_units.py` is removed.
- GitHub Actions
  - Replaced the Miniconda and `tox` test workflow with `setup-python` on Python 3.11 and 3.14
    (Ubuntu) and 3.14 (Windows).
  - Added a manually triggered `generate_reference_data.yml` workflow.
  - Updated GitHub Actions to current releases (`actions/checkout@v7`, `actions/setup-python@v7`,
    `prefix-dev/setup-pixi@v0.11.0`, `actions/upload-artifact@v7`).

## [0.1.0](https://github.com/pace-neutrons/resins/releases/tag/0.1.0) - 2026-01-21

Initial PyPI release. API should be considered unstable between minor
versions until 1.0.

Resolution functions from AbINS (including Pychop) are implemented and
validated. Currently broaden() method operates on "sparse" points; on
dense pre-binned data this is not computationally optimal but gives an
"exact" reference for approximate optimised schemes.
