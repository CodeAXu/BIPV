# City-scale building-integrated photovoltaics

Code and analysis workbooks for a study of rooftop and facade building-integrated
photovoltaics (BIPV) submitted to Nature Cities. The scripts cover building geometry,
Radiance irradiance simulations, random-forest coefficient prediction and photovoltaic
generation. The tables contain generation, economic and carbon results and their inputs.

**Release:** 0.1.0, 2 December 2026. This repository combines all ten scripts from the
two supplied source archives and all sixteen workbooks from the selected data archive.
Code and data are included here together; no second repository is required.

## Repository contents

```text
.
|-- README.md                  Repository overview
|-- LICENSE                    MIT license for software
|-- LICENSE_SCOPE.md           Software/data license boundary
|-- CITATION.md                How to cite this repository version
|-- requirements-demo.txt      Tested numerical-demo dependencies
|-- requirements-workflow.txt  Full workflow dependency inventory
|-- scripts/                   Ten research scripts and a path helper
|-- data/
|   |-- workbooks/             Sixteen English-language Excel workbooks
|   |-- metadata/              File, sheet, column and source-URL indices
|   |-- FILE_GUIDE.md          Workbook descriptions
|   `-- RIGHTS.md              Data rights and source attribution
|-- examples/                  Synthetic PV demonstration and expected output
|-- tests/                     Seven focused verification tests
|-- tools/                     Side-effect-free numerical test loader
|-- docs/                      Workflow, changes and reproducibility scope
|-- SHA256SUMS.txt             Repository file checksums
`-- verify_repository.py       Read-only integrity verification
```

## Start here

- **Read the data:** [Workbook guide](data/FILE_GUIDE.md) and [data README](data/README.md).
- **Understand the code:** [Script guide](docs/SCRIPT_GUIDE.md).
- **Review the correction:** [Area-normalization changelog](docs/CHANGELOG.md).
- **Review what can be reproduced:** [Reproducibility scope](docs/REPRODUCIBILITY.md).
- **Upload this directory:** [Upload instructions](UPLOAD.md).

## Install and test

Python 3.14.6 on Windows was used for the numerical tests and demo. The tested package
versions are recorded in [tested_environment.json](docs/tested_environment.json).
The small demo needs no GPU or raw city inputs.

```sh
python -m venv .venv
# Activate .venv using your shell's activation command.
python -m pip install -r requirements-demo.txt
python -m unittest discover -s tests -v
python examples/pv_area_demo.py
python verify_repository.py
```

The demo uses four synthetic one-hour irradiance values, not research observations.
[Expected output](examples/expected_output.json) includes module area 2.08131 m2 and
STC module power approximately 333.0823 W. Tests and demo run in seconds on the
packaging machine. Dependency installation time depends on the network and platform.

`requirements-workflow.txt` lists the additional Python dependencies used by the
research scripts. A complete Radiance/Ladybug Tools runtime is also required for
ray tracing. This is a dependency inventory, not the original simulation environment
lockfile; full Radiance execution was not tested in this release.

## Research workflow

```text
Building GeoJSON + EPW
  -> shade.py                   Surface irradiance in SQLite
  -> build_training_data.py     Grid features and coefficient training targets
  -> Forest.py                  Model evaluation
  -> train_shade.py             Predictor-compatible model pack
  -> predict.py                 Batch grid coefficient prediction
  -> Pvlib.py                   Grid and city electricity generation
```

The two original files named `get.py` have different functions. They are retained as
`build_training_data.py` and `local_carbon_npv.py`. [Source mapping](docs/source_mapping.csv)
records the original archive, filename and checksum.

`predict_new_region.py` is a separate single-region generation variant. `energy.py`
is a separate CEC-module ModelChain calculation. `total.py` counts buildings, and
`local_carbon_npv.py` is an auxiliary carbon-inclusive local NPV analysis. Their
physical parameters and purposes are not silently combined.

## Paths and inputs

The scripts use `work/` as the default root for external simulation inputs and
generated outputs. `local_carbon_npv.py` reads the bundled `data/workbooks/` by default.
No personal computer or server path is required. Optional environment variables
`BIPV_WORK_DIR` and `BIPV_ANALYSIS_DIR` override those defaults.

The raw building GeoJSON, EPW weather, Radiance databases, full training CSVs and
trained model packs are not included in the supplied archives. They are required
for a complete research rerun. Review city/CRS/model settings before running the
scripts. Several scripts perform I/O at import time; run them as scripts rather than
importing them. `energy.py` updates its SQLite input, so use a working copy.

## PV module area correction

Two supplied functions omitted the conversion from module power to power density.
Both now use:

```text
power density [W/m2] = module power [W] / module area [m2] * performance ratio
energy [kWh] = sum(power density * interval hours) * envelope area [m2] / 1000
```

The batch `Pvlib.py` branch uses 1.855 x 1.122 m = 2.08131 m2, with its supplied
approximately 333 W electrical parameterization. The single-region branch retains
its original 1.908795 m2 geometry and different electrical parameters. These branches
are not interchangeable. Other physical assumptions were not changed during packaging.

## Data preservation and scope

The sixteen XLSX files are English-language versions of the selected input archive.
Filenames, worksheet names, labels and notes were translated. Numeric values, cached
results, calculation rules and workbook layouts were preserved. Formula text references
were updated only where required by the translated labels.
The area correction was not applied to the workbooks a second time. The main city
generation and LCOE-wide tables contain 1,090 non-empty city records.

This is a source-and-analysis-data release, not a claim that the complete submitted
paper can be regenerated from this repository alone. Historical identity-matching
assumptions and differing generation configurations are documented in
[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). No new full-city simulations, economic
recalculations or figure regeneration were performed for this release.

## License and citation

Software is licensed under [MIT](LICENSE). The software license does not cover
third-party records or the Excel data; see [license scope](LICENSE_SCOPE.md) and
[data rights](data/RIGHTS.md). Recorded source URLs are indexed in
`data/metadata/source_urls.csv`; a source URL does not establish redistribution rights.

For citation, use the repository location and a specific release/commit as described
in [CITATION.md](CITATION.md). No author identities, article DOI, archive DOI or
publication status have been invented.

## English-language edition

All repository filenames, documentation, code comments and messages, and workbook
text use English. Generated grid-feature labels are synchronized across the training,
prediction and test scripts. Pre-existing external CSVs or model packs that use the
former labels require the corresponding English labels before use with this edition.
The source archive labels in `docs/source_mapping.csv` are English descriptors;
the recorded source-script hashes identify the original inputs.
