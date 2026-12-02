# Packaging changes, 2026-12-02

- Took the union of ten scripts from two source ZIPs. No original script or function
  was dropped. No byte-identical scripts were found.
- Renamed the training `get.py` to `build_training_data.py`; renamed the auxiliary
  NPV `get.py` to `local_carbon_npv.py` so they can coexist in one directory.
- Replaced machine-specific input/output roots with a common `BIPV_WORK_DIR` path
  helper and `BIPV_ANALYSIS_DIR` for the auxiliary spreadsheet reader.
- In `Pvlib.py`, declared module area as `1.855 * 1.122 = 2.08131 m2` and added
  `power_flat / PV_MODULE_AREA_M2` before the existing performance-ratio operation.
- In `predict_new_region.py`, replaced the ineffective `power_flat = power_flat`
  statement with the missing area division, using the existing area 1.908795 m2.
- Both numerical functions reject non-finite or non-positive module area.
- Added numerical tests, a synthetic demo, dependency inventories, source mapping,
  metadata and MIT license. The first package retained original workbook bytes; this English-language edition translates workbook text without recalculating numeric results.
- Combined code and data into one repository, with Excel files in `data/workbooks/`.
  The auxiliary spreadsheet reader defaults to this bundled folder; its optional
  `BIPV_ANALYSIS_DIR` override remains available. No new numerical changes were made
  during this repository consolidation.

Under otherwise identical inputs, the missing-normalization correction scales
the batch power densities by `1 / 2.08131`; the single-region variant scales by
`1 / 1.908795`. These are code-change relationships, not an instruction to rescale
the distributed workbooks. Those workbooks may already include separate corrections.

No change was made to module electrical parameters, efficiency assumptions, PR,
wall multiplier, grid scale, model split, sample membership or spreadsheet values.
`energy.py` already uses module area in panel counts and in per-area output; adding
another area division there would be incorrect.

## English-language edition

- Translated workbook and instruction filenames, documentation, code comments and
  messages, worksheet labels, source descriptions and existing notes into English.
- Synchronized filename references, feature labels, metadata and checksums.
- Preserved numeric workbook values, formula caches, calculation rules and layouts.
- Original source files and the preceding package remain unchanged.
