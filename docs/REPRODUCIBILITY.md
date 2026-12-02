# Reproducibility scope and input requirements

## What was verified

- Every supplied source script is represented in the merged directory.
- Original functions are retained; edits to numerical function bodies are confined
  to module-area validation and normalization in the two PV density functions.
- Python syntax was checked without importing scripts that perform file I/O.
- The area correction was tested numerically using the actual pvlib functions on
  synthetic roof and wall irradiance, including zero input and invalid module area.
- The bundled workbooks are exact copies of the selected data ZIP, not regenerated
  outputs of this release. Hashes allow verification of the distributed files.

## Not supplied in the two code ZIPs or the analysis-data ZIP

- Building GeoJSON inputs and a resolved city/region-to-file manifest.
- EPW weather files and the city-to-weather mapping used for the analysis.
- Radiance output databases and the full grid-level coefficient training CSVs.
- Trained joblib model packs and a historical dependency/Radiance environment lock.
- Per-grid coefficient and energy CSVs for a full production generation run.
- Complete economic reprocessing, classification and manuscript-figure generation
  scripts. The XLSX files contain analysis outputs but are not a replacement for
  all of those generating scripts.

These omissions prevent an independent end-to-end rerun from this package alone.
They do not prevent inspection of the supplied code, testing the area correction,
or reading the supplied analysis workbooks. No full-city simulation, model retraining
or figure regeneration was performed as part of this packaging task.

## Source-version limits to review before a research rerun

1. The batch and single-region generation scripts retain different electrical
   parameterizations. They are alternative branches, not interchangeable stages.
2. The supplied prediction scripts set `USE_MEAN_FOR_ROOF_NONDIRECT = False`.
   A manuscript describing a training-set-mean rooftop non-direct coefficient
   requires the corresponding run configuration; it was not silently substituted.
3. The legacy auxiliary NPV script still joins some records by city/model name and
   its CSV resolver searches basenames. The batch predictor also writes city-named
   CSVs to a shared directory. Same-named places require an explicit region/record
   mapping before rerunning these paths. Packaging and area normalization do not
   constitute a repair of those historical city-identity assumptions.
4. `energy.py` retains its illustrative CEC module, location and inverter settings.
   It is not evidence that those settings generated the submitted global results.
5. Spreadsheet record counts and summary tabs belong to the author-selected data
   snapshot. The packaging audit is structural, not a new certification that all
   spreadsheet results match the final manuscript or corrected Data 1-5.

No raw data, pretrained weights, DOI, author names or numerical results have been
invented to fill these gaps. Record the actual production configuration and inputs
in a versioned archive before claiming complete reproducibility.
