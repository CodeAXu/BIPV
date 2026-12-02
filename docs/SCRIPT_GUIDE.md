# Script guide

All ten source scripts are present. Two same-named files were renamed by function.
`scripts/project_paths.py` is a new path helper, not an additional scientific model.

| Script | Purpose and manuscript-method connection | Main inputs | Main outputs |
| --- | --- | --- | --- |
| `shade.py` | Radiance training simulations of direct and non-direct surface irradiance | City building GeoJSON, EPW, projected CRS, Radiance runtime | `DataBase/<city>.db` with surface metadata and hourly irradiance |
| `build_training_data.py` | Grid construction, morphology features and irradiance-coefficient training targets; originally the first `get.py` | `DataBase/`, `geojson/`, `epw/` | `CSV_Data/<city>.csv` |
| `Forest.py` | Train/test evaluation of coefficient regressors, grouped city splits and metrics | `CSV_Data/` | Validation CSVs, feature importances, `rf_model_pack_coeff_only.joblib` |
| `train_shade.py` | Fit the model pack consumed by the prediction scripts | `CSV_Data/` | `RF_Results/shading_model_pack.joblib`, metadata and importance CSVs |
| `predict.py` | Batch extraction of grid morphology and prediction of irradiance coefficients | Region-grouped `geojson/` and `epw/`, `shading_model_pack.joblib` | `Predict_Results_Batch/` grid coefficient CSVs and city summary |
| `Pvlib.py` | Reconstruct irradiance, calculate temperature and single-diode power, normalize by module area and aggregate generation | Coefficient CSVs, EPW, batch PV parameters | `Energy_Results/` per-grid generation and city summary |
| `predict_new_region.py` | Single-region feature extraction, coefficient prediction and generation; separate parameter variant | `CHINA/geojson/<region>.geojson`, `CHINA/epw/<region>.epw`, model pack | `Predict_Results/<region>/` generation, summaries and optional hourly output |
| `energy.py` | Separate surface-level CEC module/ModelChain electricity calculation | Surface irradiance SQLite and EPW | Updates to SQLite plus facade/orientation CSV summaries |
| `total.py` | Counts buildings after geometry and height filtering | Region-grouped GeoJSON | Building-count CSVs and checkpoints |
| `local_carbon_npv.py` | Auxiliary local carbon-inclusive NPV screen; originally the second `get.py` | LCOE/carbon workbook, generation workbook, grid energy CSVs | Local driver CSVs and selection audit; not the paper's local rooftop LCOE threshold screen |

## Typical execution order

These commands describe stages, not an automatic end-to-end reproduction. Supply
the inputs and set each script's city/CRS/grid settings before execution.

```sh
python scripts/shade.py
python scripts/build_training_data.py
python scripts/Forest.py
python scripts/train_shade.py
python scripts/predict.py
python scripts/Pvlib.py
```

`Forest.py` and `train_shade.py` serve different purposes and produce differently
named model packs; do not rename one pack and assume compatibility. The prediction
scripts request `shading_model_pack.joblib`, which is produced by `train_shade.py`.

The Radiance and training-data scripts use single-city files directly under their
input folders. The batch predictor expects the region/continent subfolders listed
in its `REGION_FOLDERS` setting. The supplied lists, filtering thresholds, seed,
training/test definitions and coefficient clipping rules were retained.

## Do not mix the generation branches

| Branch | Module geometry | Electrical profile | Intended interpretation |
| --- | --- | --- | --- |
| `Pvlib.py` | 1.855 x 1.122 m, 2.08131 m2 | Supplied 11 A photocurrent single-diode profile; about 333 W at STC | Batch generation branch with area normalization added |
| `predict_new_region.py` | Supplied 1.855 x 1.029 m, 1.908795 m2 | Supplied 5.5 A profile; about 166.5 W at STC | Older separate single-region parameter variant; not the 16% batch profile |
| `energy.py` | From selected CEC module `A_c` | CEC module plus inverter ModelChain | Separate whole-panel calculation, already accounts for module area via panel count |

No commercial module identity is asserted for the custom single-diode profiles.
The batch wall multiplier 0.85 is retained, separate from system performance ratio
0.85. Neither multiplier nor any electrical parameter was changed during packaging.
