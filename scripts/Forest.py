import os
import re
import glob
import json
import joblib
import warnings
from project_paths import work_path
from roof_nondirect import ROOF_NONDIRECT_TARGET, training_roof_mean
from sklearn.dummy import DummyRegressor

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")


# =========================================================
# 0. Parameter settings
# =========================================================
DATA_DIR = work_path("CSV_Data")
OUTPUT_DIR = work_path("RF_Results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42

# None = Use all scales; to exclude 250m， change to [500, 750, 1000]
GRID_SIZES_TO_USE = [1000]
# GRID_SIZES_TO_USE = [500, 750, 1000]

# "loso" = Cross-city holdout by city group
# "random" = Random test split
# "manual" = Manually specified training set / test set
EVAL_MODE = "manual"

# =========================================================
# Manual split settings
# =========================================================
# Recommended: "City_Group"， to avoid leakage from Ankara1/Ankara2 partitions of the same city
# To split by specific CSV filenames, change to "Test_City"
MANUAL_SPLIT_BY = "City_Group"

# Manually specify the test set
# If MANUAL_SPLIT_BY = "City_Group"， enter city-group names here, for example "Auckland", "Ankara"
# If MANUAL_SPLIT_BY = "Test_City"， enter specific CSV filenames without .csv the suffix
MANUAL_TEST_GROUPS = [
    "Abu_dhabi",
    "Aleppo",
    "Bangkok",
    "Karachi",
    "Herat",
    "Conakry",
    "Dar_es_Salaam",
    "Kampala",
    "Johannesburg",
    "Toronto",
    "Mexico_city",
    "Vancouver",
    "Lima",
    "Manaus",
    "Oslo",
    "Sydney",

    # Replacement cities retained from the preceding run
    "Bukavu",
    "Maputo",
    "Busan",
    "Madrid",
    "Medellin",

    # Cities newly added to this test set
    "Dakar",
    "Tashkend",
    "Monterrey",
    "Dhaka",
    "Berlin",
    "Montevideo",
]

# Short display name for console and result tables, avoiding excessively long city lists
MANUAL_TEST_NAME = "Manual_Test_27_Cities"

# Short tag for output filenames to avoid excessive filename length
MANUAL_RESULT_TAG = "manual_27_city_group_test"

# Print compact console columns only; full city lists remain in the output CSV in
PRINT_COMPACT_RESULTS = True

# Manually specified training set
# If left empty []， use all cities outside the test set by default / city groups as the training set
MANUAL_TRAIN_GROUPS = [
    # "Aden",
    # "David",
    # "Graz",
    # "Homs",
    # "Turkmenabat",
    # "Wellington",
]

SAVE_MANUAL_SPLIT_LIST = True

MAX_DIRECT_TRAIN_ROWS = 200000

# Whether to train final models on all data after evaluation.
# For a quick look at manual evaluation results, first change to False。
TRAIN_FINAL_MODEL_ON_ALL_DATA = True


RF_COEFF_PARAMS = dict(
    n_estimators=220,
    max_depth=30,
    min_samples_leaf=8,
    max_features=0.7,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# =========================================================
# 1. Basic utility functions
# =========================================================
def city_name_from_path(path):
    name = os.path.splitext(os.path.basename(path))[0]
    name = name.replace("(1)", "")
    return name


def city_group_from_city_name(city):
    """
     Combine partitions of the same city into one group. 
     For example: 
    Ankara1 -> Ankara
    Ankara_2 -> Ankara
    Blumenau_1 -> Blumenau
    Abu_dhabi2 -> Abu_dhabi
    """
    return re.sub(r"[_-]?\d+$", "", city)


def safe_filename_token(text):
    text = str(text)
    text = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")


def select_existing(df, cols):
    return [c for c in cols if c in df.columns]


def make_rf_pipeline(params):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(**params))
    ])


def get_rf_from_pipeline(model):
    if isinstance(model, Pipeline):
        return model.named_steps["rf"]
    return model


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if len(y_true) == 0:
        return {
            "N": 0,
            "R2": np.nan,
            "MAE": np.nan,
            "RMSE": np.nan,
            "Bias(%)": np.nan
        }

    r2 = r2_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else np.nan
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    denom = np.sum(y_true)
    bias = np.nan if abs(denom) < 1e-12 else np.sum(y_pred - y_true) / denom * 100.0

    return {
        "N": len(y_true),
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "Bias(%)": bias
    }


def calc_metrics_weighted(y_true, y_pred, weight):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    weight = np.asarray(weight, dtype=float)

    valid = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & np.isfinite(weight)
        & (weight > 0)
    )

    y_true = y_true[valid]
    y_pred = y_pred[valid]
    weight = weight[valid]

    if len(y_true) == 0:
        return {
            "N": 0,
            "R2": np.nan,
            "MAE": np.nan,
            "RMSE": np.nan,
            "Bias(%)": np.nan
        }

    r2 = r2_score(y_true, y_pred, sample_weight=weight) if len(np.unique(y_true)) > 1 else np.nan
    mae = mean_absolute_error(y_true, y_pred, sample_weight=weight)
    rmse = np.sqrt(np.average((y_pred - y_true) ** 2, weights=weight))

    denom = np.sum(weight * y_true)
    bias = np.nan if abs(denom) < 1e-12 else np.sum(weight * (y_pred - y_true)) / denom * 100.0

    return {
        "N": len(y_true),
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "Bias(%)": bias
    }

def calc_true_pred_mean(y_true, y_pred):
    """
     Non-direct model: 
     Calculate the current test set's / mean observed and predicted values for test cities. 
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(y_true) & np.isfinite(y_pred)

    if valid.sum() == 0:
        return np.nan, np.nan

    true_value = np.mean(y_true[valid])
    pred_value = np.mean(y_pred[valid])

    return true_value, pred_value


def calc_true_pred_mean_weighted(y_true, y_pred, weight):
    """
    Direct  Model: 
     Use exactly the same  sqrt(bin_hours)  weights as the current error evaluation, 
     calculate mean observed and predicted values. 
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    weight = np.asarray(weight, dtype=float)

    valid = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & np.isfinite(weight)
        & (weight > 0)
    )

    if valid.sum() == 0:
        return np.nan, np.nan

    y_true = y_true[valid]
    y_pred = y_pred[valid]
    weight = weight[valid]

    true_value = np.average(
        y_true,
        weights=weight
    )

    pred_value = np.average(
        y_pred,
        weights=weight
    )

    return true_value, pred_value


def parse_bin_key(bin_key):
    """
     Input example :
    ALT00_15_AZ030_060
    """
    m = re.match(r"ALT(\d+)_(\d+)_AZ(\d+)_(\d+)", bin_key)
    if m is None:
        raise ValueError(f"Cannot parse solar bin: {bin_key}")

    alt_lo = int(m.group(1))
    alt_hi = int(m.group(2))
    az_lo = int(m.group(3))
    az_hi = int(m.group(4))

    alt_mid = (alt_lo + alt_hi) / 2.0
    az_mid = (az_lo + az_hi) / 2.0

    if az_mid >= 360:
        az_mid -= 360

    return alt_lo, alt_hi, az_lo, az_hi, alt_mid, az_mid


# =========================================================
# 2. Separate predictors by target
# =========================================================
def get_feature_groups(df):
    """
     Based on the current  CSV  available fields, select predictors for shading / and irradiance-reduction random forests. 

     This version removes roof / and facade area prediction models, retaining only: 
    1.  Roof non-direct equivalent-coefficient model 
    2.  Facade non-direct equivalent-coefficient model 
    3.  roof_direct_equivalent_coefficient  bin  model 
    4.  facade_direct_equivalent_coefficient  bin  model 

     Principles: 
    1.  grid ID、 Construction mode is not used as a predictor. 
    2.  Usable roof and facade areas are neither prediction targets nor shading-model inputs. 
    3.  Non-direct and direct coefficients are targets, not predictors. 
    4.  solar Bin Hour counts are not predictors; they serve only as  direct  weights in the long-format  sample_weight  data. 
    """

    nondirect_roof = [
        "grid_scale",
        "building_density",
        "volume_density",
        "sky_view_factor(SVF)",
        "mean_building_height",
        "height_std",
        "max_building_height",
        "mean_footprint_area",
        "footprint_area_std",
        "mean_building_compactness",
        "compactness_std",
        "mean_neighbor_count",
    ]

    nondirect_wall = [
        "grid_scale",
        "building_density",
        "volume_density",
        "sky_view_factor(SVF)",
        "mean_building_height",
        "height_std",
        "max_building_height",
        "mean_building_perimeter",
        "perimeter_std",
        "mean_building_compactness",
        "compactness_std",
        "orientation_vector_Sin",
        "orientation_vector_Cos",
        "orientation_consistency",
        "mean_neighbor_count",
    ]

    direct_roof_base = [
        "grid_scale",
        "building_density",
        "volume_density",
        "sky_view_factor(SVF)",
        "mean_building_height",
        "height_std",
        "max_building_height",
        "mean_footprint_area",
        "footprint_area_std",
        "mean_building_compactness",
        "compactness_std",
        "mean_neighbor_count",
    ]

    direct_wall_base = [
        "grid_scale",
        "building_density",
        "volume_density",
        "sky_view_factor(SVF)",
        "mean_building_height",
        "height_std",
        "max_building_height",
        "mean_building_perimeter",
        "perimeter_std",
        "mean_building_compactness",
        "compactness_std",
        "orientation_vector_Sin",
        "orientation_vector_Cos",
        "orientation_consistency",
        "mean_neighbor_count",
    ]

    groups = {
        "nondirect_roof": select_existing(df, nondirect_roof),
        "nondirect_wall": select_existing(df, nondirect_wall),
        "direct_roof_base": select_existing(df, direct_roof_base),
        "direct_wall_base": select_existing(df, direct_wall_base),
    }

    for k, v in groups.items():
        if len(v) == 0:
            raise ValueError(f"{k} predictor set is empty; check CSV column names.")

    return groups


# =========================================================
# 3. Data loading and direct long-format table construction
# =========================================================
def load_all_csv(data_dir):
    all_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))

    if not all_files:
        raise FileNotFoundError(f"No files in {data_dir} found CSV file")

    df_list = []

    for f in all_files:
        temp = pd.read_csv(f)
        city = city_name_from_path(f)
        temp["Test_City"] = city
        temp["City_Group"] = city_group_from_city_name(city)
        df_list.append(temp)

    df = pd.concat(df_list, ignore_index=True)

    if GRID_SIZES_TO_USE is not None:
        df = df[df["grid_scale"].isin(GRID_SIZES_TO_USE)].copy()

    df = df.reset_index(drop=True)
    df["Sample_UID"] = np.arange(len(df))

    # Do not apply global dropna， because direct bin columns naturally contain NaN
    area_cols = [c for c in ["usable_roof_area", "usable_facade_area"] if c in df.columns]
    if area_cols:
        df = df[df[area_cols].fillna(0).sum(axis=1) > 1e-6].copy()
        df = df.reset_index(drop=True)
        df["Sample_UID"] = np.arange(len(df))

    return df


def build_direct_long_table(df, base_feature_cols, part):
    """
     Convert direct  bin  wide-format data to long format. 
    part = " roof "  or  " facade "

     Long-format features: 
    base_feature_cols + alt_mid + az_sin + az_cos
    """
    assert part in ["roof", "facade"]

    pattern = re.compile(rf"^direct_equivalent_coefficient_bin_(ALT\d+_\d+_AZ\d+_\d+)_{part}$")

    direct_cols = []
    for col in df.columns:
        m = pattern.match(col)
        if m:
            direct_cols.append((col, m.group(1)))

    rows = []

    for target_col, bin_key in direct_cols:
        hour_col = f"solarBinhour_count_{bin_key}"

        if hour_col not in df.columns:
            continue

        valid = df[target_col].notna() & df[hour_col].notna() & (df[hour_col] > 0)

        if valid.sum() == 0:
            continue

        alt_lo, alt_hi, az_lo, az_hi, alt_mid, az_mid = parse_bin_key(bin_key)

        keep_cols = base_feature_cols + ["Test_City", "City_Group", "Sample_UID"]

        if "gridID" in df.columns:
            keep_cols.append("gridID")

        if "construction_mode" in df.columns:
            keep_cols.append("construction_mode")

        temp = df.loc[valid, keep_cols].copy()

        temp["bin_key"] = bin_key
        temp["alt_mid"] = alt_mid
        temp["alt_lo"] = alt_lo
        temp["alt_hi"] = alt_hi
        temp["az_mid"] = az_mid
        temp["az_sin"] = np.sin(np.deg2rad(az_mid))
        temp["az_cos"] = np.cos(np.deg2rad(az_mid))
        temp["bin_hours"] = df.loc[valid, hour_col].values
        temp["y"] = df.loc[valid, target_col].values

        rows.append(temp)

    if not rows:
        raise ValueError(f"Not found: {part} direct bin target column")

    long_df = pd.concat(rows, ignore_index=True)

    # Guard against extreme outliers
    long_df = long_df[(long_df["y"] >= 0) & (long_df["y"] <= 1.5)].copy()
    long_df = long_df.reset_index(drop=True)

    return long_df


# =========================================================
# 4. Model training functions
# =========================================================
def train_single_target_model(train_df, feature_cols, target_col, params, log_transform=False):
    X = train_df[feature_cols].copy()
    y = train_df[target_col].astype(float).values

    valid = np.isfinite(y)
    X = X.loc[valid]
    y = y[valid]

    if len(X) == 0:
        raise ValueError(f"{target_col} No training samples for the model.")

    if target_col == ROOF_NONDIRECT_TARGET:
        if log_transform:
            raise ValueError("The rooftop non-direct mean uses untransformed training targets.")
        model = DummyRegressor(strategy="constant", constant=training_roof_mean(y))
        model.fit(X, y)
        return model

    if log_transform:
        y = np.log1p(np.clip(y, 0, None))

    model = make_rf_pipeline(params)
    model.fit(X, y)

    return model


def predict_single_target_model(model, test_df, feature_cols, log_transform=False, clip_min=0.0, clip_max=None):
    pred = model.predict(test_df[feature_cols])

    if isinstance(model, DummyRegressor):
        return pred

    if log_transform:
        pred = np.expm1(pred)

    if clip_min is not None:
        pred[pred < clip_min] = clip_min

    if clip_max is not None:
        pred[pred > clip_max] = clip_max

    return pred


def train_direct_model(train_long_df, direct_feature_cols):
    data = train_long_df.copy()

    if MAX_DIRECT_TRAIN_ROWS is not None and len(data) > MAX_DIRECT_TRAIN_ROWS:
        data = data.sample(MAX_DIRECT_TRAIN_ROWS, random_state=RANDOM_STATE)

    X = data[direct_feature_cols].copy()
    y = data["y"].astype(float).values

    valid = np.isfinite(y)
    X = X.loc[valid]
    y = y[valid]
    data = data.loc[valid]

    if len(X) == 0:
        raise ValueError("No training samples for the direct model.")

    sample_weight = np.sqrt(data["bin_hours"].values)

    model = make_rf_pipeline(RF_COEFF_PARAMS)
    model.fit(X, y, rf__sample_weight=sample_weight)

    return model


def predict_direct_model(model, test_long_df, direct_feature_cols):
    pred = model.predict(test_long_df[direct_feature_cols])
    pred[pred < 0] = 0
    pred[pred > 1.2] = 1.2
    return pred


# =========================================================
# 5. Feature importance
# =========================================================
def save_feature_importance(model, feature_names, filename):
    rf = get_rf_from_pipeline(model)

    if not hasattr(rf, "feature_importances_"):
        return

    imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf.feature_importances_
    }).sort_values("Importance", ascending=False)

    out_path = os.path.join(OUTPUT_DIR, filename)
    imp.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Feature importance saved: {out_path}")


# =========================================================
# 6. Random test split
# =========================================================
def random_split_evaluation(df, feature_groups):
    print("\n" + "=" * 90)
    print("Random test split Random Split")
    print("=" * 90)

    targets = {
        "Nondirect_Roof": "nondirect_equivalent_coefficient_annual_roof",
        "Nondirect_Wall": "nondirect_equivalent_coefficient_annual_facade",
    }

    for col in targets.values():
        if col not in df.columns:
            raise ValueError(f"Missing target column: {col}")

    stratify_col = df["City_Group"] if df["City_Group"].nunique() > 1 else None

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify_col
    )

    train_df = train_df.copy()
    test_df = test_df.copy()

    result_rows = []

    model_specs = [
        ("Nondirect_Roof", targets["Nondirect_Roof"], feature_groups["nondirect_roof"], RF_COEFF_PARAMS, False),
        ("Nondirect_Wall", targets["Nondirect_Wall"], feature_groups["nondirect_wall"], RF_COEFF_PARAMS, False),
    ]

    for model_group, target_col, feat_cols, params, log_tf in model_specs:
        model = train_single_target_model(train_df, feat_cols, target_col, params, log_transform=log_tf)
        pred = predict_single_target_model(
            model,
            test_df,
            feat_cols,
            log_transform=log_tf,
            clip_min=0.0,
            clip_max=1.2
        )

        met = calc_metrics(test_df[target_col].values, pred)
        met.update({
            "Test_Mode": "Random",
            "Test_City": "RandomSplit",
            "Metric_Level": "overall_test_set",
            "Model_Group": model_group,
            "Target": target_col,
            "Feature_Count": len(feat_cols)
        })
        result_rows.append(met)

    roof_long = build_direct_long_table(df, feature_groups["direct_roof_base"], "roof")
    direct_roof_cols = feature_groups["direct_roof_base"] + ["alt_mid", "az_sin", "az_cos"]

    train_uids = set(train_df["Sample_UID"].values)
    test_uids = set(test_df["Sample_UID"].values)

    train_roof = roof_long[roof_long["Sample_UID"].isin(train_uids)].copy()
    test_roof = roof_long[roof_long["Sample_UID"].isin(test_uids)].copy()

    if len(train_roof) > 0 and len(test_roof) > 0:
        model = train_direct_model(train_roof, direct_roof_cols)
        pred = predict_direct_model(model, test_roof, direct_roof_cols)

        met = calc_metrics_weighted(
            test_roof["y"].values,
            pred,
            np.sqrt(test_roof["bin_hours"].values)
        )
        met.update({
            "Test_Mode": "Random",
            "Test_City": "RandomSplit",
            "Metric_Level": "overall_test_set",
            "Model_Group": "Direct_Roof",
            "Target": "direct_equivalent_coefficient_bin_roof",
            "Feature_Count": len(direct_roof_cols)
        })
        result_rows.append(met)

    wall_long = build_direct_long_table(df, feature_groups["direct_wall_base"], "facade")
    direct_wall_cols = feature_groups["direct_wall_base"] + ["alt_mid", "az_sin", "az_cos"]

    train_wall = wall_long[wall_long["Sample_UID"].isin(train_uids)].copy()
    test_wall = wall_long[wall_long["Sample_UID"].isin(test_uids)].copy()

    if len(train_wall) > 0 and len(test_wall) > 0:
        model = train_direct_model(train_wall, direct_wall_cols)
        pred = predict_direct_model(model, test_wall, direct_wall_cols)

        met = calc_metrics_weighted(
            test_wall["y"].values,
            pred,
            np.sqrt(test_wall["bin_hours"].values)
        )
        met.update({
            "Test_Mode": "Random",
            "Test_City": "RandomSplit",
            "Metric_Level": "overall_test_set",
            "Model_Group": "Direct_Wall",
            "Target": "direct_equivalent_coefficient_bin_facade",
            "Feature_Count": len(direct_wall_cols)
        })
        result_rows.append(met)

    return pd.DataFrame(result_rows)


# =========================================================
# 7. LOSO test
# =========================================================
def loso_evaluation(df, feature_groups):
    print("\n" + "=" * 90)
    print("Cross-city-group holdout test Leave-One-City-Out")
    print("=" * 90)

    targets = {
        "Nondirect_Roof": "nondirect_equivalent_coefficient_annual_roof",
        "Nondirect_Wall": "nondirect_equivalent_coefficient_annual_facade",
    }

    for col in targets.values():
        if col not in df.columns:
            raise ValueError(f"Missing target column: {col}")

    roof_long = build_direct_long_table(df, feature_groups["direct_roof_base"], "roof")
    wall_long = build_direct_long_table(df, feature_groups["direct_wall_base"], "facade")

    direct_roof_cols = feature_groups["direct_roof_base"] + ["alt_mid", "az_sin", "az_cos"]
    direct_wall_cols = feature_groups["direct_wall_base"] + ["alt_mid", "az_sin", "az_cos"]

    result_rows = []
    city_groups = sorted(df["City_Group"].unique())

    if len(city_groups) < 2:
        raise ValueError("LOSO At least 2 groups required: City_Group。")

    for test_group in city_groups:
        print("\n" + "-" * 90)
        print(f"Holdout city groups:{test_group}")

        train_df = df[df["City_Group"] != test_group].copy()
        test_df = df[df["City_Group"] == test_group].copy()

        model_specs = [
            ("Nondirect_Roof", targets["Nondirect_Roof"], feature_groups["nondirect_roof"], RF_COEFF_PARAMS, False),
            ("Nondirect_Wall", targets["Nondirect_Wall"], feature_groups["nondirect_wall"], RF_COEFF_PARAMS, False),
        ]

        for model_group, target_col, feat_cols, params, log_tf in model_specs:
            model = train_single_target_model(train_df, feat_cols, target_col, params, log_transform=log_tf)
            pred = predict_single_target_model(
                model,
                test_df,
                feat_cols,
                log_transform=log_tf,
                clip_min=0.0,
                clip_max=1.2
            )

            met = calc_metrics(test_df[target_col].values, pred)
            met.update({
                "Test_Mode": "LOSO",
                "Test_City": test_group,
                "Metric_Level": "heldout_city",
                "Model_Group": model_group,
                "Target": target_col,
                "Feature_Count": len(feat_cols)
            })
            result_rows.append(met)

        train_roof = roof_long[roof_long["City_Group"] != test_group].copy()
        test_roof = roof_long[roof_long["City_Group"] == test_group].copy()

        if len(train_roof) > 0 and len(test_roof) > 0:
            model = train_direct_model(train_roof, direct_roof_cols)
            pred = predict_direct_model(model, test_roof, direct_roof_cols)

            met = calc_metrics_weighted(
                test_roof["y"].values,
                pred,
                np.sqrt(test_roof["bin_hours"].values)
            )
            met.update({
                "Test_Mode": "LOSO",
                "Test_City": test_group,
                "Metric_Level": "heldout_city",
                "Model_Group": "Direct_Roof",
                "Target": "direct_equivalent_coefficient_bin_roof",
                "Feature_Count": len(direct_roof_cols)
            })
            result_rows.append(met)

        train_wall = wall_long[wall_long["City_Group"] != test_group].copy()
        test_wall = wall_long[wall_long["City_Group"] == test_group].copy()

        if len(train_wall) > 0 and len(test_wall) > 0:
            model = train_direct_model(train_wall, direct_wall_cols)
            pred = predict_direct_model(model, test_wall, direct_wall_cols)

            met = calc_metrics_weighted(
                test_wall["y"].values,
                pred,
                np.sqrt(test_wall["bin_hours"].values)
            )
            met.update({
                "Test_Mode": "LOSO",
                "Test_City": test_group,
                "Metric_Level": "heldout_city",
                "Model_Group": "Direct_Wall",
                "Target": "direct_equivalent_coefficient_bin_facade",
                "Feature_Count": len(direct_wall_cols)
            })
            result_rows.append(met)

    return pd.DataFrame(result_rows)


# =========================================================
# 8. Manually specified training set / test set
# =========================================================
def get_manual_train_test_df(df):
    if MANUAL_SPLIT_BY not in df.columns:
        raise ValueError(
            f"MANUAL_SPLIT_BY={MANUAL_SPLIT_BY} not in df.columns data."
            f"Available columns:: {list(df.columns)}"
        )

    available_groups = sorted(df[MANUAL_SPLIT_BY].dropna().unique().tolist())

    print("\n" + "=" * 90)
    print("Manual split mode Manual Split")
    print("=" * 90)
    print(f"Split field: {MANUAL_SPLIT_BY}")

    print("\nAvailable groups:")
    for g in available_groups:
        print(f"  - {g}")

    if len(MANUAL_TEST_GROUPS) == 0:
        raise ValueError("MANUAL_TEST_GROUPS must not be empty; specify at least one test city/or city group.")

    missing_test = [g for g in MANUAL_TEST_GROUPS if g not in available_groups]
    if missing_test:
        raise ValueError(
            f"The following test groups do not exist: {missing_test}\n"
            f"Check MANUAL_TEST_GROUPS matches {MANUAL_SPLIT_BY} the corresponding values."
        )

    if len(MANUAL_TRAIN_GROUPS) > 0:
        missing_train = [g for g in MANUAL_TRAIN_GROUPS if g not in available_groups]
        if missing_train:
            raise ValueError(
                f"The following training groups do not exist: {missing_train}\n"
                f"Check MANUAL_TRAIN_GROUPS matches {MANUAL_SPLIT_BY} the corresponding values."
            )

        overlap = sorted(set(MANUAL_TRAIN_GROUPS) & set(MANUAL_TEST_GROUPS))
        if overlap:
            raise ValueError(f"Training and test sets overlap: {overlap}")

        train_groups = MANUAL_TRAIN_GROUPS
    else:
        train_groups = [g for g in available_groups if g not in MANUAL_TEST_GROUPS]

    test_groups = MANUAL_TEST_GROUPS

    train_df = df[df[MANUAL_SPLIT_BY].isin(train_groups)].copy()
    test_df = df[df[MANUAL_SPLIT_BY].isin(test_groups)].copy()

    if len(train_df) == 0:
        raise ValueError("Manual training set is empty; check MANUAL_TRAIN_GROUPS。")

    if len(test_df) == 0:
        raise ValueError("Manual test set is empty; check MANUAL_TEST_GROUPS。")

    print("\nTraining groups:")
    for g in train_groups:
        print(f"  - {g}")

    print("\nTest groups:")
    for g in test_groups:
        print(f"  - {g}")

    print("\nTraining sample count:", len(train_df))
    print("Test sample count:", len(test_df))

    print("\nTraining sample counts by group:")
    print(train_df.groupby(MANUAL_SPLIT_BY).size())

    print("\nTest sample counts by group:")
    print(test_df.groupby(MANUAL_SPLIT_BY).size())

    if SAVE_MANUAL_SPLIT_LIST:
        split_rows = []

        for g in train_groups:
            split_rows.append({
                "split": "train",
                "split_by": MANUAL_SPLIT_BY,
                "group": g,
                "n_samples": int((df[MANUAL_SPLIT_BY] == g).sum())
            })

        for g in test_groups:
            split_rows.append({
                "split": "test",
                "split_by": MANUAL_SPLIT_BY,
                "group": g,
                "n_samples": int((df[MANUAL_SPLIT_BY] == g).sum())
            })

        split_df = pd.DataFrame(split_rows)
        split_path = os.path.join(OUTPUT_DIR, "manual_split_list.csv")
        split_df.to_csv(split_path, index=False, encoding="utf-8-sig")
        print(f"\nManual split manifest saved: {split_path}")

    return train_df, test_df, train_groups, test_groups


def manual_split_evaluation(df, feature_groups):
    """
     Manually specified training set  /  test set. 

     Model training logic is unchanged. 

     Added: 
     For each overall test set  /  save the following for each test city: 
    True_Value
    Pred_Value

     Retain the existing metrics: 
    R2
    MAE
    RMSE
    Bias(%)
    N
    """

    train_df, test_df, train_groups, test_groups = get_manual_train_test_df(df)

    targets = {
        "Nondirect_Roof": "nondirect_equivalent_coefficient_annual_roof",
        "Nondirect_Wall": "nondirect_equivalent_coefficient_annual_facade",
    }

    for col in targets.values():
        if col not in df.columns:
            raise ValueError(f"Missing target column: {col}")

    result_rows = []

    train_groups_text = ",".join([str(x) for x in train_groups])
    test_groups_text = ",".join([str(x) for x in test_groups])

    # =====================================================
    # 1) Non-direct model
    # =====================================================
    model_specs = [
        (
            "Nondirect_Roof",
            targets["Nondirect_Roof"],
            feature_groups["nondirect_roof"],
            RF_COEFF_PARAMS,
            False
        ),
        (
            "Nondirect_Wall",
            targets["Nondirect_Wall"],
            feature_groups["nondirect_wall"],
            RF_COEFF_PARAMS,
            False
        ),
    ]

    trained_models = {}

    for model_group, target_col, feat_cols, params, log_tf in model_specs:

        print(f"\nTrain model: {model_group} -> {target_col}")

        model = train_single_target_model(
            train_df,
            feat_cols,
            target_col,
            params,
            log_transform=log_tf
        )

        trained_models[model_group] = {
            "model": model,
            "target_col": target_col,
            "feat_cols": feat_cols,
            "log_tf": log_tf
        }

    # =====================================================
    # Non-direct: all test cities combined
    # =====================================================
    print("\nCalculate overall non-direct metrics across all test cities...")

    for model_group, pack in trained_models.items():

        model = pack["model"]
        target_col = pack["target_col"]
        feat_cols = pack["feat_cols"]
        log_tf = pack["log_tf"]

        pred_all = predict_single_target_model(
            model,
            test_df,
            feat_cols,
            log_transform=log_tf,
            clip_min=0.0,
            clip_max=1.2
        )

        y_true_all = test_df[target_col].values

        true_value, pred_value = calc_true_pred_mean(
            y_true_all,
            pred_all
        )

        met = calc_metrics(
            y_true_all,
            pred_all
        )

        met.update({
            "Test_Mode": "Manual",
            "Test_City": "ALL_TEST",
            "Metric_Level": "overall_test_set",
            "Model_Group": model_group,
            "Target": target_col,

            # added
            "True_Value": true_value,
            "Pred_Value": pred_value,

            "Feature_Count": len(feat_cols),
            "Train_Groups": train_groups_text,
            "Test_Groups": test_groups_text,
        })

        result_rows.append(met)

    # =====================================================
    # Non-direct: each test city
    # =====================================================
    print("\nEvaluate the non-direct model separately for each test city...")

    for test_group in test_groups:

        one_test_df = test_df[
            test_df[MANUAL_SPLIT_BY] == test_group
        ].copy()

        if len(one_test_df) == 0:
            print(
                f"Warning: test group {test_group} "
                f"has no regional samples; skipping."
            )
            continue

        for model_group, pack in trained_models.items():

            model = pack["model"]
            target_col = pack["target_col"]
            feat_cols = pack["feat_cols"]
            log_tf = pack["log_tf"]

            pred = predict_single_target_model(
                model,
                one_test_df,
                feat_cols,
                log_transform=log_tf,
                clip_min=0.0,
                clip_max=1.2
            )

            y_true = one_test_df[target_col].values

            true_value, pred_value = calc_true_pred_mean(
                y_true,
                pred
            )

            met = calc_metrics(
                y_true,
                pred
            )

            met.update({
                "Test_Mode": "Manual",
                "Test_City": test_group,
                "Metric_Level": "heldout_city",
                "Model_Group": model_group,
                "Target": target_col,

                # added
                "True_Value": true_value,
                "Pred_Value": pred_value,

                "Feature_Count": len(feat_cols),
                "Train_Groups": train_groups_text,
                "Test_Groups": test_groups_text,
            })

            result_rows.append(met)

    # =====================================================
    # UID
    # =====================================================
    train_uids = set(
        train_df["Sample_UID"].values
    )

    test_uids = set(
        test_df["Sample_UID"].values
    )

    # =====================================================
    # 2) Direct Roof
    # =====================================================
    print("\nConstruct roof direct long-format data...")

    roof_long = build_direct_long_table(
        df,
        feature_groups["direct_roof_base"],
        "roof"
    )

    direct_roof_cols = (
        feature_groups["direct_roof_base"]
        + ["alt_mid", "az_sin", "az_cos"]
    )

    train_roof = roof_long[
        roof_long["Sample_UID"].isin(
            train_uids
        )
    ].copy()

    test_roof_all = roof_long[
        roof_long["Sample_UID"].isin(
            test_uids
        )
    ].copy()

    print(
        "Roof direct long-format training samples:",
        len(train_roof)
    )

    print(
        "Roof direct long-format test samples:",
        len(test_roof_all)
    )

    roof_model = None

    if len(train_roof) > 0:

        roof_model = train_direct_model(
            train_roof,
            direct_roof_cols
        )

    else:

        print(
            "Warning:Direct_Roof Training long-format table is empty;"
            "skipping the roof direct model."
        )

    # =====================================================
    # Direct Roof： Overall test set
    # =====================================================
    if (
        roof_model is not None
        and
        len(test_roof_all) > 0
    ):

        roof_pred_all = predict_direct_model(
            roof_model,
            test_roof_all,
            direct_roof_cols
        )

        roof_weight_all = np.sqrt(
            test_roof_all[
                "bin_hours"
            ].values
        )

        true_value, pred_value = (
            calc_true_pred_mean_weighted(
                test_roof_all["y"].values,
                roof_pred_all,
                roof_weight_all
            )
        )

        met = calc_metrics_weighted(
            test_roof_all["y"].values,
            roof_pred_all,
            roof_weight_all
        )

        met.update({
            "Test_Mode": "Manual",
            "Test_City": "ALL_TEST",
            "Metric_Level": "overall_test_set",
            "Model_Group": "Direct_Roof",
            "Target": "direct_equivalent_coefficient_bin_roof",

            # added
            "True_Value": true_value,
            "Pred_Value": pred_value,

            "Feature_Count": len(
                direct_roof_cols
            ),
            "Train_Groups": train_groups_text,
            "Test_Groups": test_groups_text,
        })

        result_rows.append(met)

        # =================================================
        # Direct Roof： Each city
        # =================================================
        for test_group in test_groups:

            test_roof = test_roof_all[
                test_roof_all[
                    MANUAL_SPLIT_BY
                ]
                ==
                test_group
            ].copy()

            if len(test_roof) == 0:

                print(
                    f"Warning: test group {test_group} "
                    f"for Direct_Roof long-format table is empty; skipping."
                )

                continue

            roof_pred = predict_direct_model(
                roof_model,
                test_roof,
                direct_roof_cols
            )

            weight = np.sqrt(
                test_roof[
                    "bin_hours"
                ].values
            )

            true_value, pred_value = (
                calc_true_pred_mean_weighted(
                    test_roof["y"].values,
                    roof_pred,
                    weight
                )
            )

            met = calc_metrics_weighted(
                test_roof["y"].values,
                roof_pred,
                weight
            )

            met.update({
                "Test_Mode": "Manual",
                "Test_City": test_group,
                "Metric_Level": "heldout_city",
                "Model_Group": "Direct_Roof",
                "Target": "direct_equivalent_coefficient_bin_roof",

                # added
                "True_Value": true_value,
                "Pred_Value": pred_value,

                "Feature_Count": len(
                    direct_roof_cols
                ),
                "Train_Groups": train_groups_text,
                "Test_Groups": test_groups_text,
            })

            result_rows.append(met)

    # =====================================================
    # 3) Direct Wall
    # =====================================================
    print("\nConstruct facade direct long-format data...")

    wall_long = build_direct_long_table(
        df,
        feature_groups["direct_wall_base"],
        "facade"
    )

    direct_wall_cols = (
        feature_groups["direct_wall_base"]
        + ["alt_mid", "az_sin", "az_cos"]
    )

    train_wall = wall_long[
        wall_long["Sample_UID"].isin(
            train_uids
        )
    ].copy()

    test_wall_all = wall_long[
        wall_long["Sample_UID"].isin(
            test_uids
        )
    ].copy()

    print(
        "Facade direct long-format training samples:",
        len(train_wall)
    )

    print(
        "Facade direct long-format test samples:",
        len(test_wall_all)
    )

    wall_model = None

    if len(train_wall) > 0:

        wall_model = train_direct_model(
            train_wall,
            direct_wall_cols
        )

    else:

        print(
            "Warning:Direct_Wall Training long-format table is empty;"
            "Skipping the facade direct model."
        )

    # =====================================================
    # Direct Wall： Overall test set
    # =====================================================
    if (
        wall_model is not None
        and
        len(test_wall_all) > 0
    ):

        wall_pred_all = predict_direct_model(
            wall_model,
            test_wall_all,
            direct_wall_cols
        )

        wall_weight_all = np.sqrt(
            test_wall_all[
                "bin_hours"
            ].values
        )

        true_value, pred_value = (
            calc_true_pred_mean_weighted(
                test_wall_all["y"].values,
                wall_pred_all,
                wall_weight_all
            )
        )

        met = calc_metrics_weighted(
            test_wall_all["y"].values,
            wall_pred_all,
            wall_weight_all
        )

        met.update({
            "Test_Mode": "Manual",
            "Test_City": "ALL_TEST",
            "Metric_Level": "overall_test_set",
            "Model_Group": "Direct_Wall",
            "Target": "direct_equivalent_coefficient_bin_facade",

            # added
            "True_Value": true_value,
            "Pred_Value": pred_value,

            "Feature_Count": len(
                direct_wall_cols
            ),
            "Train_Groups": train_groups_text,
            "Test_Groups": test_groups_text,
        })

        result_rows.append(met)

        # =================================================
        # Direct Wall： Each city
        # =================================================
        for test_group in test_groups:

            test_wall = test_wall_all[
                test_wall_all[
                    MANUAL_SPLIT_BY
                ]
                ==
                test_group
            ].copy()

            if len(test_wall) == 0:

                print(
                    f"Warning: test group {test_group} "
                    f"for Direct_Wall long-format table is empty; skipping."
                )

                continue

            wall_pred = predict_direct_model(
                wall_model,
                test_wall,
                direct_wall_cols
            )

            weight = np.sqrt(
                test_wall[
                    "bin_hours"
                ].values
            )

            true_value, pred_value = (
                calc_true_pred_mean_weighted(
                    test_wall["y"].values,
                    wall_pred,
                    weight
                )
            )

            met = calc_metrics_weighted(
                test_wall["y"].values,
                wall_pred,
                weight
            )

            met.update({
                "Test_Mode": "Manual",
                "Test_City": test_group,
                "Metric_Level": "heldout_city",
                "Model_Group": "Direct_Wall",
                "Target": "direct_equivalent_coefficient_bin_facade",

                # added
                "True_Value": true_value,
                "Pred_Value": pred_value,

                "Feature_Count": len(
                    direct_wall_cols
                ),
                "Train_Groups": train_groups_text,
                "Test_Groups": test_groups_text,
            })

            result_rows.append(met)

    # =====================================================
    # Sort
    # =====================================================
    results = pd.DataFrame(
        result_rows
    )

    metric_order = {
        "overall_test_set": 0,
        "heldout_city": 1,
    }

    model_order = {
        "Nondirect_Roof": 1,
        "Nondirect_Wall": 2,
        "Direct_Roof": 3,
        "Direct_Wall": 4,
    }

    results["_metric_order"] = (
        results["Metric_Level"]
        .map(metric_order)
        .fillna(999)
    )

    results["_model_order"] = (
        results["Model_Group"]
        .map(model_order)
        .fillna(999)
    )

    results = (
        results
        .sort_values(
            [
                "_metric_order",
                "Test_City",
                "_model_order"
            ]
        )
        .drop(
            columns=[
                "_metric_order",
                "_model_order"
            ]
        )
        .reset_index(drop=True)
    )

    return results


# =========================================================
# 9. Train and save final models
# =========================================================
def train_final_models(df, feature_groups):
    print("\n" + "=" * 90)
    print("Train final models using all data")
    print("=" * 90)

    targets = {
        "Nondirect_Roof": "nondirect_equivalent_coefficient_annual_roof",
        "Nondirect_Wall": "nondirect_equivalent_coefficient_annual_facade",
    }

    models = {}

    model_specs = [
        ("nondirect_roof_model", "Nondirect_Roof", targets["Nondirect_Roof"], feature_groups["nondirect_roof"], RF_COEFF_PARAMS, False),
        ("nondirect_wall_model", "Nondirect_Wall", targets["Nondirect_Wall"], feature_groups["nondirect_wall"], RF_COEFF_PARAMS, False),
    ]

    for key, group_name, target_col, feat_cols, params, log_tf in model_specs:
        model = train_single_target_model(df, feat_cols, target_col, params, log_transform=log_tf)
        models[key] = model
        save_feature_importance(model, feat_cols, f"importance_{group_name}.csv")

    roof_long = build_direct_long_table(df, feature_groups["direct_roof_base"], "roof")
    direct_roof_cols = feature_groups["direct_roof_base"] + ["alt_mid", "az_sin", "az_cos"]
    direct_roof_model = train_direct_model(roof_long, direct_roof_cols)
    models["direct_roof_model"] = direct_roof_model
    save_feature_importance(direct_roof_model, direct_roof_cols, "importance_Direct_Roof.csv")

    wall_long = build_direct_long_table(df, feature_groups["direct_wall_base"], "facade")
    direct_wall_cols = feature_groups["direct_wall_base"] + ["alt_mid", "az_sin", "az_cos"]
    direct_wall_model = train_direct_model(wall_long, direct_wall_cols)
    models["direct_wall_model"] = direct_wall_model
    save_feature_importance(direct_wall_model, direct_wall_cols, "importance_Direct_Wall.csv")

    model_pack = {
        **models,
        "roof_nondirect_method": "training_mean",
        "roof_nondir_mean": training_roof_mean(df[ROOF_NONDIRECT_TARGET]),
        "feature_groups": feature_groups,
        "direct_roof_cols": direct_roof_cols,
        "direct_wall_cols": direct_wall_cols,
        "targets": targets,
        "grid_sizes_used": GRID_SIZES_TO_USE,
    }

    model_path = os.path.join(OUTPUT_DIR, "rf_model_pack_coeff_only.joblib")
    joblib.dump(model_pack, model_path)

    meta = {
        "roof_nondirect_method": "training_mean",
        "roof_nondir_mean": model_pack["roof_nondir_mean"],
        "feature_groups": feature_groups,
        "direct_roof_cols": direct_roof_cols,
        "direct_wall_cols": direct_wall_cols,
        "targets": targets,
        "grid_sizes_used": GRID_SIZES_TO_USE,
        "random_state": RANDOM_STATE,
        "note": "Area_Roof and Area_Wall models have been removed. This pack only contains attenuation/coefficient models.",
    }

    meta_path = os.path.join(OUTPUT_DIR, "rf_model_metadata_coeff_only.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Model saved: {model_path}")
    print(f"Metadata saved: {meta_path}")


# =========================================================
# 10. Main program
# =========================================================
if __name__ == "__main__":
    df = load_all_csv(DATA_DIR)
    feature_groups = get_feature_groups(df)

    print("\n" + "=" * 90)
    print("Data loading completed")
    print("=" * 90)
    print(f"Total sample count: {len(df)}")

    print("\nSamples by city Test_City:")
    print(df.groupby("Test_City").size())

    print("\nSamples by city group City_Group:")
    print(df.groupby("City_Group").size())

    print("\nSamples by grid scale:")
    print(df.groupby("grid_scale").size())

    print("\nSample_UID Check:")
    print("unique Sample_UID count:", df["Sample_UID"].nunique())
    print("Total rows:", len(df))

    print("\nPredictors for each model:")
    for k, v in feature_groups.items():
        print(f"\n[{k}] Total {len(v)} features")
        for col in v:
            print(f"  - {col}")

    if EVAL_MODE == "loso":
        results = loso_evaluation(df, feature_groups)
    elif EVAL_MODE == "random":
        results = random_split_evaluation(df, feature_groups)
    elif EVAL_MODE == "manual":
        results = manual_split_evaluation(df, feature_groups)
    else:
        raise ValueError("EVAL_MODE must be one of 'loso'、'random' or 'manual'")

    if EVAL_MODE == "manual":
        manual_tag = safe_filename_token(MANUAL_RESULT_TAG)
        result_path = os.path.join(
            OUTPUT_DIR,
            f"rf_results_manual_{manual_tag}_coeff_only.csv"
        )
    else:
        result_path = os.path.join(
            OUTPUT_DIR,
            f"rf_results_{EVAL_MODE}_coeff_only.csv"
        )

    results["Prediction_Method"] = np.where(
        results["Model_Group"].eq("Nondirect_Roof"), "training_mean", "random_forest"
    )
    results.loc[results["Model_Group"].eq("Nondirect_Roof"), "Feature_Count"] = 0

    # Save complete results, including training/test groups and both metric levels.
    results.to_csv(result_path, index=False, encoding="utf-8-sig")

    base_name = os.path.splitext(result_path)[0]

    print("\n" + "=" * 90)
    print("Evaluation results")
    print("=" * 90)

    ordered_cols = [
    "Test_Mode",
    "Test_City",
    "Metric_Level",
    "Model_Group",
    "Target",

    "True_Value",
    "Pred_Value",

    "Feature_Count",
    "N",
    "R2",
    "MAE",
    "RMSE",
    "Bias(%)"
]

    # Print only compact console output, omitting long Train_Groups / Test_Groups
    print_cols = [c for c in ordered_cols if c in results.columns]
    print_df = results[print_cols].copy()

    print(print_df.round(5).to_string(index=False))

    print(f"\nComplete results saved: {result_path}")

    # Save final overall test-set metrics separately. manual In this mode, these are the primary overall test-set metrics.
    if "Metric_Level" in results.columns:
        overall_df = results[results["Metric_Level"] == "overall_test_set"].copy()
    else:
        overall_df = results.copy()

    if len(overall_df) > 0:
        overall_path = f"{base_name}_overall_test_metrics.csv"
        overall_df.to_csv(overall_path, index=False, encoding="utf-8-sig")
        print(f"Final overall test-set metrics saved: {overall_path}")

    # Save per-test-city means separately to inspect held-out city stability; these are not overall test-set metrics.
    if "Metric_Level" in results.columns:
        city_level_df = results[results["Metric_Level"] == "heldout_city"].copy()
    else:
        city_level_df = results.copy()
    
    if len(city_level_df) > 0:

        city_detail_cols = [
            "Test_City",
            "Model_Group",
            "Target",
            "True_Value",
            "Pred_Value",
            "R2",
            "MAE",
            "RMSE",
            "Bias(%)",
            "N",
            "Feature_Count",
        ]

        city_detail_cols = [
            c
            for c in city_detail_cols
            if c in city_level_df.columns
        ]

        city_detail_df = (
            city_level_df[
                city_detail_cols
            ]
            .copy()
        )

        city_detail_path = (
            f"{base_name}_"
            f"heldout_city_true_pred_metrics.csv"
        )

        city_detail_df.to_csv(
            city_detail_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            "\nObserved values, predictions and error metrics for each test city:"
        )

        print(
            city_detail_df
            .round(6)
            .to_string(index=False)
        )

        print(
            f"\nPer-city detailed results saved: "
            f"{city_detail_path}"
        )

    if len(city_level_df) > 0:
        city_mean = (
            city_level_df
            .groupby(["Model_Group", "Target"], as_index=False)[["R2", "MAE", "RMSE", "Bias(%)"]]
            .mean()
        )
        city_mean_path = f"{base_name}_heldout_city_mean_metrics.csv"
        city_mean.to_csv(city_mean_path, index=False, encoding="utf-8-sig")

        print("\nAverages across test cities describe cross-city stability, not overall test-set performance:")
        print(city_mean.round(5).to_string(index=False))
        print(f"City-averaged metrics saved: {city_mean_path}")

    if EVAL_MODE == "manual":
        print("\nManual test-set name:")
        print(f"  {MANUAL_TEST_NAME}")

        print("\nNumber of manual test groups:")
        print(f"  {len(MANUAL_TEST_GROUPS)}")

        print("\nComplete test-group list saved in the outputCSVfor Test_Groups column and manual_split_list.csv。")

    if TRAIN_FINAL_MODEL_ON_ALL_DATA:
        train_final_models(df, feature_groups)
