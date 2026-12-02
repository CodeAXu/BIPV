import os
import re
import glob
import json
import joblib
import warnings
from project_paths import work_path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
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

# Use all scales for final training; to use a specific scale, change to [500] or [1000]
GRID_SIZES_TO_USE =[1000]
# GRID_SIZES_TO_USE = [500, 750, 1000]

MAX_DIRECT_TRAIN_ROWS = None
# If memory is insufficient, change to 1000000 or 500000
# MAX_DIRECT_TRAIN_ROWS = 1000000

RF_COEFF_PARAMS = dict(
    n_estimators=220,
    max_depth=30,
    min_samples_leaf=8,
    max_features=0.7,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

MODEL_PACK_PATH = os.path.join(OUTPUT_DIR, "shading_model_pack.joblib")
METADATA_PATH = os.path.join(OUTPUT_DIR, "shading_model_metadata.json")


# =========================================================
# 1. Basic functions
# =========================================================
def city_name_from_path(path):
    name = os.path.splitext(os.path.basename(path))[0]
    name = name.replace("(1)", "")
    return name


def city_group_from_city_name(city):
    return re.sub(r"[_-]?\d+$", "", city)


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


def parse_bin_key(bin_key):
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
# 2. Feature groups
# =========================================================
def get_feature_groups(df):
    """
     Area is no longer a prediction target. 
     Retain only feature groups required by the shading models. 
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
# 3. Load data and construct direct long-format tables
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
        if "grid_scale" not in df.columns:
            raise ValueError("CSV contains no grid_scale column; cannot filter by scale.")
        df = df[df["grid_scale"].isin(GRID_SIZES_TO_USE)].copy()

    df = df.reset_index(drop=True)
    df["Sample_UID"] = np.arange(len(df))

    return df


def build_direct_long_table(df, base_feature_cols, part):
    assert part in ["roof", "facade"]

    pattern = re.compile(rf"^direct_equivalent_coefficient_bin_(ALT\d+_\d+_AZ\d+_\d+)_{part}$")

    direct_cols = []
    for col in df.columns:
        m = pattern.match(col)
        if m:
            direct_cols.append((col, m.group(1)))

    if len(direct_cols) == 0:
        raise ValueError(f"Not found: {part} direct bin target column.")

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

        temp = df.loc[valid, keep_cols].copy()

        temp["bin_key"] = bin_key
        temp["alt_mid"] = alt_mid
        temp["az_mid"] = az_mid
        temp["az_sin"] = np.sin(np.deg2rad(az_mid))
        temp["az_cos"] = np.cos(np.deg2rad(az_mid))
        temp["bin_hours"] = df.loc[valid, hour_col].values
        temp["y"] = df.loc[valid, target_col].values

        rows.append(temp)

    if not rows:
        raise ValueError(f"{part} Direct long-format table is empty.")

    long_df = pd.concat(rows, ignore_index=True)

    # Protective filtering
    long_df = long_df[np.isfinite(long_df["y"])]
    long_df = long_df[(long_df["y"] >= 0) & (long_df["y"] <= 1.5)].copy()
    long_df = long_df.reset_index(drop=True)

    return long_df


# =========================================================
# 4. Train model
# =========================================================
def train_single_target_model(df, feature_cols, target_col):
    if target_col not in df.columns:
        raise ValueError(f"Missing target column: {target_col}")

    X = df[feature_cols].copy()
    y = df[target_col].astype(float).values

    valid = np.isfinite(y)
    X = X.loc[valid]
    y = y[valid]

    if len(X) == 0:
        raise ValueError(f"{target_col} No training samples for the model.")

    model = make_rf_pipeline(RF_COEFF_PARAMS)
    model.fit(X, y)

    return model


def train_direct_model(long_df, direct_feature_cols):
    data = long_df.copy()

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


# =========================================================
# 5. Main program
# =========================================================
if __name__ == "__main__":
    print("=" * 90)
    print("Read training CSV")
    print("=" * 90)

    df = load_all_csv(DATA_DIR)
    feature_groups = get_feature_groups(df)

    print(f"Total sample count: {len(df)}")
    print("\nSamples by city group:")
    print(df.groupby("City_Group").size())

    print("\nFeatures for each model:")
    for k, v in feature_groups.items():
        print(f"\n{k}: {len(v)} groups required:")
        for c in v:
            print("  -", c)

    print("\n" + "=" * 90)
    print("Train annual non-direct models")
    print("=" * 90)

    nondirect_roof_model = train_single_target_model(
        df,
        feature_groups["nondirect_roof"],
        "nondirect_equivalent_coefficient_annual_roof"
    )
    save_feature_importance(
        nondirect_roof_model,
        feature_groups["nondirect_roof"],
        "importance_Nondirect_Roof_shading_only.csv"
    )

    nondirect_wall_model = train_single_target_model(
        df,
        feature_groups["nondirect_wall"],
        "nondirect_equivalent_coefficient_annual_facade"
    )
    save_feature_importance(
        nondirect_wall_model,
        feature_groups["nondirect_wall"],
        "importance_Nondirect_Wall_shading_only.csv"
    )

    print("\n" + "=" * 90)
    print("Train direct bin model")
    print("=" * 90)

    roof_long = build_direct_long_table(df, feature_groups["direct_roof_base"], "roof")
    wall_long = build_direct_long_table(df, feature_groups["direct_wall_base"], "facade")

    direct_roof_cols = feature_groups["direct_roof_base"] + ["alt_mid", "az_sin", "az_cos"]
    direct_wall_cols = feature_groups["direct_wall_base"] + ["alt_mid", "az_sin", "az_cos"]

    print("Roof direct long-format sample count:", len(roof_long))
    print("Facade direct long-format sample count:", len(wall_long))

    direct_roof_model = train_direct_model(roof_long, direct_roof_cols)
    save_feature_importance(
        direct_roof_model,
        direct_roof_cols,
        "importance_Direct_Roof_shading_only.csv"
    )

    direct_wall_model = train_direct_model(wall_long, direct_wall_cols)
    save_feature_importance(
        direct_wall_model,
        direct_wall_cols,
        "importance_Direct_Wall_shading_only.csv"
    )

    bin_keys = sorted(list(set(roof_long["bin_key"].unique()) | set(wall_long["bin_key"].unique())))

    # Fallback roof non-direct mean: if the roof non-direct RF model performs worse than the mean, switch in the prediction script
    roof_nondir_mean = float(df["nondirect_equivalent_coefficient_annual_roof"].dropna().mean())
    wall_nondir_mean = float(df["nondirect_equivalent_coefficient_annual_facade"].dropna().mean())

    model_pack = {
        "nondirect_roof_model": nondirect_roof_model,
        "nondirect_wall_model": nondirect_wall_model,
        "direct_roof_model": direct_roof_model,
        "direct_wall_model": direct_wall_model,
        "feature_groups": feature_groups,
        "direct_roof_cols": direct_roof_cols,
        "direct_wall_cols": direct_wall_cols,
        "bin_keys": bin_keys,
        "roof_nondir_mean": roof_nondir_mean,
        "wall_nondir_mean": wall_nondir_mean,
        "grid_sizes_used": GRID_SIZES_TO_USE,
        "random_state": RANDOM_STATE,
    }

    joblib.dump(model_pack, MODEL_PACK_PATH)

    metadata = {
        "feature_groups": feature_groups,
        "direct_roof_cols": direct_roof_cols,
        "direct_wall_cols": direct_wall_cols,
        "bin_keys": bin_keys,
        "roof_nondir_mean": roof_nondir_mean,
        "wall_nondir_mean": wall_nondir_mean,
        "grid_sizes_used": GRID_SIZES_TO_USE,
        "model_pack_path": MODEL_PACK_PATH,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 90)
    print("Final shading-model training completed")
    print("=" * 90)
    print("Model saved:", MODEL_PACK_PATH)
    print("Metadata saved:", METADATA_PATH)
