import json
import os
from pathlib import Path
from project_paths import work_path, analysis_path

import numpy as np
import pandas as pd


# =========================================================
# 0. User parameters
# =========================================================

NATURE_DIR = analysis_path()
ENERGY_RESULTS_DIR = Path(work_path("Energy_Results"))

OUTPUT_DIR = Path(work_path("bipv_positive_zones_driver_data"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Reliability threshold:
# local grid CSV total energy must match city-level total energy within 1%.
ENERGY_MATCH_TOLERANCE = 0.01


# =========================================================
# 1. Helpers
# =========================================================

GRID_ID_COL = "gridID"
ROOF_AREA_COL = "roof_area_direct_calculation"
FACADE_AREA_COL = "facade_area_direct_calculation"


def find_workbook_by_sheet(required_sheets):
    """Find an xlsx workbook in NATURE_DIR containing all required sheets."""
    required_sheets = set(required_sheets)
    for path in NATURE_DIR.glob("*.xlsx"):
        try:
            xls = pd.ExcelFile(path)
        except Exception:
            continue
        if required_sheets.issubset(set(xls.sheet_names)):
            return path
    raise FileNotFoundError(f"No workbook found with sheets: {sorted(required_sheets)}")


def resolve_energy_csv(row):
    """
    Resolve the local energy CSV path.

    For duplicated city names, the local data may use the same model_city_id
    filename. Those ambiguous cases are retained only if they pass the energy
    consistency check later.
    """
    names = []

    energy_csv = row.get("energy_csv")
    if isinstance(energy_csv, str) and energy_csv.strip():
        names.append(os.path.basename(energy_csv.replace("\\", "/")))

    for key in [row.get("model_city_id"), row.get("city_original"), row.get("city")]:
        if isinstance(key, str) and key.strip():
            names.append(f"{key}_energy.csv")
            names.append(f"{key.replace(' ', '_')}_energy.csv")

    for name in dict.fromkeys(names):
        candidate = ENERGY_RESULTS_DIR / name
        if candidate.exists():
            return candidate

    return None


def safe_divide(numerator, denominator):
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def weighted_mean(values, weights):
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return np.nan
    return float((values[mask] * weights[mask]).sum() / weights[mask].sum())


# =========================================================
# 2. Load city-level economic model and generation metadata
# =========================================================

lcoe_workbook = find_workbook_by_sheet(["LCOE_Long", "LCOE_Wide", "Carbon_Benefits"])
generation_workbook = find_workbook_by_sheet(["Generation_Corrected"])

print(f"Using LCOE workbook: {lcoe_workbook}")
print(f"Using generation workbook: {generation_workbook}")

lcoe_long = pd.read_excel(lcoe_workbook, sheet_name="LCOE_Long")
lcoe_wide = pd.read_excel(lcoe_workbook, sheet_name="LCOE_Wide")
generation = pd.read_excel(generation_workbook, sheet_name="Generation_Corrected")

base = lcoe_long[lcoe_long["scenario"].astype(str).str.lower().eq("base")].copy()

wide_cols = [
    "generation_order",
    "base_npv_before_carbon_usd",
    "base_npv_with_carbon_usd",
    "base_total_lcoe_to_price_ratio",
    "base_economic_capture_tier",
]

generation_map = generation.drop_duplicates("city", keep="first")[
    ["city", "city_display", "energy_csv", "city_original"]
].copy()

city_params = (
    base.merge(lcoe_wide[wide_cols], on="generation_order", how="left")
    .merge(generation_map, left_on="model_city_id", right_on="city", how="left", suffixes=("", "_generation"))
)


# =========================================================
# 3. First pass: identify reliable negative cities with positive grids
# =========================================================

audit_rows = []
selected_generation_orders = []

negative_city_params = city_params[city_params["base_npv_with_carbon_usd"] < 0].copy()

for _, row in negative_city_params.iterrows():
    energy_csv_path = resolve_energy_csv(row)
    if energy_csv_path is None:
        audit_rows.append(
            {
                "generation_order": row["generation_order"],
                "model_city_id": row["model_city_id"],
                "city": row["city"],
                "country": row["country"],
                "status": "missing_energy_csv",
            }
        )
        continue

    grid = pd.read_csv(energy_csv_path)
    for col in [ROOF_AREA_COL, FACADE_AREA_COL, "total_yield_kwh"]:
        grid[col] = pd.to_numeric(grid[col], errors="coerce").fillna(0)

    total_energy_city = float(row["total_energy_kwh_year1"])
    total_energy_grid = float(grid["total_yield_kwh"].sum())
    energy_diff_pct = (
        (total_energy_grid - total_energy_city) / total_energy_city if total_energy_city else np.nan
    )
    reliable = abs(energy_diff_pct) <= ENERGY_MATCH_TOLERANCE

    roof_cost = float(row["roof_cost_usd_m2"])
    facade_cost = float(row["facade_cost_usd_m2"])
    cost_factor = float(row["pv_cost_factor_per_usd_capex"])
    generation_factor = float(row["pv_generation_factor_years"])
    electricity_price = float(row["electricity_price_usd_per_kwh"])
    annual_carbon_value_per_kwh = (
        float(row["annual_net_carbon_value_usd"]) / total_energy_city if total_energy_city else 0.0
    )

    capex = grid[ROOF_AREA_COL] * roof_cost + grid[FACADE_AREA_COL] * facade_cost
    pv_cost = capex * cost_factor
    discounted_electricity_value = grid["total_yield_kwh"] * electricity_price * generation_factor
    discounted_carbon_value = grid["total_yield_kwh"] * annual_carbon_value_per_kwh * generation_factor
    npv_before_carbon = discounted_electricity_value - pv_cost
    npv_with_carbon = npv_before_carbon + discounted_carbon_value

    positive_grid_count = int((npv_with_carbon > 0).sum())
    positive_grid_count_before_carbon = int((npv_before_carbon > 0).sum())

    if reliable and positive_grid_count > 0:
        selected_generation_orders.append(int(row["generation_order"]))

    audit_rows.append(
        {
            "generation_order": int(row["generation_order"]),
            "model_city_id": row["model_city_id"],
            "city": row["city"],
            "city_display": row.get("city_display"),
            "continent": row["continent"],
            "country": row["country"],
            "iso3": row["iso3"],
            "overall_base_npv_with_carbon_usd": row["base_npv_with_carbon_usd"],
            "overall_base_npv_before_carbon_usd": row["base_npv_before_carbon_usd"],
            "energy_csv_file": str(energy_csv_path),
            "city_total_energy_kwh": total_energy_city,
            "grid_total_energy_kwh": total_energy_grid,
            "energy_diff_pct": energy_diff_pct,
            "reliable_match": reliable,
            "positive_grid_count_with_carbon": positive_grid_count,
            "positive_grid_count_before_carbon": positive_grid_count_before_carbon,
            "selected_for_grid_export": reliable and positive_grid_count > 0,
            "status": "ok",
        }
    )


audit = pd.DataFrame(audit_rows)
selected_generation_orders = sorted(set(selected_generation_orders))

print(f"Overall-negative cities with carbon: {len(negative_city_params)}")
print(f"Reliable selected cities with positive grids: {len(selected_generation_orders)}")


# =========================================================
# 4. Second pass: export all grids for the selected 231 cities
# =========================================================

grid_output_parts = []
summary_rows = []

selected_params = city_params[city_params["generation_order"].isin(selected_generation_orders)].copy()

for _, row in selected_params.iterrows():
    energy_csv_path = resolve_energy_csv(row)
    if energy_csv_path is None:
        continue

    grid = pd.read_csv(energy_csv_path)

    numeric_cols = [
        ROOF_AREA_COL,
        FACADE_AREA_COL,
        "roof_yield_kwh",
        "wall_yield_kwh",
        "total_yield_kwh",
        "roof_yield_kwh_per_m2",
        "wall_yield_kwh_per_m2",
        "roof_irrad_kwh_per_m2",
        "wall_irrad_kwh_per_m2",
        "roof_irrad_kwh",
        "wall_irrad_kwh",
    ]
    for col in numeric_cols:
        if col in grid.columns:
            grid[col] = pd.to_numeric(grid[col], errors="coerce").fillna(0)

    roof_cost = float(row["roof_cost_usd_m2"])
    facade_cost = float(row["facade_cost_usd_m2"])
    cost_factor = float(row["pv_cost_factor_per_usd_capex"])
    generation_factor = float(row["pv_generation_factor_years"])
    electricity_price = float(row["electricity_price_usd_per_kwh"])
    total_energy_city = float(row["total_energy_kwh_year1"])
    annual_carbon_value_per_kwh = (
        float(row["annual_net_carbon_value_usd"]) / total_energy_city if total_energy_city else 0.0
    )

    roof_area = grid[ROOF_AREA_COL]
    facade_area = grid[FACADE_AREA_COL]
    total_area = roof_area + facade_area

    capex = roof_area * roof_cost + facade_area * facade_cost
    pv_cost = capex * cost_factor
    discounted_electricity_value = grid["total_yield_kwh"] * electricity_price * generation_factor
    discounted_carbon_value = grid["total_yield_kwh"] * annual_carbon_value_per_kwh * generation_factor
    npv_before_carbon = discounted_electricity_value - pv_cost
    npv_with_carbon = npv_before_carbon + discounted_carbon_value

    out = pd.DataFrame(
        {
            "generation_order": int(row["generation_order"]),
            "model_city_id": row["model_city_id"],
            "city": row["city"],
            "city_display": row.get("city_display"),
            "continent": row["continent"],
            "country": row["country"],
            "iso3": row["iso3"],
            "grid_id": grid[GRID_ID_COL],
            "grid_lon": grid["grid_lon"],
            "grid_lat": grid["grid_lat"],
            "roof_area_m2": roof_area,
            "facade_area_m2": facade_area,
            "total_bipv_area_m2": total_area,
            "roof_area_share": safe_divide(roof_area, total_area),
            "facade_area_share": safe_divide(facade_area, total_area),
            "roof_yield_kwh": grid["roof_yield_kwh"],
            "facade_yield_kwh": grid["wall_yield_kwh"],
            "total_yield_kwh": grid["total_yield_kwh"],
            "total_yield_kwh_per_m2": safe_divide(grid["total_yield_kwh"], total_area),
            "roof_yield_kwh_per_m2": grid.get("roof_yield_kwh_per_m2", np.nan),
            "facade_yield_kwh_per_m2": grid.get("wall_yield_kwh_per_m2", np.nan),
            "roof_irrad_kwh_per_m2": grid.get("roof_irrad_kwh_per_m2", np.nan),
            "facade_irrad_kwh_per_m2": grid.get("wall_irrad_kwh_per_m2", np.nan),
            "roof_cost_usd_m2_base": roof_cost,
            "facade_cost_usd_m2_base": facade_cost,
            "pv_cost_factor_per_usd_capex": cost_factor,
            "pv_generation_factor_years": generation_factor,
            "electricity_price_usd_per_kwh": electricity_price,
            "annual_carbon_value_usd_per_kwh": annual_carbon_value_per_kwh,
            "capex_usd": capex,
            "pv_cost_usd": pv_cost,
            "discounted_electricity_value_usd": discounted_electricity_value,
            "discounted_carbon_value_usd": discounted_carbon_value,
            "npv_before_carbon_usd": npv_before_carbon,
            "npv_with_carbon_usd": npv_with_carbon,
            "npv_with_carbon_usd_per_m2": safe_divide(npv_with_carbon, total_area),
            "is_positive_before_carbon": npv_before_carbon > 0,
            "is_positive_with_carbon": npv_with_carbon > 0,
            "positive_type": np.select(
                [
                    npv_before_carbon > 0,
                    (npv_before_carbon <= 0) & (npv_with_carbon > 0),
                ],
                [
                    "positive_without_carbon",
                    "positive_only_with_carbon",
                ],
                default="negative_grid",
            ),
            "overall_city_base_npv_with_carbon_usd": row["base_npv_with_carbon_usd"],
            "overall_city_base_npv_before_carbon_usd": row["base_npv_before_carbon_usd"],
            "base_total_lcoe_to_price_ratio": row["base_total_lcoe_to_price_ratio"],
            "base_economic_capture_tier": row["base_economic_capture_tier"],
            "energy_csv_file": str(energy_csv_path),
        }
    )

    grid_output_parts.append(out)

    positive = out["is_positive_with_carbon"]
    positive_before = out["is_positive_before_carbon"]

    summary_rows.append(
        {
            "generation_order": int(row["generation_order"]),
            "model_city_id": row["model_city_id"],
            "city_display": row.get("city_display"),
            "country": row["country"],
            "iso3": row["iso3"],
            "grid_count": len(out),
            "positive_grid_count_with_carbon": int(positive.sum()),
            "positive_grid_share_with_carbon": float(positive.mean()),
            "positive_grid_count_before_carbon": int(positive_before.sum()),
            "positive_grid_share_before_carbon": float(positive_before.mean()),
            "all_grid_yield_kwh_per_m2_weighted": weighted_mean(out["total_yield_kwh_per_m2"], out["total_bipv_area_m2"]),
            "positive_grid_yield_kwh_per_m2_weighted": weighted_mean(
                out.loc[positive, "total_yield_kwh_per_m2"], out.loc[positive, "total_bipv_area_m2"]
            ),
            "all_grid_roof_area_share_weighted": weighted_mean(out["roof_area_share"], out["total_bipv_area_m2"]),
            "positive_grid_roof_area_share_weighted": weighted_mean(
                out.loc[positive, "roof_area_share"], out.loc[positive, "total_bipv_area_m2"]
            ),
            "all_grid_npv_per_m2_median": float(out["npv_with_carbon_usd_per_m2"].median()),
            "positive_grid_npv_per_m2_median": float(out.loc[positive, "npv_with_carbon_usd_per_m2"].median()),
            "positive_grid_npv_sum_with_carbon_usd": float(out.loc[positive, "npv_with_carbon_usd"].sum()),
            "negative_grid_npv_sum_with_carbon_usd": float(out.loc[~positive, "npv_with_carbon_usd"].sum()),
            "overall_city_base_npv_with_carbon_usd": row["base_npv_with_carbon_usd"],
            "base_total_lcoe_to_price_ratio": row["base_total_lcoe_to_price_ratio"],
            "energy_csv_file": str(energy_csv_path),
        }
    )


grid_data = pd.concat(grid_output_parts, ignore_index=True)
city_summary = pd.DataFrame(summary_rows)


# =========================================================
# 5. Save outputs
# =========================================================

grid_output_path = OUTPUT_DIR / "01_grid_level_driver_data_231_cities.csv"
city_summary_path = OUTPUT_DIR / "02_city_level_driver_summary_231_cities.csv"
audit_path = OUTPUT_DIR / "03_selection_audit.csv"
summary_path = OUTPUT_DIR / "04_run_summary.json"

grid_data.to_csv(grid_output_path, index=False, encoding="utf-8-sig")
city_summary.to_csv(city_summary_path, index=False, encoding="utf-8-sig")
audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

run_summary = {
    "lcoe_workbook": str(lcoe_workbook),
    "generation_workbook": str(generation_workbook),
    "energy_results_dir": str(ENERGY_RESULTS_DIR),
    "base_city_count": int(len(base)),
    "overall_negative_city_count_with_carbon": int(len(negative_city_params)),
    "reliable_negative_city_count": int(
        audit.query("status == 'ok' and reliable_match == True").shape[0]
    ),
    "selected_city_count": int(len(selected_generation_orders)),
    "exported_grid_rows": int(len(grid_data)),
    "positive_grid_rows_with_carbon": int(grid_data["is_positive_with_carbon"].sum()),
    "positive_grid_rows_before_carbon": int(grid_data["is_positive_before_carbon"].sum()),
    "energy_match_tolerance": ENERGY_MATCH_TOLERANCE,
    "outputs": {
        "grid_level_driver_data": str(grid_output_path),
        "city_level_driver_summary": str(city_summary_path),
        "selection_audit": str(audit_path),
    },
}

summary_path.write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")

print(json.dumps(run_summary, ensure_ascii=False, indent=2))
