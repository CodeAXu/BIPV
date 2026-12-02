import os
import re
import time
import gc
import warnings

import numpy as np
import pandas as pd
import pvlib
from project_paths import work_path

warnings.filterwarnings("ignore")

try:
    import psutil
except Exception:
    psutil = None

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

# =========================================================
# 0. User parameters: edit this section
# =========================================================

# Saved by the preceding step: per-city CSV containing directory
COEFF_CSV_DIR = work_path("Predict_Results_Batch")

# EPW root directory (same structure as the original: epw_root/ continent / city name .epw）
EPW_ROOT = work_path("epw")

# Original summary path (used to read continent / epw_path information)
ALL_CITIES_SUMMARY_PATH = os.path.join(COEFF_CSV_DIR, "all_cities_summary.csv")

# Generation output directory
OUTPUT_DIR = work_path("Energy_Results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Generation summary table
ENERGY_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "all_cities_energy_summary.csv")

# Process in batches to avoid grid × 8760 being too large (same as the original)
BATCH_SIZE = 600

# =========================================================
# PV parameters (unchanged from the original)
# =========================================================
PERFORMANCE_RATIO = 0.85

PV_MODULE_LENGTH_M = 1.855
PV_MODULE_WIDTH_M = 1.122
PV_MODULE_AREA_M2 = PV_MODULE_LENGTH_M * PV_MODULE_WIDTH_M

PV_GAMMA_REF = 1.1          # unchanged
PV_MU_GAMMA = 0.003        # unchanged

PV_IL_REF = 11.0           # 5.5 × 2
PV_IO_REF = 4.4e-10        # 2.2e-10 × 2

PV_RSH_REF = 100.0         # 200 / 2
PV_RSH_0 = 100.0           # 200 / 2
PV_RS = 0.25               # 0.5 / 2

PV_CELLS_IN_SERIES = 60    # unchanged
PV_ALPHA_SC = 0.0050       # 0.0025 × 2

PV_EG_REF = 1.121          # unchanged
PV_RSH_EXP = 5.5           # unchanged

PV_IRRAD_REF = 1000.0      # unchanged
PV_TEMP_REF = 25.0         # unchanged


# =========================================================
# SAPM Temperature parameters: all unchanged
# =========================================================

SAPM_ROOF_A = -2.98
SAPM_ROOF_B = -0.0471
SAPM_ROOF_DELTA_T = 1.0

SAPM_WALL_A = -2.81
SAPM_WALL_B = -0.0455
SAPM_WALL_DELTA_T = 0.0


# =========================================================
# 1. Utility functions
# =========================================================
def mem_gb():
    if psutil is None:
        return -1.0
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 3


def log_step(msg):
    if psutil is None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    else:
        print(f"[{time.strftime('%H:%M:%S')}] {msg} | RSS={mem_gb():.2f} GB", flush=True)


def parse_bin_key(bin_key):
    m = re.match(r"ALT(\d+)_(\d+)_AZ(\d+)_(\d+)", str(bin_key))
    if m is None:
        raise ValueError(f"Cannot parse solar bin: {bin_key}")
    alt_lo, alt_hi = int(m.group(1)), int(m.group(2))
    az_lo, az_hi = int(m.group(3)), int(m.group(4))
    return alt_lo, alt_hi, az_lo, az_hi


def get_default_bin_keys():
    bin_keys = []
    for alt_lo, alt_hi in zip([0, 15, 30, 45, 60, 75], [15, 30, 45, 60, 75, 90]):
        for az_lo in range(0, 360, 30):
            bin_keys.append(f"ALT{alt_lo:02d}_{alt_hi:02d}_AZ{az_lo:03d}_{az_lo + 30:03d}")
    return bin_keys



# =========================================================
# 2a. EPW lookup (reuse the original logic)
# =========================================================
def find_epw(epw_root: str, continent: str, city_name: str) -> str | None:
    """
     In  epw_root/continent/  search by city name for  EPW  files. 
     Search order: 
      1. city_name.epw（ original letter case) 
      2.  case-insensitive match 
    """
    epw_dir = os.path.join(epw_root, continent)
    if not os.path.isdir(epw_dir):
        return None
    for ext in [".epw", ".EPW"]:
        p = os.path.join(epw_dir, city_name + ext)
        if os.path.isfile(p):
            return p
    # case-insensitive fallback
    wanted = city_name.casefold() + ".epw"
    for fn in os.listdir(epw_dir):
        if fn.casefold() == wanted:
            return os.path.join(epw_dir, fn)
    return None


# =========================================================
# 2. EPW reading and solar bin（ unchanged from the original)
# =========================================================
def read_epw_with_pvlib(epw_path):
    import tempfile, shutil
    # First try reading directly ( UTF-8）
    # If this fails, decode the file as latin-1 and re-encode as UTF-8 write a temporary file and read it
    # This supports non- ASCII characters in comments, such as EPW（ Brazilian INMET file contents á）
    def _read(path):
        return pvlib.iotools.read_epw(path)
    try:
        data, meta = _read(epw_path)
    except UnicodeDecodeError:
        # decode as latin-1， encode as utf-8 temporary file
        with open(epw_path, 'r', encoding='latin-1') as f_in:
            content = f_in.read()
        tmp = tempfile.NamedTemporaryFile(
            mode='w', suffix='.epw', encoding='utf-8',
            delete=False
        )
        tmp.write(content)
        tmp.close()
        try:
            data, meta = _read(tmp.name)
        finally:
            os.remove(tmp.name)
    lat = float(meta["latitude"])
    lon = float(meta["longitude"])
    alt = float(meta.get("altitude", 0.0))
    for c in ["dni", "dhi", "ghi", "temp_air", "wind_speed"]:
        if c not in data.columns:
            raise ValueError(f"EPW Missing columns: {c}")
    data = data.copy()
    data["dni"] = data["dni"].clip(lower=0)
    data["dhi"] = data["dhi"].clip(lower=0)
    data["ghi"] = data["ghi"].clip(lower=0)
    data["temp_air"] = pd.to_numeric(data["temp_air"], errors="coerce").fillna(20.0)
    data["wind_speed"] = (
        pd.to_numeric(data["wind_speed"], errors="coerce").fillna(1.0).clip(lower=0)
    )
    solpos = pvlib.solarposition.get_solarposition(data.index, lat, lon, alt)
    data["solar_altitude"] = solpos["apparent_elevation"].values
    data["solar_azimuth"] = solpos["azimuth"].values
    return data, meta


def assign_hourly_bins_vectorized(weather_df):
    alt = weather_df["solar_altitude"].values.astype(float)
    az = weather_df["solar_azimuth"].values.astype(float) % 360.0
    alt_bounds = np.array([0, 15, 30, 45, 60, 75, 90], dtype=float)
    az_bounds = np.array(list(range(0, 361, 30)), dtype=float)
    alt_idx = np.clip(
        np.digitize(alt, alt_bounds, right=False) - 1, 0, len(alt_bounds) - 2
    )
    az_idx = np.clip(
        np.digitize(az, az_bounds, right=False) - 1, 0, len(az_bounds) - 2
    )
    label_matrix = np.empty(
        (len(alt_bounds) - 1, len(az_bounds) - 1), dtype=object
    )
    for ai in range(len(alt_bounds) - 1):
        for zi in range(len(az_bounds) - 1):
            label_matrix[ai, zi] = (
                f"ALT{int(alt_bounds[ai]):02d}_{int(alt_bounds[ai + 1]):02d}_"
                f"AZ{int(az_bounds[zi]):03d}_{int(az_bounds[zi + 1]):03d}"
            )
    keys = label_matrix[alt_idx, az_idx].astype(object)
    keys[~np.isfinite(alt) | (alt <= 0)] = None
    return keys


# =========================================================
# 3. pvlib Module electrical model (unchanged from the original)
# =========================================================
def get_sapm_temperature_params(surface_type):
    if surface_type == "roof":
        return {"a": SAPM_ROOF_A, "b": SAPM_ROOF_B, "deltaT": SAPM_ROOF_DELTA_T}
    if surface_type == "wall":
        return {"a": SAPM_WALL_A, "b": SAPM_WALL_B, "deltaT": SAPM_WALL_DELTA_T}
    raise ValueError(f"Unknown surface_type: {surface_type}")


def pvlib_module_power_density(poa, temp_air, wind_speed, surface_type):
    if not np.isfinite(PV_MODULE_AREA_M2) or PV_MODULE_AREA_M2 <= 0:
        raise ValueError("PV_MODULE_AREA_M2 must be finite and positive.")
    poa = np.asarray(poa, dtype=np.float64)
    original_shape = poa.shape
    n_grid, n_hour = original_shape
    temp_air = np.asarray(temp_air, dtype=np.float64).reshape(-1)
    wind_speed = np.asarray(wind_speed, dtype=np.float64).reshape(-1)
    poa = np.nan_to_num(poa, nan=0.0, posinf=0.0, neginf=0.0)
    poa[poa < 0] = 0.0
    temp_air = np.nan_to_num(temp_air, nan=20.0, posinf=20.0, neginf=20.0)
    wind_speed = np.nan_to_num(wind_speed, nan=1.0, posinf=1.0, neginf=1.0)
    wind_speed[wind_speed < 0] = 0.0
    if np.nanmax(poa) <= 0:
        return np.zeros_like(poa, dtype=np.float32)

    temp_params = get_sapm_temperature_params(surface_type)
    poa_flat = poa.reshape(-1)
    temp_air_2d = np.broadcast_to(temp_air[None, :], original_shape)
    wind_speed_2d = np.broadcast_to(wind_speed[None, :], original_shape)
    temp_air_flat = temp_air_2d.reshape(-1)
    wind_speed_flat = wind_speed_2d.reshape(-1)
    power_flat = np.zeros_like(poa_flat, dtype=np.float64)
    valid_idx = np.where(poa_flat > 0.0)[0]
    if len(valid_idx) == 0:
        return np.zeros(original_shape, dtype=np.float32)

    chunk_size = 200000
    for i0 in range(0, len(valid_idx), chunk_size):
        idx = valid_idx[i0:min(i0 + chunk_size, len(valid_idx))]
        poa_i = poa_flat[idx]
        temp_i = temp_air_flat[idx]
        wind_i = wind_speed_flat[idx]
        cell_temp_i = np.nan_to_num(
            pvlib.temperature.sapm_cell(
                poa_i, temp_i, wind_i,
                a=temp_params["a"], b=temp_params["b"],
                deltaT=temp_params["deltaT"],
                irrad_ref=PV_IRRAD_REF,
            ),
            nan=25.0, posinf=25.0, neginf=25.0,
        )
        (photocurrent, saturation_current, resistance_series,
         resistance_shunt, nNsVth) = pvlib.pvsystem.calcparams_pvsyst(
            effective_irradiance=poa_i,
            temp_cell=cell_temp_i,
            alpha_sc=PV_ALPHA_SC,
            gamma_ref=PV_GAMMA_REF,
            mu_gamma=PV_MU_GAMMA,
            I_L_ref=PV_IL_REF,
            I_o_ref=PV_IO_REF,
            R_sh_ref=PV_RSH_REF,
            R_sh_0=PV_RSH_0,
            R_s=PV_RS,
            cells_in_series=PV_CELLS_IN_SERIES,
            R_sh_exp=PV_RSH_EXP,
            EgRef=PV_EG_REF,
            irrad_ref=PV_IRRAD_REF,
            temp_ref=PV_TEMP_REF,
        )
        sd = pvlib.pvsystem.singlediode(
            photocurrent, saturation_current, resistance_series,
            resistance_shunt, nNsVth, method="lambertw",
        )
        if isinstance(sd, pd.DataFrame):
            p_mp_i = sd["p_mp"].values
        else:
            p_mp_i = np.asarray(sd["p_mp"], dtype=np.float64)
        p_mp_i = np.nan_to_num(p_mp_i, nan=0.0, posinf=0.0, neginf=0.0)
        p_mp_i[p_mp_i < 0] = 0.0
        power_flat[idx] = p_mp_i

    # singlediode returns W/module; normalize before multiplying by envelope area.
    power_flat = power_flat / float(PV_MODULE_AREA_M2)
    power_flat = power_flat * float(PERFORMANCE_RATIO)
    power_flat = np.maximum(power_flat, 0.0)
    return power_flat.reshape(original_shape).astype(np.float32)


# =========================================================
# 4. From coeff_df Calculate generation (same as the original compute_energy_for_one_part implementation)
# =========================================================
def compute_energy_from_coeff(coeff_df: pd.DataFrame, bin_keys: list, epw_path: str) -> dict:
    """
     Input: 
        coeff_df  -  From  CSV  loaded coefficient  DataFrame（ including  K_nondir_*  and  K_dir_*  columns) 
        bin_keys  - 72  groups required:  bin key  list 
        epw_path  -  for the corresponding city  EPW  path 

     Returns: 
         generation by grid  DataFrame， Columns include: 
             grid ID, grid_lon, grid_lat,
             roof_area _ direct_calculation ,  facade_area _ direct_calculation ,
            roof_yield_kwh, wall_yield_kwh, total_yield_kwh,
            roof_yield_kwh_per_m2, wall_yield_kwh_per_m2
         and a city-level summary  dict。
    """
    weather, _ = read_epw_with_pvlib(epw_path)
    hourly_bins = assign_hourly_bins_vectorized(weather)

    dni = weather["dni"].values.astype(np.float32)
    dhi = weather["dhi"].values.astype(np.float32)
    temp_air = weather["temp_air"].values.astype(np.float32)
    wind_speed = weather["wind_speed"].values.astype(np.float32)

    n_hour = len(weather)
    n_grid = len(coeff_df)

    # Collect grid results
    roof_yield_kwh_per_m2_all = np.zeros(n_grid, dtype=np.float32)
    wall_yield_kwh_per_m2_all = np.zeros(n_grid, dtype=np.float32)
    roof_irrad_wh_per_m2_all  = np.zeros(n_grid, dtype=np.float32)  # Annual total irradiance Wh/m²
    wall_irrad_wh_per_m2_all  = np.zeros(n_grid, dtype=np.float32)

    for start in range(0, n_grid, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_grid)
        batch = coeff_df.iloc[start:end]
        bsz = len(batch)

        roof_poa = np.zeros((bsz, n_hour), dtype=np.float32)
        wall_poa = np.zeros((bsz, n_hour), dtype=np.float32)

        k_nd_roof = batch["K_nondir_roof"].values.astype(np.float32)
        k_nd_wall = batch["K_nondir_wall"].values.astype(np.float32)

        roof_poa += k_nd_roof[:, None] * dhi[None, :]
        wall_poa += k_nd_wall[:, None] * dhi[None, :]

        for bin_key in bin_keys:
            hour_mask = hourly_bins == bin_key
            if not np.any(hour_mask):
                continue
            rc = f"K_dir_roof_{bin_key}"
            wc = f"K_dir_wall_{bin_key}"
            if rc in batch.columns:
                roof_poa[:, hour_mask] += (
                    batch[rc].values.astype(np.float32)[:, None]
                    * dni[None, hour_mask]
                )
            if wc in batch.columns:
                wall_poa[:, hour_mask] += (
                    batch[wc].values.astype(np.float32)[:, None]
                    * dni[None, hour_mask]
                )

        roof_poa = np.maximum(roof_poa, 0.0)
        wall_poa = np.maximum(wall_poa, 0.0)

        roof_power = pvlib_module_power_density(roof_poa, temp_air, wind_speed, "roof")
        wall_power = pvlib_module_power_density(wall_poa, temp_air, wind_speed, "wall")

        roof_yield_kwh_per_m2_all[start:end] = roof_power.sum(axis=1) / 1000.0
        wall_yield_kwh_per_m2_all[start:end] = wall_power.sum(axis=1) / 1000.0
        roof_irrad_wh_per_m2_all[start:end]  = roof_poa.sum(axis=1)   # Wh/m²
        wall_irrad_wh_per_m2_all[start:end]  = wall_poa.sum(axis=1)

        del batch, roof_poa, wall_poa, roof_power, wall_power
        gc.collect()

    # Efficiency correction factor (compensating for pvlib generation underestimation from low parameter values)
    ROOF_CORRECTION = 1
    WALL_CORRECTION = 0.85

    # Assemble grid results
    roof_area = coeff_df["roof_area_direct_calculation"].values.astype(np.float32)
    wall_area = coeff_df["facade_area_direct_calculation"].values.astype(np.float32)
    roof_yield_kwh = roof_yield_kwh_per_m2_all * roof_area * ROOF_CORRECTION
    wall_yield_kwh = wall_yield_kwh_per_m2_all * wall_area * WALL_CORRECTION

    result_df = coeff_df[["gridID", "grid_lon", "grid_lat",
                           "roof_area_direct_calculation", "facade_area_direct_calculation"]].copy()
    result_df["roof_yield_kwh"]        = roof_yield_kwh.round(4)
    result_df["wall_yield_kwh"]        = wall_yield_kwh.round(4)
    result_df["total_yield_kwh"]       = (roof_yield_kwh + wall_yield_kwh).round(4)
    result_df["roof_yield_kwh_per_m2"] = (roof_yield_kwh_per_m2_all * ROOF_CORRECTION).round(4)
    result_df["wall_yield_kwh_per_m2"] = (wall_yield_kwh_per_m2_all * WALL_CORRECTION).round(4)
    # irradiance (units kWh/m²， namely, Wh/m² divide by 1000）
    result_df["roof_irrad_kwh_per_m2"] = (roof_irrad_wh_per_m2_all / 1000.0).round(4)
    result_df["wall_irrad_kwh_per_m2"] = (wall_irrad_wh_per_m2_all / 1000.0).round(4)
    result_df["roof_irrad_kwh"]        = (roof_irrad_wh_per_m2_all / 1000.0 * roof_area).round(4)
    result_df["wall_irrad_kwh"]        = (wall_irrad_wh_per_m2_all / 1000.0 * wall_area).round(4)

    city_summary = {
        "total_roof_area_m2":  float(roof_area.sum()),
        "total_wall_area_m2":  float(wall_area.sum()),
        "roof_energy_kwh":     float(roof_yield_kwh.sum()),
        "wall_energy_kwh":     float(wall_yield_kwh.sum()),
        "total_energy_kwh":    float((roof_yield_kwh + wall_yield_kwh).sum()),
        "roof_energy_gwh":     float(roof_yield_kwh.sum()) / 1e6,
        "wall_energy_gwh":     float(wall_yield_kwh.sum()) / 1e6,
        "total_energy_gwh":    float((roof_yield_kwh + wall_yield_kwh).sum()) / 1e6,
    }

    return result_df, city_summary


# =========================================================
# 5. Main program
# =========================================================
def main():
    print("=" * 90)
    print("BIPV Generation calculation: from per-city CSV read coefficients → pvlib calculate → output generation by grid")
    print(f"coefficient CSV directory: {COEFF_CSV_DIR}")
    print(f"EPW Root directory:    {EPW_ROOT}")
    print(f"Output directory:      {OUTPUT_DIR}")
    print("=" * 90)

    # Read the preceding summary to retrieve each city's continent and epw_path
    if not os.path.exists(ALL_CITIES_SUMMARY_PATH):
        raise FileNotFoundError(
            f"Coefficient summary not found: {ALL_CITIES_SUMMARY_PATH}\n"
            f"Please run bipv_batch_save_coeffs.py to generate coefficients first CSV。"
        )
    summary = pd.read_csv(ALL_CITIES_SUMMARY_PATH, encoding="utf-8-sig")
    # Process only cities completed successfully in the preceding step
    summary = summary[summary["status"] == "OK"].reset_index(drop=True)
    log_step(f"Summary loaded; cities to process: {len(summary)}")

    # Resume: check completed generation results
    already_done = set()
    all_energy_results = []
    if os.path.exists(ENERGY_SUMMARY_PATH):
        try:
            prev = pd.read_csv(ENERGY_SUMMARY_PATH, encoding="utf-8-sig")
            done_rows = prev[prev["status"] == "OK"]
            already_done = set(
                zip(done_rows["continent"].astype(str), done_rows["city"].astype(str))
            )
            for _, row in prev.iterrows():
                all_energy_results.append(row.to_dict())
            log_step(f"Cities with completed generation calculations found {len(already_done)} cities; skipping.")
        except Exception as e:
            log_step(f"Failed to read the existing generation summary (all cities will be rerun): {repr(e)}")

    # Fixed bin_keys（ unchanged from the original)
    bin_keys = get_default_bin_keys()

    n_total = len(summary)
    _col_order = [
        "city", "continent", "status", "error",
        "total_roof_area_m2", "total_wall_area_m2",
        "roof_energy_kwh", "wall_energy_kwh", "total_energy_kwh",
        "roof_energy_gwh", "wall_energy_gwh", "total_energy_gwh",
        "coeff_csv", "energy_csv",
    ]

    for i, row in summary.iterrows():
        city_name = str(row["city"])
        continent = str(row.get("continent", ""))
        epw_path  = str(row.get("epw_path", ""))
        done_key  = (continent, city_name)

        if done_key in already_done:
            log_step(f"[{i+1}/{n_total}] {continent}/{city_name} Already completed; skipping.")
            continue

        # Locate coefficients CSV
        coeff_csv = os.path.join(COEFF_CSV_DIR, f"{city_name}.csv")
        if not os.path.exists(coeff_csv):
            msg = f"coefficient CSV does not exist: {coeff_csv}"
            log_step(f"[{i+1}/{n_total}] [skip] {city_name}: {msg}")
            all_energy_results.append({
                "city": city_name, "continent": continent,
                "status": "SKIPPED_NO_CSV", "error": msg,
            })
            continue

        # Confirm EPW path: prefer the path in the summary; if missing, search by continent/city_name again
        if not epw_path or not os.path.isfile(epw_path):
            epw_path = find_epw(EPW_ROOT, continent, city_name)

        if not epw_path or not os.path.isfile(epw_path):
            msg = f"EPW does not exist (tried {EPW_ROOT}/{continent}/{city_name}.epw and case variants)"
            log_step(f"[{i+1}/{n_total}] [skip] {city_name}: {msg}")
            all_energy_results.append({
                "city": city_name, "continent": continent,
                "status": "SKIPPED_NO_EPW", "error": msg,
            })
            continue

        log_step(f"[{i+1}/{n_total}] Start: {continent}/{city_name}")

        try:
            # read coefficients CSV
            coeff_df = pd.read_csv(coeff_csv, encoding="utf-8-sig")
            log_step(f"  read coefficients CSV Completed; grid count: {len(coeff_df)}")

            # Calculate generation
            result_df, city_summary = compute_energy_from_coeff(
                coeff_df, bin_keys, epw_path
            )

            # Save generation results by grid
            energy_csv = os.path.join(OUTPUT_DIR, f"{city_name}_energy.csv")
            result_df.to_csv(energy_csv, index=False, encoding="utf-8-sig")
            log_step(
                f"  Generation calculation completed: roof={city_summary['roof_energy_gwh']:.4f} GWh, "
                f"facade={city_summary['wall_energy_gwh']:.4f} GWh"
            )
            log_step(f"  Grid results saved: {energy_csv}")

            all_energy_results.append({
                "city": city_name,
                "continent": continent,
                "status": "OK",
                "error": "",
                **city_summary,
                "coeff_csv": coeff_csv,
                "energy_csv": energy_csv,
            })

            del coeff_df, result_df
            gc.collect()

        except Exception as e:
            log_step(f"  [Error] {city_name}: {repr(e)}")
            all_energy_results.append({
                "city": city_name, "continent": continent,
                "status": "FAILED", "error": repr(e),
            })

        # Write the summary after each city
        energy_df = pd.DataFrame(all_energy_results)
        for c in _col_order:
            if c not in energy_df.columns:
                energy_df[c] = np.nan
        energy_df = energy_df[
            [c for c in _col_order if c in energy_df.columns]
            + [c for c in energy_df.columns if c not in _col_order]
        ]
        energy_df.to_csv(ENERGY_SUMMARY_PATH, index=False, encoding="utf-8-sig")
        log_step(f"  Summary updated: {ENERGY_SUMMARY_PATH}")

    # Final statistics
    print("\n" + "=" * 90)
    print("Generation calculation completed for all cities")
    print("=" * 90)
    final_df = pd.DataFrame(all_energy_results)
    if "status" in final_df.columns:
        ok_df   = final_df[final_df["status"] == "OK"]
        fail_df = final_df[final_df["status"] != "OK"]
    else:
        ok_df, fail_df = final_df, pd.DataFrame()

    if not ok_df.empty:
        print(f"Successful city count:   {len(ok_df)}")
        print(f"total roof generation:   {ok_df['roof_energy_gwh'].sum():.4f} GWh")
        print(f"total facade generation:   {ok_df['wall_energy_gwh'].sum():.4f} GWh")
        print(f"total generation:     {ok_df['total_energy_gwh'].sum():.4f} GWh")

    if not fail_df.empty:
        print(f"\nfailed/skip: {len(fail_df)} groups required:")
        for _, r in fail_df.iterrows():
            print(f"  {r.get('city','?')} ({r.get('continent','?')}): "
                  f"{r.get('status','?')} - {r.get('error','')}")

    print(f"\nGeneration summary: {ENERGY_SUMMARY_PATH}")
    print(f"Grid results: {OUTPUT_DIR}/<city_name>_energy.csv")


if __name__ == "__main__":
    main()
