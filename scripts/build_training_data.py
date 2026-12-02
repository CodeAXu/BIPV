import os
import sqlite3
from project_paths import work_path
from datetime import timezone, timedelta

import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import box
from ladybug.epw import EPW
import pvlib
from tqdm import tqdm

try:
    import orjson as fast_json
except ImportError:
    import json as fast_json

# =========================================================
# 0. Global parameter configuration
# =========================================================
BASE_DB_DIR = work_path("DataBase")
BASE_GEOJSON_DIR = work_path("geojson")
BASE_EPW_DIR = work_path("epw")
OUTPUT_DIR = work_path("CSV_Data")

os.makedirs(OUTPUT_DIR, exist_ok=True)

CITY_LIST = [
    "Colombo"
]

NEIGHBOR_RADIUS = 100
FIXED_GRID_SIZE = 1000
RANDOM_GRID_SIZES = [250, 500, 750, 1000]
RANDOM_SAMPLE_COUNTS = [500, 500, 500, 500]

ALT_BINS = [0, 15, 30, 45, 60, 75, 90]
AZ_BINS = list(range(0, 361, 30))

MIN_DNI = 10.0
MIN_DHI = 10.0
EPS = 1e-6
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# =========================================================
# 1. Utility functions (unchanged from the original)
# =========================================================
def infer_utm_epsg_from_lonlat(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return 32600 + zone if lat >= 0 else 32700 + zone

def safe_json_loads(x):
    try:
        return fast_json.loads(x)
    except Exception:
        return []

def build_times_and_solpos(epw_obj):
    tz_offset_hours = float(epw_obj.location.time_zone)
    tzinfo = timezone(timedelta(hours=tz_offset_hours))
    times = pd.date_range(start='2023-01-01 00:00:00', periods=8760, freq='h', tz=tzinfo)
    solpos = pvlib.solarposition.get_solarposition(
        time=times,
        latitude=epw_obj.location.latitude,
        longitude=epw_obj.location.longitude,
        altitude=getattr(epw_obj.location, 'elevation', 0)
    )
    return times, solpos

def build_bin_masks(solpos):
    alt = np.array(solpos['apparent_elevation'].fillna(-90), dtype=np.float32)
    az = np.array(solpos['azimuth'].fillna(0), dtype=np.float32)
    bin_masks = {}
    for i in range(len(ALT_BINS) - 1):
        alt_lo, alt_hi = ALT_BINS[i], ALT_BINS[i + 1]
        alt_mask = (alt >= alt_lo) & (alt < alt_hi)
        for j in range(len(AZ_BINS) - 1):
            az_lo, az_hi = AZ_BINS[j], AZ_BINS[j + 1]
            az_mask = (az >= az_lo) & (az < az_hi)
            key = f"ALT{alt_lo:02d}_{alt_hi:02d}_AZ{az_lo:03d}_{az_hi:03d}"
            bin_masks[key] = alt_mask & az_mask
    return bin_masks

def extract_morph(geom):
    if geom is None or geom.is_empty:
        return 0.0, 0.0, 0.0
    mrr = geom.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)
    if len(coords) < 4:
        return 0.0, 0.0, 0.0
    e1_dx, e1_dy = coords[1][0] - coords[0][0], coords[1][1] - coords[0][1]
    e2_dx, e2_dy = coords[2][0] - coords[1][0], coords[2][1] - coords[1][1]
    l1, l2 = np.hypot(e1_dx, e1_dy), np.hypot(e2_dx, e2_dy)
    angle = np.degrees(np.arctan2(e1_dy, e1_dx)) if l1 > l2 else np.degrees(np.arctan2(e2_dy, e2_dx))
    peri = geom.length
    compact = (4 * np.pi * geom.area) / (peri**2 + 1e-6)
    return angle % 180, peri, compact

def make_fixed_grid(bounds, grid_size, crs, mode_name):
    xmin, ymin, xmax, ymax = bounds
    cols = list(np.arange(xmin, xmax + grid_size, grid_size))
    rows = list(np.arange(ymin, ymax + grid_size, grid_size))
    polys, ids = [], []
    idx = 0
    for x in cols[:-1]:
        for y in rows[:-1]:
            polys.append(box(x, y, x + grid_size, y + grid_size))
            ids.append(f"{mode_name}_{idx}")
            idx += 1
    return gpd.GeoDataFrame({"grid_id": ids}, geometry=polys, crs=crs)

def make_random_grid(bounds, grid_size, sample_count, crs, mode_name):
    xmin, ymin, xmax, ymax = bounds
    half = grid_size / 2
    x_c = np.random.uniform(xmin + half, xmax - half, sample_count)
    y_c = np.random.uniform(ymin + half, ymax - half, sample_count)
    polys, ids = [], []
    for i, (cx, cy) in enumerate(zip(x_c, y_c)):
        polys.append(box(cx - half, cy - half, cx + half, cy + half))
        ids.append(f"{mode_name}_{i}")
    return gpd.GeoDataFrame({"grid_id": ids}, geometry=polys, crs=crs)

def preload_radiation_subset(conn, unique_fids, batch_size=8000):
    """
     Load irradiance sequences and return two matrices rather than a dictionary: 
        rad_matrix_dir   shape=(N, 8760)  float32
        rad_matrix_ndir  shape=(N, 8760)  float32
        fid_to_row       dict: facade_id ->  row index 
    """
    fid_list = list(unique_fids)
    n = len(fid_list)
    if n == 0:
        return np.empty((0, 8760), dtype=np.float32), \
               np.empty((0, 8760), dtype=np.float32), {}

    rad_dir  = np.zeros((n, 8760), dtype=np.float32)
    rad_ndir = np.zeros((n, 8760), dtype=np.float32)
    fid_to_row = {}

    cursor = conn.cursor()
    for i in tqdm(range(0, n, batch_size), desc="Preload all irradiance sequences for the city"):
        batch = fid_list[i:i + batch_size]
        placeholder = ",".join("?" * len(batch))
        cursor.execute(
            f"SELECT facade_id, hourly_direct_json, hourly_nondirect_json "
            f"FROM irradiance_timeseries WHERE facade_id IN ({placeholder})",
            batch
        )
        for fid, d_str, nd_str in cursor.fetchall():
            row_idx = fid_list.index(fid)  # Use the precomputed ordering
            rad_dir[row_idx]  = np.asarray(safe_json_loads(d_str),  dtype=np.float32)
            rad_ndir[row_idx] = np.asarray(safe_json_loads(nd_str), dtype=np.float32)
            fid_to_row[fid] = row_idx

    return rad_dir, rad_ndir, fid_to_row


def preload_radiation_fast(conn, unique_fids, batch_size=5000):
    """
    fid_list.index()  on a large list is  O(N)， Use the dictionary-based version for speed. 
    """
    fid_list = list(unique_fids)
    n = len(fid_list)
    if n == 0:
        return np.empty((0, 8760), dtype=np.float32), \
               np.empty((0, 8760), dtype=np.float32), {}

    fid_to_row = {fid: i for i, fid in enumerate(fid_list)}
    rad_dir  = np.zeros((n, 8760), dtype=np.float32)
    rad_ndir = np.zeros((n, 8760), dtype=np.float32)

    cursor = conn.cursor()
    for i in tqdm(range(0, n, batch_size), desc="Preload all irradiance sequences for the city"):
        batch = fid_list[i:i + batch_size]
        placeholder = ",".join("?" * len(batch))
        cursor.execute(
            f"SELECT facade_id, hourly_direct_json, hourly_nondirect_json "
            f"FROM irradiance_timeseries WHERE facade_id IN ({placeholder})",
            batch
        )
        for fid, d_str, nd_str in cursor.fetchall():
            row_idx = fid_to_row[fid]
            rad_dir[row_idx]  = np.asarray(safe_json_loads(d_str),  dtype=np.float32)
            rad_ndir[row_idx] = np.asarray(safe_json_loads(nd_str), dtype=np.float32)

    return rad_dir, rad_ndir, fid_to_row


def region_eq_coeff(energy_series, total_area, driver_series, mask):
    if total_area <= EPS:
        return np.nan
    denom = driver_series[mask].sum()
    if denom <= EPS:
        return np.nan
    return float((energy_series[mask].sum() / total_area) / denom)


# =========================================================
# 2. Single-city processing
# =========================================================
def process_city(city_name):
    print("\n" + "=" * 90)
    print(f"🚀 Processing city:{city_name}")

    db_path      = os.path.join(BASE_DB_DIR,     f"{city_name}.db")
    geojson_path = os.path.join(BASE_GEOJSON_DIR, f"{city_name}.geojson")
    epw_path     = os.path.join(BASE_EPW_DIR,     f"{city_name}.epw")
    output_csv   = os.path.join(OUTPUT_DIR,       f"{city_name}.csv")

    # A. EPW
    print("🌤️ stage 1：parse EPW and solar position...")
    epw = EPW(epw_path)
    times, solpos = build_times_and_solpos(epw)
    dni = np.array(epw.direct_normal_radiation.values,    dtype=np.float32)
    dhi = np.array(epw.diffuse_horizontal_radiation.values, dtype=np.float32)
    bin_masks        = build_bin_masks(solpos)
    annual_valid_dir = dni > MIN_DNI
    annual_valid_dhi = dhi > MIN_DHI

    # B. GeoJSON
    print("🏘️ stage 2：read GeoJSON and extract building-morphology features...")
    raw_gdf = gpd.read_file(geojson_path)
    if raw_gdf.empty:
        return

    raw_gdf['building_id'] = [f"Bldg_{i:03d}" for i in range(len(raw_gdf))]
    raw_gdf = raw_gdf.set_crs(epsg=4326, allow_override=True)
    centroid_ll  = raw_gdf.geometry.union_all().centroid
    epsg_local   = infer_utm_epsg_from_lonlat(centroid_ll.x, centroid_ll.y)

    bldg_gdf = raw_gdf.to_crs(epsg=epsg_local).copy()
    bldg_gdf['height'] = pd.to_numeric(bldg_gdf['height'], errors='coerce').fillna(0.0)
    bldg_gdf = bldg_gdf[bldg_gdf['height'] >= 1.5].copy()
    bldg_gdf['Foot_Area'] = bldg_gdf.geometry.area

    if bldg_gdf.empty:
        return

    morph_results = bldg_gdf['geometry'].apply(extract_morph)
    bldg_gdf['Ori'], bldg_gdf['Peri'], bldg_gdf['Comp'] = zip(*morph_results)

    b_buf = bldg_gdf.copy()
    b_buf.geometry = b_buf.geometry.buffer(NEIGHBOR_RADIUS)
    joined_neighbors = gpd.sjoin(bldg_gdf, b_buf, how='left', predicate='intersects')
    bldg_gdf['neighboring building count'] = joined_neighbors.groupby(joined_neighbors.index).size() - 1

    xmin, ymin, xmax, ymax = bldg_gdf.total_bounds

    # C. database: load metadata + irradiance matrices
    # -------------------------------------------------------
    # 【 Key change]: no longer construct bldg_face_data dictionaries (the original bottleneck).
    # Instead:
    # - rad_dir / rad_ndir : shape=(N_faces, 8760) keep full matrices in memory
    # - df_meta : DataFrame， retain building_id / face_type / area_m2 / row_idx
    # Within each grid iteration, use DataFrame row-index slicing + matrix multiplication to aggregate energy, without any Python loops.
    # -------------------------------------------------------
    print("🔗 stage 3：Connect to the database and load irradiance matrices...")
    conn = sqlite3.connect(db_path)

    df_meta = pd.read_sql(
        "SELECT facade_id, building_id, face_type, area_m2 FROM facades_metadata", conn
    )
    df_meta = df_meta[df_meta['area_m2'] >= 3.0].copy()

    all_city_fids = df_meta['facade_id'].unique().tolist()

    # Load as matrices, O(1) access by row index
    rad_dir, rad_ndir, fid_to_row = preload_radiation_fast(conn, all_city_fids)
    conn.close()

    # Retain only records with irradiance data: face
    valid_fids = set(fid_to_row.keys())
    df_meta = df_meta[df_meta['facade_id'].isin(valid_fids)].copy()

    # Record each surface element's matrix row index for subsequent slicing
    df_meta['row_idx'] = df_meta['facade_id'].map(fid_to_row).astype(int)

    # by building_id build an index for efficient filtering within each grid iteration
    # Structure: {building_id: DataFrame( subset )}， but store only meta， not the matrix data
    # memory use ≈ df_meta itself; for 15 ten-thousand surface elements, memory use remains manageable
    bldg_meta_index = {
        b_id: grp for b_id, grp in df_meta.groupby('building_id')
    }

    # D. Construct grids (unchanged from the original)
    print("🧩 stage 4：Construct regional grids...")
    all_grid_sets = []
    fixed_grid_gdf = make_fixed_grid(
        (xmin, ymin, xmax, ymax), FIXED_GRID_SIZE, bldg_gdf.crs, "Fixed_Base"
    )
    all_grid_sets.append((fixed_grid_gdf, FIXED_GRID_SIZE, "Fixed_Base"))
    for r_size, r_count in zip(RANDOM_GRID_SIZES, RANDOM_SAMPLE_COUNTS):
        random_grid_gdf = make_random_grid(
            (xmin, ymin, xmax, ymax), r_size, r_count, bldg_gdf.crs, f"Random_{r_size}m"
        )
        all_grid_sets.append((random_grid_gdf, r_size, f"Random_{r_size}m"))

    # E. Main loop
    print("📦 stage 5：Generate wide-format regional tables using proportional allocation...")
    all_rows = []

    for grid_gdf, grid_size, mode_name in all_grid_sets:
        print(f"\n▶ Processing:{city_name} | [{mode_name}]")

        joined_bldg = gpd.sjoin(bldg_gdf, grid_gdf, how="inner", predicate="intersects")
        bldg_grouped = joined_bldg.groupby('grid_id')

        for g_id, group in tqdm(bldg_grouped, desc="grid aggregation"):
            grid_poly = grid_gdf.loc[grid_gdf['grid_id'] == g_id, 'geometry'].values[0]
            grid_area = grid_size ** 2

            intersected_geoms = group.geometry.intersection(grid_poly)
            intersect_areas   = intersected_geoms.area

            valid_mask = intersect_areas > EPS
            if not valid_mask.any():
                continue

            v_areas = intersect_areas[valid_mask]
            v_group = group[valid_mask].copy()

            v_group['frac'] = v_areas / v_group['Foot_Area']

            # Building-morphology features (unchanged from the original)
            v_geoms = intersected_geoms[valid_mask]
            bldg_area_in_grid = (
                v_geoms.union_all().area
                if hasattr(v_geoms, 'union_all')
                else v_geoms.unary_union.area
            )
            rho            = min(bldg_area_in_grid / grid_area, 0.999)
            volume_density = (v_areas * v_group['height']).sum() / grid_area
            hw             = np.average(v_group['height'], weights=v_areas) / (
                15.0 * (1.0 / np.sqrt(max(rho, 0.01)) - 1.0)
            )
            svf = np.cos(np.arctan(hw))

            avg_h    = np.average(v_group['height'],    weights=v_areas)
            std_height = np.sqrt(max(0, np.average((v_group['height']    - avg_h)**2,    weights=v_areas)))
            mean_foot  = np.average(v_group['Foot_Area'], weights=v_areas)
            std_foot   = np.sqrt(max(0, np.average((v_group['Foot_Area'] - mean_foot)**2, weights=v_areas)))
            mean_peri  = np.average(v_group['Peri'],    weights=v_areas)
            std_peri   = np.sqrt(max(0, np.average((v_group['Peri']   - mean_peri)**2,  weights=v_areas)))
            mean_comp  = np.average(v_group['Comp'],    weights=v_areas)
            std_comp   = np.sqrt(max(0, np.average((v_group['Comp']   - mean_comp)**2,  weights=v_areas)))

            rads = np.radians(v_group['Ori'].values) * 2.0
            asin = np.average(np.sin(rads), weights=v_areas)
            acos = np.average(np.cos(rads), weights=v_areas)
            ori_consistency = np.sqrt(asin**2 + acos**2)

            # --------------------------------------------------
            # 【 Key change] Irradiance-energy aggregation: replace per-building loops with vectorized matrix multiplication
            # --------------------------------------------------
            # Collect all surface elements in this grid: (row_idx, scaled_area)
            roof_row_idxs, roof_scaled_areas = [], []
            wall_row_idxs, wall_scaled_areas = [], []

            for _, row_b in v_group.iterrows():
                b_id = row_b['building_id']
                frac = row_b['frac']
                if b_id not in bldg_meta_index:
                    continue

                fdata = bldg_meta_index[b_id]
                is_roof = fdata['face_type'] == 'roof'

                r_sub = fdata[is_roof]
                if not r_sub.empty:
                    roof_row_idxs.extend(r_sub['row_idx'].tolist())
                    roof_scaled_areas.extend((r_sub['area_m2'] * frac).tolist())

                w_sub = fdata[~is_roof]
                if not w_sub.empty:
                    wall_row_idxs.extend(w_sub['row_idx'].tolist())
                    wall_scaled_areas.extend((w_sub['area_m2'] * frac).tolist())

            if not roof_row_idxs and not wall_row_idxs:
                continue

            # Matrix multiplication: area_weight @ radiation_matrix = (8760,) hourly energy
            # Perform only two @ operations (direct / and non-direct, once each), with no Python loop
            grid_roof_area = 0.0
            grid_wall_area = 0.0
            grid_roof_dir_energy  = np.zeros(8760, dtype=np.float32)
            grid_roof_ndir_energy = np.zeros(8760, dtype=np.float32)
            grid_wall_dir_energy  = np.zeros(8760, dtype=np.float32)
            grid_wall_ndir_energy = np.zeros(8760, dtype=np.float32)

            if roof_row_idxs:
                r_w = np.array(roof_scaled_areas, dtype=np.float32)   # (M_roof,)
                r_idx = np.array(roof_row_idxs, dtype=np.int32)
                grid_roof_area           = float(r_w.sum())
                grid_roof_dir_energy  = r_w @ rad_dir[r_idx]           # (8760,)
                grid_roof_ndir_energy = r_w @ rad_ndir[r_idx]

            if wall_row_idxs:
                w_w = np.array(wall_scaled_areas, dtype=np.float32)   # (M_wall,)
                w_idx = np.array(wall_row_idxs, dtype=np.int32)
                grid_wall_area           = float(w_w.sum())
                grid_wall_dir_energy  = w_w @ rad_dir[w_idx]           # (8760,)
                grid_wall_ndir_energy = w_w @ rad_ndir[w_idx]

            if grid_roof_area <= EPS and grid_wall_area <= EPS:
                continue

            # Assemble results (unchanged from the original)
            row = {
                'gridID': g_id, 'construction_mode': mode_name, 'grid_scale': grid_size,

                'building_count':          len(v_group),
                'mean_neighbor_count':  round(v_group['neighboring building count'].mean(), 2),
                'building_density':            round(rho, 4),
                'volume_density':            round(volume_density, 4),
                'mean_building_height':        round(avg_h, 2),
                'height_std':          round(std_height, 2),
                'max_building_height':        round(v_group['height'].max(), 2),
                'min_building_height':        round(v_group['height'].min(), 2),
                'mean_footprint_area':    round(mean_foot, 2),
                'footprint_area_std':      round(std_foot, 2),
                'max_footprint_area':    round(v_group['Foot_Area'].max(), 2),
                'min_footprint_area':    round(v_group['Foot_Area'].min(), 2),
                'mean_building_perimeter':        round(mean_peri, 2),
                'perimeter_std':          round(std_peri, 2),
                'mean_building_compactness':      round(mean_comp, 4),
                'compactness_std':        round(std_comp, 4),
                'sky_view_factor(SVF)':     round(svf, 4),
                'orientation_vector_Sin':        round(asin, 4),
                'orientation_vector_Cos':        round(acos, 4),
                'orientation_consistency':          round(ori_consistency, 4),

                'usable_roof_area':      round(grid_roof_area, 2),
                'usable_facade_area':      round(grid_wall_area, 2),
            }

            row['nondirect_equivalent_coefficient_annual_roof'] = (
                round(region_eq_coeff(grid_roof_ndir_energy, grid_roof_area, dhi, annual_valid_dhi), 6)
                if grid_roof_area > EPS else np.nan
            )
            row['nondirect_equivalent_coefficient_annual_facade'] = (
                round(region_eq_coeff(grid_wall_ndir_energy, grid_wall_area, dhi, annual_valid_dhi), 6)
                if grid_wall_area > EPS else np.nan
            )

            for bin_key, mask in bin_masks.items():
                dir_mask = mask & annual_valid_dir
                row[f'solarBinhour_count_{bin_key}'] = int(dir_mask.sum())
                row[f'direct_equivalent_coefficient_bin_{bin_key}_roof'] = (
                    round(region_eq_coeff(grid_roof_dir_energy, grid_roof_area, dni, dir_mask), 6)
                    if (dir_mask.any() and grid_roof_area > EPS) else np.nan
                )
                row[f'direct_equivalent_coefficient_bin_{bin_key}_facade'] = (
                    round(region_eq_coeff(grid_wall_dir_energy, grid_wall_area, dni, dir_mask), 6)
                    if (dir_mask.any() and grid_wall_area > EPS) else np.nan
                )

            all_rows.append(row)

    if not all_rows:
        print(f"⚠️ {city_name} No valid samples were generated.")
        return

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"✅ {city_name} Dataset saved:{output_csv} (Sample count:{len(df_out)})")


if __name__ == "__main__":
    for city in CITY_LIST:
        process_city(city)
    print("\n" + "=" * 90)
    print("🎉 Dataset construction completed for all cities.")
