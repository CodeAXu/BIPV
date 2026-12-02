import os
import re
import json
import math
import time
import gc
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import joblib
from project_paths import work_path

from shapely.geometry import box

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
REGION_NAME = "shandong"

GEOJSON_PATH = work_path("CHINA/geojson/" + REGION_NAME + ".geojson")
EPW_PATH = work_path("CHINA/epw/" + REGION_NAME + ".epw")

MODEL_PACK_PATH = work_path("RF_Results/shading_model_pack.joblib")

OUTPUT_DIR = work_path(f"Predict_Results/{REGION_NAME}")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Select one prediction grid scale only; do not sum areas across scales
GRID_SIZE = 1000

# Building filters
MIN_HEIGHT_M = 2.0
MIN_FOOTPRINT_AREA_M2 = 10.0
DROP_MISSING_HEIGHT = True
DEFAULT_HEIGHT_M = 10.0

# Neighbor-search radius: match training as closely as possible
NEIGHBOR_RADIUS = 100.0

# If roof non-direct R2 performance is poor but bias is small, first try True， using the training mean instead of RF
USE_MEAN_FOR_ROOF_NONDIRECT = False


# =========================================================
# PV parameters: detailed pvlib module electrical simulation
# =========================================================
# Original version:
#   PV_EFFICIENCY × 1000 -> pdc0_per_m2
# NOCT simplified cell temperature
#   pvlib.pvsystem.pvwatts_dc
#
# New version:
#   POA + temp_air + wind_speed
# -> pvlib.temperature.sapm_cell calculate cell_temp
# -> pvlib.pvsystem.calcparams_pvsyst Calculate five single-diode parameters
# -> pvlib.pvsystem.singlediode Solve the maximum power point p_mp
# -> p_mp / PV_MODULE_AREA_M2 obtain W/m2
# -> multiply by PERFORMANCE_RATIO obtain system-derated W/m2
# =========================================================

# System derating: inverter, wiring, soiling, availability and other losses
# Note: this is system derating, not module conversion efficiency
PERFORMANCE_RATIO = 0.85

# Module dimensions, used to convert “ single-module power W” to “ unit-area power density W/m2”
# The dimensions used here are 1855 × 1029 mm module dimensions.
# If a module datasheet becomes available, datasheet， use its actual dimensions.
PV_MODULE_LENGTH_M = 1.855
PV_MODULE_WIDTH_M = 1.029
PV_MODULE_AREA_M2 = PV_MODULE_LENGTH_M * PV_MODULE_WIDTH_M

# PVsyst / single-diode Module parameters
# These parameters represent a module similar to those described in the literature.
# If more accurate module specifications become available, datasheet， replace these parameters.
PV_GAMMA_REF = 1.1          # diode ideality factor
PV_MU_GAMMA = 0.003         # 1/°C
PV_IL_REF = 5.5             # A, light-generated current at STC
PV_IO_REF = 2.2e-10         # A, diode saturation current at STC
PV_RSH_REF = 200.0          # ohm, shunt resistance at STC
PV_RSH_0 = 200.0            # ohm, shunt resistance at zero irradiance
PV_RS = 0.5                 # ohm, series resistance
PV_CELLS_IN_SERIES = 60
PV_ALPHA_SC = 0.0025        # A/°C
PV_EG_REF = 1.121           # eV
PV_RSH_EXP = 5.5

PV_IRRAD_REF = 1000.0       # W/m2
PV_TEMP_REF = 25.0          # °C

# SAPM Temperature-model parameters
# Roof: close mount glass/glass
SAPM_ROOF_A = -2.98
SAPM_ROOF_B = -0.0471
SAPM_ROOF_DELTA_T = 1.0

# facade / BIPV：insulated back glass/polymer
SAPM_WALL_A = -2.81
SAPM_WALL_B = -0.0455
SAPM_WALL_DELTA_T = 0.0


# Process in batches to avoid grid × 8760 being too large
# If memory remains limited, change to 50
BATCH_SIZE = 600

# Whether to save each grid's 8760 irradiance time series
# For global prediction, use False； For validation of a few cities, use True
SAVE_HOURLY_GRID_IRRADIANCE = False

# An unusually high grid count may indicate spatial outliers or CRS issues
MAX_GRID_CELLS_WARNING = 200000


# =========================================================
# 1. Basic utilities
# =========================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def mem_gb():
    if psutil is None:
        return -1.0
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 3


def log_step(msg):
    if psutil is None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    else:
        print(f"[{time.strftime('%H:%M:%S')}] {msg} | RSS={mem_gb():.2f} GB", flush=True)


def pbar(iterable, desc="", total=None, leave=True):
    if tqdm is None:
        return iterable
    return tqdm(
        iterable,
        desc=desc,
        total=total,
        ncols=110,
        mininterval=0.5,
        smoothing=0.1,
        leave=leave
    )


def infer_utm_epsg_from_lonlat(lon, lat):
    zone = int((lon + 180) // 6) + 1
    if lat >= 0:
        return 32600 + zone
    else:
        return 32700 + zone


def parse_bin_key(bin_key):
    """
     Parse solar  bin  name. 

     Input example: 
        ALT00_15_AZ000_030
        ALT15_30_AZ120_150
        ALT75_90_AZ330_360

     Returns: 
        alt_lo, alt_hi, az_lo, az_hi, alt_mid, az_mid
    """
    m = re.match(r"ALT(\d+)_(\d+)_AZ(\d+)_(\d+)", str(bin_key))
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


def get_height_from_row(row):
    """
     Where possible, read from  GeoJSON properties  the height values. 
     Supported common fields: 
    height, Height, HEIGHT, building:height, levels, building:levels
    """
    candidates = [
        "height", "Height", "HEIGHT",
        "building:height", "building_height",
        "elevation", "Elev"
    ]

    for c in candidates:
        if c in row and pd.notna(row[c]):
            try:
                val = str(row[c]).replace("m", "").replace("M", "").strip()
                h = float(val)
                if h > 0:
                    return h
            except Exception:
                pass

    level_candidates = ["levels", "building:levels", "building_levels", "floors", "Floor"]
    for c in level_candidates:
        if c in row and pd.notna(row[c]):
            try:
                lev = float(row[c])
                if lev > 0:
                    return lev * 3.0
            except Exception:
                pass

    if DROP_MISSING_HEIGHT:
        return np.nan

    return DEFAULT_HEIGHT_M


def compactness(area, perimeter):
    if perimeter <= 0:
        return np.nan
    return 4.0 * np.pi * area / (perimeter ** 2 + 1e-9)


def get_main_orientation_deg(geom):
    """
     Use the long-edge direction of the minimum rotated bounding rectangle as the building's  footprint  principal orientation. 
     return  0-180  degree axial orientation. 
    """
    try:
        mrr = geom.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) < 4:
            return 0.0

        edges = []
        for i in range(4):
            p1 = coords[i]
            p2 = coords[i + 1]
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            length = math.hypot(dx, dy)
            angle = math.degrees(math.atan2(dy, dx)) % 180
            edges.append((length, angle))

        edges = sorted(edges, key=lambda x: x[0], reverse=True)
        return float(edges[0][1] % 180)
    except Exception:
        return 0.0


def exterior_perimeter(geom):
    """
     Count exterior perimeter only, excluding interior hole boundaries. 
     Used to estimate facade area: 
        wall_area = exterior_perimeter * height
    """
    if geom is None or geom.is_empty:
        return 0.0

    if geom.geom_type == "Polygon":
        return float(geom.exterior.length)

    if geom.geom_type == "MultiPolygon":
        total = 0.0
        for poly in geom.geoms:
            if poly is not None and not poly.is_empty:
                total += float(poly.exterior.length)
        return total

    return 0.0


def weighted_mean(values, weights, default=0.0):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if mask.sum() == 0:
        return default
    return float(np.average(values[mask], weights=weights[mask]))


def weighted_std(values, weights, default=0.0):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if mask.sum() == 0:
        return default
    mu = np.average(values[mask], weights=weights[mask])
    var = np.average((values[mask] - mu) ** 2, weights=weights[mask])
    return float(np.sqrt(max(0.0, var)))


def safe_clip(series_or_array, lo, hi):
    arr = np.asarray(series_or_array, dtype=float)
    arr[~np.isfinite(arr)] = 0
    arr[arr < lo] = lo
    arr[arr > hi] = hi
    return arr


def set_col_if_present(df, col, value):
    """
     Assign only when the column belongs to the model's feature set. 
     Do not add extra columns, to prevent  sklearn  feature-count / or feature-name mismatch errors. 
    """
    if col in df.columns:
        df.loc[:, col] = value


# =========================================================
# 2. GeoJSON → grid features
# =========================================================
def read_and_prepare_buildings(geojson_path):
    print("\n" + "=" * 90)
    print("Read and preprocess GeoJSON")
    print("=" * 90)

    gdf = gpd.read_file(geojson_path)

    if gdf.empty:
        raise ValueError("GeoJSON is empty.")

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()

    log_step("Repair invalid geometries...")
    gdf["geometry"] = gdf.geometry.buffer(0)
    gdf = gdf[~gdf.geometry.is_empty].copy()

    if gdf.empty:
        raise ValueError("No valid building geometries remain after repair and filtering.")

    centroid_ll = gdf.to_crs("EPSG:4326").geometry.unary_union.centroid
    lon, lat = centroid_ll.x, centroid_ll.y
    epsg = infer_utm_epsg_from_lonlat(lon, lat)
    crs_proj = f"EPSG:{epsg}"

    print(f"Infer a projected coordinate system: {crs_proj}, lon={lon:.5f}, lat={lat:.5f}")

    gdf = gdf.to_crs(crs_proj)
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)

    log_step("Read building heights...")
    heights = []
    for _, row in pbar(gdf.iterrows(), desc="Read building heights", total=len(gdf)):
        heights.append(get_height_from_row(row))
    gdf["height"] = heights

    gdf = gdf[np.isfinite(gdf["height"])].copy()
    gdf = gdf[gdf["height"] >= MIN_HEIGHT_M].copy()

    if gdf.empty:
        raise ValueError("No valid buildings remain after height filtering; check the height field or DROP_MISSING_HEIGHT settings.")

    gdf["footprint_area"] = gdf.geometry.area
    gdf["perimeter"] = gdf.geometry.length
    gdf["exterior_perimeter"] = [
        exterior_perimeter(geom)
        for geom in pbar(gdf.geometry, desc="Calculate exterior perimeter", total=len(gdf))
    ]

    gdf = gdf[gdf["footprint_area"] >= MIN_FOOTPRINT_AREA_M2].copy()

    if gdf.empty:
        raise ValueError("No valid buildings remain after area filtering; check MIN_FOOTPRINT_AREA_M2。")

    gdf["compactness"] = [
        compactness(a, p)
        for a, p in pbar(
            zip(gdf["footprint_area"], gdf["perimeter"]),
            desc="Calculate compactness",
            total=len(gdf)
        )
    ]

    log_step("Calculate principal building orientation...")
    gdf["orientation"] = [
        get_main_orientation_deg(geom)
        for geom in pbar(gdf.geometry, desc="Calculate principal building orientation", total=len(gdf))
    ]

    gdf["building_id"] = [f"Bldg_{i:08d}" for i in range(len(gdf))]
    gdf["wall_area_total"] = gdf["exterior_perimeter"] * gdf["height"]

    gdf = gdf.reset_index(drop=True)

    print(f"Valid building count: {len(gdf)}")
    print(f"Height range: {gdf['height'].min():.2f} - {gdf['height'].max():.2f} m")
    print(f"Projection CRS: {crs_proj}")

    return gdf, crs_proj, lon, lat


def make_grid(buildings_gdf, grid_size):
    """
     Optimized grid generation: 
     The original logic covers the complete  total_bounds  extent with a rectangular grid; if  GeoJSON  contains spatial outliers, many empty cells are generated. 
     Instead, use each building's  bounds  bounds to generate candidate grids, then use  sjoin  to retain intersecting grids. 
    """
    log_step("Generate valid grids...")

    bounds = buildings_gdf.geometry.bounds
    cell_keys = set()

    bounds_iter = bounds[["minx", "miny", "maxx", "maxy"]].itertuples(index=False, name=None)

    for minx, miny, maxx, maxy in pbar(bounds_iter, desc="Generate candidate grids", total=len(bounds)):
        if not np.isfinite([minx, miny, maxx, maxy]).all():
            continue

        ix0 = math.floor(minx / grid_size)
        ix1 = math.floor((maxx - 1e-9) / grid_size)
        iy0 = math.floor(miny / grid_size)
        iy1 = math.floor((maxy - 1e-9) / grid_size)

        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                cell_keys.add((ix, iy))

    if len(cell_keys) == 0:
        raise ValueError("No valid grids were generated; check building geometry or CRS。")

    if len(cell_keys) > MAX_GRID_CELLS_WARNING:
        log_step(f"Warning: excessive candidate grid count:{len(cell_keys)}，Check GeoJSON for spatial outliers or CRS errors.")

    rows = []
    sorted_cell_keys = sorted(cell_keys)

    for idx, (ix, iy) in enumerate(
        pbar(sorted_cell_keys, desc="Create grid geometry", total=len(sorted_cell_keys))
    ):
        x0 = ix * grid_size
        y0 = iy * grid_size
        rows.append({
            "gridID": f"Grid_{idx:08d}",
            "grid_ix": ix,
            "grid_iy": iy,
            "grid_scale": grid_size,
            "geometry": box(x0, y0, x0 + grid_size, y0 + grid_size)
        })

    grid_gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=buildings_gdf.crs)

    log_step("Select valid grids intersecting buildings...")
    joined = gpd.sjoin(
        grid_gdf[["gridID", "grid_ix", "grid_iy", "grid_scale", "geometry"]],
        buildings_gdf[["building_id", "geometry"]],
        how="inner",
        predicate="intersects"
    )

    keep_ids = joined["gridID"].unique()
    grid_gdf = grid_gdf[grid_gdf["gridID"].isin(keep_ids)].copy()
    grid_gdf = grid_gdf.reset_index(drop=True)

    log_step(f"Valid grid count: {len(grid_gdf)}")

    return grid_gdf


def compute_neighbor_counts(buildings_gdf, radius):
    """
     Optimized neighbor counting: 
     The original per-building  buffer + sindex + distance， approach is slow for many buildings. 
     Here, use  scipy.cKDTree  batched radius queries. 
    """
    log_step("Count neighbors KDTree...")

    try:
        from scipy.spatial import cKDTree
    except ImportError:
        raise ImportError("Missing scipy，Please install:pip install scipy")

    buildings_gdf = buildings_gdf.copy()

    centroids = buildings_gdf.geometry.centroid
    coords = np.column_stack([centroids.x.values, centroids.y.values]).astype(float)

    valid = np.isfinite(coords).all(axis=1)
    counts = np.zeros(len(buildings_gdf), dtype=int)

    if valid.sum() == 0:
        buildings_gdf["neighbor_count"] = counts
        return buildings_gdf

    tree = cKDTree(coords[valid])

    try:
        local_counts = tree.query_ball_point(coords[valid], r=radius, return_length=True)
    except TypeError:
        local_counts = np.array([len(x) for x in tree.query_ball_point(coords[valid], r=radius)])

    local_counts = np.asarray(local_counts, dtype=int) - 1
    local_counts[local_counts < 0] = 0

    counts[np.where(valid)[0]] = local_counts

    buildings_gdf["neighbor_count"] = counts

    log_step("Neighbor counting completed")
    return buildings_gdf


def build_intersection_table_vectorized(candidates, grid):
    """
     For  sjoin  the candidate building - and grid pairs, calculate exact  intersection。

     Prefer  Shapely >= 2.0  vectorized operations from  intersection。
     If the server's  Shapely  version is older, fall back to a standard loop. 
    """
    grid_geom_dict = grid.geometry.to_dict()

    candidates = candidates.copy()
    candidates["grid_geom"] = candidates["index_right"].map(grid_geom_dict)

    try:
        from shapely import intersection as shapely_intersection
        from shapely import area as shapely_area

        log_step("use Shapely 2.x vectorized intersection...")

        left_geoms = np.asarray(candidates.geometry.values, dtype=object)
        right_geoms = np.asarray(candidates["grid_geom"].values, dtype=object)

        clipped_geoms = shapely_intersection(left_geoms, right_geoms)
        areas = shapely_area(clipped_geoms)
        areas = np.asarray(areas, dtype=float)
        areas = np.nan_to_num(areas, nan=0.0, posinf=0.0, neginf=0.0)

        candidates["inter_area"] = areas
        candidates = candidates[candidates["inter_area"] > 1e-6].reset_index(drop=True)

        if candidates.empty:
            raise ValueError("vectorized intersection produced no valid intersection area.")

        numeric_cols = [
            "height",
            "footprint_area",
            "perimeter",
            "exterior_perimeter",
            "wall_area_total",
            "compactness",
            "orientation",
            "inter_area"
        ]

        for c in numeric_cols:
            candidates[c] = pd.to_numeric(candidates[c], errors="coerce")

        footprint = candidates["footprint_area"].replace(0, np.nan)
        candidates["wall_area_part"] = (
            candidates["wall_area_total"] * candidates["inter_area"] / footprint
        )
        candidates["wall_area_part"] = (
            candidates["wall_area_part"]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

        out_cols = [
            "gridID",
            "building_id",
            "height",
            "footprint_area",
            "perimeter",
            "exterior_perimeter",
            "wall_area_total",
            "compactness",
            "orientation",
            "inter_area",
            "wall_area_part"
        ]

        out = candidates[out_cols].copy()
        out[numeric_cols + ["wall_area_part"]] = (
            out[numeric_cols + ["wall_area_part"]]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

        return pd.DataFrame(out)

    except Exception as e:
        log_step(f"vectorized intersection unavailable or failed; falling back to a loop. Reason:: {repr(e)}")

        inter_rows = []

        vals = zip(
            candidates["gridID"].values,
            candidates["building_id"].values,
            pd.to_numeric(candidates["height"], errors="coerce").values,
            pd.to_numeric(candidates["footprint_area"], errors="coerce").values,
            pd.to_numeric(candidates["perimeter"], errors="coerce").values,
            pd.to_numeric(candidates["exterior_perimeter"], errors="coerce").values,
            pd.to_numeric(candidates["wall_area_total"], errors="coerce").values,
            pd.to_numeric(candidates["compactness"], errors="coerce").values,
            pd.to_numeric(candidates["orientation"], errors="coerce").values,
            candidates.geometry.values,
            candidates["grid_geom"].values
        )

        for (
            gid,
            bid,
            height,
            footprint_area,
            perimeter,
            ext_perimeter,
            wall_area_total,
            comp,
            orientation,
            b_geom,
            g_geom
        ) in pbar(vals, desc="Clip candidate pairs in a loop", total=len(candidates)):
            try:
                clipped = b_geom.intersection(g_geom)
            except Exception:
                continue

            if clipped is None or clipped.is_empty:
                continue

            area = float(clipped.area)
            if area <= 1e-6:
                continue

            if not np.isfinite(footprint_area) or footprint_area <= 0:
                wall_area_part = 0.0
            else:
                wall_area_part = float(wall_area_total) * area / float(footprint_area)

            inter_rows.append({
                "gridID": gid,
                "building_id": bid,
                "height": float(height) if np.isfinite(height) else 0.0,
                "footprint_area": float(footprint_area) if np.isfinite(footprint_area) else 0.0,
                "perimeter": float(perimeter) if np.isfinite(perimeter) else 0.0,
                "exterior_perimeter": float(ext_perimeter) if np.isfinite(ext_perimeter) else 0.0,
                "wall_area_total": float(wall_area_total) if np.isfinite(wall_area_total) else 0.0,
                "compactness": float(comp) if np.isfinite(comp) else 0.0,
                "orientation": float(orientation) if np.isfinite(orientation) else 0.0,
                "inter_area": area,
                "wall_area_part": wall_area_part,
            })

        if len(inter_rows) == 0:
            raise ValueError("No valid results after exact clipping: inter_area，Check the geometry data.")

        return pd.DataFrame(inter_rows)


def build_grid_features(geojson_path, grid_size):
    buildings, crs_proj, lon, lat = read_and_prepare_buildings(geojson_path)
    buildings = compute_neighbor_counts(buildings, NEIGHBOR_RADIUS)
    grid = make_grid(buildings, grid_size)

    print("\n" + "=" * 90)
    print("Calculate grid morphology features")
    print("=" * 90)

    grid_area = float(grid_size * grid_size)

    log_step("Count buildings and neighbors...")
    bcent = buildings.copy()
    bcent.geometry = buildings.geometry.representative_point()

    joined_cent = gpd.sjoin(
        bcent[["building_id", "neighbor_count", "geometry"]],
        grid[["gridID", "geometry"]],
        how="inner",
        predicate="intersects"
    )

    count_stat = joined_cent.groupby("gridID").agg(
        building_count=("building_id", "nunique"),
        mean_neighbor_count=("neighbor_count", "mean")
    ).reset_index()

    log_step("Calculate building-and grid candidate intersections...")

    b_attrs = buildings[[
        "building_id",
        "height",
        "footprint_area",
        "perimeter",
        "exterior_perimeter",
        "wall_area_total",
        "compactness",
        "orientation",
        "geometry"
    ]].copy()

    candidates = gpd.sjoin(
        b_attrs,
        grid[["gridID", "geometry"]],
        how="inner",
        predicate="intersects"
    )

    if candidates.empty:
        raise ValueError("No building-grid intersections; check CRS or the grid-generation logic.")

    log_step(f"Candidate building-and grid intersection pairs: {len(candidates)}")

    inter = build_intersection_table_vectorized(candidates, grid)

    del candidates, b_attrs
    gc.collect()

    log_step(f"Valid building-and grid intersection records: {len(inter)}")

    feature_rows = []

    grouped = inter.groupby("gridID", sort=False)
    n_groups = inter["gridID"].nunique()

    for gid, group in pbar(grouped, desc="Aggregate grid morphology features", total=n_groups):
        weights = group["inter_area"].values.astype(float)

        roof_area = float(group["inter_area"].sum())
        wall_area = float(group["wall_area_part"].sum())
        rho = roof_area / grid_area

        h_mean = weighted_mean(group["height"], weights)
        h_std = weighted_std(group["height"], weights)
        h_max = float(group["height"].max())
        h_min = float(group["height"].min())

        area_mean = weighted_mean(group["footprint_area"], weights)
        area_std = weighted_std(group["footprint_area"], weights)
        area_max = float(group["footprint_area"].max())
        area_min = float(group["footprint_area"].min())

        peri_mean = weighted_mean(group["perimeter"], weights)
        peri_std = weighted_std(group["perimeter"], weights)

        comp_mean = weighted_mean(group["compactness"], weights)
        comp_std = weighted_std(group["compactness"], weights)

        volume_density = float(np.sum(group["inter_area"].values * group["height"].values) / grid_area)

        safe_rho = float(np.clip(rho, 0.01, 0.99))
        street_width_proxy = 15.0 * (1.0 / np.sqrt(safe_rho) - 1.0)
        hw = h_mean / (street_width_proxy + 1e-6)
        svf = float(np.cos(np.arctan(hw)))
        svf = float(np.clip(svf, 0.0, 1.0))

        rads = np.radians(group["orientation"].values.astype(float)) * 2.0
        if np.sum(weights) > 0:
            asin = float(np.average(np.sin(rads), weights=weights))
            acos = float(np.average(np.cos(rads), weights=weights))
        else:
            asin = 0.0
            acos = 0.0

        ori_consistency = float(np.sqrt(asin ** 2 + acos ** 2))

        feature_rows.append({
            "gridID": gid,
            "grid_scale": grid_size,
            "roof_area_direct_calculation": roof_area,
            "facade_area_direct_calculation": wall_area,
            "building_density": rho,
            "volume_density": volume_density,
            "mean_building_height": h_mean,
            "height_std": h_std,
            "max_building_height": h_max,
            "min_building_height": h_min,
            "mean_footprint_area": area_mean,
            "footprint_area_std": area_std,
            "max_footprint_area": area_max,
            "min_footprint_area": area_min,
            "mean_building_perimeter": peri_mean,
            "perimeter_std": peri_std,
            "mean_building_compactness": comp_mean,
            "compactness_std": comp_std,
            "sky_view_factor(SVF)": svf,
            "orientation_vector_Sin": asin,
            "orientation_vector_Cos": acos,
            "orientation_consistency": ori_consistency,
        })

    feat = pd.DataFrame(feature_rows)

    feat = feat.merge(count_stat, on="gridID", how="left")
    feat["building_count"] = feat["building_count"].fillna(0).astype(int)
    feat["mean_neighbor_count"] = feat["mean_neighbor_count"].fillna(0.0)

    log_step("Calculate grid-center longitude and latitude...")
    grid_cent = grid.copy()
    grid_cent["geometry"] = grid_cent.geometry.centroid
    grid_cent_ll = grid_cent.to_crs("EPSG:4326")
    grid_cent_ll["grid_lon"] = grid_cent_ll.geometry.x
    grid_cent_ll["grid_lat"] = grid_cent_ll.geometry.y

    feat = feat.merge(
        grid_cent_ll[["gridID", "grid_lon", "grid_lat"]],
        on="gridID",
        how="left"
    )

    feat = feat.sort_values("gridID").reset_index(drop=True)

    numeric_cols = feat.select_dtypes(include=[np.number]).columns
    feat[numeric_cols] = feat[numeric_cols].replace([np.inf, -np.inf], np.nan)
    feat[numeric_cols] = feat[numeric_cols].fillna(0.0)

    out_path = os.path.join(OUTPUT_DIR, f"{REGION_NAME}_grid_features.csv")
    feat.to_csv(out_path, index=False, encoding="utf-8-sig")
    log_step(f"Grid features saved: {out_path}")

    meta = {
        "region_name": REGION_NAME,
        "geojson_path": geojson_path,
        "grid_size": grid_size,
        "crs_proj": crs_proj,
        "center_lon": lon,
        "center_lat": lat,
        "n_buildings": int(len(buildings)),
        "n_grids": int(len(feat)),
        "optimization": {
            "neighbor_count": "scipy.cKDTree",
            "grid_generation": "building_bounds_based_grid",
            "intersection": "sjoin_candidates_then_vectorized_shapely_intersection_if_available",
            "wall_area": "exterior_perimeter_times_height_allocated_by_intersection_area"
        }
    }

    meta_path = os.path.join(OUTPUT_DIR, f"{REGION_NAME}_grid_feature_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    del buildings, grid, inter
    gc.collect()

    return feat


# =========================================================
# 3. RF Predict shading coefficients
# =========================================================
def ensure_features(df, feature_cols):
    """
     Use the model-training  feature_cols  feature list to fill and order columns. 
     Note: return  copy， so subsequent modifications are safe. 
    """
    out = df.copy()
    for c in feature_cols:
        if c not in out.columns:
            out[c] = 0.0
    return out[feature_cols].copy()


def get_default_bin_keys():
    bin_keys = []
    for alt_lo, alt_hi in zip([0, 15, 30, 45, 60, 75], [15, 30, 45, 60, 75, 90]):
        for az_lo in range(0, 360, 30):
            az_hi = az_lo + 30
            bin_keys.append(f"ALT{alt_lo:02d}_{alt_hi:02d}_AZ{az_lo:03d}_{az_hi:03d}")
    return bin_keys


def predict_coefficients(grid_df, model_pack):
    """
     Optimized  RF  prediction: 
     The original method constructs  roof_long / wall_long:
        n_grid × n_bin × n_cols
     which may exhaust memory for large cities. 

     Instead, predict each  bin  separately, with a progress bar. 
    """
    print("\n" + "=" * 90)
    print("Predict shading/equivalent coefficients")
    print("=" * 90)

    result = grid_df.copy()

    feature_groups = model_pack["feature_groups"]

    log_step("Predict non-direct coefficients...")

    if USE_MEAN_FOR_ROOF_NONDIRECT:
        k_roof_nd = np.full(len(result), float(model_pack["roof_nondir_mean"]))
    else:
        X = ensure_features(result, feature_groups["nondirect_roof"])
        k_roof_nd = model_pack["nondirect_roof_model"].predict(X)

    X = ensure_features(result, feature_groups["nondirect_wall"])
    k_wall_nd = model_pack["nondirect_wall_model"].predict(X)

    result["K_nondir_roof"] = safe_clip(k_roof_nd, 0.0, 1.5)
    result["K_nondir_wall"] = safe_clip(k_wall_nd, 0.0, 1.5)

    bin_keys = model_pack.get("bin_keys", None)
    if bin_keys is None or len(bin_keys) == 0:
        bin_keys = get_default_bin_keys()

    direct_roof_cols = model_pack["direct_roof_cols"]
    direct_wall_cols = model_pack["direct_wall_cols"]

    X_roof_base = ensure_features(result, direct_roof_cols).copy()
    X_wall_base = ensure_features(result, direct_wall_cols).copy()

    new_cols = {}

    log_step(f"Start per- bin direct coefficient prediction;bin count: {len(bin_keys)}")

    for bin_key in pbar(bin_keys, desc="RFdirectbinprediction", total=len(bin_keys)):
        _, _, _, _, alt_mid, az_mid = parse_bin_key(bin_key)
        az_sin = np.sin(np.deg2rad(az_mid))
        az_cos = np.cos(np.deg2rad(az_mid))

        set_col_if_present(X_roof_base, "bin_key", bin_key)
        set_col_if_present(X_roof_base, "alt_mid", alt_mid)
        set_col_if_present(X_roof_base, "az_sin", az_sin)
        set_col_if_present(X_roof_base, "az_cos", az_cos)

        set_col_if_present(X_wall_base, "bin_key", bin_key)
        set_col_if_present(X_wall_base, "alt_mid", alt_mid)
        set_col_if_present(X_wall_base, "az_sin", az_sin)
        set_col_if_present(X_wall_base, "az_cos", az_cos)

        k_roof = model_pack["direct_roof_model"].predict(X_roof_base)
        k_wall = model_pack["direct_wall_model"].predict(X_wall_base)

        new_cols[f"K_dir_roof_{bin_key}"] = safe_clip(k_roof, 0.0, 1.2)
        new_cols[f"K_dir_wall_{bin_key}"] = safe_clip(k_wall, 0.0, 1.2)

    gc.collect()

    coeff_extra = pd.DataFrame(new_cols, index=result.index)
    coeff_df = pd.concat([result, coeff_extra], axis=1)
    coeff_df = coeff_df.fillna(0.0)

    del result, coeff_extra, X_roof_base, X_wall_base, new_cols
    gc.collect()

    out_path = os.path.join(OUTPUT_DIR, f"{REGION_NAME}_grid_coefficients.csv")
    coeff_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    log_step(f"Shading coefficients saved: {out_path}")

    return coeff_df, bin_keys


# =========================================================
# 4. EPW reading, solar bin、 irradiance and detailed pvlib generation
# =========================================================
def read_epw_with_pvlib(epw_path):
    try:
        import pvlib
    except ImportError:
        raise ImportError("Missing pvlib，Please install:pip install pvlib")

    data, meta = pvlib.iotools.read_epw(epw_path)

    lat = float(meta["latitude"])
    lon = float(meta["longitude"])
    alt = float(meta.get("altitude", 0.0))

    required = ["dni", "dhi", "ghi", "temp_air", "wind_speed"]
    for c in required:
        if c not in data.columns:
            raise ValueError(f"EPW Missing columns after loading: {c}")

    data = data.copy()

    # Irradiance must not be negative
    data["dni"] = data["dni"].clip(lower=0)
    data["dhi"] = data["dhi"].clip(lower=0)
    data["ghi"] = data["ghi"].clip(lower=0)

    # Clean invalid temperature and wind-speed values
    data["temp_air"] = pd.to_numeric(data["temp_air"], errors="coerce").fillna(20.0)
    data["wind_speed"] = pd.to_numeric(data["wind_speed"], errors="coerce").fillna(1.0)
    data["wind_speed"] = data["wind_speed"].clip(lower=0)

    log_step("pvlib Calculate solar position...")

    solpos = pvlib.solarposition.get_solarposition(
        time=data.index,
        latitude=lat,
        longitude=lon,
        altitude=alt
    )

    data["solar_altitude"] = solpos["apparent_elevation"].values
    data["solar_azimuth"] = solpos["azimuth"].values

    return data, meta


def make_bin_key_from_alt_az(alt, az):
    if not np.isfinite(alt) or alt <= 0:
        return None

    if not np.isfinite(az):
        return None

    alt_bins = [(0, 15), (15, 30), (30, 45), (45, 60), (60, 75), (75, 90)]
    az_bins = [(i, i + 30) for i in range(0, 360, 30)]

    alt_pair = None
    for lo, hi in alt_bins:
        if alt >= lo and alt < hi:
            alt_pair = (lo, hi)
            break

    if alt >= 90:
        alt_pair = (75, 90)

    if alt_pair is None:
        return None

    az = az % 360
    az_pair = None
    for lo, hi in az_bins:
        if az >= lo and az < hi:
            az_pair = (lo, hi)
            break

    if az_pair is None:
        az_pair = (330, 360)

    return f"ALT{alt_pair[0]:02d}_{alt_pair[1]:02d}_AZ{az_pair[0]:03d}_{az_pair[1]:03d}"


def assign_hourly_bins_vectorized(weather_df):
    """
     Vectorized solar  bin  assignment. 
     Night-time  alt <= 0  hours return  None。
    """
    alt = weather_df["solar_altitude"].values.astype(float)
    az = weather_df["solar_azimuth"].values.astype(float) % 360.0

    alt_bounds = np.array([0, 15, 30, 45, 60, 75, 90], dtype=float)
    az_bounds = np.array(list(range(0, 361, 30)), dtype=float)

    alt_idx = np.digitize(alt, alt_bounds, right=False) - 1
    alt_idx = np.clip(alt_idx, 0, len(alt_bounds) - 2)

    az_idx = np.digitize(az, az_bounds, right=False) - 1
    az_idx = np.clip(az_idx, 0, len(az_bounds) - 2)

    label_matrix = np.empty((len(alt_bounds) - 1, len(az_bounds) - 1), dtype=object)
    for ai in range(len(alt_bounds) - 1):
        for zi in range(len(az_bounds) - 1):
            label_matrix[ai, zi] = (
                f"ALT{int(alt_bounds[ai]):02d}_{int(alt_bounds[ai + 1]):02d}_"
                f"AZ{int(az_bounds[zi]):03d}_{int(az_bounds[zi + 1]):03d}"
            )

    keys = label_matrix[alt_idx, az_idx].astype(object)
    keys[~np.isfinite(alt) | (alt <= 0)] = None

    return keys


def get_sapm_temperature_params(surface_type):
    """
     Choose according to roof / or facade  SAPM  temperature-model parameters. 

    roof:
        close mount glass/glass
         Represents close-mounted roofs or limited rear ventilation 

    wall:
        insulated back glass/polymer
         Represents  BIPV  limited rear ventilation on facades 
    """
    if surface_type == "roof":
        return {
            "a": SAPM_ROOF_A,
            "b": SAPM_ROOF_B,
            "deltaT": SAPM_ROOF_DELTA_T
        }

    if surface_type == "wall":
        return {
            "a": SAPM_WALL_A,
            "b": SAPM_WALL_B,
            "deltaT": SAPM_WALL_DELTA_T
        }

    raise ValueError(f"Unknown surface_type: {surface_type}")


def pvlib_module_power_density(poa, temp_air, wind_speed, surface_type):
    """
     Use  pvlib +  module electrical parameters to calculate unit-area generation power density. 

     Important correction: 
        pvlib.pvsystem.singlediode  does not reliably support two-dimensional inputs. 
         Therefore, first flatten  (n_grid, n_hour)  to one dimension, 
         then reshape the calculated values  reshape  to the original shape. 

     input :
        poa:
             equivalent  POA  irradiance, W/m2
            shape = (n_grid, n_hour)

        temp_air:
             ambient temperature, °C
            shape = (n_hour,)

        wind_speed:
             wind speed, m/s
            shape = (n_hour,)

        surface_type:
            "roof"  or  "wall"

     output :
        power_density:
             system-derated unit-area power density, W/m2
            shape = (n_grid, n_hour)
    """
    try:
        import pvlib
    except ImportError:
        raise ImportError("Missing pvlib，Please install:pip install pvlib")

    if not np.isfinite(PV_MODULE_AREA_M2) or PV_MODULE_AREA_M2 <= 0:
        raise ValueError("PV_MODULE_AREA_M2 must be finite and positive.")
    poa = np.asarray(poa, dtype=np.float64)
    original_shape = poa.shape

    if poa.ndim != 2:
        raise ValueError(f"poa must be a two-dimensional matrix; current shape={poa.shape}")

    n_grid, n_hour = original_shape

    temp_air = np.asarray(temp_air, dtype=np.float64).reshape(-1)
    wind_speed = np.asarray(wind_speed, dtype=np.float64).reshape(-1)

    if len(temp_air) != n_hour:
        raise ValueError(
            f"temp_air length must equal poa the number of hours.temp_air={len(temp_air)}, n_hour={n_hour}"
        )

    if len(wind_speed) != n_hour:
        raise ValueError(
            f"wind_speed length must equal poa the number of hours.wind_speed={len(wind_speed)}, n_hour={n_hour}"
        )

    # Clean invalid values
    poa = np.nan_to_num(poa, nan=0.0, posinf=0.0, neginf=0.0)
    poa[poa < 0] = 0.0

    temp_air = np.nan_to_num(temp_air, nan=20.0, posinf=20.0, neginf=20.0)

    wind_speed = np.nan_to_num(wind_speed, nan=1.0, posinf=1.0, neginf=1.0)
    wind_speed[wind_speed < 0] = 0.0

    # If all values are 0， return directly
    if np.nanmax(poa) <= 0:
        return np.zeros_like(poa, dtype=np.float32)

    temp_params = get_sapm_temperature_params(surface_type)

    # =====================================================
    # Key correction: flatten two-dimensional matrices to one dimension
    # =====================================================
    poa_flat = poa.reshape(-1)

    temp_air_2d = np.broadcast_to(temp_air[None, :], original_shape)
    wind_speed_2d = np.broadcast_to(wind_speed[None, :], original_shape)

    temp_air_flat = temp_air_2d.reshape(-1)
    wind_speed_flat = wind_speed_2d.reshape(-1)

    power_flat = np.zeros_like(poa_flat, dtype=np.float64)

    valid_mask = poa_flat > 0.0
    valid_idx = np.where(valid_mask)[0]

    if len(valid_idx) == 0:
        return np.zeros(original_shape, dtype=np.float32)

    # Calculate in batches to avoid excessively large singlediode arrays
    chunk_size = 200000

    for i0 in range(0, len(valid_idx), chunk_size):
        i1 = min(i0 + chunk_size, len(valid_idx))
        idx = valid_idx[i0:i1]

        poa_i = poa_flat[idx]
        temp_i = temp_air_flat[idx]
        wind_i = wind_speed_flat[idx]

        # =====================================================
        # 1) SAPM Cell temperature model
        # Explicitly use poa、temp_air、wind_speed
        # =====================================================
        cell_temp_i = pvlib.temperature.sapm_cell(
            poa_global=poa_i,
            temp_air=temp_i,
            wind_speed=wind_i,
            a=temp_params["a"],
            b=temp_params["b"],
            deltaT=temp_params["deltaT"],
            irrad_ref=PV_IRRAD_REF
        )

        cell_temp_i = np.asarray(cell_temp_i, dtype=np.float64)
        cell_temp_i = np.nan_to_num(cell_temp_i, nan=25.0, posinf=25.0, neginf=25.0)

        # =====================================================
        # 2) PVsyst five-parameter single-diode model
        # =====================================================
        (
            photocurrent,
            saturation_current,
            resistance_series,
            resistance_shunt,
            nNsVth
        ) = pvlib.pvsystem.calcparams_pvsyst(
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
            temp_ref=PV_TEMP_REF
        )

        # =====================================================
        # 3) singlediode Solve the maximum power point
        # Note: all inputs here are one-dimensional arrays, avoiding pandas DataFrame shape errors
        # =====================================================
        sd = pvlib.pvsystem.singlediode(
            photocurrent=photocurrent,
            saturation_current=saturation_current,
            resistance_series=resistance_series,
            resistance_shunt=resistance_shunt,
            nNsVth=nNsVth,
            method="lambertw"
        )

        # pvlib Different versions may return dict or DataFrame， both types are supported here
        if isinstance(sd, pd.DataFrame):
            p_mp_i = sd["p_mp"].values
        elif isinstance(sd, dict):
            p_mp_i = np.asarray(sd["p_mp"], dtype=np.float64)
        else:
            try:
                p_mp_i = np.asarray(sd["p_mp"], dtype=np.float64)
            except Exception:
                raise TypeError(f"Unrecognized singlediode return type: {type(sd)}")

        p_mp_i = np.nan_to_num(p_mp_i, nan=0.0, posinf=0.0, neginf=0.0)
        p_mp_i[p_mp_i < 0] = 0.0

        power_flat[idx] = p_mp_i

    # =====================================================
    # 4) single-module power W -> unit-area power density W/m2
    # =====================================================
    power_flat = power_flat / float(PV_MODULE_AREA_M2)

    # =====================================================
    # 5) System derating
    # =====================================================
    power_flat = power_flat * float(PERFORMANCE_RATIO)
    power_flat = np.maximum(power_flat, 0.0)

    # =====================================================
    # 6) reshape Restore the original matrix shape
    # =====================================================
    power_density = power_flat.reshape(original_shape)

    return power_density.astype(np.float32)


def compute_irradiance_and_energy(coeff_df, bin_keys, epw_path):
    print("\n" + "=" * 90)
    print("read EPW，and use pvlib the module electrical model to calculate hourly generation")
    print("=" * 90)

    weather, epw_meta = read_epw_with_pvlib(epw_path)
    hourly_bins = assign_hourly_bins_vectorized(weather)

    dni = weather["dni"].values.astype(np.float32)
    dhi = weather["dhi"].values.astype(np.float32)
    temp_air = weather["temp_air"].values.astype(np.float32)
    wind_speed = weather["wind_speed"].values.astype(np.float32)

    n_hour = len(weather)
    print(f"EPW hour_count: {n_hour}")
    print(f"EPW latitude/longitude: {epw_meta['latitude']}, {epw_meta['longitude']}")
    print("Generation calculation method: SAPM temperature + PVsyst single-diode parameters + singlediode + PERFORMANCE_RATIO")
    print("No longer use PV_EFFICIENCY × 1000 as installed capacity per unit area")
    print("No longer use NOCT simplified temperature model")
    print(f"PV module area for density normalization: {PV_MODULE_AREA_M2:.4f} m2")
    print(f"Performance Ratio: {PERFORMANCE_RATIO}")
    print(f"Roof SAPM params: a={SAPM_ROOF_A}, b={SAPM_ROOF_B}, deltaT={SAPM_ROOF_DELTA_T}")
    print(f"Wall SAPM params: a={SAPM_WALL_A}, b={SAPM_WALL_B}, deltaT={SAPM_WALL_DELTA_T}")

    month_array = np.array(weather.index.month)

    grid_results = []
    monthly_rows = []

    n_grid = len(coeff_df)
    print(f"Grid count: {n_grid}")

    all_bin_keys = list(bin_keys)
    batch_starts = list(range(0, n_grid, BATCH_SIZE))

    for start in pbar(batch_starts, desc="For eachbatchcalculate irradiance and detailedpvlibgeneration", total=len(batch_starts)):
        end = min(start + BATCH_SIZE, n_grid)
        batch = coeff_df.iloc[start:end].copy()
        bsz = len(batch)

        log_step(f"Process grids batch: {start} - {end} / {n_grid}")

        roof_poa = np.zeros((bsz, n_hour), dtype=np.float32)
        wall_poa = np.zeros((bsz, n_hour), dtype=np.float32)

        k_nd_roof = batch["K_nondir_roof"].values.astype(np.float32)
        k_nd_wall = batch["K_nondir_wall"].values.astype(np.float32)

        # Non-direct component: DHI × K_nondir
        roof_poa += k_nd_roof[:, None] * dhi[None, :]
        wall_poa += k_nd_wall[:, None] * dhi[None, :]

        # Direct component: DNI × K_dir_bin
        for bin_key in pbar(
            all_bin_keys,
            desc=f"Populate directbin {start}-{end}",
            total=len(all_bin_keys),
            leave=False
        ):
            hour_mask = hourly_bins == bin_key
            if not np.any(hour_mask):
                continue

            roof_col = f"K_dir_roof_{bin_key}"
            wall_col = f"K_dir_wall_{bin_key}"

            if roof_col in batch.columns:
                k_roof = batch[roof_col].values.astype(np.float32)
                roof_poa[:, hour_mask] += k_roof[:, None] * dni[None, hour_mask]

            if wall_col in batch.columns:
                k_wall = batch[wall_col].values.astype(np.float32)
                wall_poa[:, hour_mask] += k_wall[:, None] * dni[None, hour_mask]

        roof_poa = np.maximum(roof_poa, np.float32(0.0))
        wall_poa = np.maximum(wall_poa, np.float32(0.0))

        # annual irradiance, kWh/m2
        roof_irr_kwh_m2 = roof_poa.sum(axis=1) / 1000.0
        wall_irr_kwh_m2 = wall_poa.sum(axis=1) / 1000.0

        # =====================================================
        # Use the detailed pvlib module electrical model to calculate unit-area power density, W/m2
        # wind speed and temperature enter SAPM cell temperature
        # =====================================================
        roof_power_density = pvlib_module_power_density(
            roof_poa,
            temp_air,
            wind_speed,
            surface_type="roof"
        )

        wall_power_density = pvlib_module_power_density(
            wall_poa,
            temp_air,
            wind_speed,
            surface_type="wall"
        )

        # annual unit-area generation, kWh/m2
        roof_yield_kwh_m2 = roof_power_density.sum(axis=1) / 1000.0
        wall_yield_kwh_m2 = wall_power_density.sum(axis=1) / 1000.0

        roof_area = batch["roof_area_direct_calculation"].values.astype(np.float32)
        wall_area = batch["facade_area_direct_calculation"].values.astype(np.float32)

        # total grid generation, kWh
        roof_energy_kwh = roof_yield_kwh_m2 * roof_area
        wall_energy_kwh = wall_yield_kwh_m2 * wall_area

        if "grid_lon" in batch.columns:
            grid_lon = batch["grid_lon"].values
        else:
            grid_lon = np.full(bsz, np.nan)

        if "grid_lat" in batch.columns:
            grid_lat = batch["grid_lat"].values
        else:
            grid_lat = np.full(bsz, np.nan)

        batch_result = pd.DataFrame({
            "gridID": batch["gridID"].values,
            "grid_lon": grid_lon,
            "grid_lat": grid_lat,

            "roof_area_direct_calculation": roof_area,
            "facade_area_direct_calculation": wall_area,

            "K_nondir_roof": k_nd_roof,
            "K_nondir_wall": k_nd_wall,

            "annual roof irradiance_kwh_m2": roof_irr_kwh_m2,
            "annual facade irradiance_kwh_m2": wall_irr_kwh_m2,

            "annual roof generation per unit area_kwh_m2": roof_yield_kwh_m2,
            "annual facade generation per unit area_kwh_m2": wall_yield_kwh_m2,

            "annual roof generation_kwh": roof_energy_kwh,
            "annual facade generation_kwh": wall_energy_kwh,
            "total annual generation_kwh": roof_energy_kwh + wall_energy_kwh,
        })

        grid_results.append(batch_result)

        # Monthly roof / and facade values are aggregated separately
        for m in range(1, 12 + 1):
            mask = month_array == m
            if not np.any(mask):
                continue

            roof_m_yield = roof_power_density[:, mask].sum(axis=1) / 1000.0
            wall_m_yield = wall_power_density[:, mask].sum(axis=1) / 1000.0

            roof_m_energy = roof_m_yield * roof_area
            wall_m_energy = wall_m_yield * wall_area

            monthly_rows.append({
                "month": m,
                "roof_energy_kwh": float(np.sum(roof_m_energy)),
                "wall_energy_kwh": float(np.sum(wall_m_energy)),
                "total_energy_kwh": float(np.sum(roof_m_energy + wall_m_energy)),
            })

        if SAVE_HOURLY_GRID_IRRADIANCE:
            hourly_dir = os.path.join(OUTPUT_DIR, "hourly_irradiance_batches")
            ensure_dir(hourly_dir)
            np.save(os.path.join(hourly_dir, f"roof_poa_batch_{start}_{end}.npy"), roof_poa)
            np.save(os.path.join(hourly_dir, f"wall_poa_batch_{start}_{end}.npy"), wall_poa)

        del batch, batch_result
        del roof_poa, wall_poa, roof_power_density, wall_power_density
        gc.collect()

    if len(grid_results) == 0:
        raise ValueError("No grid generation results were generated.")

    grid_energy_df = pd.concat(grid_results, ignore_index=True)
    grid_energy_path = os.path.join(OUTPUT_DIR, f"{REGION_NAME}_grid_energy.csv")
    grid_energy_df.to_csv(grid_energy_path, index=False, encoding="utf-8-sig")
    log_step(f"Grid generation results saved: {grid_energy_path}")

    monthly_df = pd.DataFrame(monthly_rows)
    monthly_df = monthly_df.groupby("month", as_index=False)[
        ["roof_energy_kwh", "wall_energy_kwh", "total_energy_kwh"]
    ].sum()

    monthly_path = os.path.join(OUTPUT_DIR, f"{REGION_NAME}_monthly_energy.csv")
    monthly_df.to_csv(monthly_path, index=False, encoding="utf-8-sig")
    print("Monthly generation results saved:", monthly_path)

    total_roof_area = float(grid_energy_df["roof_area_direct_calculation"].sum())
    total_wall_area = float(grid_energy_df["facade_area_direct_calculation"].sum())

    roof_energy_kwh_total = float(grid_energy_df["annual roof generation_kwh"].sum())
    wall_energy_kwh_total = float(grid_energy_df["annual facade generation_kwh"].sum())
    total_energy_kwh = roof_energy_kwh_total + wall_energy_kwh_total

    summary = {
        "region_name": REGION_NAME,
        "geojson_path": GEOJSON_PATH,
        "epw_path": EPW_PATH,
        "grid_size": GRID_SIZE,
        "n_grids": int(len(grid_energy_df)),

        "total_roof_area_m2": total_roof_area,
        "total_wall_area_m2": total_wall_area,

        "roof_energy_kwh": roof_energy_kwh_total,
        "wall_energy_kwh": wall_energy_kwh_total,
        "total_energy_kwh": total_energy_kwh,

        "roof_energy_mwh": roof_energy_kwh_total / 1e3,
        "wall_energy_mwh": wall_energy_kwh_total / 1e3,
        "total_energy_mwh": total_energy_kwh / 1e3,

        "roof_energy_gwh": roof_energy_kwh_total / 1e6,
        "wall_energy_gwh": wall_energy_kwh_total / 1e6,
        "total_energy_gwh": total_energy_kwh / 1e6,

        "mean_roof_irradiance_kwh_m2": float(grid_energy_df["annual roof irradiance_kwh_m2"].mean()),
        "mean_wall_irradiance_kwh_m2": float(grid_energy_df["annual facade irradiance_kwh_m2"].mean()),

        "mean_roof_yield_kwh_m2": float(grid_energy_df["annual roof generation per unit area_kwh_m2"].mean()),
        "mean_wall_yield_kwh_m2": float(grid_energy_df["annual facade generation per unit area_kwh_m2"].mean()),

        "pv_model": "pvlib.temperature.sapm_cell + pvlib.pvsystem.calcparams_pvsyst + pvlib.pvsystem.singlediode + performance_ratio",
        "temperature_model": "SAPM cell temperature",
        "dc_model": "PVsyst single-diode parameters + singlediode",
        "performance_ratio": PERFORMANCE_RATIO,

        "module_geometry": {
            "module_length_m": PV_MODULE_LENGTH_M,
            "module_width_m": PV_MODULE_WIDTH_M,
            "module_area_m2": PV_MODULE_AREA_M2
        },

        "pv_module_parameters": {
            "gamma_ref": PV_GAMMA_REF,
            "mu_gamma_1_per_C": PV_MU_GAMMA,
            "I_L_ref_A": PV_IL_REF,
            "I_o_ref_A": PV_IO_REF,
            "R_sh_ref_ohm": PV_RSH_REF,
            "R_sh_0_ohm": PV_RSH_0,
            "R_s_ohm": PV_RS,
            "cells_in_series": PV_CELLS_IN_SERIES,
            "alpha_sc_A_per_C": PV_ALPHA_SC,
            "EgRef_eV": PV_EG_REF,
            "R_sh_exp": PV_RSH_EXP,
            "irrad_ref_W_m2": PV_IRRAD_REF,
            "temp_ref_C": PV_TEMP_REF
        },

        "sapm_temperature_parameters": {
            "roof": {
                "a": SAPM_ROOF_A,
                "b": SAPM_ROOF_B,
                "deltaT": SAPM_ROOF_DELTA_T
            },
            "wall": {
                "a": SAPM_WALL_A,
                "b": SAPM_WALL_B,
                "deltaT": SAPM_WALL_DELTA_T
            }
        },

        "use_mean_for_roof_nondirect": USE_MEAN_FOR_ROOF_NONDIRECT,
        "batch_size": BATCH_SIZE
    }

    summary_path = os.path.join(OUTPUT_DIR, f"{REGION_NAME}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    summary_csv_path = os.path.join(OUTPUT_DIR, f"{REGION_NAME}_summary.csv")
    pd.DataFrame([summary]).to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

    print("Overall summary saved:", summary_path)
    print("Overall summary CSV Saved:", summary_csv_path)

    print("\n" + "=" * 90)
    print("Prediction completed")
    print("=" * 90)
    print(f"total roof area: {summary['total_roof_area_m2']:.2f} m2")
    print(f"total facade area: {summary['total_wall_area_m2']:.2f} m2")
    print("-" * 90)
    print(f"total roof generation: {summary['roof_energy_kwh']:.2f} kWh = {summary['roof_energy_gwh']:.6f} GWh")
    print(f"total facade generation: {summary['wall_energy_kwh']:.2f} kWh = {summary['wall_energy_gwh']:.6f} GWh")
    print(f"total generation:     {summary['total_energy_kwh']:.2f} kWh = {summary['total_energy_gwh']:.6f} GWh")
    print("=" * 90)

    return grid_energy_df, monthly_df, summary


# =========================================================
# 5. Main program
# =========================================================
if __name__ == "__main__":
    print("=" * 90)
    print("New region BIPV potential prediction")
    print("=" * 90)

    if not os.path.exists(GEOJSON_PATH):
        raise FileNotFoundError(f"Cannot find GeoJSON: {GEOJSON_PATH}")

    if not os.path.exists(EPW_PATH):
        raise FileNotFoundError(f"Cannot find EPW: {EPW_PATH}")

    if not os.path.exists(MODEL_PACK_PATH):
        raise FileNotFoundError(f"Model pack not found: {MODEL_PACK_PATH}")

    log_step("Load model pack...")
    model_pack = joblib.load(MODEL_PACK_PATH)

    grid_features = build_grid_features(GEOJSON_PATH, GRID_SIZE)
    coeff_df, bin_keys = predict_coefficients(grid_features, model_pack)
    compute_irradiance_and_energy(coeff_df, bin_keys, EPW_PATH)
