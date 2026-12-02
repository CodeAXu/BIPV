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

GEOJSON_ROOT = work_path("geojson")
EPW_ROOT = work_path("epw")
MODEL_PACK_PATH = work_path("RF_Results/shading_model_pack.joblib")

# Output root (each city's grid coefficients CSV are saved here)
OUTPUT_DIR = work_path("Predict_Results_Batch")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Path to the processing-status summary for all cities
ALL_CITIES_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "all_cities_summary.csv")

GRID_SIZE = 1000
MIN_HEIGHT_M = 2.0
MIN_FOOTPRINT_AREA_M2 = 10.0
DROP_MISSING_HEIGHT = True
DEFAULT_HEIGHT_M = 10.0
NEIGHBOR_RADIUS = 100.0
USE_MEAN_FOR_ROOF_NONDIRECT = False
MAX_GRID_CELLS_WARNING = 200000


# =========================================================
# 1. Discover cities and normalize names
# =========================================================

REGION_FOLDERS = [
    "Additional_cities",
    "USA",
    "Europe",
    "Africa",
    "Asia",
    "South_America",
]


def normalize_city_name(raw_name: str) -> str:
    name = raw_name.strip("_")
    name = re.sub(r"_\d+_?$", "", name)
    return name


def get_base_name(raw_name: str) -> str:
    return normalize_city_name(raw_name)


def get_city_merge_key(raw_name: str) -> str:
    return normalize_city_name(raw_name).casefold()


CITY_TYPO_CORRECTIONS = {
    "Africa": {
        "alexendria": "alexandria",
    },
    "USA": {
        "washintop_dc2": "washington_dc",
        "washintop_dc": "washington_dc",
    },
}


def _merge_parent(parent: dict, target: str, source: str):
    if target not in parent or source not in parent:
        return

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    target_root = find(target)
    source_root = find(source)
    if target_root != source_root:
        parent[source_root] = target_root


def build_city_merge_map(raw_names: list[str], continent: str) -> dict[str, str]:
    keys = {get_city_merge_key(name) for name in raw_names}
    parent = {key: key for key in keys}

    for key in list(keys):
        base = re.sub(r"\d+$", "", key).strip("_")
        if base != key:
            _merge_parent(parent, base, key)

    for key in list(keys):
        base = re.sub(r"_[a-z]$", "", key).strip("_")
        if base != key:
            _merge_parent(parent, base, key)

    for wrong, right in CITY_TYPO_CORRECTIONS.get(continent, {}).items():
        _merge_parent(parent, right, wrong)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    return {key: find(key) for key in keys}


def choose_group_base_name(parts: list[dict]) -> str:
    candidates = []
    for part in parts:
        raw_name = part["raw_name"]
        epw_base = get_base_name(raw_name)
        merge_key = get_city_merge_key(raw_name)
        penalty = 0
        if re.search(r"_\d+_?$", raw_name):
            penalty += 10
        if re.search(r"\d+$", raw_name):
            penalty += 10
        if re.search(r"_[A-Za-z]_?$", raw_name):
            penalty += 10
        if epw_base.casefold() != merge_key:
            penalty += 5
        candidates.append((penalty, len(epw_base), epw_base))

    candidates.sort()
    return candidates[0][2]


def find_epw(epw_root: str, continent: str, base_name: str, raw_name: str) -> str | None:
    epw_continent_dir = os.path.join(epw_root, continent)

    for candidate_name in [base_name, raw_name]:
        for ext in [".epw", ".EPW"]:
            p = os.path.join(epw_continent_dir, candidate_name + ext)
            if os.path.isfile(p):
                return p

    if os.path.isdir(epw_continent_dir):
        wanted = {base_name.casefold() + ".epw", raw_name.casefold() + ".epw"}
        for fn in os.listdir(epw_continent_dir):
            if fn.casefold() in wanted:
                return os.path.join(epw_continent_dir, fn)

    return None


def discover_cities(geojson_root: str, epw_root: str):
    city_groups = {}
    skipped = []

    for continent in REGION_FOLDERS:
        continent_dir = os.path.join(geojson_root, continent)
        if not os.path.isdir(continent_dir):
            skipped.append(f"[skip] Continent directory does not exist: {continent_dir}")
            continue

        continent_entries = []
        for entry in sorted(os.listdir(continent_dir)):
            city_dir = os.path.join(continent_dir, entry)
            if not os.path.isdir(city_dir):
                continue

            geojson_candidates = [
                f for f in os.listdir(city_dir)
                if f.lower().endswith(".geojson")
            ]

            if len(geojson_candidates) == 0:
                skipped.append(f"[skip] No geojson: {city_dir}")
                continue

            if len(geojson_candidates) > 1:
                skipped.append(
                    f"[Warning] {city_dir} Multiple files under geojson，use the first: {geojson_candidates[0]}"
                )

            geojson_path = os.path.join(city_dir, geojson_candidates[0])
            continent_entries.append({
                "raw_name": entry,
                "geojson_path": geojson_path,
            })

        merge_map = build_city_merge_map(
            [item["raw_name"] for item in continent_entries],
            continent,
        )

        pending_groups = {}
        for item in continent_entries:
            raw_name = item["raw_name"]
            merge_key = merge_map[get_city_merge_key(raw_name)]
            group_key = (continent, merge_key)

            if group_key not in pending_groups:
                pending_groups[group_key] = []
            pending_groups[group_key].append({
                "raw_name": raw_name,
                "geojson_path": item["geojson_path"],
            })

        for group_key, parts in pending_groups.items():
            base_name = choose_group_base_name(parts)
            raw_name = parts[0]["raw_name"]

            epw_path = find_epw(epw_root, continent, base_name, raw_name)

            if epw_path is None:
                skipped.append(
                    f"[Warning] {continent}/{base_name}: Not found EPW"
                    f"（Tried {base_name}.epw and {raw_name}.epw）"
                )

            city_groups[group_key] = {
                "base_name": base_name,
                "continent": continent,
                "parts": parts,
                "epw_path": epw_path,
            }

    return city_groups, skipped


# =========================================================
# 2. Basic utility functions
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
    return tqdm(iterable, desc=desc, total=total, ncols=110,
                mininterval=0.5, smoothing=0.1, leave=leave)


def infer_utm_epsg_from_lonlat(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return (32600 + zone) if lat >= 0 else (32700 + zone)


def parse_bin_key(bin_key):
    m = re.match(r"ALT(\d+)_(\d+)_AZ(\d+)_(\d+)", str(bin_key))
    if m is None:
        raise ValueError(f"Cannot parse solar bin: {bin_key}")
    alt_lo, alt_hi = int(m.group(1)), int(m.group(2))
    az_lo, az_hi = int(m.group(3)), int(m.group(4))
    alt_mid = (alt_lo + alt_hi) / 2.0
    az_mid = (az_lo + az_hi) / 2.0
    if az_mid >= 360:
        az_mid -= 360
    return alt_lo, alt_hi, az_lo, az_hi, alt_mid, az_mid


def get_height_from_row(row):
    candidates = ["height", "Height", "HEIGHT", "building:height",
                  "building_height", "elevation", "Elev"]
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
    return np.nan if DROP_MISSING_HEIGHT else DEFAULT_HEIGHT_M


def compactness(area, perimeter):
    if perimeter <= 0:
        return np.nan
    return 4.0 * np.pi * area / (perimeter ** 2 + 1e-9)


def get_main_orientation_deg(geom):
    try:
        mrr = geom.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) < 4:
            return 0.0
        edges = []
        for i in range(4):
            p1, p2 = coords[i], coords[i + 1]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = math.hypot(dx, dy)
            angle = math.degrees(math.atan2(dy, dx)) % 180
            edges.append((length, angle))
        edges = sorted(edges, key=lambda x: x[0], reverse=True)
        return float(edges[0][1] % 180)
    except Exception:
        return 0.0


def exterior_perimeter(geom):
    if geom is None or geom.is_empty:
        return 0.0
    if geom.geom_type == "Polygon":
        return float(geom.exterior.length)
    if geom.geom_type == "MultiPolygon":
        return sum(float(p.exterior.length) for p in geom.geoms if p and not p.is_empty)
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


def safe_clip(arr, lo, hi):
    arr = np.asarray(arr, dtype=float)
    arr[~np.isfinite(arr)] = 0
    arr[arr < lo] = lo
    arr[arr > hi] = hi
    return arr


def set_col_if_present(df, col, value):
    if col in df.columns:
        df.loc[:, col] = value


# =========================================================
# 3. GeoJSON → building → grid features
# =========================================================
def read_and_prepare_buildings(geojson_path, city_name):
    gdf = gpd.read_file(geojson_path)
    if gdf.empty:
        raise ValueError(f"{city_name}: GeoJSON is empty.")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    gdf["geometry"] = gdf.geometry.buffer(0)
    gdf = gdf[~gdf.geometry.is_empty].copy()
    if gdf.empty:
        raise ValueError(f"{city_name}: No valid building geometries remain after repair.")

    centroid_ll = gdf.to_crs("EPSG:4326").geometry.unary_union.centroid
    lon, lat = centroid_ll.x, centroid_ll.y
    epsg = infer_utm_epsg_from_lonlat(lon, lat)
    crs_proj = f"EPSG:{epsg}"

    gdf = gdf.to_crs(crs_proj)
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)

    heights = [get_height_from_row(row) for _, row in gdf.iterrows()]
    gdf["height"] = heights
    gdf = gdf[np.isfinite(gdf["height"])].copy()
    gdf = gdf[gdf["height"] >= MIN_HEIGHT_M].copy()
    if gdf.empty:
        raise ValueError(f"{city_name}: No valid buildings remain after height filtering.")

    gdf["footprint_area"] = gdf.geometry.area
    gdf["perimeter"] = gdf.geometry.length
    gdf["exterior_perimeter"] = [exterior_perimeter(g) for g in gdf.geometry]
    gdf = gdf[gdf["footprint_area"] >= MIN_FOOTPRINT_AREA_M2].copy()
    if gdf.empty:
        raise ValueError(f"{city_name}: No valid buildings remain after area filtering.")

    gdf["compactness"] = [compactness(a, p)
                          for a, p in zip(gdf["footprint_area"], gdf["perimeter"])]
    gdf["orientation"] = [get_main_orientation_deg(g) for g in gdf.geometry]
    gdf["building_id"] = [f"Bldg_{i:08d}" for i in range(len(gdf))]
    gdf["wall_area_total"] = gdf["exterior_perimeter"] * gdf["height"]
    gdf = gdf.reset_index(drop=True)

    return gdf, crs_proj, lon, lat


def compute_neighbor_counts(buildings_gdf, radius):
    from scipy.spatial import cKDTree
    centroids = buildings_gdf.geometry.centroid
    coords = np.column_stack([centroids.x.values, centroids.y.values]).astype(float)
    valid = np.isfinite(coords).all(axis=1)
    counts = np.zeros(len(buildings_gdf), dtype=int)
    if valid.sum() > 0:
        tree = cKDTree(coords[valid])
        try:
            local_counts = tree.query_ball_point(coords[valid], r=radius,
                                                 return_length=True)
        except TypeError:
            local_counts = np.array(
                [len(x) for x in tree.query_ball_point(coords[valid], r=radius)]
            )
        local_counts = np.asarray(local_counts, dtype=int) - 1
        local_counts[local_counts < 0] = 0
        counts[np.where(valid)[0]] = local_counts
    buildings_gdf = buildings_gdf.copy()
    buildings_gdf["neighbor_count"] = counts
    return buildings_gdf


def make_grid(buildings_gdf, grid_size):
    bounds = buildings_gdf.geometry.bounds
    cell_keys = set()
    for minx, miny, maxx, maxy in bounds[["minx", "miny", "maxx", "maxy"]].itertuples(
        index=False, name=None
    ):
        if not np.isfinite([minx, miny, maxx, maxy]).all():
            continue
        ix0, ix1 = math.floor(minx / grid_size), math.floor((maxx - 1e-9) / grid_size)
        iy0, iy1 = math.floor(miny / grid_size), math.floor((maxy - 1e-9) / grid_size)
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                cell_keys.add((ix, iy))

    if len(cell_keys) == 0:
        raise ValueError("No valid grids were generated.")
    if len(cell_keys) > MAX_GRID_CELLS_WARNING:
        log_step(f"Warning: excessive candidate grid count:{len(cell_keys)}")

    rows = []
    for idx, (ix, iy) in enumerate(sorted(cell_keys)):
        x0, y0 = ix * grid_size, iy * grid_size
        rows.append({
            "gridID": f"Grid_{idx:08d}",
            "grid_ix": ix,
            "grid_iy": iy,
            "grid_scale": grid_size,
            "geometry": box(x0, y0, x0 + grid_size, y0 + grid_size)
        })

    grid_gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=buildings_gdf.crs)
    joined = gpd.sjoin(
        grid_gdf[["gridID", "grid_ix", "grid_iy", "grid_scale", "geometry"]],
        buildings_gdf[["building_id", "geometry"]],
        how="inner", predicate="intersects"
    )
    keep_ids = joined["gridID"].unique()
    grid_gdf = grid_gdf[grid_gdf["gridID"].isin(keep_ids)].reset_index(drop=True)
    return grid_gdf


def build_intersection_table_vectorized(candidates, grid):
    grid_geom_dict = grid.geometry.to_dict()
    candidates = candidates.copy()
    candidates["grid_geom"] = candidates["index_right"].map(grid_geom_dict)

    try:
        from shapely import intersection as shapely_intersection
        from shapely import area as shapely_area

        left_geoms = np.asarray(candidates.geometry.values, dtype=object)
        right_geoms = np.asarray(candidates["grid_geom"].values, dtype=object)
        clipped_geoms = shapely_intersection(left_geoms, right_geoms)
        areas = np.nan_to_num(shapely_area(clipped_geoms).astype(float), 0.0)
        candidates["inter_area"] = areas
        candidates = candidates[candidates["inter_area"] > 1e-6].reset_index(drop=True)

        numeric_cols = ["height", "footprint_area", "perimeter", "exterior_perimeter",
                        "wall_area_total", "compactness", "orientation", "inter_area"]
        for c in numeric_cols:
            candidates[c] = pd.to_numeric(candidates[c], errors="coerce")

        footprint = candidates["footprint_area"].replace(0, np.nan)
        candidates["wall_area_part"] = (
            candidates["wall_area_total"] * candidates["inter_area"] / footprint
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        out_cols = ["gridID", "building_id", "height", "footprint_area", "perimeter",
                    "exterior_perimeter", "wall_area_total", "compactness", "orientation",
                    "inter_area", "wall_area_part"]
        out = candidates[out_cols].copy()
        out[numeric_cols + ["wall_area_part"]] = (
            out[numeric_cols + ["wall_area_part"]]
            .replace([np.inf, -np.inf], np.nan).fillna(0.0)
        )
        return pd.DataFrame(out)

    except Exception as e:
        log_step(f"vectorized intersection failed; falling back to a loop: {repr(e)}")
        inter_rows = []
        for _, row in candidates.iterrows():
            try:
                clipped = row.geometry.intersection(row["grid_geom"])
            except Exception:
                continue
            if clipped is None or clipped.is_empty:
                continue
            area = float(clipped.area)
            if area <= 1e-6:
                continue
            fa = float(row["footprint_area"]) if np.isfinite(float(row["footprint_area"])) else 0.0
            wa = float(row["wall_area_total"]) * area / fa if fa > 0 else 0.0
            inter_rows.append({
                "gridID": row["gridID"], "building_id": row["building_id"],
                "height": float(row["height"]) if np.isfinite(float(row["height"])) else 0.0,
                "footprint_area": fa, "perimeter": float(row["perimeter"]),
                "exterior_perimeter": float(row["exterior_perimeter"]),
                "wall_area_total": float(row["wall_area_total"]),
                "compactness": float(row["compactness"]), "orientation": float(row["orientation"]),
                "inter_area": area, "wall_area_part": wa,
            })
        if not inter_rows:
            raise ValueError("No valid results after exact clipping: inter_area。")
        return pd.DataFrame(inter_rows)


def build_grid_features(geojson_path, grid_size, city_name):
    buildings, crs_proj, lon, lat = read_and_prepare_buildings(geojson_path, city_name)
    buildings = compute_neighbor_counts(buildings, NEIGHBOR_RADIUS)
    grid = make_grid(buildings, grid_size)

    grid_area = float(grid_size * grid_size)

    bcent = buildings.copy()
    bcent.geometry = buildings.geometry.representative_point()
    joined_cent = gpd.sjoin(
        bcent[["building_id", "neighbor_count", "geometry"]],
        grid[["gridID", "geometry"]],
        how="inner", predicate="intersects"
    )
    count_stat = joined_cent.groupby("gridID").agg(
        building_count=("building_id", "nunique"),
        mean_neighbor_count=("neighbor_count", "mean")
    ).reset_index()

    b_attrs = buildings[["building_id", "height", "footprint_area", "perimeter",
                          "exterior_perimeter", "wall_area_total", "compactness",
                          "orientation", "geometry"]].copy()
    candidates = gpd.sjoin(b_attrs, grid[["gridID", "geometry"]],
                           how="inner", predicate="intersects")
    if candidates.empty:
        raise ValueError(f"{city_name}: No intersections between buildings and grids.")

    inter = build_intersection_table_vectorized(candidates, grid)
    del candidates, b_attrs
    gc.collect()

    feature_rows = []
    for gid, group in inter.groupby("gridID", sort=False):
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
        svf = float(np.clip(np.cos(np.arctan(hw)), 0.0, 1.0))
        rads = np.radians(group["orientation"].values.astype(float)) * 2.0
        if np.sum(weights) > 0:
            asin = float(np.average(np.sin(rads), weights=weights))
            acos = float(np.average(np.cos(rads), weights=weights))
        else:
            asin, acos = 0.0, 0.0
        ori_consistency = float(np.sqrt(asin ** 2 + acos ** 2))
        feature_rows.append({
            "gridID": gid, "grid_scale": grid_size,
            "roof_area_direct_calculation": roof_area, "facade_area_direct_calculation": wall_area,
            "building_density": rho, "volume_density": volume_density,
            "mean_building_height": h_mean, "height_std": h_std,
            "max_building_height": h_max, "min_building_height": h_min,
            "mean_footprint_area": area_mean, "footprint_area_std": area_std,
            "max_footprint_area": area_max, "min_footprint_area": area_min,
            "mean_building_perimeter": peri_mean, "perimeter_std": peri_std,
            "mean_building_compactness": comp_mean, "compactness_std": comp_std,
            "sky_view_factor(SVF)": svf,
            "orientation_vector_Sin": asin, "orientation_vector_Cos": acos,
            "orientation_consistency": ori_consistency,
        })

    feat = pd.DataFrame(feature_rows)
    feat = feat.merge(count_stat, on="gridID", how="left")
    feat["building_count"] = feat["building_count"].fillna(0).astype(int)
    feat["mean_neighbor_count"] = feat["mean_neighbor_count"].fillna(0.0)

    grid_cent = grid.copy()
    grid_cent["geometry"] = grid_cent.geometry.centroid
    grid_cent_ll = grid_cent.to_crs("EPSG:4326")
    grid_cent_ll["grid_lon"] = grid_cent_ll.geometry.x
    grid_cent_ll["grid_lat"] = grid_cent_ll.geometry.y
    feat = feat.merge(grid_cent_ll[["gridID", "grid_lon", "grid_lat"]], on="gridID", how="left")
    feat = feat.sort_values("gridID").reset_index(drop=True)

    numeric_cols = feat.select_dtypes(include=[np.number]).columns
    feat[numeric_cols] = feat[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    del buildings, grid, inter
    gc.collect()

    return feat


# =========================================================
# 4. RF Predict shading coefficients
# =========================================================
def ensure_features(df, feature_cols):
    out = df.copy()
    for c in feature_cols:
        if c not in out.columns:
            out[c] = 0.0
    return out[feature_cols].copy()


def get_default_bin_keys():
    bin_keys = []
    for alt_lo, alt_hi in zip([0, 15, 30, 45, 60, 75], [15, 30, 45, 60, 75, 90]):
        for az_lo in range(0, 360, 30):
            bin_keys.append(f"ALT{alt_lo:02d}_{alt_hi:02d}_AZ{az_lo:03d}_{az_lo + 30:03d}")
    return bin_keys


def predict_coefficients(grid_df, model_pack):
    result = grid_df.copy()
    feature_groups = model_pack["feature_groups"]

    if USE_MEAN_FOR_ROOF_NONDIRECT:
        k_roof_nd = np.full(len(result), float(model_pack["roof_nondir_mean"]))
    else:
        X = ensure_features(result, feature_groups["nondirect_roof"])
        k_roof_nd = model_pack["nondirect_roof_model"].predict(X)

    X = ensure_features(result, feature_groups["nondirect_wall"])
    k_wall_nd = model_pack["nondirect_wall_model"].predict(X)

    result["K_nondir_roof"] = safe_clip(k_roof_nd, 0.0, 1.5)
    result["K_nondir_wall"] = safe_clip(k_wall_nd, 0.0, 1.5)

    bin_keys = model_pack.get("bin_keys") or get_default_bin_keys()

    direct_roof_cols = model_pack["direct_roof_cols"]
    direct_wall_cols = model_pack["direct_wall_cols"]
    X_roof_base = ensure_features(result, direct_roof_cols).copy()
    X_wall_base = ensure_features(result, direct_wall_cols).copy()

    new_cols = {}
    for bin_key in bin_keys:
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
    coeff_df = pd.concat([result, coeff_extra], axis=1).fillna(0.0)
    del result, coeff_extra, X_roof_base, X_wall_base, new_cols
    gc.collect()
    return coeff_df, bin_keys


# =========================================================
# 5. Save grid coefficients for a single partition CSV
# =========================================================

# output CSV column order:
# City identifier columns → Area columns → Location columns → K_nondir → K_dir_roof series → K_dir_wall series
_AREA_AND_META_COLS = [
    "city",
    "part",
    "gridID",
    "grid_lon",
    "grid_lat",
    "roof_area_direct_calculation",
    "facade_area_direct_calculation",
    "K_nondir_roof",
    "K_nondir_wall",
]


def build_output_cols(bin_keys: list[str]) -> list[str]:
    """ Construct the complete output column order. """
    cols = list(_AREA_AND_META_COLS)
    for bk in bin_keys:
        cols.append(f"K_dir_roof_{bk}")
    for bk in bin_keys:
        cols.append(f"K_dir_wall_{bk}")
    return cols


def save_part_coefficients(
    coeff_df: pd.DataFrame,
    bin_keys: list[str],
    city_name: str,
    part_name: str,
    out_dir: str,
) -> str:
    """
     From  coeff_df  extract area columns and all  RF  coefficient columns; append city / and partition identifiers, 
     save as  CSV。 Return the saved path. 

     Output columns: 
        city, part,  grid ID, grid_lon, grid_lat,
         roof_area _ direct_calculation ,  facade_area _ direct_calculation ,
        K_nondir_roof, K_nondir_wall,
        K_dir_roof_ALT..._AZ...  (bin_keys  order ),
        K_dir_wall_ALT..._AZ...  (bin_keys  order )
    """
    out_cols = build_output_cols(bin_keys)

    df = coeff_df.copy()
    df["city"] = city_name
    df["part"] = part_name

    # Ensure all expected columns exist (fill missing values with 0）
    for c in out_cols:
        if c not in df.columns:
            df[c] = 0.0

    df_out = df[out_cols].reset_index(drop=True)

    # Retain numeric columns to 6 significant digits to reduce file size
    numeric_cols = df_out.select_dtypes(include=[np.number]).columns
    df_out[numeric_cols] = df_out[numeric_cols].round(6)

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{city_name}.csv")

    # Append multiple partitions (write a header for the first partition; subsequent partitions append）
    write_header = not os.path.exists(csv_path)
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig",
                  mode="a" if not write_header else "w",
                  header=write_header)

    return csv_path


# =========================================================
# 6. Complete single-city workflow (supports multiple partitions)
# =========================================================
def process_one_city(city_info: dict, model_pack: dict, output_dir: str) -> dict:
    """
     Process one city (possibly with multiple  geojson  partitions). 
     Append grid coefficients from each partition to the same  CSV：
        output_dir/{base_name}.csv

     Return the city summary  dict。
    """
    base_name = city_info["base_name"]
    continent = city_info["continent"]
    parts = city_info["parts"]
    epw_path = city_info["epw_path"]

    print(f"\n{'=' * 80}")
    print(f"city: {base_name} | continent: {continent} | Partition count: {len(parts)}")
    print(f"{'=' * 80}")

    # If a same-named output already exists, CSV， remove it first to prevent mixing old data
    city_csv_path = os.path.join(output_dir, f"{base_name}.csv")
    if os.path.exists(city_csv_path):
        os.remove(city_csv_path)
        log_step(f"  Old file removed: {city_csv_path}")

    total_grids = 0
    total_roof_area = 0.0
    total_wall_area = 0.0
    saved_csv_path = None

    for part in parts:
        raw_name = part["raw_name"]
        geojson_path = part["geojson_path"]
        log_step(f"  Processing partition: {raw_name} -> {geojson_path}")

        try:
            grid_feat = build_grid_features(geojson_path, GRID_SIZE, city_name=raw_name)
            log_step(f"  [partition {raw_name}] Grid features complete; grid count: {len(grid_feat)}")

            coeff_df, bin_keys = predict_coefficients(grid_feat, model_pack)
            log_step(f"  [partition {raw_name}] Coefficient prediction complete; coefficient column count: {len(bin_keys) * 2 + 2}")

            # Aggregate areas (console reporting only)
            part_roof = float(coeff_df["roof_area_direct_calculation"].sum())
            part_wall = float(coeff_df["facade_area_direct_calculation"].sum())
            total_roof_area += part_roof
            total_wall_area += part_wall
            total_grids += len(coeff_df)

            # Save coefficients for this partition CSV（ append multiple partitions to the same file)
            saved_csv_path = save_part_coefficients(
                coeff_df, bin_keys,
                city_name=base_name,
                part_name=raw_name,
                out_dir=output_dir,
            )
            log_step(
                f"  [partition {raw_name}] Written: {saved_csv_path}"
                f"  (roof_area={part_roof:.1f} m², facade_area={part_wall:.1f} m²)"
            )

            del grid_feat, coeff_df
            gc.collect()

        except Exception as e:
            log_step(f"  [Error] partition {raw_name} failed: {repr(e)}")
            # On failure, remove the incomplete output CSV
            if os.path.exists(city_csv_path):
                os.remove(city_csv_path)
            return {
                "city": base_name,
                "continent": continent,
                "n_parts": len(parts),
                "status": "FAILED",
                "error": repr(e),
                "total_grids": 0,
                "total_roof_area_m2": 0.0,
                "total_wall_area_m2": 0.0,
                "csv_path": "",
            }

    print(f"\n  [summary] {base_name}")
    print(f"  Total grid count:   {total_grids}")
    print(f"  roof_area:   {total_roof_area:.2f} m²")
    print(f"  facade_area:   {total_wall_area:.2f} m²")
    print(f"  CSV path:   {saved_csv_path}")

    return {
        "city": base_name,
        "continent": continent,
        "n_parts": len(parts),
        "status": "OK",
        "error": "",
        "total_grids": total_grids,
        "total_roof_area_m2": total_roof_area,
        "total_wall_area_m2": total_wall_area,
        "csv_path": saved_csv_path or "",
    }


# =========================================================
# 7. Main program: batch city prediction
# =========================================================
def main():
    print("=" * 90)
    print("Batch BIPV grid coefficient prediction (output per-city CSV，without calculating pvlib generation)")
    print(f"GeoJSON Root directory: {GEOJSON_ROOT}")
    print(f"EPW Root directory:     {EPW_ROOT}")
    print(f"Output directory:       {OUTPUT_DIR}")
    print("=" * 90)

    # 1. Load model pack
    if not os.path.exists(MODEL_PACK_PATH):
        raise FileNotFoundError(f"Model pack not found: {MODEL_PACK_PATH}")
    log_step("Load model pack...")
    model_pack = joblib.load(MODEL_PACK_PATH)
    log_step("Model pack loaded")

    # 2. Scan cities
    log_step("Scan city directories...")
    city_groups, skipped = discover_cities(GEOJSON_ROOT, EPW_ROOT)

    print(f"\nCities found (after partition merging): {len(city_groups)} groups required:")
    if skipped:
        print(f"skip/Warning: {len(skipped)} records")
        for s in skipped:
            print(f"  {s}")

    # 3. Resume: check completed cities (existing CSV and status OK）
    already_done = set()
    all_results = []

    if os.path.exists(ALL_CITIES_SUMMARY_PATH):
        try:
            prev = pd.read_csv(ALL_CITIES_SUMMARY_PATH, encoding="utf-8-sig")
            done_rows = prev[prev["status"] == "OK"]
            if "continent" in done_rows.columns:
                already_done = set(
                    zip(
                        done_rows["continent"].astype(str).tolist(),
                        done_rows["city"].astype(str).tolist(),
                    )
                )
            else:
                already_done = set(done_rows["city"].astype(str).tolist())
            log_step(f"Completed cities found {len(already_done)} cities; duplicate computation will be skipped.")
            for _, row in prev.iterrows():
                all_results.append(row.to_dict())
        except Exception as e:
            log_step(f"Failed to read the existing summary (all cities will be rerun): {repr(e)}")

    # 4. Predict each city
    city_list = sorted(city_groups.keys())
    n_total = len(city_list)

    _col_order = [
        "city", "continent", "n_parts", "status", "error",
        "total_grids", "total_roof_area_m2", "total_wall_area_m2",
        "csv_path",
    ]

    for i, group_key in enumerate(city_list, 1):
        city_info = city_groups[group_key]
        city_name = city_info["base_name"]
        done_key = (city_info["continent"], city_name)

        if done_key in already_done or city_name in already_done:
            log_step(f"[{i}/{n_total}] {city_info['continent']}/{city_name} Already completed; skipping.")
            continue

        # None EPW Skip when unavailable ( EPW no longer used in calculation; check retained for consistent logging)
        if city_info["epw_path"] is None:
            msg = f"Not found EPW（logging only; coefficient output is unaffected)"
            log_step(f"[{i}/{n_total}] {city_info['continent']}/{city_name}: {msg}")
            # Continue coefficient calculation despite missing input ( EPW is no longer involved)

        log_step(f"[{i}/{n_total}] Start processing: {city_info['continent']}/{city_name}")

        result = process_one_city(city_info, model_pack, OUTPUT_DIR)
        all_results.append(result)

        # Write the summary after each city
        summary_df = pd.DataFrame(all_results)
        for c in _col_order:
            if c not in summary_df.columns:
                summary_df[c] = np.nan
        summary_df = summary_df[
            [c for c in _col_order if c in summary_df.columns]
            + [c for c in summary_df.columns if c not in _col_order]
        ]
        summary_df.to_csv(ALL_CITIES_SUMMARY_PATH, index=False, encoding="utf-8-sig")
        log_step(
            f"[{i}/{n_total}] {city_info['continent']}/{city_name} Completed,"
            f"Summary updated: {ALL_CITIES_SUMMARY_PATH}"
        )

    # 5. Final statistics
    print("\n" + "=" * 90)
    print("Prediction completed for all cities")
    print("=" * 90)

    final_df = pd.DataFrame(all_results)
    if "status" in final_df.columns:
        ok_df = final_df[final_df["status"] == "OK"]
        fail_df = final_df[final_df["status"] != "OK"]
    else:
        ok_df = final_df
        fail_df = pd.DataFrame()

    if not ok_df.empty:
        print(f"Successful city count:   {len(ok_df)}")
        if "total_grids" in ok_df.columns:
            print(f"Total grid count:     {int(ok_df['total_grids'].sum())}")
        if "total_roof_area_m2" in ok_df.columns:
            print(f"total_roof_area:   {ok_df['total_roof_area_m2'].sum():.2f} m²")
        if "total_wall_area_m2" in ok_df.columns:
            print(f"total_facade_area:   {ok_df['total_wall_area_m2'].sum():.2f} m²")

    if not fail_df.empty:
        print(f"\nfailed/Skipped city count: {len(fail_df)}")
        for _, row in fail_df.iterrows():
            print(f"  {row.get('city', '?')} ({row.get('continent', '?')}): "
                  f"{row.get('status', '?')} - {row.get('error', '')}")

    print(f"\nSummary saved: {ALL_CITIES_SUMMARY_PATH}")
    print(f"Each city's CSV located at: {OUTPUT_DIR}/<city_name>.csv")


if __name__ == "__main__":
    main()
