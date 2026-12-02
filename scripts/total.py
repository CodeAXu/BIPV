import os
import re
import gc
import warnings
from project_paths import work_path
from datetime import datetime

import numpy as np
import pandas as pd
import geopandas as gpd

warnings.filterwarnings("ignore")


# =========================================================
# 0. User parameters: normally only this section needs editing
# =========================================================

GEOJSON_ROOT = work_path("geojson")

# Final output: exactly two columns; same-named cities in different regions may occupy separate rows.
OUTPUT_CSV = work_path("city_building_counts.csv")

# Internal city checkpoints: use “ continent + city name ” to uniquely identify cities.
CITY_CHECKPOINT_CSV = (
    os.path.splitext(OUTPUT_CSV)[0] + "_city_checkpoint.csv"
)

# Partition checkpoints: save immediately after each GeoJSON partition finishes.
PART_CHECKPOINT_CSV = (
    os.path.splitext(OUTPUT_CSV)[0] + "_parts_checkpoint.csv"
)

# Failure records are retried automatically on the next run.
FAILED_CSV = os.path.splitext(OUTPUT_CSV)[0] + "_failed.csv"

MIN_HEIGHT_M = 2.0
MIN_FOOTPRINT_AREA_M2 = 10.0
DROP_MISSING_HEIGHT = True
DEFAULT_HEIGHT_M = 10.0

# Force reruns by city name: all same-named cities are rerun regardless of region.
# Example: FORCE_RECOUNT_CITIES = {"Tokyo", "Salem"}
FORCE_RECOUNT_CITIES = set()

# Specify an exact “ region + city name ” for a forced rerun.
# Example: FORCE_RECOUNT_CITY_KEYS = {("USA", "Salem")}
FORCE_RECOUNT_CITY_KEYS = set()

# True lists all completed cities; for many cities, keep False。
PRINT_ALL_COMPLETED_CITIES = False


# =========================================================
# 1. Discover cities and normalize names
# Follow the original logic: merge only within the same REGION_FOLDERS directory.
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


def build_city_merge_map(
    raw_names: list[str],
    continent: str,
) -> dict[str, str]:
    keys = {get_city_merge_key(name) for name in raw_names}
    parent = {key: key for key in keys}

    # Merge city1、city2 numeric partitions.
    for key in list(keys):
        base = re.sub(r"\d+$", "", key).strip("_")
        if base != key:
            _merge_parent(parent, base, key)

    # Merge city_a、city_b alphabetic partitions.
    for key in list(keys):
        base = re.sub(r"_[a-z]$", "", key).strip("_")
        if base != key:
            _merge_parent(parent, base, key)

    # Merge spelling variants explicitly listed in the original code.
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
        base_name = get_base_name(raw_name)
        merge_key = get_city_merge_key(raw_name)

        penalty = 0

        if re.search(r"_\d+_?$", raw_name):
            penalty += 10
        if re.search(r"\d+$", raw_name):
            penalty += 10
        if re.search(r"_[A-Za-z]_?$", raw_name):
            penalty += 10
        if base_name.casefold() != merge_key:
            penalty += 5

        candidates.append((penalty, len(base_name), base_name))

    candidates.sort()
    return candidates[0][2]


def discover_cities(geojson_root: str):
    """
     Scan all city directories. 

     Key rules: 
    -  Merge partitions within the same region using the original naming rules; 
    -  keep same-named cities in different regions separate; 
    -  the internal unique key is  (continent, merge_key)。
    """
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

            geojson_candidates = sorted(
                filename
                for filename in os.listdir(city_dir)
                if filename.lower().endswith(".geojson")
            )

            if not geojson_candidates:
                skipped.append(f"[skip] No GeoJSON: {city_dir}")
                continue

            if len(geojson_candidates) > 1:
                skipped.append(
                    f"[Warning] {city_dir} Multiple files under GeoJSON，"
                    f"Use the first file in sorted order: {geojson_candidates[0]}"
                )

            geojson_path = os.path.abspath(
                os.path.join(city_dir, geojson_candidates[0])
            )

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

            pending_groups.setdefault(group_key, []).append({
                "raw_name": raw_name,
                "geojson_path": item["geojson_path"],
            })

        for group_key, parts in pending_groups.items():
            city_groups[group_key] = {
                "base_name": choose_group_base_name(parts),
                "continent": continent,
                "parts": sorted(parts, key=lambda item: item["raw_name"]),
            }

    return city_groups, skipped


# =========================================================
# 2. Safe checkpoint reading and writing
# =========================================================

FINAL_RESULT_COLUMNS = ["city name", "total_building_count"]
CITY_CHECKPOINT_COLUMNS = ["continent", "city name", "total_building_count"]
PART_COLUMNS = [
    "continent",
    "city name",
    "partition_name",
    "GeoJSONpath",
    "file_size",
    "file_modified_time_ns",
    "valid_building_count",
]
FAILED_COLUMNS = ["continent", "city name", "Error", "failure_time"]


def atomic_write_csv(df: pd.DataFrame, path: str):
    """ Use a temporary file and  os.replace， to avoid corrupting existing files on interruption:  CSV。"""
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    temp_path = f"{path}.tmp.{os.getpid()}"

    try:
        with open(temp_path, "w", encoding="utf-8-sig", newline="") as file:
            df.to_csv(file, index=False)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def make_city_key(continent: str, city_name: str) -> tuple[str, str]:
    return str(continent), str(city_name)


def load_city_records(path: str) -> dict[tuple[str, str], int]:
    if not os.path.isfile(path):
        return {}

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return {}

    missing = [
        column
        for column in CITY_CHECKPOINT_COLUMNS
        if column not in df.columns
    ]
    if missing:
        print(
            f"[Warning] City checkpoint columns are incomplete; ignoring the old file: "
            f"{path}; Missing {missing}",
            flush=True,
        )
        return {}

    records = {}

    for _, row in df[CITY_CHECKPOINT_COLUMNS].iterrows():
        try:
            continent = str(row["continent"]).strip()
            city_name = str(row["city name"]).strip()
            count = int(pd.to_numeric(row["total_building_count"], errors="raise"))

            if not continent or not city_name or count < 0:
                continue

            records[make_city_key(continent, city_name)] = count
        except (TypeError, ValueError):
            continue

    return records


def city_records_to_checkpoint_df(
    city_records: dict[tuple[str, str], int],
) -> pd.DataFrame:
    rows = [
        {
            "continent": continent,
            "city name": city_name,
            "total_building_count": int(count),
        }
        for (continent, city_name), count in city_records.items()
    ]

    if not rows:
        return pd.DataFrame(columns=CITY_CHECKPOINT_COLUMNS)

    return (
        pd.DataFrame(rows, columns=CITY_CHECKPOINT_COLUMNS)
        .sort_values(["continent", "city name"], kind="stable")
        .reset_index(drop=True)
    )


def city_records_to_final_df(
    city_records: dict[tuple[str, str], int],
    current_city_keys: set[tuple[str, str]],
) -> pd.DataFrame:
    """
     Keep only two columns in the final output. 

     Same-named cities in different regions are neither renamed nor merged; repeated names are allowed “ city name ”。
     Sort internally by city name and region for deterministic output ordering. 
    """
    rows = []

    for continent, city_name in sorted(
        current_city_keys,
        key=lambda item: (item[1].casefold(), item[0].casefold()),
    ):
        key = make_city_key(continent, city_name)
        if key not in city_records:
            continue

        rows.append({
            "city name": city_name,
            "total_building_count": int(city_records[key]),
        })

    return pd.DataFrame(rows, columns=FINAL_RESULT_COLUMNS)


def save_city_records(
    city_records: dict[tuple[str, str], int],
    current_city_keys: set[tuple[str, str]],
):
    atomic_write_csv(
        city_records_to_checkpoint_df(city_records),
        CITY_CHECKPOINT_CSV,
    )
    atomic_write_csv(
        city_records_to_final_df(city_records, current_city_keys),
        OUTPUT_CSV,
    )


def migrate_legacy_two_column_results(
    path: str,
    city_groups: dict,
    city_records: dict[tuple[str, str], int],
) -> int:
    """
     Support older two-column result files. 

     Migrate safely only when a city name identifies exactly one region in the current directory. 
     For same-named cities across regions, the two-column table cannot identify the region; recount instead of migrating. 
    """
    if not os.path.isfile(path):
        return 0

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, UnicodeDecodeError):
        return 0

    if not set(FINAL_RESULT_COLUMNS).issubset(df.columns):
        return 0

    name_to_keys = {}
    for city_info in city_groups.values():
        key = make_city_key(
            city_info["continent"],
            city_info["base_name"],
        )
        name_to_keys.setdefault(
            city_info["base_name"].casefold(), []
        ).append(key)

    migrated = 0

    for _, row in df[FINAL_RESULT_COLUMNS].iterrows():
        try:
            city_name = str(row["city name"]).strip()
            count = int(pd.to_numeric(row["total_building_count"], errors="raise"))
        except (TypeError, ValueError):
            continue

        candidate_keys = name_to_keys.get(city_name.casefold(), [])

        if len(candidate_keys) != 1 or count < 0:
            continue

        key = candidate_keys[0]
        if key not in city_records:
            city_records[key] = count
            migrated += 1

    return migrated


def make_part_key(
    continent: str,
    city_name: str,
    raw_name: str,
    geojson_path: str,
) -> tuple[str, str, str, str]:
    return (
        str(continent),
        str(city_name),
        str(raw_name),
        os.path.abspath(geojson_path),
    )


def load_part_records(path: str) -> dict[tuple, dict]:
    if not os.path.isfile(path):
        return {}

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return {}

    missing = [column for column in PART_COLUMNS if column not in df.columns]
    if missing:
        print(
            f"[Warning] Partition checkpoint columns are incomplete; ignoring the old file: "
            f"{path}; Missing {missing}",
            flush=True,
        )
        return {}

    records = {}

    for _, row in df[PART_COLUMNS].iterrows():
        try:
            continent = str(row["continent"]).strip()
            city_name = str(row["city name"]).strip()
            raw_name = str(row["partition_name"]).strip()
            geojson_path = os.path.abspath(str(row["GeoJSONpath"]))

            record = {
                "continent": continent,
                "city name": city_name,
                "partition_name": raw_name,
                "GeoJSONpath": geojson_path,
                "file_size": int(row["file_size"]),
                "file_modified_time_ns": int(row["file_modified_time_ns"]),
                "valid_building_count": int(row["valid_building_count"]),
            }

            key = make_part_key(
                continent,
                city_name,
                raw_name,
                geojson_path,
            )
            records[key] = record
        except (TypeError, ValueError, OSError):
            continue

    return records


def part_records_to_df(part_records: dict[tuple, dict]) -> pd.DataFrame:
    rows = list(part_records.values())

    if not rows:
        return pd.DataFrame(columns=PART_COLUMNS)

    return (
        pd.DataFrame(rows, columns=PART_COLUMNS)
        .sort_values(["continent", "city name", "partition_name", "GeoJSONpath"])
        .reset_index(drop=True)
    )


def save_part_records(part_records: dict[tuple, dict]):
    atomic_write_csv(
        part_records_to_df(part_records),
        PART_CHECKPOINT_CSV,
    )


def load_failed_records(path: str) -> dict[tuple[str, str], dict]:
    if not os.path.isfile(path):
        return {}

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return {}

    missing = [column for column in FAILED_COLUMNS if column not in df.columns]
    if missing:
        return {}

    records = {}

    for _, row in df[FAILED_COLUMNS].iterrows():
        continent = str(row["continent"]).strip()
        city_name = str(row["city name"]).strip()

        if not continent or not city_name:
            continue

        records[make_city_key(continent, city_name)] = {
            "continent": continent,
            "city name": city_name,
            "Error": str(row["Error"]),
            "failure_time": str(row["failure_time"]),
        }

    return records


def failed_records_to_df(
    failed_records: dict[tuple[str, str], dict],
) -> pd.DataFrame:
    rows = list(failed_records.values())

    if not rows:
        return pd.DataFrame(columns=FAILED_COLUMNS)

    return (
        pd.DataFrame(rows, columns=FAILED_COLUMNS)
        .sort_values(["continent", "city name"])
        .reset_index(drop=True)
    )


def save_failed_records(failed_records: dict[tuple[str, str], dict]):
    atomic_write_csv(
        failed_records_to_df(failed_records),
        FAILED_CSV,
    )


def get_file_signature(path: str) -> tuple[int, int]:
    stat = os.stat(path)
    return int(stat.st_size), int(stat.st_mtime_ns)


def is_part_checkpoint_valid(record: dict, geojson_path: str) -> bool:
    if not os.path.isfile(geojson_path):
        return False

    try:
        file_size, mtime_ns = get_file_signature(geojson_path)
    except OSError:
        return False

    return (
        int(record["file_size"]) == file_size
        and int(record["file_modified_time_ns"]) == mtime_ns
        and int(record["valid_building_count"]) >= 0
    )


def clear_city_part_records(
    part_records: dict[tuple, dict],
    continent: str,
    city_name: str,
):
    keys_to_remove = [
        key
        for key, record in part_records.items()
        if record["continent"] == continent
        and record["city name"] == city_name
    ]

    for key in keys_to_remove:
        part_records.pop(key, None)


def completed_city_needs_recount(
    city_info: dict,
    recorded_total: int,
    part_records: dict[tuple, dict],
) -> tuple[bool, str]:
    """
     When partition checkpoints exist, verify whether source files changed. 

     Retain migrated city-level results without partition checkpoints; 
     to recalculate, use  FORCE_RECOUNT_CITIES/KEYS。
    """
    continent = city_info["continent"]
    city_name = city_info["base_name"]

    matching_records = [
        record
        for record in part_records.values()
        if record["continent"] == continent
        and record["city name"] == city_name
    ]

    if not matching_records:
        return False, "Legacy city-level result without partition checkpoints"

    expected_keys = []
    part_total = 0

    for part in city_info["parts"]:
        raw_name = part["raw_name"]
        geojson_path = os.path.abspath(part["geojson_path"])
        key = make_part_key(continent, city_name, raw_name, geojson_path)
        expected_keys.append(key)

        record = part_records.get(key)
        if record is None:
            return True, f"Missing partition checkpoint: {raw_name}"

        if not is_part_checkpoint_valid(record, geojson_path):
            return True, f"Partition source changed or checkpoint invalid: {raw_name}"

        part_total += int(record["valid_building_count"])

    if part_total != int(recorded_total):
        return (
            True,
            f"City total differs from the sum of partitions: "
            f"city={recorded_total}, partition={part_total}",
        )

    return False, ""


# =========================================================
# 3. Read building heights
# =========================================================


def get_height_from_row(row):
    height_candidates = [
        "height",
        "Height",
        "HEIGHT",
        "building:height",
        "building_height",
        "elevation",
        "Elev",
    ]

    for column in height_candidates:
        if column in row and pd.notna(row[column]):
            try:
                value = (
                    str(row[column])
                    .replace("m", "")
                    .replace("M", "")
                    .strip()
                )
                height = float(value)

                if height > 0:
                    return height
            except Exception:
                pass

    level_candidates = [
        "levels",
        "building:levels",
        "building_levels",
        "floors",
        "Floor",
    ]

    for column in level_candidates:
        if column in row and pd.notna(row[column]):
            try:
                levels = float(row[column])

                if levels > 0:
                    return levels * 3.0
            except Exception:
                pass

    if DROP_MISSING_HEIGHT:
        return np.nan

    return DEFAULT_HEIGHT_M


# =========================================================
# 4. Read and filter buildings
# =========================================================


def read_and_prepare_buildings(
    geojson_path: str,
    city_name: str,
) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(geojson_path)

    if gdf.empty:
        raise ValueError(f"{city_name}: GeoJSON is empty.")

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[
        gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    ].copy()

    gdf["geometry"] = gdf.geometry.buffer(0)
    gdf = gdf[~gdf.geometry.is_empty].copy()

    if gdf.empty:
        raise ValueError(f"{city_name}: No valid building geometries remain after repair.")

    centroid_ll = (
        gdf.to_crs("EPSG:4326")
        .geometry
        .unary_union
        .centroid
    )

    lon = centroid_ll.x
    lat = centroid_ll.y

    zone = int((lon + 180) // 6) + 1
    zone = max(1, min(zone, 60))
    epsg = 32600 + zone if lat >= 0 else 32700 + zone

    gdf = gdf.to_crs(f"EPSG:{epsg}")
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)

    gdf["height"] = [
        get_height_from_row(row)
        for _, row in gdf.iterrows()
    ]

    gdf = gdf[np.isfinite(gdf["height"])].copy()
    gdf = gdf[gdf["height"] >= MIN_HEIGHT_M].copy()

    if gdf.empty:
        raise ValueError(f"{city_name}: No valid buildings remain after height filtering.")

    gdf["footprint_area"] = gdf.geometry.area
    gdf = gdf[
        gdf["footprint_area"] >= MIN_FOOTPRINT_AREA_M2
    ].copy()

    if gdf.empty:
        raise ValueError(f"{city_name}: No valid buildings remain after area filtering.")

    return gdf.reset_index(drop=True)


# =========================================================
# 5. Single-city counting with partition checkpoints
# =========================================================


def count_one_city(
    city_info: dict,
    part_records: dict[tuple, dict],
    force_recount: bool = False,
) -> int:
    city_name = city_info["base_name"]
    continent = city_info["continent"]
    total_buildings = 0

    if force_recount:
        clear_city_part_records(part_records, continent, city_name)
        save_part_records(part_records)

    for part_index, part in enumerate(city_info["parts"], start=1):
        raw_name = part["raw_name"]
        geojson_path = os.path.abspath(part["geojson_path"])

        print(
            f"  [{part_index}/{len(city_info['parts'])}] partition: "
            f"{raw_name} -> {geojson_path}",
            flush=True,
        )

        part_key = make_part_key(
            continent,
            city_name,
            raw_name,
            geojson_path,
        )
        old_record = part_records.get(part_key)

        if (
            not force_recount
            and old_record is not None
            and is_part_checkpoint_valid(old_record, geojson_path)
        ):
            part_count = int(old_record["valid_building_count"])
            total_buildings += part_count

            print(
                f"    [Reuse checkpoint] Recorded valid building count: "
                f"{part_count:,}",
                flush=True,
            )
            continue

        if old_record is not None:
            print(
                "    [Recount] GeoJSON File signature changed or prior checkpoint invalid.",
                flush=True,
            )
        else:
            print("    [Start counting] No valid checkpoint exists for this partition.", flush=True)

        buildings = read_and_prepare_buildings(
            geojson_path=geojson_path,
            city_name=raw_name,
        )

        part_count = len(buildings)
        total_buildings += part_count

        file_size, mtime_ns = get_file_signature(geojson_path)
        part_records[part_key] = {
            "continent": continent,
            "city name": city_name,
            "partition_name": raw_name,
            "GeoJSONpath": geojson_path,
            "file_size": file_size,
            "file_modified_time_ns": mtime_ns,
            "valid_building_count": int(part_count),
        }

        # Save immediately after each partition finishes.
        save_part_records(part_records)

        print(
            f"    [Partition checkpoint saved] valid_building_count: "
            f"{part_count:,}",
            flush=True,
        )

        del buildings
        gc.collect()

    print(
        f"  City total: {continent}/{city_name} = "
        f"{total_buildings:,}",
        flush=True,
    )

    return total_buildings


# =========================================================
# 6. Main program
# =========================================================


def main():
    print("=" * 80)
    print("Count buildings in each city (resumable version)")
    print(f"GeoJSON Root directory:   {GEOJSON_ROOT}")
    print(f"Final results CSV:     {OUTPUT_CSV}")
    print(f"City checkpoints CSV:     {CITY_CHECKPOINT_CSV}")
    print(f"Partition checkpoints CSV:     {PART_CHECKPOINT_CSV}")
    print(f"Failure records CSV:     {FAILED_CSV}")
    print("=" * 80)

    city_groups, skipped = discover_cities(GEOJSON_ROOT)
    city_list = sorted(city_groups.keys())
    total_cities = len(city_list)

    current_city_keys = {
        make_city_key(
            city_groups[group_key]["continent"],
            city_groups[group_key]["base_name"],
        )
        for group_key in city_list
    }

    city_records = load_city_records(CITY_CHECKPOINT_CSV)
    part_records = load_part_records(PART_CHECKPOINT_CSV)
    failed_records = load_failed_records(FAILED_CSV)

    # Support prior two-column results; migrate only city names unique within the current directory.
    migrated = migrate_legacy_two_column_results(
        OUTPUT_CSV,
        city_groups,
        city_records,
    )
    if migrated:
        print(
            f"\nSafely migrated {migrated} uniquely named cities from prior two-column results.",
            flush=True,
        )

    # Remove records for cities no longer in the directory to avoid stale output rows.
    stale_city_keys = set(city_records) - current_city_keys
    if stale_city_keys:
        for key in stale_city_keys:
            city_records.pop(key, None)
        print(
            f"Removed {len(stale_city_keys)} stale city records absent from the current directory.",
            flush=True,
        )

    # for a forced rerun.
    forced_keys = {
        key
        for key in current_city_keys
        if key[1] in FORCE_RECOUNT_CITIES
        or key in FORCE_RECOUNT_CITY_KEYS
    }
    for key in forced_keys:
        city_records.pop(key, None)

    # Check source changes for completed cities with partition checkpoints.
    invalidated = []
    for group_key in city_list:
        city_info = city_groups[group_key]
        city_key = make_city_key(
            city_info["continent"],
            city_info["base_name"],
        )

        if city_key not in city_records:
            continue

        needs_recount, reason = completed_city_needs_recount(
            city_info=city_info,
            recorded_total=city_records[city_key],
            part_records=part_records,
        )

        if needs_recount:
            invalidated.append((city_key, reason))
            city_records.pop(city_key, None)

    # Save at startup after migrating the old format and removing invalid records.
    save_city_records(city_records, current_city_keys)

    if invalidated:
        print("\nThese completed cities have changed source files or checkpoints and will be recalculated:")
        for (continent, city_name), reason in invalidated:
            print(f"  {continent}/{city_name}: {reason}")

    completed_keys = current_city_keys.intersection(city_records.keys())
    pending_keys = current_city_keys - completed_keys

    # Informational only; do not rename or merge cities.
    name_to_regions = {}
    for continent, city_name in current_city_keys:
        name_to_regions.setdefault(city_name.casefold(), []).append(
            (continent, city_name)
        )
    cross_region_duplicates = {
        key: values
        for key, values in name_to_regions.items()
        if len(values) > 1
    }

    print(f"\nCities found after partition merging: {total_cities}")
    print(f"Existing city checkpoints:     {len(city_records)}")
    print(f"Completed cities in the current directory: {len(completed_keys)}")
    print(f"Pending cities in the current directory: {len(pending_keys)}")
    print(f"Existing partition checkpoints:       {len(part_records)}")
    print(f"Existing failure records:       {len(failed_records)}")

    if completed_keys:
        completed_display = sorted(
            f"{continent}/{city_name}"
            for continent, city_name in completed_keys
        )

        if PRINT_ALL_COMPLETED_CITIES:
            print("\nCompleted cities:")
            for item in completed_display:
                print(f"  {item}")
        else:
            preview = ", ".join(completed_display[:10])
            if len(completed_display) > 10:
                preview += f" ...（Total {len(completed_display)} cities)"
            print(f"Examples of completed cities:       {preview}")

    if cross_region_duplicates:
        print(
            f"\nDetected {len(cross_region_duplicates)} groups of same-named cities across regions."
            "Under the original naming rules, they remain separate; the final two-column CSV output may contain repeated names:"
        )
        for values in sorted(
            cross_region_duplicates.values(),
            key=lambda items: items[0][1].casefold(),
        ):
            city_name = values[0][1]
            regions = ", ".join(sorted(item[0] for item in values))
            print(f"  {city_name}: {regions}")

    if skipped:
        print(f"\nScan warning/Skip information: {len(skipped)} records")
        for message in skipped:
            print(f"  {message}")

    newly_completed = 0
    newly_failed = 0

    try:
        for index, group_key in enumerate(city_list, start=1):
            city_info = city_groups[group_key]
            city_name = city_info["base_name"]
            continent = city_info["continent"]
            city_key = make_city_key(continent, city_name)
            force_recount = city_key in forced_keys

            print("\n" + "-" * 80)
            print(f"[{index}/{total_cities}] {continent}/{city_name}")

            if city_key in city_records and not force_recount:
                print(
                    f"  [skip-City already completed] Recorded building count: "
                    f"{int(city_records[city_key]):,}",
                    flush=True,
                )
                continue

            try:
                building_count = count_one_city(
                    city_info=city_info,
                    part_records=part_records,
                    force_recount=force_recount,
                )

                city_records[city_key] = int(building_count)

                # Update both internal checkpoints and final two-column results immediately after each city.
                save_city_records(city_records, current_city_keys)

                failed_records.pop(city_key, None)
                save_failed_records(failed_records)

                newly_completed += 1

                print(
                    f"  [City results saved] "
                    f"{continent}/{city_name}: {building_count:,}",
                    flush=True,
                )

            except Exception as exc:
                failed_records[city_key] = {
                    "continent": continent,
                    "city name": city_name,
                    "Error": repr(exc),
                    "failure_time": datetime.now().isoformat(timespec="seconds"),
                }
                save_failed_records(failed_records)
                newly_failed += 1

                print(
                    f"  [failed-Failure record saved] "
                    f"{continent}/{city_name}: {repr(exc)}",
                    flush=True,
                )

    except KeyboardInterrupt:
        print("\n" + "!" * 80)
        print("Manual interruption detected.")
        print("Completed cities and partitions are already saved; rerun the same script to resume.")
        print(f"Final results: {OUTPUT_CSV}")
        print(f"City checkpoints: {CITY_CHECKPOINT_CSV}")
        print(f"Partition checkpoints: {PART_CHECKPOINT_CSV}")
        print("!" * 80)
        return

    save_city_records(city_records, current_city_keys)
    save_part_records(part_records)
    save_failed_records(failed_records)

    final_completed_keys = current_city_keys.intersection(city_records.keys())
    final_total_buildings = sum(
        int(city_records[key])
        for key in final_completed_keys
    )

    print("\n" + "=" * 80)
    print("Run finished")
    print(f"Cities newly completed this run:     {newly_completed}")
    print(f"Cities newly failed this run:     {newly_failed}")
    print(f"Cumulative completed cities:   {len(final_completed_keys)}/{total_cities}")
    print(f"Cumulative valid buildings:   {final_total_buildings:,}")
    print(f"Final two-column results:         {OUTPUT_CSV}")
    print(f"Internal city checkpoints:       {CITY_CHECKPOINT_CSV}")
    print(f"Internal partition checkpoints:       {PART_CHECKPOINT_CSV}")
    print(f"Failure records:             {FAILED_CSV}")
    print("=" * 80)


if __name__ == "__main__":
    main()
