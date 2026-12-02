import os
import sys
import re
import gc
import glob
import json
import math
import shutil
import sqlite3
import multiprocessing
from project_paths import work_path

import pandas as pd
import numpy as np

from pyproj import Transformer
from ladybug.epw import EPW
from ladybug_geometry.geometry3d.pointvector import Point3D
from ladybug_geometry.geometry3d.face import Face3D
from honeybee.face import Face
from honeybee.model import Model
from honeybee_radiance.sensorgrid import SensorGrid
from lbt_recipes.recipe import Recipe
from lbt_recipes.settings import RecipeSettings

try:
    from tqdm import tqdm
except ImportError:
    print("Please install tqdm: pip install tqdm")
    sys.exit(1)


# =========================================================
# 0. Parameter section
# =========================================================
location = "Colombo"   
epw_file = work_path(f"epw/{location}.epw")
wea_file = work_path(f"wea/{location}.wea")
geojson_file = work_path(f"geojson/{location}.geojson")

# Retain the manually specified
epsg_local = 32644


db_dir = work_path("DataBase")
os.makedirs(db_dir, exist_ok=True)

RADIANCE_PARAMS = "-ab 1 -ad 96 -lw 0.01"
RECIPE_WORKERS = 128
BATCH_SIZE = 30000

orient_map_cn = {
    "North": "north",
    "South": "south",
    "East": "east",
    "West": "west",
    "Roof": "horizontal(roof)"
}

# =========================================================
# 1. Global cache (geometry → and result parsing)
# =========================================================
facade_areas_dict = {}
facade_coords_dict = {}
facade_type_dict = {}
facade_tilt_dict = {}
facade_azimuth_dict = {}
facade_center_xyz_dict = {}
facade_building_height_dict = {}
facade_building_id_dict = {}
facade_orientation_label_dict = {}

# =========================================================
# 2. Geometry helper functions
# =========================================================
def get_orientation_label(normal):
    angle = math.degrees(math.atan2(normal.x, normal.y))
    if angle < 0:
        angle += 360

    if angle >= 315 or angle < 45:
        return "North"
    elif 45 <= angle < 135:
        return "East"
    elif 135 <= angle < 225:
        return "South"
    else:
        return "West"


def normal_to_azimuth_deg(normal):
    """
     north =0,  east =90,  south =180,  west =270
    """
    az = math.degrees(math.atan2(normal.x, normal.y))
    if az < 0:
        az += 360
    return az


def normal_to_tilt_deg(normal):
    """
    pvlib  in  tilt:
    0 =  upward-facing horizontal 
    90 =  vertical surface 
    """
    nz = max(-1.0, min(1.0, normal.z))
    tilt = math.degrees(math.acos(nz))
    return tilt


def get_face_identity_from_filename(filepath):
    """
     Revised parsing logic supporting filesystem directory hierarchy 
    """
    basename = os.path.basename(filepath)
    name_no_ext = os.path.splitext(basename)[0]
    
    # 【 Correction] Split the path into components and inspect those containing direct directory or filename
    path_parts = [p.lower() for p in os.path.normpath(filepath).split(os.sep)]
    is_direct = ("direct" in path_parts) or ("direct" in name_no_ext.lower())

    cleaned = re.sub(r'(?i)\.direct$', '', name_no_ext)
    cleaned = re.sub(r'(?i)_direct$', '', cleaned)
    cleaned = re.sub(r'(?i)direct$', '', cleaned)
    cleaned = cleaned.replace("Grid_", "")

    return cleaned, is_direct


# =========================================================
# 3. .ill Parsing function
# =========================================================
def read_ill_to_8760(filepath, sun_up_indices):
    """
     Read a single  .ill  file and return the complete  8760  time series ( numpy array）
    """
    full_8760 = np.zeros(8760, dtype=np.float32)

    if filepath is None or (not os.path.exists(filepath)):
        return full_8760

    if os.path.getsize(filepath) < 5:
        return full_8760

    try:
        df_raw = pd.read_csv(
            filepath,
            sep=r'\s+',
            comment='#',
            header=None,
            on_bad_lines='skip',
            engine='c'
        )
        if df_raw.empty:
            return full_8760

        mat = df_raw.values.astype(np.float32)
        mat[mat < 0] = 0

        hourly_series = mat.mean(axis=0)[-len(sun_up_indices):]

        if len(hourly_series) != len(sun_up_indices):
            return full_8760

        full_8760[np.array(sun_up_indices, dtype=int)] = hourly_series
        return full_8760

    except Exception:
        return full_8760


def parse_face_pair_worker(args):
    """
     Parse one  face  for  total / direct  with two result sets 
    """
    face_id, total_path, direct_path, sun_up_indices = args

    total_8760 = read_ill_to_8760(total_path, sun_up_indices)
    direct_8760 = read_ill_to_8760(direct_path, sun_up_indices)

    # Numerical safeguard: direct must not exceed total
    direct_8760 = np.minimum(direct_8760, total_8760)
    nondirect_8760 = np.maximum(total_8760 - direct_8760, 0)

    annual_total_kwh_m2 = float(total_8760.sum() / 1000.0)
    annual_direct_kwh_m2 = float(direct_8760.sum() / 1000.0)
    annual_nondirect_kwh_m2 = float(nondirect_8760.sum() / 1000.0)

    return (
        face_id,
        total_8760,
        direct_8760,
        nondirect_8760,
        annual_total_kwh_m2,
        annual_direct_kwh_m2,
        annual_nondirect_kwh_m2
    )


# =========================================================
# 4. Read EPW， Generate only WEA
# =========================================================
print("Generating WEA weather file...")
epw = EPW(epw_file)
epw.to_wea(wea_file)

# =========================================================
# 5. read GeoJSON， Construct geometry
# =========================================================
transformer = Transformer.from_crs("epsg:4326", f"epsg:{epsg_local}", always_xy=True)
transformer_inv = Transformer.from_crs(f"epsg:{epsg_local}", "epsg:4326", always_xy=True)

with open(geojson_file, 'r', encoding='utf-8') as f:
    geo_data = json.load(f)

hb_faces = []
sensor_grids = []
base_x, base_y = None, None

print("Parsing GeoJSON and constructing 3D model...")

for feature_idx, feature in enumerate(tqdm(geo_data['features'], desc="Parse building models")):
    raw_height = feature['properties'].get('height', None)
    if raw_height is None:
        continue
    try:
        height = float(raw_height)
        if height <= 1.0:
            continue
    except Exception:
        continue

    safe_bldg_id = f"Bldg_{feature_idx:03d}"

    ring = feature['geometry']['coordinates'][0]
    if len(ring) > 0 and isinstance(ring[0], list) and isinstance(ring[0][0], list):
        ring = ring[0]

    local_points = []
    for pt in ring:
        lon, lat = pt[0], pt[1]
        x, y = transformer.transform(lon, lat)
        if base_x is None:
            base_x, base_y = x, y
        local_points.append((x - base_x, y - base_y))

    if len(local_points) < 3:
        continue

    pts_for_centroid = local_points[:-1]
    cx = sum(p[0] for p in pts_for_centroid) / len(pts_for_centroid)
    cy = sum(p[1] for p in pts_for_centroid) / len(pts_for_centroid)

    # ---------------------- roof ----------------------
    try:
        roof_pts = [Point3D(p[0], p[1], height) for p in pts_for_centroid]
        lb_roof = Face3D(roof_pts)
        if lb_roof.area >= 2.0:
            if lb_roof.normal.z < 0:
                lb_roof = lb_roof.flip()

            roof_id = f"{safe_bldg_id}_Roof"
            hb_roof = Face(roof_id, lb_roof)
            hb_roof.display_name = roof_id
            hb_faces.append(hb_roof)

            center_local = lb_roof.center
            true_x, true_y = center_local.x + base_x, center_local.y + base_y
            center_lon, center_lat = transformer_inv.transform(true_x, true_y)

            facade_areas_dict[roof_id] = lb_roof.area
            facade_coords_dict[roof_id] = (center_lat, center_lon)
            facade_type_dict[roof_id] = "roof"
            facade_tilt_dict[roof_id] = normal_to_tilt_deg(lb_roof.normal)
            facade_azimuth_dict[roof_id] = 180.0
            facade_center_xyz_dict[roof_id] = (center_local.x, center_local.y, center_local.z)
            facade_building_height_dict[roof_id] = height
            facade_building_id_dict[roof_id] = safe_bldg_id
            facade_orientation_label_dict[roof_id] = "Roof"

            center_pt = center_local.move(lb_roof.normal * 0.1)
            try:
                grid_roof = SensorGrid(f"Grid_{roof_id}", [center_pt], [lb_roof.normal])
            except Exception:
                from honeybee_radiance.sensor import Sensor
                grid_roof = SensorGrid(f"Grid_{roof_id}", [Sensor(center_pt, lb_roof.normal)])

            grid_roof.display_name = grid_roof.identifier
            sensor_grids.append(grid_roof)

    except Exception:
        pass

    # ---------------------- wall ----------------------
    for i in range(len(local_points) - 1):
        p1, p2 = local_points[i], local_points[i + 1]
        if p1 == p2:
            continue

        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if dist < 1.0:
            continue

        pt1, pt2 = Point3D(p1[0], p1[1], 0), Point3D(p2[0], p2[1], 0)
        pt3, pt4 = Point3D(p2[0], p2[1], height), Point3D(p1[0], p1[1], height)

        try:
            lb_wall = Face3D([pt1, pt2, pt3, pt4])
            if lb_wall.area < 2.0:
                continue

            face_center = lb_wall.center
            if (lb_wall.normal.x * (face_center.x - cx) + lb_wall.normal.y * (face_center.y - cy)) < 0:
                lb_wall = lb_wall.flip()

            orient = get_orientation_label(lb_wall.normal)
            facade_id = f"{safe_bldg_id}_Wall_{orient}_{i}"

            hb_wall = Face(facade_id, lb_wall)
            hb_wall.display_name = facade_id
            hb_faces.append(hb_wall)

            center_local = lb_wall.center
            true_x, true_y = center_local.x + base_x, center_local.y + base_y
            center_lon, center_lat = transformer_inv.transform(true_x, true_y)

            facade_areas_dict[facade_id] = lb_wall.area
            facade_coords_dict[facade_id] = (center_lat, center_lon)
            facade_type_dict[facade_id] = "wall"
            facade_tilt_dict[facade_id] = normal_to_tilt_deg(lb_wall.normal)
            facade_azimuth_dict[facade_id] = normal_to_azimuth_deg(lb_wall.normal)
            facade_center_xyz_dict[facade_id] = (center_local.x, center_local.y, center_local.z)
            facade_building_height_dict[facade_id] = height
            facade_building_id_dict[facade_id] = safe_bldg_id
            facade_orientation_label_dict[facade_id] = orient

            center_pt = center_local.move(lb_wall.normal * 0.1)
            try:
                grid = SensorGrid(f"Grid_{facade_id}", [center_pt], [lb_wall.normal])
            except Exception:
                from honeybee_radiance.sensor import Sensor
                grid = SensorGrid(f"Grid_{facade_id}", [Sensor(center_pt, lb_wall.normal)])

            grid.display_name = grid.identifier
            sensor_grids.append(grid)

        except Exception:
            pass

print(f"Model constructed; total {len(hb_faces)} groups required: face，context sensors {len(sensor_grids)} items.")
del geo_data
gc.collect()

# =========================================================
# 6. Create database
# =========================================================
geojson_basename = os.path.splitext(os.path.basename(geojson_file))[0]
db_filename = f"{geojson_basename}.db"
db_path = os.path.join(db_dir, db_filename)

print(f"Target database:{db_path}")

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS facades_metadata (
    facade_id TEXT PRIMARY KEY,
    building_id TEXT,
    face_type TEXT,
    face_label TEXT,
    orientation_label TEXT,
    orientation_cn TEXT,
    area_m2 REAL,
    tilt_deg REAL,
    azimuth_deg REAL,
    center_x REAL,
    center_y REAL,
    center_z REAL,
    building_height REAL,
    latitude REAL,
    longitude REAL
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS irradiance_timeseries (
    facade_id TEXT PRIMARY KEY,
    hourly_total_json TEXT,
    hourly_direct_json TEXT,
    hourly_nondirect_json TEXT,
    annual_total_kwh_m2 REAL,
    annual_direct_kwh_m2 REAL,
    annual_nondirect_kwh_m2 REAL
)
""")

conn.commit()

# Resume calculations
cursor.execute("SELECT facade_id FROM irradiance_timeseries")
completed_ids = {row[0] for row in cursor.fetchall()}
print(f"The database already contains {len(completed_ids)} groups required: face hourly results.")

if completed_ids:
    original_grid_count = len(sensor_grids)
    sensor_grids = [g for g in sensor_grids if g.identifier.replace('Grid_', '') not in completed_ids]
    print(f"Skip completed face，Remaining this run {len(sensor_grids)} / {original_grid_count}")

# Insert first metadata
metadata_rows = []
for face_id, area in facade_areas_dict.items():
    face_type = facade_type_dict[face_id]
    if face_type == "roof":
        face_label = "roof"
        orientation_label = "Roof"
    else:
        orientation_label = facade_orientation_label_dict[face_id]
        face_label = face_id.split("_")[-1]
        face_label = f"wall_{face_label}"

    orientation_cn = orient_map_cn.get(orientation_label, "Unknown")
    lat, lon = facade_coords_dict.get(face_id, (0.0, 0.0))
    cx, cy, cz = facade_center_xyz_dict.get(face_id, (0.0, 0.0, 0.0))

    metadata_rows.append((
        face_id,
        facade_building_id_dict.get(face_id, ""),
        face_type,
        face_label,
        orientation_label,
        orientation_cn,
        round(area, 3),
        round(facade_tilt_dict.get(face_id, 0.0), 3),
        round(facade_azimuth_dict.get(face_id, 180.0), 3),
        round(cx, 3),
        round(cy, 3),
        round(cz, 3),
        round(facade_building_height_dict.get(face_id, 0.0), 3),
        round(lat, 6),
        round(lon, 6),
    ))

cursor.executemany("""
INSERT OR REPLACE INTO facades_metadata (
    facade_id, building_id, face_type, face_label,
    orientation_label, orientation_cn, area_m2,
    tilt_deg, azimuth_deg, center_x, center_y, center_z,
    building_height, latitude, longitude
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
""", metadata_rows)
conn.commit()

if len(sensor_grids) == 0:
    print("All surfaces have been calculated.")
    conn.close()
    sys.exit(0)


# 7. Radiance Batch processing
if __name__ == '__main__':
    total_grids = len(sensor_grids)
    total_batches = math.ceil(total_grids / BATCH_SIZE)

    print(f"Start Radiance annual irradiance simulation; total {total_batches} batches.")

    for batch_idx in range(total_batches):
        start_idx = batch_idx * BATCH_SIZE
        end_idx = min((batch_idx + 1) * BATCH_SIZE, total_grids)
        current_grids = sensor_grids[start_idx:end_idx]

        print(f"\n▶ batch {batch_idx + 1}/{total_batches}：grid {start_idx} ~ {end_idx}")

        urban_model = Model(f"{location}_Batch_{batch_idx}", orphaned_faces=hb_faces)
        urban_model.properties.radiance.sensor_grids = current_grids
        
        # 【 Change 1】: Prefix model filenames with location to prevent overwriting across cities
        model_file = os.path.abspath(f"urban_model_{location}_batch_{batch_idx}.hbjson")
        urban_model.to_hbjson(model_file)

        # 【 Change 2】: Prefix result directories with location to isolate concurrent processes
        project_dir = os.path.abspath(f"sim_results_{location}")
        if os.path.exists(project_dir):
            shutil.rmtree(project_dir, ignore_errors=True)

        recipe = Recipe('annual-irradiance')
        recipe.input_value_by_name('model', model_file)
        recipe.input_value_by_name('wea', wea_file)
        recipe.input_value_by_name('radiance-parameters', RADIANCE_PARAMS)

        run_settings = RecipeSettings(folder=project_dir, workers=RECIPE_WORKERS)

        print("⚡ Start Radiance ray tracing...")
        try:
            recipe.run(settings=run_settings)
        except Exception as e:
            print(f"❌ batch {batch_idx + 1} Execution failed:{e}")
            continue

        sun_up_files = glob.glob(os.path.join(project_dir, "**", "sun-up-hours.txt"), recursive=True)
        if not sun_up_files:
            sun_up_files = glob.glob(os.path.join(project_dir, "**", "hoys.txt"), recursive=True)

        if not sun_up_files:
            print("⚠️ Not found sun-up-hours.txt / hoys.txt，Skip this batch.")
            continue

        with open(sun_up_files[0], 'r') as f:
            sun_up_indices = [int(float(line.strip())) for line in f if line.strip()]

        all_ill_files = glob.glob(os.path.join(project_dir, "**", "Grid_*.ill"), recursive=True)
        file_map = {}

        for fp in all_ill_files:
            face_id, is_direct = get_face_identity_from_filename(fp)
            if face_id not in file_map:
                file_map[face_id] = {'total': None, 'direct': None}
            if is_direct:
                file_map[face_id]['direct'] = fp
            else:
                file_map[face_id]['total'] = fp

        batch_face_ids = [g.identifier.replace("Grid_", "") for g in current_grids]
        task_args = [
            (fid, file_map.get(fid, {}).get('total'), file_map.get(fid, {}).get('direct'), sun_up_indices)
            for fid in batch_face_ids
        ]

        parse_workers = max(1, min(70, multiprocessing.cpu_count() - 2))
        ts_rows = []

        with multiprocessing.Pool(processes=parse_workers) as pool:
            for result in tqdm(
                pool.imap_unordered(parse_face_pair_worker, task_args),
                total=len(task_args),
                desc=f"batch {batch_idx + 1} parse total/direct"
            ):
                if result is None:
                    continue

                (
                    face_id,
                    total_8760,
                    direct_8760,
                    nondirect_8760,
                    annual_total_kwh_m2,
                    annual_direct_kwh_m2,
                    annual_nondirect_kwh_m2
                ) = result

                ts_rows.append((
                    face_id,
                    json.dumps(np.round(total_8760, 2).tolist(), ensure_ascii=False),
                    json.dumps(np.round(direct_8760, 2).tolist(), ensure_ascii=False),
                    json.dumps(np.round(nondirect_8760, 2).tolist(), ensure_ascii=False),
                    round(annual_total_kwh_m2, 4),
                    round(annual_direct_kwh_m2, 4),
                    round(annual_nondirect_kwh_m2, 4)
                ))

        if ts_rows:
            cursor.executemany("""
            INSERT OR REPLACE INTO irradiance_timeseries (
                facade_id, hourly_total_json, hourly_direct_json, hourly_nondirect_json,
                annual_total_kwh_m2, annual_direct_kwh_m2, annual_nondirect_kwh_m2
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, ts_rows)

            conn.commit()
            print(f"✅ batch {batch_idx + 1} Written to the database.")

        # 【 Change 3】: Remove intermediate files to prevent disk inode and storage exhaustion
        if os.path.exists(model_file):
            os.remove(model_file)
        if os.path.exists(project_dir):
            shutil.rmtree(project_dir, ignore_errors=True)
            
        del urban_model
        gc.collect()

    conn.close()
    print(f"\n🎉 Simulation complete; results saved to:{db_path}")
