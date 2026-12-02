import os
import sys
import json
import sqlite3
from project_paths import work_path
import pandas as pd
import numpy as np
import pvlib
from pvlib import location, pvsystem, temperature, modelchain, iotools
try:
    from tqdm import tqdm 
except ImportError:
    print("Please install tqdm library: pip install tqdm")
    sys.exit(1)

# ==========================================
# 1. Configure file paths and database connection
# ==========================================
epw_file = work_path("data/graz.epw")
db_path = work_path("DataBase/graz.db")

if not os.path.exists(db_path):
    print(f"❌ Database file not found: {db_path}，Check that the ray-tracing script has finished.")
    sys.exit(1)

print("▶ Connecting to SQLite database and initializing tables...")
conn = sqlite3.connect(db_path)
cursor = conn.cursor()


try:
    cursor.execute("ALTER TABLE facades_metadata ADD COLUMN annual_pv_yield_kwh REAL")
except sqlite3.OperationalError:
    pass 

cursor.execute('''
    CREATE TABLE IF NOT EXISTS pv_yield_timeseries (
        facade_id TEXT PRIMARY KEY,
        hourly_pv_yield_json TEXT
    )
''')
conn.commit()


print("▶ Loading EPW weather conditions and building-feature metadata...")
meta_df = pd.read_sql("SELECT * FROM facades_metadata", conn)

epw_data, epw_meta = iotools.read_epw(epw_file)
times_8760 = epw_data.index
temp_air = epw_data['temp_air'].values
wind_speed = epw_data['wind_speed'].values

site = location.Location(latitude=30.26, longitude=120.10, tz='Asia/Shanghai', altitude=10)

print("▶ Configuring PV modules and microinverters...")
cec_modules = pvsystem.retrieve_sam('CECMod')
cec_inverters = pvsystem.retrieve_sam('CECInverter')

module_name = 'Canadian_Solar_Inc__CS6K_275M'
if module_name not in cec_modules.columns:
    module_name = [m for m in cec_modules.columns if 'Mono-c-Si' in str(cec_modules[m].get('Technology', ''))][0]
    
module_params = cec_modules[module_name]
module_area = module_params['A_c'] 

micro_inverters = [name for name in cec_inverters.columns if 'MICRO' in name.upper()]
if len(micro_inverters) > 0:
    inverter_name = micro_inverters[0] 
else:
    inverter_name = cec_inverters.columns[0] 

inverter_params = cec_inverters[inverter_name].copy()
inverter_params['Paco'] = 1000.0 
inverter_params['Pdco'] = 1050.0 

temp_model_params = temperature.TEMPERATURE_MODEL_PARAMETERS['sapm']['insulated_back_glass_polymer']

single_panel_system = pvsystem.PVSystem(
    module_parameters=module_params,
    inverter_parameters=inverter_params,
    temperature_model_parameters=temp_model_params,
    modules_per_string=1, 
    strings_per_inverter=1
)

mc_config = {
    'aoi_model': 'no_loss',        
    'spectral_model': 'no_loss',   
    'temperature_model': 'sapm',   
    'losses_model': 'pvwatts',     
    'solar_position_method': 'nrel_numpy', 
}
mc = modelchain.ModelChain(single_panel_system, site, **mc_config)

# ==========================================
# 4. Run facade engineering simulation and write results to the database
# ==========================================
print("\n🚀 Starting city-wide BIPV engineering-potential simulation (streaming database version)...")

packing_factor = 1
results = []
db_timeseries_batch = []
db_metadata_update_batch = []
BATCH_SIZE = 10  # Write results after every 10,000 surfaces to limit memory use and preserve progress

for idx, row in tqdm(meta_df.iterrows(), total=len(meta_df), desc="Calculation progress"):
    # 【 Note] Database columns already use English names
    facade_id = row['facade_id']
    facade_area = row['area_m2']
    
    num_panels = int((facade_area * packing_factor) / module_area)
    actual_pv_area = num_panels * module_area
    
    # Dynamically retrieve this surface's 8760 irradiance array from the second table. (0 memory use )
    cursor.execute("SELECT hourly_rad_json FROM irradiance_timeseries WHERE facade_id=?", (facade_id,))
    rad_row = cursor.fetchone()
    
    if rad_row is None or num_panels == 0:
        results.append({
            "Facade_ID": facade_id,
            "building_id": row['chinese_name'],
            "orientation": row['orientation'],
            "total_facade_area(m2)": facade_area,
            "pv_coverage_area(m2)": 0.0,
            "panel_count": 0,
            "installed_capacity(kWp)": 0.0,
            "annual_surface_generation(kWh)": 0.0,
            "generation_per_facade_area(kWh/m2)": 0.0,
            "generation_per_pv_area(kWh/m2)": 0.0
        })
        continue

    # Convert JSON back to 8760 floating-point array
    effective_irr = np.array(json.loads(rad_row[0]))

    weather_df = pd.DataFrame({
        'effective_irradiance': effective_irr,
        'temp_air': temp_air,
        'wind_speed': wind_speed
    }, index=times_8760)

    try:
        mc.run_model_from_effective_irradiance(weather_df)
        
        ac_power_w = mc.results.ac.fillna(0)
        ac_power_w[ac_power_w < 0] = 0 
        
        single_panel_annual_yield = ac_power_w.sum() / 1000.0
        
        total_facade_yield = single_panel_annual_yield * num_panels
        total_capacity_kw = (module_params['STC'] * num_panels) / 1000.0
        
        yield_per_facade_m2 = total_facade_yield / facade_area
        yield_per_pv_m2 = total_facade_yield / actual_pv_area
        
        results.append({
            "Facade_ID": facade_id,
            "building_id": row['chinese_name'],
            "orientation": row['orientation'],
            "total_facade_area(m2)": round(facade_area, 2),
            "pv_coverage_area(m2)": round(actual_pv_area, 2),
            "panel_count": num_panels,
            "installed_capacity(kWp)": round(total_capacity_kw, 2),
            "annual_surface_generation(kWh)": round(total_facade_yield, 2),
            "generation_per_facade_area(kWh/m2)": round(yield_per_facade_m2, 2),
            "generation_per_pv_area(kWh/m2)": round(yield_per_pv_m2, 2)
        })
        
        # --- Prepare data for database storage ---
        # 1. Learning target: update the first table ( value first, ID last, to match UPDATE)
        db_metadata_update_batch.append((round(total_facade_yield, 2), facade_id))
        
        # 2. detailed 8760 generation profiles: pack into the third table
        # Multiply generation by panel count to recover the surface's total generation profile
        total_ac_power_w = ac_power_w * num_panels
        db_timeseries_batch.append((facade_id, json.dumps(total_ac_power_w.round(2).tolist())))
        
        # --- Commit the database transaction when the batch is full ---
        if len(db_timeseries_batch) >= BATCH_SIZE:
            cursor.executemany("UPDATE facades_metadata SET annual_pv_yield_kwh=? WHERE facade_id=?", db_metadata_update_batch)
            cursor.executemany("INSERT OR REPLACE INTO pv_yield_timeseries (facade_id, hourly_pv_yield_json) VALUES (?, ?)", db_timeseries_batch)
            conn.commit()
            db_metadata_update_batch = []
            db_timeseries_batch = []
            
    except Exception as e:
        print(f"\n⚠️ calculate {facade_id} failed: {e}")

# After the loop, save the remaining records
if len(db_timeseries_batch) > 0:
    cursor.executemany("UPDATE facades_metadata SET annual_pv_yield_kwh=? WHERE facade_id=?", db_metadata_update_batch)
    cursor.executemany("INSERT OR REPLACE INTO pv_yield_timeseries (facade_id, hourly_pv_yield_json) VALUES (?, ?)", db_timeseries_batch)
    conn.commit()

# Close the database connection safely
conn.close()

# ==========================================
# 5. Aggregate and export results ( Also export a separate file for inspection: CSV)
# ==========================================
results_df = pd.DataFrame(results)

detail_csv_path = "city-wide_engineering_facade_generation_details.csv"
results_df.to_csv(detail_csv_path, index=False, encoding='utf-8-sig')

summary_by_orientation = results_df.groupby('orientation').agg(
    Include_facade_count=('Facade_ID', 'count'),
    total_facade_area_m2=('total_facade_area(m2)', 'sum'),
    actual_pv_area_m2=('pv_coverage_area(m2)', 'sum'),
    total_installed_capacity_kWp=('installed_capacity(kWp)', 'sum'),
    annual_total_generation_kWh=('annual_surface_generation(kWh)', 'sum')
).reset_index()

summary_by_orientation['generation_potential_per_facade_area(kWh/m2)'] = (summary_by_orientation['annual_total_generation_kWh'] / summary_by_orientation['total_facade_area_m2']).round(2)
summary_by_orientation['actual_yield_per_pv_area(kWh/m2)'] = (summary_by_orientation['annual_total_generation_kWh'] / summary_by_orientation['actual_pv_area_m2']).fillna(0).round(2)

summary_by_orientation = summary_by_orientation.sort_values(by='annual_total_generation_kWh', ascending=False)

summary_csv_path = "city-wide_engineering_generation_by_orientation.csv"
summary_by_orientation.to_csv(summary_csv_path, index=False, encoding='utf-8-sig')

print("\n🎉 Generation simulation under engineering constraints completed; all results saved to the database.")
print("=" * 70)
print(f"🏙️ usable installed capacity: {results_df['installed_capacity(kWp)'].sum():,.2f} kWp")
print(f"⚡ annual system generation: {results_df['annual_surface_generation(kWh)'].sum():,.2f} kWh")
print("=" * 70)
print("\n👇 Preview of unit-area yields by orientation:")
preview_cols = ['orientation', 'Include_facade_count', 'total_installed_capacity_kWp', 'generation_potential_per_facade_area(kWh/m2)', 'actual_yield_per_pv_area(kWh/m2)']
print(summary_by_orientation[preview_cols].to_string(index=False))
