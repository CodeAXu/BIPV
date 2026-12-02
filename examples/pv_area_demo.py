"""Small synthetic unit demonstration; not a city or manuscript result."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pv_function_loader import load_pv_functions, stc_module_power


def main():
    model = load_pv_functions(ROOT / "scripts" / "Pvlib.py")
    power = model["pvlib_module_power_density"](
        [[0, 200, 600, 1000]], [25, 25, 25, 25], [1, 1, 1, 1], "roof"
    )[0]
    energy_per_m2 = float(power.sum()) / 1000.0
    watts = stc_module_power(model)
    result = {
        "example": "synthetic four one-hour intervals, not annual research data",
        "module_area_m2": model["PV_MODULE_AREA_M2"],
        "stc_module_power_w": watts,
        "stc_module_efficiency": watts / (1000.0 * model["PV_MODULE_AREA_M2"]),
        "system_power_density_w_per_m2": [float(v) for v in power],
        "four_hour_energy_kwh_per_m2": energy_per_m2,
        "four_hour_energy_kwh_for_100_m2": energy_per_m2 * 100.0,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
