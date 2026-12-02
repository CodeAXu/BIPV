import ast
import gc
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pvlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from pv_function_loader import load_pv_functions, stc_module_power


class PowerAreaTests(unittest.TestCase):
    def variants(self):
        for name in ("Pvlib.py", "predict_new_region.py"):
            yield name, load_pv_functions(ROOT / "scripts" / name)

    def test_stc_is_watts_per_square_metre(self):
        for name, ns in self.variants():
            with self.subTest(script=name):
                module_watts = stc_module_power(ns)
                expected = module_watts / ns["PV_MODULE_AREA_M2"] * ns["PERFORMANCE_RATIO"]
                with patch.object(pvlib.temperature, "sapm_cell", side_effect=lambda *a, **k: np.full(2, 25.0)):
                    actual = ns["pvlib_module_power_density"]([[1000.0, 1000.0]], [25, 25], [1, 1], "roof")
                np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_doubling_area_halves_density(self):
        for name, ns in self.variants():
            for surface in ("roof", "wall"):
                with self.subTest(script=name, surface=surface):
                    p = np.array([[0, 200, 1000], [100, 500, 800]])
                    initial = ns["pvlib_module_power_density"](p, [10, 20, 30], [1, 2, 3], surface)
                    ns["PV_MODULE_AREA_M2"] *= 2
                    doubled = ns["pvlib_module_power_density"](p, [10, 20, 30], [1, 2, 3], surface)
                    np.testing.assert_allclose(doubled, initial / 2, rtol=1e-6)
                    ns["PV_MODULE_AREA_M2"] /= 2
                    self.assertEqual(initial.shape, p.shape)
                    self.assertEqual(initial.dtype, np.float32)

    def test_zero_and_invalid_irradiance(self):
        for name, ns in self.variants():
            with self.subTest(script=name):
                out = ns["pvlib_module_power_density"]([[0, -1, np.nan, np.inf]], [25]*4, [1]*4, "roof")
                np.testing.assert_array_equal(out, np.zeros((1, 4)))

    def test_invalid_area_rejected_even_at_night(self):
        for name, ns in self.variants():
            for area in (0, -1, float("nan"), float("inf")):
                with self.subTest(script=name, area=area):
                    ns["PV_MODULE_AREA_M2"] = area
                    with self.assertRaises(ValueError):
                        ns["pvlib_module_power_density"]([[0]], [25], [1], "roof")

    def test_declared_dimensions_and_module_parameters(self):
        main = load_pv_functions(ROOT / "scripts" / "Pvlib.py")
        self.assertAlmostEqual(main["PV_MODULE_AREA_M2"], 2.08131)
        self.assertAlmostEqual(stc_module_power(main), 333.082322, places=4)
        region = load_pv_functions(ROOT / "scripts" / "predict_new_region.py")
        self.assertAlmostEqual(region["PV_MODULE_AREA_M2"], 1.908795)
        self.assertAlmostEqual(stc_module_power(region), 166.541161, places=4)

    def test_batch_generation_uses_normalized_power_once(self):
        path = ROOT / "scripts" / "Pvlib.py"
        ns = load_pv_functions(path)
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        selected = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "compute_energy_from_coeff"]
        weather = pd.DataFrame({"dni": [0., 100., 500., 800.], "dhi": [0., 50., 80., 100.],
                                "temp_air": [25.]*4, "wind_speed": [1.]*4})
        ns.update({"gc": gc, "BATCH_SIZE": 600, "tqdm": None,
                   "log_step": lambda *a, **k: None,
                   "read_epw_with_pvlib": lambda _: (weather, {}),
                   "assign_hourly_bins_vectorized": lambda _: np.array([None, "test", "test", "test"], dtype=object)})
        exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(path), "exec"), ns)
        frame = pd.DataFrame({"gridID": [1], "grid_lon": [0.], "grid_lat": [0.],
                              "roof_area_direct_calculation": [100.], "facade_area_direct_calculation": [200.],
                              "K_nondir_roof": [1.], "K_nondir_wall": [0.5],
                              "K_dir_roof_test": [0.9], "K_dir_wall_test": [0.4]})
        result, summary = ns["compute_energy_from_coeff"](frame, ["test"], "synthetic.epw")
        for surface, direct, nondirect, area, correction in [("roof", .9, 1., 100., 1.), ("wall", .4, .5, 200., .85)]:
            poa = (direct * weather["dni"].to_numpy() + nondirect * weather["dhi"].to_numpy())[None, :]
            density = ns["pvlib_module_power_density"](poa, weather["temp_air"], weather["wind_speed"], surface)
            expected = float(density.sum()) / 1000. * area * correction
            self.assertAlmostEqual(summary[f"{surface}_energy_kwh"], expected, places=4)
            self.assertAlmostEqual(float(result.loc[0, f"{surface}_yield_kwh"]), expected, places=3)

    def test_all_scripts_parse_without_executing(self):
        for path in (ROOT / "scripts").glob("*.py"):
            with self.subTest(script=path.name):
                ast.parse(path.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
