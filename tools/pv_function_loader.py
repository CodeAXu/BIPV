"""Load only numerical PV functions, without running research-file I/O."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib


def load_pv_functions(path):
    path = Path(path)
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    names = {"get_sapm_temperature_params", "pvlib_module_power_density"}
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.startswith(("PV_", "SAPM_")) or name == "PERFORMANCE_RATIO":
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    namespace = {"np": np, "pd": pd, "pvlib": pvlib}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def stc_module_power(namespace):
    n = namespace
    values = pvlib.pvsystem.calcparams_pvsyst(
        effective_irradiance=1000.0, temp_cell=25.0,
        alpha_sc=n["PV_ALPHA_SC"], gamma_ref=n["PV_GAMMA_REF"], mu_gamma=n["PV_MU_GAMMA"],
        I_L_ref=n["PV_IL_REF"], I_o_ref=n["PV_IO_REF"], R_sh_ref=n["PV_RSH_REF"],
        R_sh_0=n["PV_RSH_0"], R_s=n["PV_RS"], cells_in_series=n["PV_CELLS_IN_SERIES"],
        R_sh_exp=n["PV_RSH_EXP"], EgRef=n["PV_EG_REF"],
        irrad_ref=n["PV_IRRAD_REF"], temp_ref=n["PV_TEMP_REF"],
    )
    return float(pvlib.pvsystem.singlediode(*values, method="lambertw")["p_mp"])
