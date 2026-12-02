"""Portable locations for the merged research scripts."""

import os
from pathlib import Path


def work_path(relative):
    root = Path(os.environ.get("BIPV_WORK_DIR", Path(__file__).resolve().parents[1] / "work"))
    return str(root.expanduser().resolve() / relative)


def analysis_path():
    bundled_data = Path(__file__).resolve().parents[1] / "data" / "workbooks"
    return Path(os.environ.get("BIPV_ANALYSIS_DIR", bundled_data)).expanduser().resolve()
