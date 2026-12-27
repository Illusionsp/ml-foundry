from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODULES = [
    "01_linear_and_glm_models",
    "02_probabilistic_and_margin",
    "03_instance_and_neighbor_models",
    "04_trees_and_bagging",
    "05_gradient_boosting_production",
    "06_clustering_and_segmentation",
    "07_dimensionality_and_manifolds",
    "08_anomaly_and_association",
    "09_time_series_forecasting",
    "10_calibration_and_meta_ensembles",
    "11_deep_learning_and_rl",
]


def load_pipeline(module_name: str) -> ModuleType:
    """Import a module's pipeline.py without executing main()."""
    cache_key = f"ml_foundry_test_{module_name}"
    if cache_key in sys.modules:
        return sys.modules[cache_key]
    path = ROOT / module_name / "pipeline.py"
    spec = importlib.util.spec_from_file_location(cache_key, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[cache_key] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def module_names() -> list[str]:
    return MODULES
