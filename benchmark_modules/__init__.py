from __future__ import annotations

import importlib
from types import ModuleType
from typing import Dict


REQUIRED_FUNCTIONS = {
    "load_examples",
    "build_prompt",
    "prepare_prediction",
    "save_outputs",
    "evaluate",
}


def load_benchmark_module(module_name: str) -> ModuleType:
    module = importlib.import_module(f"{__name__}.{module_name}")
    missing = sorted(name for name in REQUIRED_FUNCTIONS if not callable(getattr(module, name, None)))
    if missing:
        raise RuntimeError(f"Benchmark module {module.__name__} is missing: {missing}")
    return module
