"""Compatibility entry point for the installed data engine."""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
_implementation = importlib.import_module("llm_lab.data.v2.gen02_sources")

sys.modules[__name__] = _implementation
