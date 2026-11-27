#!/usr/bin/env python3
"""Compatibility wrapper for the relocated envelope probe."""
from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "probe" / "envelope_component_probe.py"), run_name="__main__")
