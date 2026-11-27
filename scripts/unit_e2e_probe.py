#!/usr/bin/env python3
"""Compatibility wrapper for the relocated unit end-to-end probe."""
from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "verify" / "unit_e2e_probe.py"), run_name="__main__")
