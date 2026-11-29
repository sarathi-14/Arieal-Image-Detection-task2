"""Aerial Object Classification & Detection source package."""

import os
from pathlib import Path

if "KERAS_HOME" not in os.environ:
    _keras_dir = Path(__file__).resolve().parent.parent / ".keras"
    _keras_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KERAS_HOME"] = str(_keras_dir)
