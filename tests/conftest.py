# -*- coding: utf-8 -*-
"""
Shared test setup.

The program's modules live in src/ and import each other by plain name
(e.g. "from transform_matrix import ..."), so src/ is put on the import path.

PDAL is only needed for point clouds and is hard to install outside conda.
If it is missing, a dummy module is registered so the other modules can still
be imported; the point cloud tests then skip themselves.
"""
import sys
import types
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

try:
    import pdal  # noqa: F401
    HAVE_PDAL = True
except ImportError:
    HAVE_PDAL = False
    sys.modules["pdal"] = types.ModuleType("pdal")
