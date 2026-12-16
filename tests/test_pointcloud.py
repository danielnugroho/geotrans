# -*- coding: utf-8 -*-
"""Point cloud tests (need PDAL and laspy; skipped when either is missing)."""
import io
import contextlib

import numpy as np
import pytest

from conftest import HAVE_PDAL

laspy = pytest.importorskip("laspy")
pytestmark = pytest.mark.skipif(not HAVE_PDAL, reason="PDAL not installed")

import transform_data as T  # noqa: E402
from transform_matrix import params_to_matrix, apply_matrix  # noqa: E402
from params import RPG_LIKE, HELMERT_3D  # noqa: E402


@pytest.fixture
def las12(tmp_path):
    """A small LAS 1.2, point format 2 file (colour, no GPS time)."""
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.scales = [0.001, 0.001, 0.001]
    header.offsets = [0.0, 6000000.0, 0.0]
    las = laspy.LasData(header)
    rng = np.random.default_rng(1)
    n = 2000
    las.x = rng.uniform(413000, 414000, n)
    las.y = rng.uniform(6323000, 6324000, n)
    las.z = rng.uniform(280, 380, n)
    las.classification = rng.integers(1, 7, n).astype(np.uint8)
    las.red = rng.integers(0, 65535, n).astype(np.uint16)
    path = tmp_path / "in.las"
    las.write(path)
    return path


@pytest.mark.parametrize("params", [RPG_LIKE, HELMERT_3D], ids=["2D", "3D"])
def test_coordinates_and_format(las12, tmp_path, params):
    out = tmp_path / "out.las"
    with contextlib.redirect_stdout(io.StringIO()):
        T.transform_pointcloud(str(las12), str(out), dict(params))

    src = laspy.read(las12)
    dst = laspy.read(out)

    # Same LAS version and point format as the input
    assert str(dst.header.version) == "1.2"
    assert dst.header.point_format.id == 2

    # Same points, same attributes, coordinates transformed to within 1 mm
    assert len(dst.points) == len(src.points)
    np.testing.assert_array_equal(dst.classification, src.classification)
    np.testing.assert_array_equal(dst.red, src.red)
    expected = apply_matrix(np.column_stack([src.x, src.y, src.z]), params_to_matrix(params))
    got = np.column_stack([dst.x, dst.y, dst.z])
    assert np.abs(got - expected).max() <= 0.0011
