# -*- coding: utf-8 -*-
"""
GeoTIFF transformation tests.

The test raster holds a plane: value = a*x + b*y + c (x, y = world coordinates).
Bilinear interpolation reproduces a plane exactly, so after transforming,
every output pixel must hold the plane value of the SOURCE location it came
from. Any error in where pixels are sampled shows up directly as a value error:
with a slope of 1 unit per metre, a 69 mm shift is a 0.069 value error.
"""
import io
import contextlib

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import transform_data as T
from transform_matrix import params_to_matrix, invert_matrix, apply_matrix
from params import ALL, RPG_LIKE

# Plane coefficients: 1 value unit per metre east, 0.5 per metre north
SLOPE_X, SLOPE_Y = 1.0, 0.5
ORIGIN_X, ORIGIN_Y = 413200.0, 6324600.0
RES = 0.5
WIDTH, HEIGHT = 400, 300   # deliberately not square


def plane(x, y):
    return SLOPE_X * (x - ORIGIN_X) + SLOPE_Y * (y - ORIGIN_Y) + 1000.0


@pytest.fixture
def plane_tif(tmp_path):
    path = tmp_path / "in.tif"
    tf = from_origin(ORIGIN_X, ORIGIN_Y, RES, RES)
    cols, rows = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HEIGHT) + 0.5)
    xs, ys = tf.c + cols * RES, tf.f - rows * RES
    data = plane(xs, ys).astype("float64")
    with rasterio.open(path, "w", driver="GTiff", width=WIDTH, height=HEIGHT, count=1,
                       dtype="float64", transform=tf, nodata=-32767,
                       crs="EPSG:28350") as dst:
        dst.write(data, 1)
    return path


def run(inp, out, params):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        T.transform_geotiff(str(inp), str(out), dict(params))


@pytest.mark.parametrize("params", ALL, ids=lambda p: f"{p['mode']}-{p['type']}")
def test_pixels_sampled_from_exact_inverse(plane_tif, tmp_path, params):
    out = tmp_path / "out.tif"
    run(plane_tif, out, params)

    with rasterio.open(out) as ds:
        data = ds.read(1)
        valid = data != ds.nodata
        rows, cols = np.nonzero(valid)
        xs, ys = rasterio.transform.xy(ds.transform, rows, cols)  # pixel centres

    # Where each output pixel truly comes from (exact inverse, at Z = 0)
    world = np.column_stack([xs, ys, np.zeros(len(xs))])
    src_xy = apply_matrix(world, invert_matrix(params_to_matrix(params)))[:, :2]
    expected = plane(src_xy[:, 0], src_xy[:, 1])

    # Most of the raster must be filled, and every value must match the plane.
    assert valid.mean() > 0.95
    error = np.abs(data[valid] - expected)
    assert error.max() < 1e-6, f"max sampling error {error.max():.6f} (value units = metres here)"


def test_old_approximate_inverse_would_fail(plane_tif):
    """
    Guard that this test suite is sensitive enough: the pre-1.2.0 shortcut
    inverse (negate each parameter) is ~69 mm off for RPG-like parameters.
    """
    approx = dict(RPG_LIKE)
    approx.update({'rotation': -approx['rotation'], 'scale': -approx['scale'],
                   'tx': -approx['tx'], 'ty': -approx['ty']})
    pts = np.array([[413300.0, 6324500.0, 0.0]])
    exact = apply_matrix(pts, invert_matrix(params_to_matrix(RPG_LIKE)))
    shortcut = T.transform_coordinates(pts, approx)
    assert np.linalg.norm(exact[0, :2] - shortcut[0, :2]) > 0.05


def test_pure_shift_keeps_size_and_extent(plane_tif, tmp_path):
    shift = {'mode': '2D', 'type': 'helmert', 'tx': 10.0, 'ty': -5.0,
             'scale': 0.0, 'rotation': 0.0, 'cx': 0.0, 'cy': 0.0}
    out = tmp_path / "out.tif"
    run(plane_tif, out, shift)
    with rasterio.open(plane_tif) as a, rasterio.open(out) as b:
        assert (b.width, b.height) == (a.width, a.height)
        assert b.bounds.left == pytest.approx(a.bounds.left + 10.0)
        assert b.bounds.top == pytest.approx(a.bounds.top - 5.0)
        assert (b.read(1) != b.nodata).all()


def test_output_is_not_labelled_with_source_crs(plane_tif, tmp_path):
    out = tmp_path / "out.tif"
    run(plane_tif, out, RPG_LIKE)
    with rasterio.open(out) as ds:
        assert ds.crs is None
