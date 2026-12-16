# -*- coding: utf-8 -*-
"""Tests for the 4x4 matrix form of the transformations."""
import numpy as np
import pytest

import transform_data as T
from transform_matrix import params_to_matrix, invert_matrix, apply_matrix
from params import ALL

RNG = np.random.default_rng(42)
POINTS = np.column_stack([RNG.uniform(412000, 415000, 500),
                          RNG.uniform(6322000, 6325000, 500),
                          RNG.uniform(250, 400, 500)])


@pytest.mark.parametrize("params", ALL, ids=lambda p: f"{p['mode']}-{p['type']}")
def test_matrix_matches_transform_coordinates(params):
    """The matrix must give exactly the same result as the original formula."""
    expected = T.transform_coordinates(POINTS, params)
    got = apply_matrix(POINTS, params_to_matrix(params))
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)  # 1 micrometre


@pytest.mark.parametrize("params", ALL, ids=lambda p: f"{p['mode']}-{p['type']}")
def test_inverse_round_trip(params):
    """Forward then inverse must return the original points."""
    m = params_to_matrix(params)
    back = apply_matrix(apply_matrix(POINTS, m), invert_matrix(m))
    np.testing.assert_allclose(back, POINTS, rtol=0, atol=1e-6)


def test_singular_matrix_is_rejected():
    flat = {'mode': '2D', 'type': 'affine', 'tx': 0, 'ty': 0,
            'a11': 1, 'a12': 2, 'a21': 2, 'a22': 4, 'cx': 0, 'cy': 0}
    with pytest.raises(ValueError):
        invert_matrix(params_to_matrix(flat))
