# -*- coding: utf-8 -*-
"""
Transformation Matrix Module
============================

Every transformation this program supports (2D/3D Helmert, 2D/3D affine) is
a *linear* transformation plus a shift. Any such transformation can be written
as ONE 4x4 "homogeneous" matrix M:

    | x' |       | x |
    | y' |  = M  | y |
    | z' |       | z |
    | 1  |       | 1 |

Why this is useful
------------------
1. The INVERSE transformation (target -> source) is simply the matrix inverse,
   numpy.linalg.inv(M). There is no hand-derived formula to get wrong.
   (Before v1.2.0 the GeoTIFF code built the inverse by flipping the sign of
   each parameter, which is mathematically wrong and shifted rasters by
   several centimetres; see the regression tests in tests/.)
2. Transformations can be chained by multiplying matrices: for example
   "output pixel -> output world -> source world -> source pixel" becomes a
   single 3x3 matrix, which makes raster resampling fast.

The parameter files written by get_localization_params.py all use the model

    p' = A (p - c) + c + t

where c is the centre (cx, cy[, cz]), t the translation (tx, ty[, tz]) and A
is either (1 + scale) * R (Helmert) or the affine coefficient matrix.
This module converts that model into a 4x4 matrix.
"""

import numpy as np


def _rotation_2d(theta):
    """2x2 rotation matrix for an angle theta in radians (counter-clockwise)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s,  c]])


def _rotation_3d(omega, phi, kappa):
    """
    3x3 rotation matrix, built exactly as in get_localization_params.py
    (R = Rx(omega) @ Ry(phi) @ Rz(kappa)), so that both modules agree.
    """
    rx = np.array([[1, 0, 0],
                   [0, np.cos(omega), -np.sin(omega)],
                   [0, np.sin(omega),  np.cos(omega)]])
    ry = np.array([[ np.cos(phi), 0, np.sin(phi)],
                   [0, 1, 0],
                   [-np.sin(phi), 0, np.cos(phi)]])
    rz = np.array([[np.cos(kappa), -np.sin(kappa), 0],
                   [np.sin(kappa),  np.cos(kappa), 0],
                   [0, 0, 1]])
    return rx @ ry @ rz


def params_to_matrix(params):
    """
    Build the 4x4 homogeneous matrix for a parameter dictionary, as returned
    by transform_data.read_params().

    In 2D mode the Z coordinate is passed through unchanged (z' = z),
    which is exactly what transform_data.transform_coordinates() does.

    Args:
        params (dict): must contain 'mode' ('2D' or '3D'), 'type'
            ('helmert' or 'affine') and the numeric parameters for that model.

    Returns:
        numpy.ndarray: 4x4 matrix M with p' = M @ [x, y, z, 1].
    """
    mode = params['mode']
    transform_type = params['type']

    if mode == '2D':
        # --- Build the 2x2 linear part A -----------------------------------
        if transform_type == 'helmert':
            a = (1 + params['scale']) * _rotation_2d(params['rotation'])
        elif transform_type == 'affine':
            a = np.array([[params['a11'], params['a12']],
                          [params['a21'], params['a22']]])
        else:
            raise ValueError(f"Unsupported transformation type: {transform_type}")

        c = np.array([params['cx'], params['cy']])
        t = np.array([params['tx'], params['ty']])

        # p' = A p + (c + t - A c)  ->  the shift part of the matrix
        shift = c + t - a @ c

        m = np.eye(4)
        m[:2, :2] = a
        m[:2, 3] = shift
        return m

    if mode == '3D':
        if transform_type == 'helmert':
            a = (1 + params['scale']) * _rotation_3d(params['omega'], params['phi'], params['kappa'])
        elif transform_type == 'affine':
            a = np.array([[params['a11'], params['a12'], params['a13']],
                          [params['a21'], params['a22'], params['a23']],
                          [params['a31'], params['a32'], params['a33']]])
        else:
            raise ValueError(f"Unsupported transformation type: {transform_type}")

        c = np.array([params['cx'], params['cy'], params['cz']])
        t = np.array([params['tx'], params['ty'], params['tz']])
        shift = c + t - a @ c

        m = np.eye(4)
        m[:3, :3] = a
        m[:3, 3] = shift
        return m

    raise ValueError(f"Unsupported transformation mode: {mode}")


def invert_matrix(m):
    """
    Exact inverse of a 4x4 transformation matrix.

    Raises ValueError if the transformation cannot be inverted
    (for example an affine matrix that flattens everything onto a line).
    """
    if abs(np.linalg.det(m)) < 1e-15:
        raise ValueError("Transformation matrix is singular and cannot be inverted")
    return np.linalg.inv(m)


def apply_matrix(coords, m):
    """
    Apply a 4x4 matrix to an (N, 3) array of points.

    Args:
        coords (numpy.ndarray): N x 3 array of X, Y, Z.
        m (numpy.ndarray): 4x4 matrix.

    Returns:
        numpy.ndarray: N x 3 array of transformed points.
    """
    coords = np.asarray(coords, dtype=np.float64)
    # Rotate/scale part, then add the shift. Written this way to avoid
    # building an N x 4 array of ones for large point clouds.
    return coords @ m[:3, :3].T + m[:3, 3]


def xy_matrix(m, z=0.0):
    """
    Reduce a 4x4 matrix to the 3x3 matrix that maps (x, y, 1) -> (x', y', 1)
    on the horizontal plane Z = z.

    Rasters (GeoTIFF) are 2D, so this is what is used to move them. In 2D mode
    it is exact. In 3D mode the result depends on the chosen elevation z,
    because a 3D rotation mixes Z into X and Y (for small tilt angles the
    effect is tiny).
    """
    out = np.eye(3)
    out[:2, :2] = m[:2, :2]
    out[:2, 2] = m[:2, 3] + m[:2, 2] * z
    return out


def affine_to_matrix(aff):
    """Convert a rasterio/affine.Affine object into a 3x3 numpy matrix."""
    return np.array([[aff.a, aff.b, aff.c],
                     [aff.d, aff.e, aff.f],
                     [0.0, 0.0, 1.0]])
