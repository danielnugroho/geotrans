# -*- coding: utf-8 -*-
"""
Example parameter sets used by the tests.

RPG_LIKE has the same size of shift, scale and rotation as a real
MGA94 -> local grid transformation (about 200 m, 338 ppm, 10 arc-seconds).
It is the case in which the old GeoTIFF code shifted rasters by ~69 mm.
"""

RPG_LIKE = {
    'mode': '2D', 'type': 'helmert',
    'tx': -138.790573, 'ty': -145.399802,
    'scale': 0.000338, 'rotation': -0.000047,
    'cx': 414919.692469, 'cy': 6321300.271538,
}

AFFINE_2D = {
    'mode': '2D', 'type': 'affine',
    'tx': 25.0, 'ty': -40.0,
    'a11': 1.0004, 'a12': 0.0021, 'a21': -0.0018, 'a22': 0.9993,
    'cx': 413500.0, 'cy': 6323800.0,
}

HELMERT_3D = {
    'mode': '3D', 'type': 'helmert',
    'tx': -140.665193, 'ty': -144.597055, 'tz': -0.197519,
    'scale': 0.000336, 'omega': -0.000001, 'phi': 0.000004, 'kappa': -0.000047,
    'cx': 409144.874383, 'cy': 6322844.403056, 'cz': -337.332710,
}

AFFINE_3D = {
    'mode': '3D', 'type': 'affine',
    'tx': 10.0, 'ty': 20.0, 'tz': 0.5,
    'a11': 1.0002, 'a12': 0.001, 'a13': 0.0,
    'a21': -0.001, 'a22': 0.9998, 'a23': 0.0,
    'a31': 0.00001, 'a32': -0.00002, 'a33': 1.0001,
    'cx': 413500.0, 'cy': 6323800.0, 'cz': 300.0,
}

ALL = [RPG_LIKE, AFFINE_2D, HELMERT_3D, AFFINE_3D]
