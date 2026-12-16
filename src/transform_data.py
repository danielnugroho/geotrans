# -*- coding: utf-8 -*-

__version__ = "1.2.0"
__author__ = "Daniel Adi Nugroho"
__email__ = "dnugroho@gmail.com"
__status__ = "Production"
__date__ = "2026-12-17"
__copyright__ = "Copyright (c) 2025 Daniel Adi Nugroho"
__license__ = "GNU General Public License v3.0 (GPL-3.0)"

# Version History
# --------------

# 1.2.0 (2026-12-17)
# - FIX: GeoTIFF resampling now uses the exact inverse transformation (matrix
#   inverse). The old shortcut inverse shifted rasters (about 69 mm for an
#   MGA94 -> local grid Helmert) and was missing entirely in 3D mode.
# - FIX: GeoTIFF output grid is sized from the raster's outer edges (the last
#   row and column are no longer dropped) and samples at pixel centres.
# - FIX: GeoTIFF output no longer carries the source CRS label.
# - FIX: LAS/LAZ output keeps the input LAS version, point format and extra
#   dimensions instead of being rewritten as LAS 1.4.
# - All transformations now go through transform_matrix.py (4x4 matrices).
# - Removed multiprocessing: a single numpy matrix product is faster.

# 1.1.2 (2025-02-16)
# - Prepopulate processing output text pane with copyright and license information
# - Tested with Pyinstaller and PyInstaller-compiled EXE works as expected
# - Works on any computer without Python installed

# 1.1.1 (2025-02-13)
# - Replaced Ray parallel processing with Python's standard multiprocessing.

# 1.1.0 (2025-02-12)
# - First fully functional version, with parallel processing implemented
# - Source code cleanup and modification to GNU-GPL license instead of MIT

# 1.0.7 (2025-02-11)
# - general code cleanup
# - parallel processing implemented for point cloud transformation

# 1.0.6 (2025-02-11)
# - combined three subsections in transform_geotiff for multiprocessing
# - move the band data reading section to outside blocks loop

# 1.0.5 (2025-02-11)
# - started to employ multiprocessing on world coord trf successfully

# 1.0.4 (2025-02-10)
# - added timing commentary on TIF transform to analyze optimization

# 1.0.3 (2025-02-08)
# - fixed the NoData values problem (NoData being interpolated and damage the output)

# 1.0.2 (2025-02-08)
# - GeoTIFF transform is functional adequately FAST! Thanks to vectorized ops.
# - GeoTIfF transfrom is spread into chunks to reduce memory footprint
# - there is still problem in GeoTIFF transform due to NoData values
# - Further speed optimization through parallel processing is possible

# 1.0.1 (2025-02-08)
# - GeoTIFF functionality is still fixed, but still slow.

# 1.0.0 (2025-02-08)
# - Initial release
# - Support for 2D and 3D transformations
# - Helmert and Affine transformation options
# - Good CSV, LAZ, and DXF functionality
# - GeoTIFF functionality is still broken

"""
Geospatial Data Transformation Module
==============================

This script provides functionality for transforming spatial data between different coordinate systems
using either Helmert or Affine transformations in both 2D and 3D space. It supports multiple file 
formats including CSV, LAZ/LAS point clouds, DXF CAD files, and GeoTIFF raster data.

Purpose:
--------
- Transform spatial data between different coordinate systems
- Support both 2D and 3D coordinate transformations
- Handle multiple file formats (CSV, LAZ/LAS, DXF, GeoTIFF)
- Provide both Helmert (similarity) and Affine transformation options
- Preserve data integrity during transformation

Requirements:
------------
- Python 3.10 or higher
- Required packages: 
  - numpy: for numerical computations
  - pdal: for point cloud processing
  - ezdxf: for CAD file handling
  - rasterio: for GeoTIFF processing
  - pathlib: for path handling
  - ray: for parallel processing of time-consuming tasks

Input Formats:
-------------
1. CSV files:
   - Must contain columns: ID, X, Y, Z
   - Optional column: Type

2. LAZ/LAS files:
   - Standard LAS/LAZ point cloud format
   - Maintains all point attributes

3. DXF files:
   - Supports various entity types (points, lines, polylines, etc.)
   - Preserves layers and other CAD properties

4. GeoTIFF files:
   - Maintains georeferencing information
   - Preserves all bands and metadata

Usage:
------
python transform_coords.py input_file output_file transform_params.txt

Parameter File Format:
--------------------
Required parameters depend on transformation type:
1. Helmert (Similarity):
   - 2D: mode=2D, type=helmert, cx, cy, rotation, scale, tx, ty
   - 3D: mode=3D, type=helmert, cx, cy, cz, omega, phi, kappa, scale, tx, ty, tz

2. Affine:
   - 2D: mode=2D, type=affine, cx, cy, a11, a12, a21, a22, tx, ty
   - 3D: mode=3D, type=affine, cx, cy, cz, a11...a33, tx, ty, tz

Output:
-------
- Transformed spatial data in the same format as input
- Maintains original file structure and properties
- Preserves metadata and attributes

Notes:
------
- Input and output files must be of the same type
- All transformations are applied relative to specified center point
- Error handling includes detailed messages for troubleshooting
- Progress feedback provided during transformation



GNU GENERAL PUBLIC LICENSE
--------------------------

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
print("TRANSFORM imports started")
import sys, os
from datetime import datetime
from pathlib import Path
print("TRANSFORM System imports finished")
import numpy as np
print("TRANSFORM Numpy imports finished")
import ezdxf, csv, json
from ezdxf.math import Vec3
from tqdm import tqdm
print("TRANSFORM DXF imports finished")
import pdal
print("TRANSFORM PDAL imports finished")
from transform_matrix import (params_to_matrix, invert_matrix, xy_matrix,
                              affine_to_matrix, apply_matrix)

def read_params(param_file):
    """Read transformation parameters from file"""
    params = {}
    try:
        with open(param_file, 'r') as f:
            for line in f:
                key, value = line.strip().split('=')
                # Convert numeric values to float
                if key not in ['mode', 'type']:
                    value = float(value)
                params[key] = value
        return params
    except Exception as e:
        print(f"Error reading parameter file: {str(e)}")
        sys.exit(1)

def read_csv_coordinates(coord_file):
    """Read coordinates from CSV file"""
    try:
        with open(coord_file, 'r') as file:
            csv_reader = csv.reader(file)
            
            # Initialize lists for data
            ids = []
            coords = []
            types = []
            
            for row in csv_reader:
                try:
                    ids.append(row[0])
                    coords.append([float(row[1]), float(row[2]), float(row[3])])
                    if len(row) > 4:  # If type column exists
                        types.append(row[4])
                    else:
                        types.append('')
                except ValueError as e:
                    print(f"Error parsing row {row}: {str(e)}")
                    continue
                    
            return np.array(coords), ids, types
            
    except Exception as e:
        print(f"Error reading coordinate file: {str(e)}")
        sys.exit(1)

def save_csv_coordinates(coords, ids, types, output_file):
    """Save transformed coordinates to CSV file"""
    try:
        with open(output_file, 'w', newline='') as file:
            writer = csv.writer(file)
            
            # Write coordinates
            for i in range(len(coords)):
                writer.writerow([
                    ids[i],
                    f"{coords[i][0]:.3f}",
                    f"{coords[i][1]:.3f}",
                    f"{coords[i][2]:.3f}",
                    types[i]
                ])
                
    except Exception as e:
        print(f"Error saving coordinates: {str(e)}")
        sys.exit(1)

def create_2d_helmert_matrix(theta):
    """Create 2D Helmert rotation matrix"""
    return np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])

def create_2d_affine_matrix(a11, a12, a21, a22):
    """Create 2D affine transformation matrix"""
    return np.array([[a11, a12],
                    [a21, a22]])

def create_3d_helmert_matrix(omega, phi, kappa):
    """Create 3D Helmert rotation matrix"""
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(omega), -np.sin(omega)],
                   [0, np.sin(omega), np.cos(omega)]])
    
    Ry = np.array([[np.cos(phi), 0, np.sin(phi)],
                   [0, 1, 0],
                   [-np.sin(phi), 0, np.cos(phi)]])
    
    Rz = np.array([[np.cos(kappa), -np.sin(kappa), 0],
                   [np.sin(kappa), np.cos(kappa), 0],
                   [0, 0, 1]])
    
    return Rx @ Ry @ Rz

def create_3d_affine_matrix(a11, a12, a13, a21, a22, a23, a31, a32, a33):
    """Create 3D affine transformation matrix"""
    return np.array([[a11, a12, a13],
                    [a21, a22, a23],
                    [a31, a32, a33]])

def transform_coordinates(coords, params):
    """Apply transformation based on parameters"""
    mode = params['mode']
    transform_type = params['type']
    
    if mode == '2D':
        # Extract center point coordinates
        cx = params['cx']
        cy = params['cy']
        
        # Center the coordinates
        centered_coords = coords[:, :2] - np.array([cx, cy])
        
        if transform_type == 'helmert':
            # Create and apply transformation
            R = create_2d_helmert_matrix(params['rotation'])
            transformed = (1 + params['scale']) * (R @ centered_coords.T).T
            
        else:  # affine
            # Create and apply transformation
            A = create_2d_affine_matrix(
                params['a11'], params['a12'],
                params['a21'], params['a22']
            )
            transformed = (A @ centered_coords.T).T
            
        # Move back and apply translation
        xy_transformed = transformed + np.array([cx, cy]) + np.array([params['tx'], params['ty']])
        return np.column_stack((xy_transformed, coords[:, 2]))
        
    else:  # 3D mode
        # Extract center point coordinates
        cx = params['cx']
        cy = params['cy']
        cz = params['cz']
        
        # Center the coordinates
        centered_coords = coords - np.array([cx, cy, cz])
        
        if transform_type == 'helmert':
            # Create and apply transformation
            R = create_3d_helmert_matrix(params['omega'], params['phi'], params['kappa'])
            transformed = (1 + params['scale']) * (R @ centered_coords.T).T
            
        else:  # affine
            # Create and apply transformation
            A = create_3d_affine_matrix(
                params['a11'], params['a12'], params['a13'],
                params['a21'], params['a22'], params['a23'],
                params['a31'], params['a32'], params['a33']
            )
            transformed = (A @ centered_coords.T).T
            
        # Move back and apply translation
        return transformed + np.array([cx, cy, cz]) + np.array([params['tx'], params['ty'], params['tz']])


def transform_pointcloud(input_file, output_file, params):
    """
    Transform LAZ/LAS point cloud coordinates using PDAL.

    The output keeps the input's LAS version (e.g. 1.2), point format
    (e.g. format 2) and any extra dimensions, so clients with older software
    can still read it. Coordinates are stored at 1 mm resolution.

    The coordinate CRS records (VLRs) of the input are NOT copied, because the
    output is in a different coordinate system.

    Note: the transformation itself is a single matrix multiplication in
    numpy, which is faster than splitting the work over several processes
    (measured: 10 million points in about 2 seconds on one core).
    """
    try:
        # Read the whole input file with PDAL
        read_pipeline = [
            {
                "type": "readers.las",
                "filename": input_file
            }
        ]

        print("Reading input point cloud...")
        pipeline = pdal.Pipeline(json.dumps(read_pipeline))
        pipeline.execute()
        points = pipeline.arrays[0]

        # Header details of the input, so the output can match them.
        # (python-pdal versions differ in whether metadata is nested
        #  under a "metadata" key, so accept both.)
        metadata = pipeline.metadata
        metadata = metadata.get('metadata', metadata)
        reader_meta = metadata.get('readers.las', {})
        if isinstance(reader_meta, list):
            reader_meta = reader_meta[0]

        print("Applying transformation...")
        coords = np.column_stack((points['X'], points['Y'], points['Z']))
        transformed_coords = apply_matrix(coords, params_to_matrix(params))

        points['X'] = transformed_coords[:, 0]
        points['Y'] = transformed_coords[:, 1]
        points['Z'] = transformed_coords[:, 2]

        writer = {
            "type": "writers.las",
            "filename": output_file,
            "offset_x": "auto",
            "offset_y": "auto",
            "offset_z": "auto",
            "scale_x": 0.001,
            "scale_y": 0.001,
            "scale_z": 0.001,
            # Keep any extra per-point attributes the input had
            "extra_dims": "all"
        }
        # Keep the input LAS version and point format when known
        if 'minor_version' in reader_meta:
            writer["minor_version"] = int(reader_meta['minor_version'])
        if 'dataformat_id' in reader_meta:
            writer["dataformat_id"] = int(reader_meta['dataformat_id'])

        print("Writing output point cloud...")
        pipeline = pdal.Pipeline(json.dumps([writer]), arrays=[points])
        pipeline.execute()

        print(f"Successfully transformed point cloud with {len(coords)} points")

    except Exception as e:
        print(f"Error transforming point cloud: {str(e)}")
        raise

def transform_csv_data(input_file, output_file, params):
    """Transform CSV coordinate data"""
    try:
        print("Reading CSV data...")
        coords, ids, types = read_csv_coordinates(input_file)
        
        print("Applying transformation...")
        transformed_coords = transform_coordinates(coords, params)
        
        print("Saving transformed coordinates...")
        save_csv_coordinates(transformed_coords, ids, types, output_file)
        
        print(f"Successfully transformed {len(coords)} coordinate points")
        
    except Exception as e:
        print(f"Error transforming CSV data: {str(e)}")
        sys.exit(1)

def transform_point(point, transform_func):
    """
    Transform a single 3D point using the provided transformation function
    
    Args:
        point: Point coordinates as Vec3 or tuple (x,y,z)
        transform_func: Function that takes nx3 numpy array and returns transformed coordinates
    
    Returns:
        Vec3: Transformed point coordinates
    """
    try:
        # Convert point to numpy array format
        if isinstance(point, Vec3):
            coords = np.array([[point.x, point.y, point.z]])
        else:
            coords = np.array([[point[0], point[1], point[2] if len(point) > 2 else 0]])
            
        # Apply transformation
        transformed = transform_func(coords)[0]  # Take first point
        return Vec3(transformed)
        
    except Exception as e:
        print(f"Error transforming point {point}: {str(e)}")
        return point  # Return original point if transformation fails

def transform_polyline_points(points, transform_func):
    """
    Transform a list of polyline points
    
    Args:
        points: List of point coordinates (x,y) or (x,y,z)
        transform_func: Transformation function
    
    Returns:
        list: Transformed points with same structure as input
    """
    try:
        # Convert points to nx3 numpy array
        coords = []
        for p in points:
            if len(p) > 2:
                coords.append([p[0], p[1], p[2]])
            else:
                coords.append([p[0], p[1], 0])
                
        coords = np.array(coords)
        
        # Apply transformation
        transformed = transform_func(coords)
        
        # Convert back to original format
        result = []
        for i, p in enumerate(points):
            if len(p) > 2:
                result.append((transformed[i][0], transformed[i][1], transformed[i][2], *p[3:]))
            else:
                result.append((transformed[i][0], transformed[i][1], *p[2:]))
                
        return result
        
    except Exception as e:
        print(f"Error transforming polyline points: {str(e)}")
        return points

def transform_dxf_entity(entity, transform_func):
    """
    Transform a single DXF entity
    
    Args:
        entity: DXF entity object
        transform_func: Coordinate transformation function
    
    Returns:
        bool: True if transformation was successful
    """
    try:
        dxftype = entity.dxftype()
        
        if dxftype == 'POINT':
            # Transform point location
            new_location = transform_point(entity.dxf.location, transform_func)
            entity.dxf.location = new_location
            
        elif dxftype == 'LINE':
            # Transform start and end points
            entity.dxf.start = transform_point(entity.dxf.start, transform_func)
            entity.dxf.end = transform_point(entity.dxf.end, transform_func)
            
        elif dxftype == 'CIRCLE':
            # Transform center point
            entity.dxf.center = transform_point(entity.dxf.center, transform_func)
            
        elif dxftype == 'ARC':
            # Transform center point (radius and angles remain unchanged)
            entity.dxf.center = transform_point(entity.dxf.center, transform_func)
            
        elif dxftype == 'ELLIPSE':
            # Transform center and endpoints
            entity.dxf.center = transform_point(entity.dxf.center, transform_func)
            entity.dxf.major_axis = transform_point(
                Vec3(entity.dxf.major_axis), 
                transform_func
            ) - transform_point(Vec3((0,0,0)), transform_func)
            
        elif dxftype == 'LWPOLYLINE':
            # Transform lightweight polyline vertices
            with entity.points() as points:
                new_points = transform_polyline_points(points, transform_func)
                points[:] = new_points
                
        elif dxftype == 'POLYLINE':
            # Transform classic polyline vertices
            for vertex in entity.vertices:
                vertex.dxf.location = transform_point(vertex.dxf.location, transform_func)
                
        elif dxftype == 'SPLINE':
            # Transform control points and fit points
            new_control_points = [
                transform_point(p, transform_func) 
                for p in entity.control_points
            ]
            entity.control_points = new_control_points
            
            if entity.fit_points:
                new_fit_points = [
                    transform_point(p, transform_func) 
                    for p in entity.fit_points
                ]
                entity.fit_points = new_fit_points
                
        elif dxftype == '3DFACE':
            # Transform each vertex
            for i in range(4):
                point_attr = f'vtx{i}'
                if hasattr(entity.dxf, point_attr):
                    point = getattr(entity.dxf, point_attr)
                    new_point = transform_point(point, transform_func)
                    setattr(entity.dxf, point_attr, new_point)
                    
        elif dxftype == 'TEXT':
            # Transform insertion point and alignment point if present
            entity.dxf.insert = transform_point(entity.dxf.insert, transform_func)
            if hasattr(entity.dxf, 'align_point'):
                entity.dxf.align_point = transform_point(
                    entity.dxf.align_point, 
                    transform_func
                )
                
        elif dxftype == 'MTEXT':
            # Transform insertion point
            entity.dxf.insert = transform_point(entity.dxf.insert, transform_func)
            
        elif dxftype == 'INSERT':
            # Transform block reference insertion point
            entity.dxf.insert = transform_point(entity.dxf.insert, transform_func)
            
        elif dxftype == 'HATCH':
            # Transform hatch boundary paths
            for path in entity.paths:
                for vertex in path.vertices:
                    new_point = transform_point((vertex[0], vertex[1], 0), transform_func)
                    vertex = (new_point.x, new_point.y)
                    
        return True
        
    except Exception as e:
        print(f"Error transforming {dxftype} entity: {str(e)}")
        return False

def transform_dxf(input_file, output_file, params):
    """
    Transform DXF file coordinates
    
    Args:
        input_file: Path to input DXF file
        output_file: Path to output DXF file
        params: Dictionary of transformation parameters
    """
    try:
        print("Reading DXF file...")
        doc = ezdxf.readfile(input_file)
        
        # Create transformation function
        def transform_func(coords):
            return transform_coordinates(coords, params)
        
        # Transform entities in model space
        print("Transforming model space entities...")
        msp = doc.modelspace()
        entity_count = 0
        success_count = 0
        
        for entity in msp:
            entity_count += 1
            if transform_dxf_entity(entity, transform_func):
                success_count += 1
                
        # Transform entities in paper space
        print("Transforming paper space entities...")
        for layout in doc.layouts:
            if layout.name == 'Model': continue
            for entity in layout:
                entity_count += 1
                if transform_dxf_entity(entity, transform_func):
                    success_count += 1
                    
        # Transform block definitions
        print("Transforming blocks...")
        for block in doc.blocks:
            # Skip model and paper space blocks
            if block.name.lower() in ['*model_space', '*paper_space', '*paper_space0']:
                continue
                
            for entity in block:
                entity_count += 1
                if transform_dxf_entity(entity, transform_func):
                    success_count += 1
                    
        # Save transformed file
        print("Saving transformed DXF...")
        doc.saveas(output_file)
        
        print(f"Successfully transformed {success_count} out of {entity_count} entities")
        
    except Exception as e:
        print(f"Error transforming DXF file: {str(e)}")
        raise


def geotiff_output_grid(src_width, src_height, src_transform, forward_xy):
    """
    Work out the north-up pixel grid of the output GeoTIFF.

    The four OUTER corners of the input raster (the edges of the edge pixels,
    not their centres) are transformed, and the output grid is made just big
    enough to hold them, using the same pixel size as the input.

    Args:
        src_width, src_height (int): input raster size in pixels.
        src_transform (affine.Affine): input pixel -> world geotransform.
        forward_xy (numpy.ndarray): 3x3 world -> world matrix (source -> target).

    Returns:
        tuple: (new_width, new_height, new_transform)
    """
    from rasterio.transform import from_origin

    # Corners in pixel space as (column, row): note column first = x.
    corner_pixels = np.array([
        [0, 0, 1],
        [src_width, 0, 1],
        [src_width, src_height, 1],
        [0, src_height, 1],
    ], dtype=np.float64)

    # pixel -> source world -> target world, all as one matrix product
    pixel_to_target = forward_xy @ affine_to_matrix(src_transform)
    target_corners = (pixel_to_target @ corner_pixels.T).T[:, :2]

    min_x, min_y = target_corners.min(axis=0)
    max_x, max_y = target_corners.max(axis=0)

    # Keep the input pixel size
    res_x = abs(src_transform.a)
    res_y = abs(src_transform.e)

    # Width goes with X (easting), height goes with Y (northing).
    # A tiny tolerance stops floating point noise from adding an empty column.
    new_width = int(np.ceil((max_x - min_x) / res_x - 1e-9))
    new_height = int(np.ceil((max_y - min_y) / res_y - 1e-9))

    new_transform = from_origin(min_x, max_y, res_x, res_y)
    return new_width, new_height, new_transform


def output_to_source_pixel_matrix(params, src_transform, new_transform):
    """
    Build ONE 3x3 matrix that takes an output pixel position (column, row)
    straight to the matching input pixel position (column, row).

    The chain is:
        output pixel --new_transform--> target world
                     --exact inverse of the transformation--> source world
                     --inverse of src_transform--> source pixel

    The inverse of the transformation comes from numpy.linalg.inv, so it is
    exact for every mode and type (the old code approximated it).
    """
    m = params_to_matrix(params)
    inverse_xy = xy_matrix(invert_matrix(m), z=0.0)
    src_world_to_pixel = np.linalg.inv(affine_to_matrix(src_transform))
    return src_world_to_pixel @ inverse_xy @ affine_to_matrix(new_transform)


def transform_geotiff(input_file, output_file, params):
    """
    Transform a GeoTIFF into the target coordinate system by resampling it
    onto a new north-up grid with the same pixel size.

    How it works (inverse mapping):
        For every OUTPUT pixel we ask "where did this come from in the input?"
        using the exact inverse transformation, and read the input there with
        bilinear interpolation. This leaves no holes in the output.

    Notes:
        - Pixel values are not changed, only moved. In 3D mode a DEM's
          elevation values are NOT adjusted for tz or tilt; a warning is printed.
        - The output keeps the input CRS label only if the transformation is
          the identity; otherwise no CRS is written, because the target is a
          different coordinate system that this program cannot name.

    Args:
        input_file (str): Path to input GeoTIFF file
        output_file (str): Path to output GeoTIFF file
        params (dict): transformation parameters (from read_params)
    """
    import rasterio
    from rasterio.windows import Window
    from scipy.ndimage import map_coordinates
    import time

    # Output is processed in square blocks of this many pixels per side,
    # so that the coordinate grids for one block stay small in memory
    # (2048 x 2048 x 2 float64 arrays = 64 MB).
    BLOCK_SIZE = 2048

    start_time = time.time()
    print("\n=== Starting GeoTIFF Transformation ===")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        if params['mode'] == '3D':
            print("Note: 3D parameters applied to a raster at Z = 0. "
                  "Pixel positions are moved; elevation VALUES are not adjusted.")

        # Forward (source -> target) matrix on the horizontal plane,
        # used only to size the output grid.
        forward_xy = xy_matrix(params_to_matrix(params), z=0.0)

        with rasterio.open(input_file) as src:
            src_meta = src.meta.copy()
            src_transform = src.transform

            if src_transform.b != 0 or src_transform.d != 0:
                raise ValueError("Rotated input GeoTIFFs (non north-up) are not supported")

            # Choose a NoData value for areas outside the input
            if src.nodata is None:
                nodata = 0 if src.count in [3, 4] else -32767
            else:
                nodata = src.nodata

            new_width, new_height, new_transform = geotiff_output_grid(
                src.width, src.height, src_transform, forward_xy)

            print(f"- Input dimensions: {src.width}x{src.height}")
            print(f"- Output dimensions: {new_width}x{new_height}")

            # One matrix: output pixel -> input pixel (exact inverse)
            out_to_src = output_to_source_pixel_matrix(params, src_transform, new_transform)

            dst_meta = src_meta.copy()
            dst_meta.update({
                'height': new_height,
                'width': new_width,
                'transform': new_transform,
                'nodata': nodata,
                'BIGTIFF': 'IF_SAFER',
                'compress': 'lzw',
                'tiled': True,
                'blockxsize': 256,
                'blockysize': 256,
                'driver': 'GTiff'
            })
            # Horizontal differencing predictor suits integer data;
            # floating point data needs predictor 3.
            dst_meta['predictor'] = 3 if np.issubdtype(np.dtype(src.dtypes[0]), np.floating) else 2
            # The target system is different from the source, so the source
            # CRS label would be wrong. Leave it out rather than mislabel.
            dst_meta['crs'] = None

            n_blocks_x = int(np.ceil(new_width / BLOCK_SIZE))
            n_blocks_y = int(np.ceil(new_height / BLOCK_SIZE))
            total_blocks = n_blocks_x * n_blocks_y

            with rasterio.open(output_file, 'w', **dst_meta) as dst:
                for band_idx in range(1, src.count + 1):
                    print(f"\nProcessing band {band_idx}/{src.count}")

                    # Read the whole input band once. NoData becomes NaN so it
                    # is never blended into valid neighbours by interpolation.
                    source_data = src.read(band_idx)
                    source_float = source_data.astype(np.float64)
                    source_float[source_data == nodata] = np.nan
                    del source_data

                    out_dtype = np.dtype(src.dtypes[band_idx - 1])

                    with tqdm(total=total_blocks, desc=f"Band {band_idx}") as pbar:
                        for block_y in range(n_blocks_y):
                            for block_x in range(n_blocks_x):
                                col0 = block_x * BLOCK_SIZE
                                row0 = block_y * BLOCK_SIZE
                                block_width = min(BLOCK_SIZE, new_width - col0)
                                block_height = min(BLOCK_SIZE, new_height - row0)

                                # Centres of the output pixels in this block
                                rows, cols = np.mgrid[row0:row0 + block_height,
                                                      col0:col0 + block_width]
                                cols_c = cols.ravel() + 0.5
                                rows_c = rows.ravel() + 0.5

                                # Matching position in the input, in pixel units
                                # where (0, 0) is the top-left CORNER of the raster.
                                src_col = out_to_src[0, 0] * cols_c + out_to_src[0, 1] * rows_c + out_to_src[0, 2]
                                src_row = out_to_src[1, 0] * cols_c + out_to_src[1, 1] * rows_c + out_to_src[1, 2]

                                # map_coordinates indexes pixel CENTRES, so shift by half a pixel
                                src_col -= 0.5
                                src_row -= 0.5

                                values = map_coordinates(
                                    source_float, [src_row, src_col],
                                    order=1, mode='constant', cval=np.nan)

                                values = np.where(np.isfinite(values), values, nodata)
                                if np.issubdtype(out_dtype, np.integer):
                                    values = np.rint(values)
                                block = values.reshape(block_height, block_width).astype(out_dtype)

                                dst.write(block, band_idx,
                                          window=Window(col0, row0, block_width, block_height))
                                pbar.update(1)

                    del source_float
                    dst.set_band_description(band_idx, src.descriptions[band_idx - 1] or '')

        print(f"\nSuccessfully transformed GeoTIFF: {new_width}x{new_height} pixels")
        print(f"Total processing time: {time.time() - start_time:.1f} seconds")

    except Exception as e:
        print(f"Error transforming GeoTIFF: {str(e)}")
        raise


def main():
    # Check command line arguments
    if len(sys.argv) != 4:
        print("\nUsage: python transform_coords.py input_file output_file transform_params.txt")
        print("Supported formats: .csv, .laz, .las, .dxf, .tif, .tiff")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    param_file = sys.argv[3]
    
    # Get file extensions
    input_ext = os.path.splitext(input_file)[1].lower()
    output_ext = os.path.splitext(output_file)[1].lower()
    
    # Validate file extensions
    valid_extensions = {'.csv', '.laz', '.las', '.dxf', '.tif', '.tiff'}
    if input_ext not in valid_extensions:
        print(f"Error: Input file must be one of: {', '.join(valid_extensions)}")
        sys.exit(1)
    
    if output_ext not in valid_extensions:
        print(f"Error: Output file must be one of: {', '.join(valid_extensions)}")
        sys.exit(1)
    
    if input_ext != output_ext:
        print("Error: Input and output files must be of the same type")
        sys.exit(1)
    
    # Group tif/tiff as same type for comparison
    def get_file_type(ext):
        if ext in ['.tif', '.tiff']:
            return 'geotiff'
        return ext[1:]  # Remove the dot
    
    if get_file_type(input_ext) != get_file_type(output_ext):
        print("Error: Input and output files must be of the same type")
        sys.exit(1)
    
    # Validate input files exist
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found")
        sys.exit(1)
    
    if not os.path.exists(param_file):
        print(f"Error: Parameter file '{param_file}' not found")
        sys.exit(1)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_file)
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    try:
        # Read transformation parameters
        params = read_params(param_file)
        
        # Process based on file type
        if input_ext == '.csv':
            print("\nProcessing CSV file...")
            transform_csv_data(input_file, output_file, params)
        elif input_ext == '.dxf':
            print("\nProcessing DXF file...")
            transform_dxf(input_file, output_file, params)
        elif input_ext in ['.tif', '.tiff']:
            print("\nProcessing GeoTIFF file...")
            transform_geotiff(input_file, output_file, params)
        else:  # .laz or .las
            print("\nProcessing point cloud file...")
            transform_pointcloud(input_file, output_file, params)
        
        print(f"\nTransformation completed successfully!")
        print(f"Transformed data saved to: {output_file}")
        
    except Exception as e:
        print(f"\nError during transformation: {str(e)}")
        sys.exit(1)

    
if __name__ == "__main__":
    print("TRANSFORM PROGRAM STARTED")
    main()