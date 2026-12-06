"""Ground and noise filters written with NumPy and SciPy, so the pipeline runs without PDAL.

`smrf` follows the Simple Morphological Filter of Pingel, Clarke and McBride (2013) as PDAL runs it
(filters.smrf), with PDAL's defaults: cell 1 m, slope 0.15, window 18 m, threshold 0.5 m, scalar 1.25,
and only last or single returns as ground candidates.

1. Minimum surface: the lowest candidate point in each cell; empty cells are filled with the mean of
   the 8 nearest filled cells.
2. Progressive opening: for radius r = 1 .. window/cell, open the surface with a disk of radius r;
   a cell whose height drops by more than slope * r * cell is marked as an object.
3. Provisional terrain: the minimum surface with object cells removed and filled again.
4. A candidate point is ground when |z - terrain| <= threshold + scalar * terrain gradient,
   both read at the point by bilinear interpolation.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def noise_sor(xyz: np.ndarray, k: int = 8, n_sd: float = 2.5) -> np.ndarray:
    """Statistical outlier removal: True where the mean distance to the k nearest neighbours is more
    than n_sd standard deviations above the mean of that distance over all points."""
    d, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    mean_d = d[:, 1:].mean(axis=1)
    return mean_d > mean_d.mean() + n_sd * mean_d.std()


def _fill(grid: np.ndarray, k: int = 8) -> np.ndarray:
    """Fill NaN cells with the mean of the k nearest non-NaN cells."""
    bad = np.isnan(grid)
    if not bad.any():
        return grid
    good_rc = np.argwhere(~bad)
    _, idx = cKDTree(good_rc).query(np.argwhere(bad), k=k, workers=-1)
    out = grid.copy()
    out[bad] = grid[~bad][idx].mean(axis=1)
    return out


def _disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def _bilinear(grid: np.ndarray, col: np.ndarray, row: np.ndarray) -> np.ndarray:
    return ndimage.map_coordinates(grid, [row, col], order=1, mode="nearest")


def smrf(x: np.ndarray, y: np.ndarray, z: np.ndarray, candidate: np.ndarray, cell: float = 1.0,
         slope: float = 0.15, window: float = 18.0, threshold: float = 0.5, scalar: float = 1.25):
    """Return (ground mask over all points, provisional terrain grid, grid origin (x0, y_top))."""
    x0, y_top = np.floor(x.min()), np.ceil(y.max())
    ncol = int(np.ceil((x.max() - x0) / cell)) + 1
    nrow = int(np.ceil((y_top - y.min()) / cell)) + 1
    col = ((x - x0) / cell).astype(int)
    row = ((y_top - y) / cell).astype(int)

    zmin = np.full(nrow * ncol, np.inf)
    np.minimum.at(zmin, row[candidate] * ncol + col[candidate], z[candidate])
    zmin = zmin.reshape(nrow, ncol)
    zmin[np.isinf(zmin)] = np.nan
    surface = _fill(zmin)

    obj = np.zeros_like(surface, dtype=bool)
    prev = surface
    for r in range(1, int(window / cell) + 1):
        opened = ndimage.grey_opening(prev, footprint=_disk(r))
        obj |= (prev - opened) > slope * r * cell
        prev = opened

    terrain = zmin.copy()
    terrain[obj] = np.nan
    terrain = _fill(terrain)

    gy, gx = np.gradient(terrain, cell)
    grad = np.hypot(gx, gy)
    # point positions in fractional grid units (cell centres at integer + 0.5)
    fc, fr = (x - x0) / cell - 0.5, (y_top - y) / cell - 0.5
    tz = _bilinear(terrain, fc, fr)
    tg = _bilinear(grad, fc, fr)
    ground = candidate & (np.abs(z - tz) <= threshold + scalar * tg)
    return ground, terrain, (x0, y_top)
