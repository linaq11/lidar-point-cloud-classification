"""Per-point features for the random forest (PREREGISTRATION.md, item 3).

Geometric features come from the eigenvalues l1 >= l2 >= l3 of the covariance of each point's 20 nearest
neighbours (the point included), following Weinmann et al. (2015):
  linearity  = (l1 - l2) / l1
  planarity  = (l2 - l3) / l1
  scattering = l3 / l1
  verticality = 1 - |n_z|, with n the eigenvector of l3 (the local normal).
Work is done in chunks so the neighbour indices never hold more than `chunk` x k entries at once.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

NAMES = ["height_above_ground", "planarity", "linearity", "scattering", "verticality",
         "return_number", "number_of_returns", "intensity"]


def eigen_features(xyz: np.ndarray, k: int = 20, chunk: int = 500_000) -> np.ndarray:
    """(n, 4) array: planarity, linearity, scattering, verticality."""
    tree = cKDTree(xyz)
    out = np.empty((len(xyz), 4), dtype=np.float32)
    for s in range(0, len(xyz), chunk):
        q = xyz[s:s + chunk]
        _, idx = tree.query(q, k=k, workers=-1)
        nb = xyz[idx] - xyz[idx].mean(axis=1, keepdims=True)          # (m, k, 3)
        cov = np.einsum("mki,mkj->mij", nb, nb) / k
        w, v = np.linalg.eigh(cov)                                    # ascending eigenvalues
        l3, l2, l1 = np.clip(w[:, 0], 0, None), w[:, 1], np.maximum(w[:, 2], 1e-12)
        out[s:s + chunk, 0] = (l2 - l3) / l1
        out[s:s + chunk, 1] = (l1 - l2) / l1
        out[s:s + chunk, 2] = l3 / l1
        out[s:s + chunk, 3] = 1.0 - np.abs(v[:, 2, 0])
    return out


def height_above_ground(x, y, z, terrain: np.ndarray, origin: tuple[float, float], cell: float = 1.0) -> np.ndarray:
    x0, y_top = origin
    tz = ndimage.map_coordinates(terrain, [(y_top - y) / cell - 0.5, (x - x0) / cell - 0.5], order=1, mode="nearest")
    return (z - tz).astype(np.float32)


def feature_matrix(p: dict[str, np.ndarray], terrain: np.ndarray, origin: tuple[float, float]) -> np.ndarray:
    xyz = np.c_[p["x"], p["y"], p["z"]]
    eig = eigen_features(xyz)
    hag = height_above_ground(p["x"], p["y"], p["z"], terrain, origin)
    return np.c_[hag, eig, p["rn"], p["nr"], p["intensity"]].astype(np.float32)
