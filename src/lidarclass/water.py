"""Water rule of PREREGISTRATION.md, Addendum 3, item 2.

On the 1 m grid of the ground filter, a cell holding ground points is water when its median ground height
lies in [-0.5, U] m IGN69 and either its ground-point count is below D times the median count of cells
holding ground points, or the median intensity of its ground points is below I times the median intensity
of all ground points. Water regions (8-neighbour) under 100 m2 go back to ground.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

Z_LOW, MIN_REGION = -0.5, 100


def _group_median(key: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    order = np.lexsort((v, key))
    k, vs = key[order], v[order].astype(float)
    cnt = np.bincount(k, minlength=n)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    out = np.full(n, np.nan)
    has = cnt > 0
    lo = start[has] + (cnt[has] - 1) // 2
    hi = start[has] + cnt[has] // 2
    out[has] = (vs[lo] + vs[hi]) / 2
    return out


def cell_stats(row, col, z, intensity, ground, shape) -> dict:
    n = shape[0] * shape[1]
    key = row[ground] * shape[1] + col[ground]
    cnt = np.bincount(key, minlength=n)
    return {"shape": shape, "count": cnt.reshape(shape), "zmed": _group_median(key, z[ground], n).reshape(shape),
            "imed": _group_median(key, intensity[ground], n).reshape(shape),
            "count_ref": float(np.median(cnt[cnt > 0])), "int_ref": float(np.median(intensity[ground]))}


def water_grid(s: dict, U: float, D: float, I: float) -> np.ndarray:
    has = s["count"] > 0
    low = has & (s["zmed"] >= Z_LOW) & (s["zmed"] <= U)
    weak = (s["count"] < D * s["count_ref"]) | (s["imed"] < I * s["int_ref"])
    w = low & weak
    lab, n = ndimage.label(w, structure=np.ones((3, 3), bool))
    area = np.bincount(lab.ravel(), minlength=n + 1)
    small = area < MIN_REGION
    small[0] = False
    w[small[lab]] = False
    return w
