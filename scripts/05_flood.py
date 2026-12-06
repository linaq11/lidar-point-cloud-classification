"""Flood exposure question (PREREGISTRATION.md, Addendum 2), on the whole block.

For each classifier (mine, and IGN as the counter-calculation):
  building         a connected group (8-neighbour) of 1 m cells holding at least one building point,
                   footprint of at least 20 m2
  ground at foot   median of the ground model in a 2 m ring around the footprint
  answer           fraction of buildings whose ground at foot is below +0.5 m and below +1.0 m IGN69

Ground models: mine is the SMRF terrain grid saved by 03_classify.py; IGN's is the lowest IGN ground
point (class 2) in each 1 m cell, empty cells filled from the 8 nearest filled cells.

Implementation notes (not in the preregistration, fixed before computing):
- ring cells that hold building points of any building are left out, since there the ground is
  interpolated under a roof, not observed; if a ring has no cell left, the whole ring is used;
- the roof height kept for the figures is the median z of the building's points minus its ground at foot.

Post-hoc diagnostic (added after seeing the result, not preregistered): for each building, the share of
its points that IGN classes as building (6), which shows what the buildings below each level are made of;
the share of its 2 m ring holding IGN water points (class 9), with "next to water" set at 25 % or more;
and the crossed calculation, each classifier's footprints with the other's ground model.

Static exposure to a water level only: waves, dikes and drainage are not modelled.

Usage: python scripts/05_flood.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lidarclass.ground import _disk, _fill  # noqa: E402

LEVELS = (0.5, 1.0)
MIN_AREA = 20


def buildings(is_bld, row, col, z, ign, terrain, shape, water=None):
    """water: grid used for ring_water_share; IGN class 9 cells when not given (08_version2.py passes mine)."""
    if water is None:
        water = np.zeros(shape, bool)
        water[row[ign == 9], col[ign == 9]] = True
    occ = np.zeros(shape, bool)
    occ[row[is_bld], col[is_bld]] = True
    lab, n = ndimage.label(occ, structure=np.ones((3, 3), bool))
    area = np.bincount(lab.ravel(), minlength=n + 1)
    keep = np.flatnonzero(area >= MIN_AREA)
    keep = keep[keep > 0]
    # median roof z per building from its points
    pl = lab[row[is_bld], col[is_bld]]
    zb, cb = z[is_bld], ign[is_bld]
    order = np.argsort(pl, kind="stable")
    pl, zb, cb = pl[order], zb[order], cb[order]
    ib = cb == 6
    starts = np.searchsorted(pl, keep)
    ends = np.searchsorted(pl, keep, side="right")
    objs = ndimage.find_objects(lab)
    disk = _disk(2)
    out = []
    for b, s, e in zip(keep, starts, ends):
        sl = objs[b - 1]
        r0, r1 = max(sl[0].start - 3, 0), min(sl[0].stop + 3, shape[0])
        c0, c1 = max(sl[1].start - 3, 0), min(sl[1].stop + 3, shape[1])
        fp = lab[r0:r1, c0:c1] == b
        ring = ndimage.binary_dilation(fp, structure=disk) & ~fp
        free = ring & ~occ[r0:r1, c0:c1]
        cells = free if free.any() else ring
        foot = float(np.median(terrain[r0:r1, c0:c1][cells]))
        out.append({"id": int(b), "area_m2": int(area[b]), "foot_m": round(foot, 3),
                    "roof_m": round(float(np.median(zb[s:e])) - foot, 2),
                    "ign_building_share": round(float(ib[s:e].mean()), 3),
                    "ign_majority_class": int(np.bincount(cb[s:e]).argmax()),
                    "ring_water_share": round(float(water[r0:r1, c0:c1][ring].mean()), 3)})
    return lab, out


def summary(rows):
    foot = np.array([r["foot_m"] for r in rows])
    share = np.array([r["ign_building_share"] for r in rows])
    wet = np.array([r["ring_water_share"] for r in rows]) >= 0.25
    maj = np.array([r["ign_majority_class"] for r in rows])

    def majority(k):
        v, c = np.unique(maj[k], return_counts=True)
        return {str(int(a)): int(b) for a, b in zip(v, c)}

    return {"buildings": len(rows),
            **{f"below_{lv:+.1f}m": {"n": int((foot < lv).sum()), "fraction": round(float((foot < lv).mean()), 4),
                                     "post_hoc_under_half_ign_building_points": int(((foot < lv) & (share < 0.5)).sum()),
                                     "post_hoc_those_with_no_ign_building_point": int(((foot < lv) & (share == 0)).sum()),
                                     "post_hoc_their_majority_ign_class": majority((foot < lv) & (share < 0.5)),
                                     "post_hoc_those_next_to_water": int(((foot < lv) & (share < 0.5) & wet).sum()),
                                     "post_hoc_next_to_water_majority_ign_class": majority((foot < lv) & (share < 0.5) & wet)}
               for lv in LEVELS},
            "foot_median_m": round(float(np.median(foot)), 2)}


def polygons(lab, rows, x0, y_top, path):
    ids = {r["id"]: r for r in rows}
    tr = Affine(1, 0, x0, 0, -1, y_top)
    parts = {}
    for geom, v in features.shapes(lab.astype(np.int32), mask=np.isin(lab, list(ids)), transform=tr):
        parts.setdefault(int(v), []).append(shape(geom))     # 8-connected cells vectorize as several polygons
    feats = [{"type": "Feature", "geometry": mapping(unary_union(p)), "properties": ids[v]} for v, p in parts.items()]
    path.write_text(json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:2154"}},
                                "features": feats}), encoding="utf-8")


def main() -> None:
    d = np.load(ROOT / "data" / "processed" / "classified.npz")
    x, y, z, ign, mine = d["x"], d["y"], d["z"], d["ign"], d["mine"]
    terrain, (x0, y_top) = d["terrain"], d["origin"]
    shape = terrain.shape
    col = np.clip((x - x0).astype(int), 0, shape[1] - 1)
    row = np.clip((y_top - y).astype(int), 0, shape[0] - 1)

    zi = np.full(shape[0] * shape[1], np.inf)
    g = ign == 2
    np.minimum.at(zi, row[g] * shape[1] + col[g], z[g])
    zi = zi.reshape(shape)
    zi[np.isinf(zi)] = np.nan
    ign_terrain = _fill(zi)

    res = {"rule": "PREREGISTRATION.md, Addendum 2", "levels_m_ign69": list(LEVELS)}
    for name, is_bld, ter in [("mine", mine == 1, terrain), ("ign", ign == 6, ign_terrain)]:
        lab, rows = buildings(is_bld, row, col, z, ign, ter, shape)
        res[name] = summary(rows)
        polygons(lab, rows, x0, y_top, ROOT / "results" / f"buildings_{name}.geojson")
        print(name, json.dumps(res[name]))
    # post-hoc: footprints of one classifier with the ground model of the other
    res["post_hoc_cross"] = {}
    for name, is_bld, ter, tname in [("mine", mine == 1, ign_terrain, "ign"), ("ign", ign == 6, terrain, "mine")]:
        _, rows = buildings(is_bld, row, col, z, ign, ter, shape)
        res["post_hoc_cross"][f"{name}_buildings_{tname}_ground"] = summary(rows)
    res["limit"] = "Static exposure to a water level. Waves, dikes and drainage are not modelled."
    (ROOT / "results" / "flood.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("written:", ROOT / "results" / "flood.json")


if __name__ == "__main__":
    main()
