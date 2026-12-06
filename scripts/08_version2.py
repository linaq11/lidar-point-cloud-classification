"""Version 2 of the classification on Sète (PREREGISTRATION.md, Addendum 3), reported next to version 1.

1. Water: the rule of src/lidarclass/water.py with U, D, I read from results/water_calibration.json
   (calibrated on the neighbouring tile); my ground points in water cells become "other".
2. Boats: a building of Addendum 2 (from version 1) becomes "other" when at least 25 % of its 2 m ring is
   my water, its footprint is at most 400 m2 and its median height above the ground at its foot is at most 5 m.
3. Report: F1 per class with 95 % bootstrap interval on the same test cells, confusion matrix, flood counts,
   and the boats with how many of them hold any IGN building point. Version 1 is read, never overwritten.

Usage: python scripts/08_version2.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lidarclass.water import cell_stats, water_grid  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


cls3 = _load("classify", "03_classify.py")
fl5 = _load("flood", "05_flood.py")
RES = ROOT / "results"
BOAT_RING, BOAT_AREA, BOAT_HEIGHT = 0.25, 400, 5.0


def scores(mine, agency, cell, test_cells):
    ev = np.isin(cell, test_cells) & (agency >= 0)
    cms = cls3.per_cell_cm(mine[ev], agency[ev], cell[ev], test_cells)
    cm = cms.sum(axis=0)
    f1 = cls3.f1_from_cm(cm)
    boot = np.array([list(cls3.f1_from_cm(cms[b].sum(axis=0)).values())
                     for b in np.random.default_rng(cls3.SEED).integers(0, len(test_cells), (cls3.N_BOOT, len(test_cells)))])
    ci = {n: [round(float(np.nanpercentile(boot[:, i], 2.5)), 4), round(float(np.nanpercentile(boot[:, i], 97.5)), 4)]
          for i, n in enumerate(cls3.AGENCY)}
    return {"f1": {k: round(v, 4) for k, v in f1.items()}, "f1_ci95": ci,
            "verdict": {k: ("meets" if f1[k] >= v else "below") + f" threshold {v}" for k, v in cls3.THRESHOLDS.items()},
            "confusion_rows_mine_cols_agency": cm.tolist()}


def main() -> None:
    cal = json.loads((RES / "water_calibration.json").read_text(encoding="utf-8"))["chosen"]
    metrics1 = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
    d = np.load(ROOT / "data" / "processed" / "classified.npz")
    x, y, z, ign, agency, mine1, cell = d["x"], d["y"], d["z"], d["ign"], d["agency"], d["mine"].astype(np.int64), d["cell"]
    terrain, (x0, y_top) = d["terrain"], d["origin"]
    block = json.loads((RES / "block.json").read_text(encoding="utf-8"))["chosen"]
    las = laspy.read(ROOT / "data" / "raw" / block["file"])
    keep = np.asarray(las.classification) != 66
    inten = np.asarray(las.intensity)[keep]
    assert len(inten) == len(x) and np.array_equal(np.asarray(las.x)[keep][:1000], x[:1000]), "point order differs"

    shape = terrain.shape
    col = np.clip((x - x0).astype(int), 0, shape[1] - 1)
    row = np.clip((y_top - y).astype(int), 0, shape[0] - 1)
    ground1 = mine1 == 0
    s = cell_stats(row, col, z, inten, ground1, shape)
    wgrid = water_grid(s, cal["U"], cal["D"], cal["I"])
    water_pts = ground1 & wgrid[row, col]
    mine2 = mine1.copy()
    mine2[water_pts] = 3

    lab, rows = fl5.buildings(mine1 == 1, row, col, z, ign, terrain, shape, water=wgrid)
    boats = [r for r in rows if r["ring_water_share"] >= BOAT_RING and r["area_m2"] <= BOAT_AREA and r["roof_m"] <= BOAT_HEIGHT]
    boat_ids = np.array([r["id"] for r in boats])
    in_boat = (mine1 == 1) & np.isin(lab[row, col], boat_ids)
    mine2[in_boat] = 3

    test_cells = np.array(metrics1["test_cells"])
    v1, v2 = scores(mine1, agency, cell, test_cells), scores(mine2, agency, cell, test_cells)
    assert v1["f1"] == metrics1["f1"], "version 1 not reproduced"

    _, rows2 = fl5.buildings(mine2 == 1, row, col, z, ign, terrain, shape)
    flood1 = json.loads((RES / "flood.json").read_text(encoding="utf-8"))
    res = {"rule": "PREREGISTRATION.md, Addendum 3", "water_parameters": cal,
           "water": {"cells": int(wgrid.sum()), "points": int(water_pts.sum()),
                     "of_which_ign_water": int((water_pts & (ign == 9)).sum()),
                     "of_which_ign_ground": int((water_pts & (ign == 2)).sum())},
           "boats": {"n": len(boats), "holding_any_ign_building_point": int(sum(r["ign_building_share"] > 0 for r in boats)),
                     "points": int(in_boat.sum()), "ign_building_points_removed": int((in_boat & (ign == 6)).sum()),
                     "ids": boat_ids.tolist(), "below_+1.0m_in_v1": int(sum(r["foot_m"] < 1.0 for r in boats))},
           "version1": {**v1, "flood": flood1["mine"]}, "version2": {**v2, "flood": fl5.summary(rows2)},
           "ign_flood": flood1["ign"]}
    (RES / "version2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.save(ROOT / "data" / "processed" / "mine_v2.npy", mine2.astype(np.int8))
    for k in ("water_parameters", "water", "boats"):
        print(k, json.dumps(res[k] if k != "boats" else {a: b for a, b in res[k].items() if a != "ids"}))
    for v in ("version1", "version2"):
        f = res[v]["flood"]
        print(v, res[v]["f1"], "| flood +0.5:", f["below_+0.5m"]["n"], "+1.0:", f["below_+1.0m"]["n"], "of", f["buildings"])
    print("written:", RES / "version2.json")


if __name__ == "__main__":
    main()
