"""Calibrate the water rule (PREREGISTRATION.md, Addendum 3, item 3) on the neighbouring tile, which is never scored.

Same noise and ground filters as on Sète. For each of the 27 combinations of U, D and I, point-level F1 of
"my ground point in a water cell" against IGN class 9. Highest F1 wins; ties go to the smaller U, then D, then I.
The choice is written to results/water_calibration.json before 08_version2.py reads it.

Usage: python scripts/07_water_calibrate.py
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lidarclass.ground import noise_sor, smrf  # noqa: E402
from lidarclass.water import cell_stats, water_grid  # noqa: E402

U_SET, D_SET, I_SET = (0.3, 0.5, 0.7), (0.25, 0.5, 0.75), (0.25, 0.5, 0.75)
OUT = ROOT / "results" / "water_calibration.json"


def main() -> None:
    nb = json.loads((ROOT / "results" / "ground_check.json").read_text(encoding="utf-8"))["neighbour"]
    path = ROOT / "data" / "raw" / nb["file"]
    las = laspy.read(path)
    cls = np.asarray(las.classification); keep = cls != 66
    x, y, z = np.asarray(las.x)[keep], np.asarray(las.y)[keep], np.asarray(las.z)[keep]
    rn, nr = np.asarray(las.return_number)[keep], np.asarray(las.number_of_returns)[keep]
    inten, cls = np.asarray(las.intensity)[keep], cls[keep]
    print("read:", path, f"| {len(x):,} points", flush=True)
    t = time.time(); noise = noise_sor(np.c_[x, y, z]); print(f"noise {noise.sum():,} ({time.time()-t:.0f} s)", flush=True)
    t = time.time(); ground, terrain, (x0, y_top) = smrf(x, y, z, (rn == nr) & ~noise)
    print(f"ground {ground.sum():,} ({time.time()-t:.0f} s)", flush=True)
    shape = terrain.shape
    col = np.clip((x - x0).astype(int), 0, shape[1] - 1)
    row = np.clip((y_top - y).astype(int), 0, shape[0] - 1)
    s = cell_stats(row, col, z, inten, ground, shape)
    ign9 = cls == 9

    rows = []
    for U, D, I in itertools.product(U_SET, D_SET, I_SET):           # already in tie-break order
        w = ground & water_grid(s, U, D, I)[row, col]
        tp, fp, fn = int((w & ign9).sum()), int((w & ~ign9).sum()), int((~w & ign9).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        rows.append({"U": U, "D": D, "I": I, "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn})
        print(rows[-1], flush=True)
    best = max(rows, key=lambda r: r["f1"])                         # max keeps the first of equals
    res = {"rule": "PREREGISTRATION.md, Addendum 3, items 2-3", "tile": nb["tile"], "file": nb["file"],
           "points_used": int(len(x)), "ign_water_points": int(ign9.sum()),
           "ign_water_called_ground": int((ground & ign9).sum()),
           "count_ref": s["count_ref"], "intensity_ref": s["int_ref"], "grid": rows,
           "chosen": {k: best[k] for k in ("U", "D", "I", "f1")}}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("chosen:", res["chosen"], "| written:", OUT)


if __name__ == "__main__":
    main()
