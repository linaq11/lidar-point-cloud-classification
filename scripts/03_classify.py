"""Classify the chosen block and measure agreement with the IGN classes (PREREGISTRATION.md, items 2 to 5a).

Pipeline, all fixed in the preregistration:
  noise   statistical outlier removal (8 neighbours, 2.5 SD)
  ground  NumPy SMRF with PDAL defaults, last or single returns only
  rest    random forest, 200 trees, on the 8 features of src/lidarclass/features.py
Split: 100 x 100 m cells, half for training and half for testing, drawn with seed 42.
Agreement: F1 per class on test cells, 95 % interval from 2,000 bootstrap resamples of test cells.
Counter-test (a): the same forest trained on shuffled labels.

Implementation notes, set before training (not in the preregistration):
  - IGN virtual points (66) are dropped before anything else; they are not measurements.
  - The forest is trained on at most 1,000,000 points drawn at random (seed 42) from the non-ground,
    non-noise points of the training cells whose IGN class is building, vegetation or other.
  - IGN ground points that SMRF did not call ground cannot be learned by the forest (ground is not one of
    its classes); they still count in the evaluation as disagreements.
  - Bootstrap seed 42; shuffled-label seed 42.

Usage: python scripts/03_classify.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import laspy
import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lidarclass.features import NAMES, feature_matrix  # noqa: E402
from lidarclass.ground import noise_sor, smrf  # noqa: E402

RAW, PROC, RES = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "results"
MINE = ["ground", "building", "vegetation", "other", "noise"]        # codes 0..4
AGENCY = ["ground", "building", "vegetation", "other"]               # codes 0..3, -1 = left out
IGN_TO_AGENCY = {2: 0, 6: 1, 3: 2, 4: 2, 5: 2, 1: 3, 9: 3, 17: 3, 64: 3, 67: -1}
THRESHOLDS = {"ground": 0.95, "building": 0.85, "vegetation": 0.85}
SEED, N_BOOT, MAX_TRAIN = 42, 2000, 1_000_000


def log(msg: str, t0: float = None) -> None:
    print(msg + (f" ({time.time() - t0:.0f} s)" if t0 else ""), flush=True)


def f1_from_cm(cm: np.ndarray) -> dict[str, float]:
    """cm[mine, agency]; F1 for each agency class (ground, building, vegetation, other)."""
    out = {}
    for c, name in enumerate(AGENCY):
        tp = cm[c, c]; fp = cm[c, :].sum() - tp; fn = cm[:, c].sum() - tp
        out[name] = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")
    return out


def per_cell_cm(mine: np.ndarray, agency: np.ndarray, cell: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """(n_cells, 5, 4) confusion matrices."""
    pos = np.searchsorted(cells, cell)
    cm = np.zeros((len(cells), len(MINE), len(AGENCY)), dtype=np.int64)
    np.add.at(cm, (pos, mine, agency), 1)
    return cm


def main() -> None:
    block = json.loads((RES / "block.json").read_text(encoding="utf-8"))["chosen"]
    bx, by = block["block_l93"][:2]
    path = RAW / block["file"]
    t = time.time(); las = laspy.read(path)
    p = {"x": np.asarray(las.x), "y": np.asarray(las.y), "z": np.asarray(las.z), "cls": np.asarray(las.classification),
         "rn": np.asarray(las.return_number), "nr": np.asarray(las.number_of_returns), "intensity": np.asarray(las.intensity)}
    log(f"read {path} | {len(p['x']):,} points", t)
    keep = p["cls"] != 66
    p = {k: v[keep] for k, v in p.items()}
    agency = np.array([IGN_TO_AGENCY.get(int(c), -1) for c in range(256)])[p["cls"]]

    t = time.time(); noise = noise_sor(np.c_[p["x"], p["y"], p["z"]]); log(f"noise: {noise.sum():,}", t)
    cand = (p["rn"] == p["nr"]) & ~noise
    t = time.time(); ground, terrain, origin = smrf(p["x"], p["y"], p["z"], cand); log(f"ground: {ground.sum():,}", t)
    t = time.time(); X = feature_matrix(p, terrain, origin); log(f"features {X.shape}", t)

    col = np.clip(((p["x"] - bx) // 100).astype(int), 0, 9)
    row = np.clip(((p["y"] - by) // 100).astype(int), 0, 9)
    cell = row * 10 + col
    rng = np.random.default_rng(SEED)
    train_cells = np.sort(rng.permutation(100)[:50]); test_cells = np.setdiff1d(np.arange(100), train_cells)
    in_train = np.isin(cell, train_cells)

    rest = ~ground & ~noise
    pool = np.flatnonzero(rest & in_train & (agency >= 1))
    take = pool if len(pool) <= MAX_TRAIN else np.sort(np.random.default_rng(SEED).choice(pool, MAX_TRAIN, replace=False))
    y_train = agency[take]
    log(f"training points: {len(take):,} of {len(pool):,} | by class {np.bincount(y_train, minlength=4).tolist()}")

    def fit_predict(labels: np.ndarray) -> tuple[np.ndarray, RandomForestClassifier]:
        rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
        t0 = time.time(); rf.fit(X[take], labels); log("forest trained", t0)
        mine = np.full(len(X), 3, dtype=np.int64)
        mine[ground] = 0; mine[noise] = 4
        idx = np.flatnonzero(rest)
        t0 = time.time()
        for s in range(0, len(idx), 2_000_000):
            mine[idx[s:s + 2_000_000]] = rf.predict(X[idx[s:s + 2_000_000]])
        log("predicted", t0)
        return mine, rf

    mine, rf = fit_predict(y_train)
    ev = np.isin(cell, test_cells) & (agency >= 0)
    cms = per_cell_cm(mine[ev], agency[ev], cell[ev], test_cells)
    cm = cms.sum(axis=0)
    f1 = f1_from_cm(cm)
    boot = np.array([[v for v in f1_from_cm(cms[b].sum(axis=0)).values()]
                     for b in np.random.default_rng(SEED).integers(0, len(test_cells), (N_BOOT, len(test_cells)))])
    ci = {name: [round(float(np.nanpercentile(boot[:, i], 2.5)), 4), round(float(np.nanpercentile(boot[:, i], 97.5)), 4)]
          for i, name in enumerate(AGENCY)}

    shuffled = np.random.default_rng(SEED).permutation(y_train)
    mine_s, _ = fit_predict(shuffled)
    cm_s = per_cell_cm(mine_s[ev], agency[ev], cell[ev], test_cells).sum(axis=0)
    f1_s = f1_from_cm(cm_s)
    prev = cm_s.sum(axis=0) / cm_s.sum(); predq = cm_s[:4].sum(axis=1) / cm_s.sum()
    chance = {n: float(2 * prev[i] * predq[i] / (prev[i] + predq[i])) for i, n in enumerate(AGENCY)}

    res = {"block": block["tile"], "points_used": int(len(X)), "noise_points": int(noise.sum()), "ground_points": int(ground.sum()),
           "train_cells": train_cells.tolist(), "test_cells": test_cells.tolist(), "training_points": int(len(take)),
           "evaluated_points": int(ev.sum()), "left_out_ign_67": int((agency == -1).sum()),
           "confusion_rows_mine_cols_agency": {"rows": MINE, "cols": AGENCY, "matrix": cm.tolist()},
           "f1": {k: round(v, 4) for k, v in f1.items()}, "f1_ci95": ci,
           "verdict": {k: ("meets" if f1[k] >= v else "below") + f" threshold {v}" for k, v in THRESHOLDS.items()},
           "shuffled_labels": {"f1": {k: round(v, 4) for k, v in f1_s.items()}, "chance_f1": {k: round(v, 4) for k, v in chance.items()}},
           "feature_importance": dict(zip(NAMES, [round(float(v), 4) for v in rf.feature_importances_]))}
    (RES / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROC / "classified.npz", x=p["x"], y=p["y"], z=p["z"], ign=p["cls"], agency=agency, mine=mine.astype(np.int8),
                        cell=cell.astype(np.int16), terrain=terrain, origin=np.array(origin))
    print(json.dumps({k: res[k] for k in ("f1", "f1_ci95", "verdict", "shuffled_labels", "feature_importance")}, indent=1))
    print("written:", RES / "metrics.json")


if __name__ == "__main__":
    main()
