"""Check the NumPy SMRF against the IGN ground class on a neighbouring tile that is never used for evaluation
(implementation note of PREREGISTRATION.md).

Neighbour rule, fixed before reading any neighbour: the first of the north, east, south and west tiles of the
chosen block that passes the same three conditions as the block (hand-corrected classification, building and
vegetation each >= 5 % of the points). SMRF runs with PDAL defaults; no parameter is changed after seeing this.

Usage: python scripts/02_ground_check.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import laspy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lidarclass.ground import noise_sor, smrf  # noqa: E402

spec = importlib.util.spec_from_file_location("sel", ROOT / "scripts" / "01_select_block.py")
sel = importlib.util.module_from_spec(spec); spec.loader.exec_module(sel)

OUT = ROOT / "results" / "ground_check.json"


def read_tile(path: Path) -> dict[str, np.ndarray]:
    las = laspy.read(path)
    return {"x": np.asarray(las.x), "y": np.asarray(las.y), "z": np.asarray(las.z),
            "cls": np.asarray(las.classification), "rn": np.asarray(las.return_number), "nr": np.asarray(las.number_of_returns)}


def main() -> None:
    block = json.loads((ROOT / "results" / "block.json").read_text(encoding="utf-8"))["chosen"]
    bx, by = block["block_l93"][:2]
    tried, chosen = [], None
    for name, dx, dy in [("north", 0, 1000), ("east", 1000, 0), ("south", 0, -1000), ("west", -1000, 0)]:
        x0, y0 = bx + dx, by + dy
        meta = sel.tile_metadata(x0 + 500, y0 + 500)
        e = {"side": name, "tile": meta.get("coordonnees_nw"), "process": meta.get("procede_classement")}
        if e["process"] in sel.PROCESS_OK:
            path = sel.download(meta["url_npl"])
            counts = sel.class_counts(path); tot = sum(counts.values())
            e["building_share"] = round(counts.get(6, 0) / tot, 4)
            e["vegetation_share"] = round(sum(counts.get(k, 0) for k in (3, 4, 5)) / tot, 4)
            e["passes"] = e["building_share"] >= sel.MIN_SHARE and e["vegetation_share"] >= sel.MIN_SHARE
            e["file"] = path.name
        else:
            e["passes"] = False
        print(e); tried.append(e)
        if e["passes"]:
            chosen = e; break
    if chosen is None:
        raise SystemExit("no neighbour passes the rule")

    path = sel.RAW / chosen["file"]
    p = read_tile(path); print("read:", path, "| points", len(p["x"]))
    keep = p["cls"] != 66                                    # virtual points are not measurements
    p = {k: v[keep] for k, v in p.items()}
    t = time.time()
    noise = noise_sor(np.c_[p["x"], p["y"], p["z"]]); print(f"noise: {noise.sum():,} points ({time.time()-t:.0f} s)")
    cand = (p["rn"] == p["nr"]) & ~noise                     # last or single returns, PDAL default
    t = time.time()
    ground, _, _ = smrf(p["x"], p["y"], p["z"], cand); print(f"smrf: {ground.sum():,} ground points ({time.time()-t:.0f} s)")

    ign = p["cls"] == 2
    tp, fp, fn = int((ground & ign).sum()), int((ground & ~ign).sum()), int((~ground & ign).sum())
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    by_class = {int(c): {"points": int((p["cls"] == c).sum()), "called_ground": int((ground & (p["cls"] == c)).sum())}
                for c in np.unique(p["cls"])}
    missed = ~ground & ign
    res = {"neighbour": chosen, "tried": tried, "points_used": int(len(p["x"])), "noise_points": int(noise.sum()),
           "ground_f1": round(2 * prec * rec / (prec + rec), 4), "precision": round(prec, 4), "recall": round(rec, 4),
           "ign_ground_missed_not_candidate": int((missed & ~cand).sum()), "ign_ground_missed_candidate": int((missed & cand).sum()),
           "by_ign_class": by_class}
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("tried", "by_ign_class")}, indent=1))
    for c, v in by_class.items():
        print(f"  IGN class {c}: {v['points']:,} points, {v['called_ground']:,} called ground by SMRF ({v['called_ground']/max(v['points'],1):.1%})")
    print("written:", OUT)


if __name__ == "__main__":
    main()
