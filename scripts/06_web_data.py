"""Data for the interactive page in docs/ (GitHub Pages). Reads the outputs of scripts 01 to 05.

docs/data/summary.json          metrics, flood answers, block corners in WGS84, cloud window
docs/data/{mine,ign,diff}.png   top views of the block, 0.5 m cells, class of the highest point per cell
docs/data/buildings_{mine,ign}.geojson   building footprints in WGS84 (simplified 0.4 m) with ground at foot
docs/data/cloud.bin             points of a 400 by 400 m window at the town hall, random subsample (seed 42):
                                uint16 x, y (cm from the window corner), int16 z (cm IGN69), uint8 my class,
                                uint8 IGN class mapped to ground/building/vegetation/other (255 = left out)

Usage: python scripts/06_web_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
# ground, building, vegetation, other, noise
RGB = np.array([[200, 176, 137], [226, 114, 91], [95, 191, 122], [111, 168, 220], [150, 156, 166]], np.uint8)
DIFF = (255, 95, 162)
WIN = 400
N_CLOUD = 450_000
TO_WGS = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)


def top_view(x, y, z, cls, x0, y0, cell=0.5, size=1000):
    n = int(size / cell)
    col = np.clip(((x - x0) / cell).astype(int), 0, n - 1)
    row = np.clip(((y0 + size - y) / cell).astype(int), 0, n - 1)
    order = np.argsort(z)
    img = np.full((n, n), -1, dtype=np.int8)
    img[row[order], col[order]] = cls[order]
    return img


def rgba(img):
    out = np.zeros(img.shape + (4,), np.uint8)
    k = img >= 0
    out[k, :3] = RGB[img[k]]
    out[k, 3] = 235
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(ROOT / "data" / "processed" / "classified.npz")
    block = json.loads((ROOT / "results" / "block.json").read_text(encoding="utf-8"))["chosen"]
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    flood = json.loads((ROOT / "results" / "flood.json").read_text(encoding="utf-8"))
    x0, y0, x1, y1 = block["block_l93"]
    x, y, z, mine, agency = d["x"], d["y"], d["z"], d["mine"].astype(int), d["agency"].astype(int)

    a_img, m_img = top_view(x, y, z, agency, x0, y0), top_view(x, y, z, mine, x0, y0)
    Image.fromarray(rgba(m_img)).save(OUT / "mine.png", optimize=True)
    Image.fromarray(rgba(a_img)).save(OUT / "ign.png", optimize=True)
    diff = np.zeros(m_img.shape + (4,), np.uint8)
    k = (a_img >= 0) & (m_img >= 0) & (a_img != m_img)
    diff[k] = (*DIFF, 240)
    Image.fromarray(diff).save(OUT / "diff.png", optimize=True)
    corners = [list(TO_WGS.transform(px, py)) for px, py in [(x0, y1), (x1, y1), (x1, y0), (x0, y0)]]

    for name in ("mine", "ign"):
        gj = json.loads((ROOT / "results" / f"buildings_{name}.geojson").read_text(encoding="utf-8"))
        feats = []
        for f in gj["features"]:
            g = transform(TO_WGS.transform, shape(f["geometry"]).simplify(0.4))
            feats.append({"type": "Feature", "geometry": json.loads(json.dumps(mapping(g)), parse_float=lambda s: round(float(s), 7)),
                          "properties": f["properties"]})
        (OUT / f"buildings_{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats},
                                                                  separators=(",", ":")), encoding="utf-8")

    hx, hy = block["town_hall_l93"]
    wx0 = min(max(hx - WIN / 2, x0), x1 - WIN)
    wy0 = min(max(hy - WIN / 2, y0), y1 - WIN)
    k = np.flatnonzero((x >= wx0) & (x < wx0 + WIN) & (y >= wy0) & (y < wy0 + WIN))
    k = np.sort(np.random.default_rng(42).choice(k, size=min(N_CLOUD, len(k)), replace=False))
    n = len(k)
    buf = bytearray()
    buf += np.round((x[k] - wx0) * 100).astype(np.uint16).tobytes()
    buf += np.round((y[k] - wy0) * 100).astype(np.uint16).tobytes()
    buf += np.round(z[k] * 100).astype(np.int16).tobytes()
    buf += mine[k].astype(np.uint8).tobytes()
    buf += np.where(agency[k] < 0, 255, agency[k]).astype(np.uint8).tobytes()
    (OUT / "cloud.bin").write_bytes(bytes(buf))
    outline = [list(TO_WGS.transform(px, py)) for px, py in
               [(wx0, wy0), (wx0 + WIN, wy0), (wx0 + WIN, wy0 + WIN), (wx0, wy0 + WIN)]]

    summary = {
        "city": "Sète", "tile": block["tile"], "acquisition": block["acquisition"], "points": block["total_points"],
        "corners": corners, "town_hall": list(TO_WGS.transform(hx, hy)),
        "f1": metrics["f1"], "f1_ci95": metrics["f1_ci95"], "thresholds": {"ground": 0.95, "building": 0.85, "vegetation": 0.85},
        "shuffled_f1": metrics["shuffled_labels"]["f1"], "importance": metrics["feature_importance"],
        "flood": {k2: flood[k2] for k2 in ("mine", "ign")},
        "cloud": {"points": n, "side_m": WIN, "outline": outline, "colors": RGB.tolist()},
    }
    v2_path = ROOT / "results" / "version2.json"                  # written by 08_version2.py (Addendum 3)
    if v2_path.exists():
        v2 = json.loads(v2_path.read_text(encoding="utf-8"))
        summary["version2"] = {"f1": v2["version2"]["f1"], "f1_ci95": v2["version2"]["f1_ci95"], "water": v2["water"],
                               "boats": {k2: v2["boats"][k2] for k2 in ("n", "holding_any_ign_building_point")},
                               "flood": {k2: v2["version2"]["flood"][k2]["n"] for k2 in ("below_+0.5m", "below_+1.0m")},
                               "buildings": v2["version2"]["flood"]["buildings"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:28s} {f.stat().st_size / 1e6:7.2f} MB")


if __name__ == "__main__":
    main()
