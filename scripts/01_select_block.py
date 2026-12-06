"""Apply the block-selection rule of Addendum 1 (PREREGISTRATION.md).

For each city in the fixed order, take the 1 km Lambert-93 square that holds the town hall, read the
LiDAR HD tile metadata (classification process) and, only if that passes, download the tile and count
its classes. The first city that meets all three conditions is written to results/block.json.
Only class counts are read here: no geometry, no heights.

Usage: python scripts/01_select_block.py
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import laspy
import numpy as np
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "block.json"
UA = {"User-Agent": "lidar-point-cloud-classification/0.1 (portfolio research)"}
CITIES = ["Sète", "Palavas-les-Flots", "Marseille"]          # fixed order, Addendum 1 item 2
PROCESS_OK = {"ST_AUTO_MANUEL", "ST_AUTO_MANUEL_POST_EXP"}   # automatic, then corrected by hand
MIN_SHARE = 0.05


def get_json(url: str, data: bytes | None = None) -> dict | list:
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, data=data, headers=UA), timeout=120).read())


def town_hall(city: str) -> tuple[float, float, str]:
    q = urllib.parse.urlencode({"q": f"Mairie de {city}", "format": "jsonv2", "limit": 5, "countrycodes": "fr"})
    for o in get_json("https://nominatim.openstreetmap.org/search?" + q):
        if o.get("category") == "amenity" and o.get("type") == "townhall":
            return float(o["lon"]), float(o["lat"]), f"{o['osm_type']}/{o['osm_id']}"
    raise LookupError(f"no amenity=townhall found for {city}")


def tile_metadata(x: float, y: float) -> dict:
    q = {"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "typeNames": "IGNF_LIDAR-HD_METADONNEE:metadata",
         "outputFormat": "application/json", "count": "1", "BBOX": f"{x-1},{y-1},{x+1},{y+1},urn:ogc:def:crs:EPSG::2154"}
    feats = get_json("https://data.geopf.fr/wfs/ows?" + urllib.parse.urlencode(q))["features"]
    if not feats:
        raise LookupError("no LiDAR HD tile metadata at this point")
    return feats[0]["properties"]


def download(url: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    dst = RAW / url.rsplit("/", 1)[1]
    if not dst.exists():
        tmp = dst.with_suffix(".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(dst)
    return dst


def class_counts(path: Path) -> dict[int, int]:
    counts: dict[int, int] = {}
    with laspy.open(path) as reader:
        for pts in reader.chunk_iterator(5_000_000):
            v, n = np.unique(np.asarray(pts.classification), return_counts=True)
            for a, b in zip(v.tolist(), n.tolist()):
                counts[a] = counts.get(a, 0) + b
    return dict(sorted(counts.items()))


def main() -> None:
    to_l93 = Transformer.from_crs(4326, 2154, always_xy=True)
    log = []
    for city in CITIES:
        lon, lat, osm = town_hall(city)
        x, y = to_l93.transform(lon, lat)
        x0, y0 = int(x // 1000) * 1000, int(y // 1000) * 1000
        meta = tile_metadata(x0 + 500, y0 + 500)
        entry = {"city": city, "town_hall_osm": osm, "town_hall_l93": [round(x), round(y)],
                 "block_l93": [x0, y0, x0 + 1000, y0 + 1000], "tile": meta.get("coordonnees_nw"),
                 "process": meta.get("procede_classement"), "acquisition": [meta.get("date_debut_acquisition"), meta.get("date_fin_acquisition")],
                 "points_in_metadata": meta.get("nombre_points")}
        print(city, "| town hall", osm, "| block", entry["block_l93"], "| tile", entry["tile"], "| process", entry["process"])
        if entry["process"] not in PROCESS_OK:
            entry["passes"] = False; entry["reason"] = "classification not corrected by hand"; log.append(entry); continue
        path = download(meta["url_npl"])
        counts = class_counts(path)
        total = sum(counts.values())
        building = counts.get(6, 0) / total
        vegetation = sum(counts.get(k, 0) for k in (3, 4, 5)) / total
        entry.update({"file": path.name, "class_counts": counts, "total_points": total,
                      "building_share": round(building, 4), "vegetation_share": round(vegetation, 4)})
        entry["passes"] = building >= MIN_SHARE and vegetation >= MIN_SHARE
        print(f"  read {path} | points {total:,} | building {building:.1%} | vegetation {vegetation:.1%} | passes {entry['passes']}")
        log.append(entry)
        if entry["passes"]:
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rule": "PREREGISTRATION.md, Addendum 1", "tried": log,
                               "chosen": next((e for e in log if e.get("passes")), None)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written:", OUT)


if __name__ == "__main__":
    main()
