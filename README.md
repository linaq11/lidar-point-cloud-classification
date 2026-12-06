# Lidar Point Cloud Classification

An open pipeline that classifies an airborne lidar point cloud into ground, buildings, vegetation and other, checks the result against the classification published by the French mapping agency (IGN), and uses both to ask how many buildings in a coastal city stand on ground below a given water level. The test case is one square kilometre of central Sète, on the Mediterranean coast of France. Every threshold and rule was written down before any score was computed ([PREREGISTRATION.md](PREREGISTRATION.md)).

**Live dashboard: https://linaq11.github.io/lidar-point-cloud-classification/**

![Dashboard: my classes over central Sète, buildings below +1.0 m in blue, and a 3-D view of the point cloud](docs/screenshot_dark_en.jpg)

## What it does

1. **Picks the block by rule.** `scripts/01_select_block.py` geocodes the town hall of each candidate city in a fixed order (Sète, Palavas-les-Flots, Marseille), takes the 1 km IGN LiDAR HD tile that holds it and keeps the first one classified by IGN's automatic-plus-manual process with at least 5 % building and 5 % vegetation points.
2. **Finds the ground.** `src/lidarclass/ground.py` removes isolated points (statistical outlier removal, 8 neighbours, 2.5 standard deviations) and runs the Simple Morphological Filter (Pingel et al., 2013), written in NumPy and SciPy with PDAL's default parameters. It was tested first on a neighbouring tile that is not scored.
3. **Describes every point.** `src/lidarclass/features.py` computes height above the ground model, planarity, linearity, scattering and verticality from the 20 nearest neighbours (Weinmann et al., 2015), plus return number, number of returns and intensity.
4. **Classifies.** A random forest (200 trees) is trained on half of the 100 by 100 m cells, chosen at random, and scored on the other half against IGN's classes, with F1 per class and a 95 % bootstrap interval over cells (`scripts/03_classify.py`). The same model is retrained on shuffled labels as a counter-test.
5. **Asks the flood question.** `scripts/05_flood.py` groups connected building points into buildings, takes the median of the ground model in a 2 m ring around each footprint and counts the buildings whose ground at the foot is below +0.5 m and +1.0 m above IGN69. It does the same with IGN's classes.
6. **Shows it.** `scripts/06_web_data.py` writes the data for a bilingual dashboard (English and Spanish, dark and light) with the classified block over satellite imagery, a water-level slider that raises the exposed buildings in 3-D, and a rotatable view of 450,000 returns at the town hall.

## Results

| Block | |
|---|---|
| Tile | LHD_FXX_0756_6257, Sète, flown 27 and 28 May 2021 |
| Points | 22,521,130 |
| IGN classes | 50.8 % building, 8.8 % vegetation |

### Agreement with IGN

Scored on the 50 held-out cells. The targets were fixed in advance.

| Class | F1 | 95 % interval | Target | Shuffled labels |
|---|---|---|---|---|
| Ground | 0.836 | 0.776 to 0.885 | 0.95 | 0.836 |
| Building | 0.905 | 0.891 to 0.918 | 0.85 | 0.868 |
| Vegetation | 0.577 | 0.515 to 0.624 | 0.85 | 0.000 |
| Other | 0.320 | 0.233 to 0.422 | none | 0.000 |

Buildings meet the target; ground and vegetation do not. Ground falls short mainly because the ground filter, like most of its kind, takes the flat water of the canals and the port for ground, where IGN has a water class: over the whole block, IGN water is the largest group among the points wrongly called ground (1.17 million, against 0.55 million building points). Vegetation is confused with buildings in both directions, about 225,000 points each way. The shuffled-label counter-test matters for reading the building score: with labels shuffled, the forest calls nearly every non-ground point a building and still reaches 0.868, so the trained forest adds only about 0.04 over the ground filter alone. The most useful descriptors were height above ground (0.26 of the importance) and scattering (0.26).

On the neighbouring tile used to test the ground filter, ground F1 was 0.81 (recall 0.97, precision 0.69). The disagreements there were water, the roofs of warehouses wider than the 18 m filter window, and low vegetation under 50 cm.

![Top view of the block: IGN classes, this repository's classes, and where they differ](figures/fig_classes.png)

### How many buildings stand below the water

| Ground at the foot below | This repository (286 buildings) | IGN classes (175 buildings) |
|---|---|---|
| +0.5 m IGN69 | 26 (9.1 %) | 1 (0.6 %) |
| +1.0 m IGN69 | 42 (14.7 %) | 2 (1.1 %) |

The two answers differ by more than ten times, and the difference comes from who draws the buildings, not from the ground model: with my footprints and IGN's ground the counts are 37 and 45, and with IGN's footprints and my ground they are 2 and 2. A diagnostic added after seeing the result (not preregistered) shows why. Of my 42 buildings below +1.0 m, 41 are objects that IGN leaves unclassified. Eighteen of them have water in at least a quarter of the ring around them: they are most likely moored boats, and one of them, looked at on the map, is an elongated object of 193 m² and 4 m high lying in the water along a quay. The other 23 stand on low ground on land and are not identified here. With IGN's classes, 2 of 175 buildings (1.1 %) have the ground at their foot below +1.0 m.

This is static exposure to a still water level. Waves, dikes, drainage and the timing of a storm are not modelled.

![Profile through the town hall, coloured by class](figures/fig_profile.png)

## Data

| Item | Value |
|---|---|
| Lidar | IGN LiDAR HD, COPC tiles found through the WFS layer `IGNF_LIDAR-HD_METADONNEE:metadata`, Licence Ouverte 2.0 |
| Coordinates | Lambert-93 (EPSG:2154), heights in IGN69 |
| Classes used | 2 ground; 6 building; 3, 4 and 5 vegetation; 1, 9, 17 and 64 other; 66 and 67 left out |
| Town hall | OpenStreetMap through Nominatim |
| Basemap in the dashboard | Esri World Imagery |

## Running it

```
pip install -r requirements.txt
python scripts/01_select_block.py     # download and choose the tile
python scripts/02_ground_check.py     # test the ground filter on the neighbouring tile
python scripts/03_classify.py         # ground, features, forest, scores (about 20 minutes)
python scripts/04_figures.py
python scripts/05_flood.py
python scripts/06_web_data.py
pytest tests
```

The tiles (about 100 MB each) go to `data/`, which is not tracked. To open the dashboard locally, serve `docs/` with `python -m http.server --directory docs`.

## References

- Pingel, T. J., Clarke, K. C., and McBride, W. A. (2013). An improved simple morphological filter for the terrain classification of airborne LIDAR data. *ISPRS Journal of Photogrammetry and Remote Sensing*, 77, 21-30.
- Weinmann, M., Jutzi, B., Hinz, S., and Mallet, C. (2015). Semantic point cloud interpretation based on optimal neighborhoods, relevant features and efficient classifiers. *ISPRS Journal of Photogrammetry and Remote Sensing*, 105, 286-304.
- IGN (2026). *LiDAR HD: descriptif de contenu*, version 1.0, July 2026.

## License

Code under the MIT License. Lidar data from IGN under the Licence Ouverte 2.0.
