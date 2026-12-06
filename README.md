# Lidar Point Cloud Classification

An open pipeline that classifies an airborne lidar point cloud into ground, buildings, vegetation and other, compares the result with the classification published by the French mapping agency (IGN), and uses both to ask how many buildings in a coastal city stand on ground below a given water level. The test case is one square kilometre of central Sète, on the Mediterranean coast of France. The thresholds, the split and the flood rule were written down before any score was computed ([PREREGISTRATION.md](PREREGISTRATION.md)); the deviations and the one check still pending are listed below. A second version with rules for water and boats, written down after seeing the first results and before computing it, is reported next to the first.

Scores are agreement with IGN, not accuracy: IGN's classes are not field truth.

**Live dashboard: https://linaq11.github.io/lidar-point-cloud-classification/**

![Dashboard: the pipeline's classes over central Sète, buildings below +1.0 m in blue, and a 3-D view of the point cloud](docs/screenshot_dark_en.jpg)

## What it does

1. **Picks the block by rule.** `scripts/01_select_block.py` geocodes the town hall of each candidate city in a fixed order (Sète, Palavas-les-Flots, Marseille), takes the 1 km IGN LiDAR HD tile that holds it and keeps the first one classified by IGN's automatic-plus-manual process with at least 5 % building and 5 % vegetation points.
2. **Finds the ground.** `src/lidarclass/ground.py` flags isolated points as noise (statistical outlier removal, 8 neighbours, 2.5 standard deviations) and runs the Simple Morphological Filter (Pingel et al., 2013), written in NumPy and SciPy with PDAL's default parameters. It was tested first on a neighbouring tile that is not scored.
3. **Describes every point.** `src/lidarclass/features.py` computes height above the ground model, planarity, linearity, scattering and verticality from the 20 nearest neighbours (Weinmann et al., 2015), plus return number, number of returns and intensity.
4. **Classifies.** A random forest (200 trees) is trained on half of the 100 by 100 m cells, drawn with seed 42, and scored on the other half against IGN's classes, with F1 per class and a 95 % bootstrap interval over cells (`scripts/03_classify.py`). The same model is retrained on shuffled labels as a counter-test.
5. **Asks the flood question.** `scripts/05_flood.py` groups connected building points into buildings, takes the median of the ground model in a 2 m ring around each footprint and counts the buildings whose ground at the foot is below +0.5 m and +1.0 m above IGN69. It does the same with IGN's classes.
6. **Shows it.** `scripts/06_web_data.py` writes the data for a bilingual dashboard (English and Spanish, dark and light) with the classified block over satellite imagery, a water-level slider that raises the exposed buildings in 3-D, and a rotatable view of 450,000 returns, a random subsample of the 400 by 400 m window nearest the town hall.

## Results

| Block | |
|---|---|
| Tile | LHD_FXX_0756_6257, Sète, flown 27 and 28 May 2021 |
| Points | 22,521,130 |
| IGN classes | 50.8 % building, 8.8 % vegetation |
| Flagged as noise by the noise filter | 509,920 |

### Agreement with IGN

Scored on the 50 held-out cells. The targets were fixed in advance.

| Class | F1 | 95 % interval | Target | Shuffled labels |
|---|---|---|---|---|
| Ground | 0.836 | 0.776 to 0.885 | 0.95 | not from the forest |
| Building | 0.905 | 0.891 to 0.918 | 0.85 | 0.868 |
| Vegetation | 0.577 | 0.515 to 0.624 | 0.85 | 0.000 |
| Other | 0.320 | 0.233 to 0.422 | none | 0.000 |

Points in the test cells, the pipeline's class (rows) against IGN's (columns):

| | IGN ground | IGN building | IGN vegetation | IGN other |
|---|---|---|---|---|
| Ground | 2,957,423 | 261,149 | 99,832 | 777,157 |
| Building | 5,903 | 4,903,802 | 223,535 | 95,923 |
| Vegetation | 838 | 226,474 | 467,626 | 45,958 |
| Other | 4,883 | 46,007 | 47,920 | 249,452 |
| Noise | 8,175 | 170,022 | 41,500 | 40,297 |

Buildings meet the target, ground and vegetation do not.

- **Ground.** The ground filter, like most of its kind, takes the flat water of the canals and the port for ground, where IGN has a water class. Over the whole block, IGN water is the largest single group among the points wrongly called ground (1.17 million, against 0.55 million building points), but it is not the only cause.
- **Vegetation.** On the test cells, vegetation and buildings are confused in both directions, about 225,000 points each way. The vegetation score is also somewhat inflated by design: IGN splits vegetation by height above its own ground, and height above ground is one of the features.
- **Noise.** LiDAR HD has no noise class, so every point the noise filter flags counts as a disagreement; 170,022 of them are IGN building points.
- **Shuffled labels, counter-test (a).** It fails for buildings. The preregistration asked that F1 fall to chance level. With shuffled labels the forest calls every point that is neither ground nor noise a building and still scores 0.868, above the chance level of 0.557 and above the 0.85 target. The trained forest adds about 0.04 over that baseline, so most of the building score comes from the ground filter and from half of the block being roofs. Ground is not affected by the shuffle because it comes from the ground filter, not from the forest.
- The most useful descriptors, by impurity-based importance, were height above ground (0.26) and scattering (0.26).

On the neighbouring tile used to test the ground filter, ground F1 was 0.81 (recall 0.97, precision 0.69). The points wrongly called ground there were mostly IGN water (3.6 million), building points that the 18 m-radius window does not remove (0.94 million) and IGN's lowest vegetation class, under 50 cm (0.62 million).

![Top view of the block: IGN classes, this repository's classes, and where they differ](figures/fig_classes.png)

### How many buildings stand below the water

| Ground at the foot below | This repository (286 buildings) | IGN classes (175 buildings) |
|---|---|---|
| +0.5 m IGN69 | 26 (9.1 %) | 1 (0.6 %) |
| +1.0 m IGN69 | 42 (14.7 %) | 2 (1.1 %) |

The two answers differ by more than ten times. Everything below in this section was added after seeing that result and was not preregistered.

- **Who draws the buildings matters most.** Crossing the inputs, the pipeline's footprints with IGN's ground give 37 and 45 buildings, and IGN's footprints with the pipeline's ground give 2 and 2. Swapping only the ground model changes the counts by 0 to 11 buildings; swapping who draws the buildings changes them by 20 or more.
- **What the extra buildings are.** Of the pipeline's 42 buildings below +1.0 m, 41 contain no point that IGN classes as building: 37 are mostly points IGN leaves unclassified (class 1), 3 mostly IGN ground and 1 mostly IGN bridge.
- **Some are probably boats.** 18 of those 41 have IGN water in at least a quarter of the 2 m ring around them, and look like moored boats; one of them, for example, covers 193 m², stands 4 m high and has two thirds of its ring on water. One of the 18 is mostly IGN bridge points. The other 23 have less water around them and are not identified here.

With IGN's classes, 2 of 175 buildings (1.1 %) have the ground at their foot below +1.0 m.

This is static exposure to a still water level. Waves, dikes, drainage and the timing of a storm are not modelled.

### Version 2: water and boats

After seeing the results above, two rules were added and preregistered before computing them (Addendum 3). Version 1 stays as reported.

- **Water.** A 1 m cell of ground is water when its median height is between -0.5 and +0.3 m IGN69 and it has fewer points than 0.75 times the median cell, or returns weaker than 0.75 times the median intensity. Water patches under 100 m² go back to ground. The three thresholds were chosen on the neighbouring tile, which is not scored, out of 27 fixed combinations; there the rule found water with F1 0.68 (precision 0.99, recall 0.51 against IGN water). All three chosen values sit at an edge of the fixed grid (the count and intensity factors at the top, the height limit at the bottom, where it changes F1 by less than 0.001), and the grid was not widened. At the top edge F1 was still rising (from 0.46 to 0.68 as the intensity factor goes from 0.5 to 0.75), so better values probably lie outside the grid. The F1 of 0.68 is measured on the same tile the values were chosen on.
- **Boats.** A building becomes "other" when at least a quarter of its 2 m ring is water by that rule, its footprint is at most 400 m² and its median height above the ground at its foot is at most 5 m. These three limits were not calibrated elsewhere: they were set after looking at the version 1 objects on Sète, including the quarter-of-the-ring cut and the 193 m² example above, so the result below, that none of the removed objects holds an IGN building point, comes from a rule written with those objects in view.

On Sète the water rule took 345,384 points away from ground; 342,875 of them are IGN water and 1,407 IGN ground. That is 29 % of the 1,169,379 IGN water points version 1 called ground. The boat rule removed 9 objects, all below +1.0 m in version 1; none of them holds a single IGN building point.

| | Version 1 | Version 2 |
|---|---|---|
| Ground F1 | 0.836 (0.776 to 0.885) | 0.863 (0.811 to 0.902) |
| Building F1 | 0.905 (0.891 to 0.918) | 0.905 (0.891 to 0.918) |
| Vegetation F1 | 0.577 (0.515 to 0.624) | 0.577 (0.515 to 0.624) |
| Other F1 | 0.320 (0.233 to 0.422) | 0.531 (0.388 to 0.667) |
| Buildings | 286 | 277 |
| Ground at the foot below +0.5 m | 26 | 17 |
| Ground at the foot below +1.0 m | 42 | 33 |

Ground still misses its 0.95 target, and the flood answer moves from 42 to 33 buildings below +1.0 m against IGN's 2. Of the 33, 32 contain no IGN building point, and 9 of those 32 still have IGN water in at least a quarter of their ring. For 8 of the 9, less than a quarter of the ring is water by the rule, so the boat rule does not reach them; the ninth covers 679 m², above the 400 m² limit, and is mostly IGN bridge points. None of these objects has been checked by eye, so none is identified as a boat. Full numbers, including the version 2 confusion matrix, are in `results/version2.json`.

![Profile through the town hall, coloured by class](figures/fig_profile.png)

## Deviations from the preregistration and pending checks

- **Counter-test (b), the blind review of 200 disagreement points, has not been done yet.** Until it is, a disagreement with IGN is not split into errors of the pipeline and errors of IGN.
- **Data access.** The preregistration says the points are read by bounding box from IGN's EPT index. That index does not cover Sète (it stops at x = 736 km in Lambert-93), so whole COPC tiles are downloaded instead, found through the WFS layer `IGNF_LIDAR-HD_METADONNEE:metadata`. The points are the same.
- **Training sample.** The forest is trained on a random sample of 1,000,000 of the 6,733,054 points in the training cells that the filters leave as neither ground nor noise and that IGN does not call ground (seed 42).
- **Flood ring.** Ring cells that hold building points are left out of the median, because there the ground is interpolated under a roof; if nothing is left, the whole ring is used.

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
python scripts/03_classify.py         # ground, features, forest, scores (about 20 minutes on a laptop)
python scripts/04_figures.py
python scripts/05_flood.py
python scripts/06_web_data.py
python scripts/07_water_calibrate.py  # version 2: water thresholds on the neighbouring tile
python scripts/08_version2.py         # version 2: water and boats on Sète, next to version 1
pytest tests
```

The tiles (about 100 MB each) go to `data/`, which is not tracked. To open the dashboard locally, serve `docs/` with `python -m http.server --directory docs`.

## References

- Pingel, T. J., Clarke, K. C., and McBride, W. A. (2013). An improved simple morphological filter for the terrain classification of airborne LIDAR data. *ISPRS Journal of Photogrammetry and Remote Sensing*, 77, 21-30.
- Weinmann, M., Jutzi, B., Hinz, S., and Mallet, C. (2015). Semantic point cloud interpretation based on optimal neighborhoods, relevant features and efficient classifiers. *ISPRS Journal of Photogrammetry and Remote Sensing*, 105, 286-304.
- IGN. *LiDAR HD: descriptif de contenu*, version 1.0, edition dated July 2026. https://data.geopf.fr/annexes/ressources/documentation/DC_LiDAR_HD_1-0.pdf

## License

Code under the MIT License. Lidar data from IGN under the Licence Ouverte 2.0.
