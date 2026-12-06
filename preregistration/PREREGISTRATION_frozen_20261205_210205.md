# Preregistration: own point-cloud classification against the IGN LiDAR HD classes

Approved on 2026-12-05, together with both addenda, before any LiDAR HD point was read. The only data looked at before writing it were class counts from 300 × 300 m samples of seven USGS 3DEP projects, none of which is used here, and the IGN content description of LiDAR HD (version 1.0, July 2026).

## Main protocol

1. **Contrast.** Agreement, class by class, between my classification and the one published by the mapping agency, for ground, building and vegetation. It is reported as agreement with the agency, never as accuracy, because the agency labels are not field truth.
2. **Data and split.** One block of about 1 km², chosen by the rule in Addendum 1 before anything is classified. The block is divided into 100 × 100 m cells; half of the cells are drawn for training and half for testing, with seed 42.
3. **Model, fixed in advance and not tuned against the test cells.**
   - Ground with the SMRF filter at its default parameters.
   - Noise by statistical removal of isolated points (8 neighbours, 2.5 standard deviations).
   - Building, vegetation or other with a random forest of 200 trees. Features: height above my ground model; planarity, linearity, scattering and verticality from 20 neighbours; return number; number of returns; intensity.
   - The agency class never enters as a feature.
4. **Statistic and thresholds.**
   - F1 per class with a 95 % interval from a bootstrap over test cells (2,000 resamples), plus the full confusion matrix.
   - Thresholds written before looking: ground ≥ 0.95, building ≥ 0.85, vegetation ≥ 0.85.
   - A class below its threshold is reported as such, and the model is not refitted to pass it.
5. **Counter-tests.**
   - (a) Shuffled labels: the model is trained on shuffled labels, and its F1 must fall to chance level.
   - (b) Blind review: 200 points where my class and the agency class disagree, stratified by class pair, are reviewed blind. The review tool shows the two labels as "A" and "B" in random order, so the reviewer cannot tell which one is mine. A pilot of 5 points comes first.
   - The result of (b) splits the disagreement into my errors and agency errors.

**Implementation note.** PDAL is not available in this Python environment, so SMRF is written in NumPy and SciPy with the PDAL defaults (cell 1 m, slope 0.15, window 18 m, threshold 0.5 m, scalar 1.25). Before use it is checked against the agency ground class on a block that is not used for evaluation. This changes the implementation, not the method.

## Addendum 1: data and classes

1. **Source.** IGN LiDAR HD (France), Licence Ouverte 2.0, Lambert-93 (EPSG:2154) with IGN69 heights, read by bounding box from the official EPT index.
2. **City, in this fixed order:** Sète, Palavas-les-Flots, Marseille. All three are on the Mediterranean, where the tide is about 30 cm, so heights above IGN69 are close to heights above the sea. On the Atlantic coast the tide exceeds 5 m and a +1 m threshold would mean nothing.
3. **Block.** The 1 km square of the Lambert-93 kilometre grid that contains the town hall, located on OpenStreetMap. The first city whose block meets all three conditions is used:
   - classified automatically and then corrected by hand (process ST_AUTO_MANUEL or ST_AUTO_MANUEL_POST_EXP in the LiDAR HD metadata);
   - building (class 6) holds at least 5 % of the points;
   - vegetation (classes 3 to 5) holds at least 5 % of the points.
   Only these counts are consulted before the choice.
4. **Class equivalences.** Ground = 2; building = 6; vegetation = 3 + 4 + 5; other = 1, 9, 17 and 64. Virtual points (66) and uncertain buildings (67) are left out of the evaluation.
5. **Noise.** LiDAR HD has no noise class. My noise filter is still applied, and its output is only described.
6. **Vegetation caveat.** IGN splits vegetation by height above its own ground, and height above ground is one of my features. Agreement on vegetation will be somewhat inflated, and the report says so.
7. The thresholds of the main protocol do not change.

## Addendum 2: flood exposure question

This is computed after the classification, on the whole block, with the model's predictions in every cell, training cells included.

1. **Question.** What fraction of the buildings in the block has the ground at its foot below +0.5 m and below +1.0 m above IGN69?
2. **Building.** A connected group of my building points with a footprint of at least 20 m².
3. **Ground at the foot.** The median of my ground model in a 2 m ring around the footprint.
4. **Counter-calculation.** The same calculation with the IGN classes. The difference shows how much the answer depends on who classifies.
5. **Stated limit.** This is static exposure to a water level. Waves, dikes and drainage are not modelled.

## Addendum 3: water and boats (version 2 of the classification)

Approved on 2026-12-05, after the version 1 results and the post-hoc flood diagnostics had been seen. Version 1 stays as reported; version 2 is reported next to it, never in its place.

1. **Why.** In version 1 the ground filter takes water for ground, the largest single source of ground disagreement, and the flood question counted objects standing on water as buildings. Both are addressed with rules of my own. IGN classes still never enter as input on the Sète block.
2. **Water.** On the 1 m grid of the ground filter, a cell holding at least one of my ground points is water when both hold:
   - the median height of its ground points lies between -0.5 m and an upper limit U above IGN69;
   - its number of ground points is below D times the median over all cells holding ground points, or the median intensity of its ground points is below I times the median intensity of all my ground points.

   Water cells in connected regions (8-neighbour) smaller than 100 m² go back to ground. My ground points in water cells become "other". The ground model used for the flood question is not changed.
3. **Calibration, on the neighbouring tile only.** U ∈ {0.3, 0.5, 0.7} m, D ∈ {0.25, 0.5, 0.75} and I ∈ {0.25, 0.5, 0.75} are chosen on tile LHD_FXX_0756_6258, which is not scored, as the combination with the highest point-level F1 of my water against IGN class 9, with the same noise and ground filters as on Sète. Ties go to the smaller U, then the smaller D, then the smaller I. The chosen values are written to a results file before the rule is applied to Sète, and are not changed afterwards.
4. **Boats.** A building from Addendum 2 (a connected group of at least 20 m²) becomes "other", with all its points, when all three hold:
   - at least 25 % of the cells of its 2 m ring are my water;
   - its footprint is at most 400 m²;
   - the median height of its points above its ground at the foot is at most 5 m.
5. **Report.** The test cells, bootstrap and thresholds (0.95 / 0.85 / 0.85) are those of the main protocol. For version 1 and version 2 side by side:
   - F1 per class with its 95 % interval;
   - the confusion matrix;
   - the flood counts of Addendum 2, version 2 counting the buildings left after the boat rule;
   - the number of objects turned into boats, and how many of them hold any IGN building point. A boat rule that removes IGN buildings counts against it.
6. **What it cannot do.** It does not identify the objects on land, and counter-test (b) is still pending.
