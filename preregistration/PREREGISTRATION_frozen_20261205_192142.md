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
