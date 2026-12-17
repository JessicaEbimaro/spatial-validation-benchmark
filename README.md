# Spatial Validation Benchmark

How much does random validation overestimate GeoAI accuracy? A spatially blocked benchmark of Sentinel-2 land-cover classification around Abuja, Nigeria.

**Status: work in progress.** The code and tests are in place and a first pilot has been run on real Abuja data (see *Pilot results*). The pilot uses one ~20 km study area, one reference region and three random seeds, so it is preliminary. Do not cite the numbers as findings.

## Research question

Random pixel-level k-fold cross-validation puts spatially adjacent, autocorrelated samples in both train and test sets, which inflates accuracy. This project quantifies that inflation for a Random Forest classifier on Sentinel-2 imagery around Abuja, and asks:

1. How large is the gap between random CV and spatially blocked CV (overall accuracy, macro-F1, per-class recall)?
2. How does the gap change with block size, relative to the spatial autocorrelation range from a semivariogram?
3. How far is each CV estimate from a held-out-region "reference" estimate?
4. Do top-label calibration (ECE) and predictive entropy change between schemes?

The general phenomenon is already documented in the literature (for example Karasiak et al., 2022, *Machine Learning*). The contribution here is a reproducible, open Abuja case study and benchmark code, not a new discovery.

## Design

- **Imagery:** Sentinel-2 L2A dry-season composite (default Jan-Feb 2021), bands B02, B03, B04, B08, B11, B12, SCL-based cloud mask, UTM zone 32N (EPSG:32632).
- **Features:** six bands plus NDVI, NDBI, MNDWI, BSI.
- **Labels:** ESA WorldCover 2021.
- **Sampling:** stratified by class with a minimum pixel spacing.
- **Validation schemes:** random k-fold; spatial block k-fold over several block sizes with a distance buffer between train and test points (guarantee checked by tests); region holdout as the reference.
- **Model:** Random Forest.
- **Block sizes:** informed by an empirical semivariogram range (heuristic).

## Pilot results (preliminary)

Settings: 200 samples per class, block sizes 1000/2500/5000 m, 3 folds, seeds 0-2, 100 trees. Estimated autocorrelation range: about 8.3 km. Reference (held-out region) overall accuracy: **0.5375**.

| Scheme | Block size (m) | OA (mean ± SD) | Macro-F1 | ECE | Gap vs random | Abs. error vs reference |
|---|---|---|---|---|---|---|
| Random | - | 0.657 ± 0.005 | 0.629 | 0.032 | - | 0.119 |
| Block | 1000 | 0.615 ± 0.031 | 0.593 | 0.062 | 0.042 | 0.077 |
| Block | 2500 | 0.514 ± 0.122 | 0.481 | 0.120 | 0.143 | 0.023 |
| Block | 5000 | 0.507 ± 0.102 | 0.478 | 0.128 | 0.150 | 0.031 |

In this pilot, random CV reported higher accuracy than the held-out region (0.657 vs 0.5375), and larger blocks moved the estimate closer to it. These results are consistent with random CV being optimistic, but they do not support a conclusion about a best block size.

**Read before citing:**

- One reference region. The comparison with the held-out region rests on a single region.
- Three seeds. The standard deviations at 2500 m and 5000 m (about 0.10-0.12) are large, and the 2500 m and 5000 m results are not distinguishable.
- Rare classes. Water and wetland are sparse in some training folds at large block sizes (a wetland-free training fold occurred in two runs), which can lower accuracy independently of spatial extrapolation.
- Block sizes stay below the estimated range because the study area is only about 20 km wide.

## Limitations

- **Label circularity.** WorldCover is itself a Sentinel-based classification. Accuracy here is agreement with that product, not with ground truth. This is acceptable for studying the gap between validation schemes, but it must not be reported as map accuracy. An independent reference set from high-resolution imagery would strengthen the study.
- The region holdout is one reference estimate, not a truth oracle.
- The semivariogram range estimate is a heuristic.
- A single study area and a single model family.

## Planned work

- Multiple held-out reference regions (`scripts/run_multi_region.py`) and 10 or more seeds.
- Handling of rare classes (drop or merge options, reported alongside the full-class results).
- A larger study area so block sizes can reach and exceed the autocorrelation range.
- An independent reference label set.

## Reproduce

```
pip install -e ".[download,dev]"
pytest
python scripts/run_synthetic_demo.py            # code check on synthetic data only

python scripts/download_s2_worldcover.py --dry-run          # check access first
python scripts/download_s2_worldcover.py --out data/processed   # resumable: rerun if interrupted

python scripts/run_benchmark.py --raster data/processed/s2_composite.tif \
    --labels data/processed/labels.tif --out results/pilot \
    --n-per-class 200 --block-sizes 1000,2500,5000 --n-splits 3 --seeds 0,1,2 --n-estimators 100

python scripts/run_multi_region.py --help       # several reference regions, class drop/merge
```

Outputs go to `results/`: `cv_results_all_runs.csv`, `cv_summary.csv`, `oa_vs_block_size.png`, `run_metadata.json`. The synthetic demo is a code sanity check and says nothing about Abuja or real-world accuracy.

## Layout

```
src/svb/        splits, io, features, models, variogram, experiment, pipeline, multiregion, synthetic
scripts/        download, run_benchmark, run_multi_region, run_synthetic_demo
tests/          split/leakage tests, sampling/feature tests, end-to-end and multi-region tests
```

## License

Code: MIT. ESA WorldCover and Sentinel-2 data have their own licences; see their providers.
