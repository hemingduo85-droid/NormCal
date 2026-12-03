# Data and reproducibility protocol

## Sources

- Internal PSMA: [TCIA PSMA-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/).
- Internal FDG: [TCIA FDG-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/).
- Challenge releases and external resources: [autoPET-IV](https://autopet-iv.grand-challenge.org/) and [official autoPET-V repository](https://github.com/lab-midas/autoPETV).

The external evaluation uses the DEEP-PSMA PSMA/FDG cohorts described in the paper (99/100 scans). Match the data revision and preprocessing when reproducing the experiments, since SUV conversion and resampling can differ across releases.

## Training and test sets

The released experiments use fixed examination-level lists in `configs/historical_splits.csv`:

| Cohort | Normal training scans | Negative test scans | Positive test scans |
|---|---:|---:|---:|
| PSMA | 42 | 18 | 18 |
| FDG | 405 | 101 | 101 |

Reference models are trained on lesion-negative paired PET/CT scans for 30 epochs. Checkpoints are selected by normal training loss. Three-dimensional segmentation is evaluated on the positive test scans.

When constructing a new cohort, group all examinations of each provider-defined patient into one train/validation/test partition and reserve test data for final evaluation. Patient identities should come from the provider's metadata.

Mapping schema for `scripts/check_splits.py` and `scripts/prepare.py`:

```csv
case_id,source_namespace,subject_id
psma_example_2020-01-01,provider_collection_v1,official_subject_001
```

Replace the example with identities from the provider metadata. `check_splits.py` checks mapping completeness and scan/patient overlap.

## Preprocessing and evaluation

The original training caches contain 6,974 PSMA and 99,961 FDG body-valid coronal center planes. Context uses two neighboring CT planes on each side, with edge replication. The input NIfTI pair must have matching shape, spacing, origin and direction.

The paper’s 2D detection protocol selects lesion-positive images using a ≥50-pixel lesion-area criterion after preprocessing. Three-dimensional evaluation uses complete volumes. `scripts/evaluate.py` computes the four 3D segmentation metrics.

The fixed Q3 component filter acts on the common initial mask before seed selection and refinement. The seven features are final anomaly score, local UCR score, local raw residual, PET, physiological prior, local uncertainty and normalized signed boundary distance. The shared head uses ESM positive/negative pseudo-labels from normal PSMA scans. Synthetic anomalies were used to calibrate the foreground budget; the release provides the frozen budget values.

After training new reference models, `calibrate.py` computes normal arm/energy statistics and priors and fits the PSMA pseudo-seed head. FDG reuses the PSMA head. The script takes β and ρ from the supplied configuration. Use the released bundles to reproduce the frozen paper inference settings.

## Provenance

`configs/source_provenance.json` records source-file hashes. `configs/pretrained_provenance.json` records checkpoint, calibration and distributed inference-file hashes for reproducibility.

## Release verification

Release checks cover one-batch reference training on synthetic data, raw PET/CT inference and native-space output geometry. Replaying the 3D segmentation stage on one archived PSMA case and one archived FDG case reproduced the stored masks exactly. Check details and the verification environment are in `configs/verification.json`.
