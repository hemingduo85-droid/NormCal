# Data and reproducibility protocol

## Sources

- Internal PSMA: [TCIA PSMA-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/).
- Internal FDG: [TCIA FDG-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/).
- Challenge releases and external resources: [autoPET-IV](https://autopet-iv.grand-challenge.org/) and [official autoPET-V repository](https://github.com/lab-midas/autoPETV).

Use the data revision corresponding to the experiment: later autoPET releases may change SUV conversion or resampling. The manuscript calls the external cohorts DEEP-PSMA PSMA/FDG (99/100 scans); this release supplies no external scans or independently verified external inclusion manifest. Consult the provider's release metadata before reconstructing those cohorts.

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

The example is illustrative. Export real mappings from the provider metadata; never derive them by truncating filenames. The checker refuses incomplete or ambiguous mappings and returns a nonzero exit code for overlap.

## Preprocessing and evaluation

The original training caches contain 6,974 PSMA and 99,961 FDG body-valid coronal center planes. Context uses two neighboring CT planes on each side, with edge replication. The input NIfTI pair must have matching shape, spacing, origin and direction.

The paper's 2D detection protocol selects lesion-positive images using a ≥50-pixel lesion-area criterion after preprocessing. That 2D filtering does not crop the full volumes used for 3D metrics. The included evaluation command is the 3D endpoint; it does not rerun the full detection benchmark or baseline methods.

The fixed Q3 component filter acts on the common initial mask before seed selection and refinement. The seven features are final anomaly score, local UCR score, local raw residual, PET, physiological prior, local uncertainty and normalized signed boundary distance. The shared head's positive/negative labels are ESM pseudo-labels from original normal PSMA scans, not injected-lesion coordinates. Synthetic anomalies were used for historical foreground-budget calibration; the release uses the frozen numerical budgets rather than retuning them.

`calibrate.py` is a compact normal-only recomputation entry point for newly trained models. It recalculates arm/energy statistics and priors and fits a PSMA pseudo-seed head; FDG reuses that head. It retains the supplied β/ρ configuration, so a new study must justify those settings for its own data. Archived bundles, rather than a new calibration run, preserve the paper's frozen calibration values.

## Provenance

`configs/source_provenance.json` records the original project-relative source paths and hashes before portability edits. `configs/pretrained_provenance.json` records original checkpoint/calibration hashes and each distributed inference file. Optimizer state, server paths and training caches are excluded from downloadable weights. Source history, alternate experiments, internal manuscripts, baseline implementations and patient volumes are not part of this compact release.

## Release verification

Both reference training entry points were exercised for one batch on synthetic data. Raw PET/CT inference and native geometry output were smoke-tested. The released 3D segmentation stage was replayed on one archived PSMA case and one archived FDG case and produced zero differing voxels relative to the final stored masks. This is not a claim that the entire cohort, full training schedule, or recomputed calibration was rerun. Exact checks and the verification environment are in `configs/verification.json`.
