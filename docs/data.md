# Data and reproducibility protocol

## Sources

- Internal PSMA: [TCIA PSMA-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/).
- Internal FDG: [TCIA FDG-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/).
- Challenge releases and external resources: [autoPET-IV](https://autopet-iv.grand-challenge.org/) and [official autoPET-V repository](https://github.com/lab-midas/autoPETV).

Use the data revision corresponding to the experiment: later autoPET releases may change SUV conversion or resampling. The manuscript calls the external cohorts DEEP-PSMA PSMA/FDG (99/100 scans); this release supplies no external scans or independently verified external inclusion manifest. Consult the provider's release metadata before reconstructing those cohorts.

## Historical cohorts versus new splits

`configs/historical_splits.csv` was exported from the frozen examination directories used by the original project: PSMA 42 normal training scans and 36 test scans; FDG 405 normal training scans and 202 test scans. It is an examination manifest, not proof of patient independence.

Earlier project audits reported 7 PSMA and 33 FDG patient keys crossing the historical train/test boundary. This release does not independently re-adjudicate those identity mappings and does not repeat the draft's blanket patient-disjointness claim. A definitive patient-level assertion requires the authoritative provider mapping and source namespace. Distinct study dates or folder names alone do not establish distinct patients.

For new experiments:

1. Resolve each complete examination ID to the provider's Subject ID; retain a source namespace where unrelated releases reuse identifiers.
2. Assign all examinations of a patient to one split. Keep test patients out of training, calibration and checkpoint selection.
3. Use only confirmed lesion-negative scans for reference training and normal calibration. Select hyperparameters on training/development data, then freeze them before test evaluation.
4. Save the examination manifest, identity mapping, seed and selected checkpoint. Do not relabel a new split as the historical paper experiment.

The historical reference checkpoints were selected by the lowest normal training loss over 30 epochs. No independent validation cohort was used for that selection. A 24/6 split found in a historical router experiment belongs to an unused router branch, not the released soft all-reference fusion.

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
