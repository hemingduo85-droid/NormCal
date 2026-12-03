# NormCal

**Uncertainty-Aware Normality Modeling and Patient-Specific Calibration for Whole-Body PET/CT Anomaly Detection and Lesion Segmentation**

Mingduo He, Yifei Chen, Yuanhan Wang, Beining Wu, Mingxuan Liu, Qiyuan Tian

[Method](#method) · [Data](#datasets) · [Training](#training) · [Inference](#inference) · [Results](#results) · [Citation](#citation)

NormCal learns normal PET appearance from lesion-negative paired PET/CT scans. Two CT-conditioned normal references provide uncertainty-calibrated anomaly evidence; a fixed shared head and scan-specific statistics turn this evidence into a native-space 3D lesion mask.

## Method

![NormCal overview](assets/method.png)

- **Normal references:** local and context-adaptive 2.5D CT-to-PET models.
- **UCR + RER:** normal-calibrated residuals and soft all-reference evidence fusion.
- **3D segmentation:** physiological suppression → foreground budget → fixed component filter → ESM pseudo-seeds → SAC → SFP.

The seven-feature linear head is learned offline from pseudo-seeds on normal PSMA scans and shared by PSMA and FDG. Inference estimates per-scan feature statistics; it does not optimize network weights or access lesion annotations.

## Code tree

```text
NormCal/
├── afseg/                 # Reference networks, scoring, seeds, 3D refinement, metrics
├── scripts/
│   ├── prepare.py         # Aligned, normal-only coronal cache
│   ├── train_local.py     # Local normal reference
│   ├── train_context.py   # Context-adaptive normal reference
│   ├── calibrate.py       # Training-normal statistics, atlas, shared head
│   ├── infer.py           # PET/CT → native-space score and binary mask
│   ├── evaluate.py        # DSC, PPV, HD95, ASSD
│   └── check_splits.py    # Scan/patient overlap audit
├── configs/               # Parameters, frozen scan lists, source/weight hashes
├── assets/                # Method diagram, paper tables, representative figures
├── docs/                  # Data protocol and complete paper results
└── tests/                 # Numerical and geometry checks
```

## Datasets

Download data from the providers; no patient images or lesion masks are included in this repository.

| Cohort | Source | Normal training scans | Internal test scans | 3D test scans |
|---|---|---:|---:|---:|
| autoPET PSMA | [TCIA PSMA-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/) | 42 | 18 negative + 18 positive | 18 positive |
| autoPET FDG | [TCIA FDG-PET-CT-Lesions](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/) | 405 | 101 negative + 101 positive | 101 positive |
| External PSMA / FDG | [autoPET-V data resources](https://github.com/lab-midas/autoPETV) | — | 99 / 100 external scans | 99 / 100 |

Historical examination lists are in [historical_splits.csv](configs/historical_splits.csv). They are **not certified patient-disjoint splits**. New experiments should group every examination of the same provider-defined patient into a single train/validation/test partition. The historical training runs selected reference checkpoints by normal training loss, with no independent validation cohort. See [data and split protocol](docs/data.md) before reproducing or constructing a new split.

CT is clipped to [−160, 240] HU and PET SUV to [0, 10], mapped to [0, 255], and resized to 256 × 256 in the coronal plane. Each reference consumes five adjacent CT planes. Full physical geometry is retained for 3D inference and evaluation.

## Environment

Recorded paper training environment: **PyTorch 2.7.1+cu118, CUDA 11.8, NVIDIA A40**. The following is a pinned release environment; ancillary package pins are not claimed to be a recovered historical environment lock.

```bash
git clone https://github.com/hemingduo85-droid/NormCal.git
cd NormCal
conda create -n normcal python=3.10.19 -y
conda activate normcal
export PYTHONNOUSERSITE=1
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Training

Use aligned `ct.nii.gz` (HU) and `pet.nii.gz` (SUV) in `data/normal/<case_id>/`. Create `data/splits/train/normal/<case_id>/` directories as the training whitelist. Supply `data/patient_mapping.csv` with `case_id,source_namespace,subject_id` from official metadata; filename prefixes are not accepted as patient identities.

```bash
python scripts/check_splits.py \
  --splits configs/historical_splits.csv --mapping data/patient_mapping.csv

python scripts/prepare.py \
  --raw-root data/normal --split-root data/splits \
  --mapping data/patient_mapping.csv --expected-count 42 --output runs/psma/cache

python scripts/train_local.py \
  --manifest runs/psma/cache/manifest.json --output runs/psma/local \
  --epochs 30 --batch-size 8 --base-channels 32 --lr 0.001 \
  --weight-decay 0.00001 --seed 1203 --device cuda

python scripts/train_context.py \
  --manifest runs/psma/cache/manifest.json --output runs/psma/context \
  --expected-studies 42 --expected-subjects 30 \
  --epochs 30 --batch-size 8 --base-channels 32 --lr 0.001 \
  --weight-decay 0.00001 --seed 1203 --device cuda

python scripts/calibrate.py \
  --manifest runs/psma/cache/manifest.json --mapping data/patient_mapping.csv \
  --local runs/psma/local/checkpoint_best.pt \
  --context runs/psma/context/checkpoint_best.pt \
  --prior runs/psma/local/physiology_prior.npy --config configs/psma.json \
  --output runs/psma/bundle --device cuda
```

Use your actual scan/patient counts when creating a new split. The overlap checker exits unsuccessfully on overlap; it does not silently repair the historical cohort. For the historical FDG training cohort, use 405 scans / 366 patient groups, `configs/fdg.json`, and pass `--shared-head runs/psma/bundle/shared_head.npz` to calibration.

Both reference networks use AdamW, cosine annealing and `L1 + 0.25 × gradient loss + 0.05 × uncertainty loss`. The shared head uses 100 AdamW steps, learning rate 0.03, weight decay 0.0001 and seed 3108. Calibration reads normal scans only; its pseudo-foreground is not a real-lesion annotation. Recomputed calibration is a new run, not a bitwise substitute for archived paper artifacts.

## Inference

Download the frozen model bundles from [Releases](https://github.com/hemingduo85-droid/NormCal/releases/tag/v0.1.0). They include inference-only reference weights, normal calibration, priors and the shared head. Large files are kept outside Git history.

```bash
mkdir -p weights
curl -L --fail -o weights/normcal_psma.zip \
  https://github.com/hemingduo85-droid/NormCal/releases/download/v0.1.0/normcal_psma.zip
unzip weights/normcal_psma.zip -d weights

python scripts/infer.py \
  --pet data/example/pet.nii.gz --ct data/example/ct.nii.gz \
  --case-id psma_example_2020-01-01 --bundle weights/psma \
  --output runs/example --device cuda --batch-size 16
```

For FDG, download `normcal_fdg.zip` and use `--bundle weights/fdg`. Use the original complete examination ID for `--case-id`, since it seeds deterministic pseudo-seed subsampling. Outputs are `anomaly.nii.gz`, `initial.nii.gz`, `prediction.nii.gz`, and `audit.json`; NIfTI spacing, origin and direction follow the input CT. PET and CT must already be co-registered. The script checks geometry and does not silently register or resample mismatched inputs.

The frozen foreground fractions are 0.014865913383970215 (PSMA) and 0.01759666364576431 (FDG), with β = 1. The shared initial mask removes ≥50 mL components whose score Q3 is <24 before SAC/SFP. The boundary band is 5 mm, with inside/outside thresholds 0.5/0.8. These are the fixed release settings, not a claim that all parameters were selected on an independent validation set.

### Evaluation

Create a CSV with columns `case_id,prediction,reference`, where the latter columns point to prediction and ground-truth NIfTI files (absolute paths or paths relative to the CSV).

```bash
python scripts/evaluate.py --cases data/evaluation.csv --output runs/evaluation
python -m pytest -q
```

DSC/PPV are percentages. HD95/ASSD use physical, face-area-weighted surfaces in mm. Empty predictions remain in the mean; a one-sided empty surface receives the physical field-of-view diagonal penalty. Results are averaged across examinations. Detection F1 thresholds are not used to generate the 3D segmentation masks.

## Results

Selected **reported paper results** for NormCal:

| Cohort | Pixel AUROC ↑ | Image AUROC ↑ | DSC ↑ | PPV ↑ | HD95 ↓ | ASSD ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Internal PSMA | 97.71 | 95.05 | 60.04 | 64.10 | 59.17 | 13.84 |
| Internal FDG | 96.63 | 88.28 | 46.86 | 48.68 | 254.22 | 76.26 |
| External PSMA | 75.26 | 87.87 | 37.87 | 38.90 | 146.80 | 50.88 |
| External FDG | 99.07 | 88.07 | 22.31 | 19.15 | 270.33 | 99.72 |

All values except surface distances are percentages. [Complete Tables 1–7, including baseline comparisons, intervals and ablations →](docs/results.md)

### Qualitative results

![Lesion segmentation comparisons](assets/segmentation.png)

![From normal references to final segmentation](assets/pipeline_results.png)

## Citation

Publication details and BibTeX will be added when available. Please do not use a placeholder DOI or venue.

## License and acknowledgments

Original code is available under the [MIT License](LICENSE). Dataset licenses and access conditions are governed by their providers; this repository does not redistribute the datasets. Paper figures and table excerpts are supplied by the authors for documenting this work. We thank the autoPET and TCIA teams for the public data resources.
