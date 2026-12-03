"""Infer a native-space score and binary segmentation from aligned PET SUV/CT."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import SimpleITK as sitk
import torch
from afseg.complete_volume_protocol import load_complete_petct
from afseg.pipeline import load_models, load_head, make_evidence, segment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pet', type=Path, required=True)
    p.add_argument('--ct', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--case-id', required=True, help='Original complete scan ID; controls deterministic seed sampling')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=16)
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError('Output directory must be empty')
    device = torch.device(a.device)
    volume = load_complete_petct(a.pet, a.ct)
    models = load_models(a.bundle, device)
    t0, evidence = make_evidence(volume, models, a.bundle, device, a.batch_size)
    prediction, audit = segment(a.case_id, t0, evidence, volume.spacing_xyz[::-1],
                                 load_head(a.bundle / 'shared_head.npz'))
    a.output.mkdir(parents=True, exist_ok=True)
    reference = sitk.ReadImage(str(a.ct))
    for name, array in [('anomaly', evidence.astar), ('initial', t0.astype(np.uint8)), ('prediction', prediction.astype(np.uint8))]:
        image = sitk.GetImageFromArray(array)
        image.CopyInformation(reference)
        sitk.WriteImage(image, str(a.output / f'{name}.nii.gz'))
    (a.output / 'audit.json').write_text(json.dumps({'case_id': a.case_id, 'gt_read': False, **audit}, indent=2) + '\n')
    print(a.output / 'prediction.nii.gz')


if __name__ == '__main__':
    main()
