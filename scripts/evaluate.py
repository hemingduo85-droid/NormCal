"""Paper 3D evaluation: per-examination means; physical face-area-weighted surfaces."""
import argparse
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import SimpleITK as sitk
from afseg.surface_metrics import surface_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, required=True, help='CSV: case_id,prediction,reference')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows = list(csv.DictReader(a.cases.open()))
    if not rows or len({r['case_id'] for r in rows}) != len(rows):
        raise ValueError('Expected nonempty, unique case IDs')
    results = []
    for row in rows:
        ims = [sitk.ReadImage(str((a.cases.parent / row[k]).resolve())) for k in ['prediction', 'reference']]
        for getter in ['GetSize', 'GetSpacing', 'GetOrigin', 'GetDirection']:
            if not np.allclose(getattr(ims[0], getter)(), getattr(ims[1], getter)(), rtol=0, atol=1e-5):
                raise ValueError(f"Geometry mismatch: {row['case_id']} {getter}")
        pred, gt = [sitk.GetArrayFromImage(im) > 0 for im in ims]
        pv, gv, tp = int(pred.sum()), int(gt.sum()), int((pred & gt).sum())
        surface = surface_metrics(pred, gt, ims[1].GetSpacing()[::-1], tolerances_mm=())
        results.append(dict(case_id=row['case_id'], DSC=100 * 2 * tp / (pv + gv) if pv + gv else 100.,
            PPV=100 * tp / pv if pv else 100. * (gv == 0), HD95=surface['hd95_mm'], ASSD=surface['assd_mm']))
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / 'per_case.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    summary = {key: float(np.mean([r[key] for r in results])) for key in ['DSC', 'PPV', 'HD95', 'ASSD']}
    (a.output / 'summary.json').write_text(json.dumps({'n': len(rows), **summary}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
