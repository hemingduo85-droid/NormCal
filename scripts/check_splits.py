"""Audit scan and patient overlap using an explicit official identity mapping."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits', type=Path, required=True, help='CSV: tracer,split,label,case_id')
    p.add_argument('--mapping', type=Path, required=True, help='CSV: case_id,source_namespace,subject_id; from provider metadata')
    a = p.parse_args()
    rows = list(csv.DictReader(a.splits.open()))
    mapping = {}
    for r in csv.DictReader(a.mapping.open()):
        identity = (r['source_namespace'].strip(), r['subject_id'].strip())
        if not all(identity):
            raise ValueError('Empty patient identity or source namespace')
        if r['case_id'] in mapping and mapping[r['case_id']] != identity:
            raise ValueError('Ambiguous mapping: ' + r['case_id'])
        mapping[r['case_id']] = identity
    missing = sorted({r['case_id'] for r in rows} - mapping.keys())
    if missing:
        raise ValueError(f'Missing authoritative patient mapping for {len(missing)} scans: {missing[:3]}')
    bad = False
    for tracer in sorted({r['tracer'] for r in rows}):
        groups = {s: {r['case_id'] for r in rows if r['tracer'] == tracer and r['split'] == s}
                  for s in ['train', 'validation', 'test']}
        for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
            scans = groups[left] & groups[right]
            patients = {mapping[c] for c in groups[left]} & {mapping[c] for c in groups[right]}
            print(json.dumps(dict(tracer=tracer, comparison=f'{left}/{right}',
                                  overlapping_scans=len(scans), overlapping_patients=len(patients))))
            bad |= bool(scans or patients)
    if bad:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
