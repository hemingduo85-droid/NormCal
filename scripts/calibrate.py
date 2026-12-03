"""Recalibrate a freshly trained dual reference using lesion-negative training scans.

This is a portable recomputation recipe, not a replacement for the sealed paper
calibration. The provided configuration fixes beta/rho; this script never tunes
them against lesion labels. FDG must reuse the head learned on normal PSMA.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from afseg.strict_af_2p5d import load_strict_normal_manifest
from afseg.pipeline import load_models, make_evidence, seed_episode
from afseg.menrf_experts import score_reference_volume
from afseg.menrf import fuse_references, build_standardized_arms
from afseg.menrf_calibration import ArmMomentAccumulator
from afseg.conditional_multireference import soft_all_reference_energy
from afseg.normal_atlas import normalize_pet_volume, resample_volume_depth
from afseg.core import normalize01
from afseg.complete_volume_protocol import load_complete_petct
from afseg.shared_head import fit_shared_subject_balanced_head


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--mapping', type=Path, required=True, help='Official CSV: case_id,source_namespace,subject_id')
    p.add_argument('--local', type=Path, required=True)
    p.add_argument('--context', type=Path, required=True)
    p.add_argument('--prior', type=Path, required=True, help='physiology_prior.npy from local training')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--shared-head', type=Path, help='Mandatory for FDG: the PSMA shared_head.npz')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=16)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    if config['tracer'] == 'FDG' and a.shared_head is None:
        p.error('FDG requires --shared-head from normal PSMA')
    manifest = load_strict_normal_manifest(a.manifest)
    identities = {}
    for row in csv.DictReader(a.mapping.open()):
        key = row['source_namespace'] + ':' + row['subject_id']
        if row['case_id'] in identities and identities[row['case_id']] != key:
            raise ValueError('Ambiguous official identity mapping')
        identities[row['case_id']] = key
    for row in manifest['studies']:
        if row['study'] not in identities:
            raise ValueError('Missing official identity: ' + row['study'])
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError('Calibration output must be empty')
    a.output.mkdir(parents=True, exist_ok=True)
    for name, path in [('local', a.local), ('context', a.context)]:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            state = torch.load(path, map_location='cpu', weights_only=True)
        torch.save({'model': state['model'], 'base_channels': state['config']['base_channels']}, a.output / f'{name}.pt')
    device = torch.device(a.device)
    models = load_models(a.output, device)
    accumulator = ArmMomentAccumulator()
    frequency = np.zeros((128, 256, 256), np.float64)
    # Keep only residuals temporarily; this avoids retaining all 3D reference volumes in RAM.
    cache = a.output / '_calibration_cache'
    cache.mkdir()
    for row in manifest['studies']:
        pet = np.load(a.manifest.parent / row['pet_planes'])
        ct = np.load(a.manifest.parent / row['ct_planes'])
        refs = score_reference_volume(*models, pet, ct, device, a.batch_size)
        valid = np.asarray(row['valid_plane_indices'], int)
        fused = fuse_references(*(refs[k][valid] for k in ['pet','mu_local','sigma_local','mu_context','sigma_context']))
        accumulator.update({k: fused['residual_' + k] for k in ['local','context','equal','menrf']})
        np.savez_compressed(cache / (row['study'] + '.npz'), local=fused['residual_local'], context=fused['residual_context'])
        normalized = resample_volume_depth(normalize_pet_volume(pet), 128)
        frequency += normalized >= .65
        print('normal reference:', row['study'], flush=True)
    arms = accumulator.finalize()
    moments = defaultdict(lambda: np.zeros(3, np.float64))
    for row in manifest['studies']:
        with np.load(cache / (row['study'] + '.npz')) as z:
            zl = np.maximum((z['local'] - arms['local']['mean']) / (arms['local']['std'] + 1e-8), 0)
            zc = np.maximum((z['context'] - arms['context']['mean']) / (arms['context']['std'] + 1e-8), 0)
            energy = soft_all_reference_energy(zl, zc).astype(np.float64)
        moments[identities[row['study']]] += [energy.size, energy.sum(), np.square(energy).sum()]
    means = np.array([v[1:] / v[0] for v in moments.values()]).mean(0)
    calibration = dict(tracer=config['tracer'], beta=config['beta'], body_fraction=config['body_fraction'],
        arms=arms, energy={'mean':float(means[0]), 'std':float(np.sqrt(max(means[1]-means[0]**2,1e-12)))},
        residual_float16=config['tracer']=='PSMA')
    (a.output / 'calibration.json').write_text(json.dumps(calibration, indent=2) + '\n')
    np.savez_compressed(a.output / 'priors.npz',
        hotspot_frequency=normalize01((frequency / len(manifest['studies'])).astype(np.float32)),
        physiology_prior=np.load(a.prior))
    if a.shared_head:
        shutil.copy2(a.shared_head, a.output / 'shared_head.npz')
    else:
        episodes = defaultdict(list)
        for row in manifest['studies']:
            raw = Path(manifest['raw_root']) / row['study']
            volume = load_complete_petct(raw / 'pet.nii.gz', raw / 'ct.nii.gz')
            t0, evidence = make_evidence(volume, models, a.output, device, a.batch_size, row['valid_plane_indices'])
            episode, _, _, _ = seed_episode(row['study'], t0, evidence, volume.spacing_xyz[::-1])
            if episode is not None:
                x, y, mean, std = episode
                episodes[identities[row['study']]].append(((x-mean)/std, y))
        head = fit_shared_subject_balanced_head(episodes, input_dim=7, torch_seed=3108,
                    steps=100, lr=.03, weight_decay=1e-4, device=a.device)
        np.savez_compressed(a.output / 'shared_head.npz', weight=head.weight, bias=head.bias,
                            input_dim=head.input_dim, subject_count=head.subject_count, sample_count=head.sample_count)
    shutil.rmtree(cache)
    print('Bundle:', a.output)


if __name__ == '__main__':
    main()
