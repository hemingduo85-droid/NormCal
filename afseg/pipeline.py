"""Portable entry point for frozen dual-reference scoring and shared-head segmentation.

The numerical primitives are copied from the final experiment; historical names
are retained for checkpoint compatibility. No lesion mask is read here.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F

from .strict_af_2p5d import StrictAFNormalTwin
from .context_adaptive_normal_twin import ContextAdaptiveNormalTwin
from .menrf_experts import score_reference_volume
from .menrf import fuse_references, build_standardized_arms
from .conditional_multireference import soft_all_reference_energy, standardize_energy
from .complete_volume_protocol import model_coronal_planes, restore_coronal_values, restore_coronal_mask
from .normal_atlas import project_atlas_to_depth
from .patient_budget import correct_score_with_atlas
from .supported_budget import allocate_supported_budget
from .component_filter import apply_q24
from .strict_af_boundary_tta import StrictAFBoundaryEvidence, select_strict_af_seeds, strict_af_feature_values, _subsample
from .boundary_tta import BoundaryTTAConfig, signed_boundary_distance, compose_narrow_band_prediction
from .shared_head import SharedHeadState, predict_shared_probability


def load_models(bundle, device):
    models = []
    for filename, cls in [('local.pt', StrictAFNormalTwin), ('context.pt', ContextAdaptiveNormalTwin)]:
        state = torch.load(Path(bundle) / filename, map_location='cpu', weights_only=True)
        model = cls(base_channels=int(state['base_channels']))
        model.load_state_dict(state['model'], strict=True)
        models.append(model.to(device).eval())
    return models


def load_head(path):
    with np.load(path, allow_pickle=False) as z:
        return SharedHeadState(z['weight'].astype(np.float32), float(z['bias']),
                               int(z['input_dim']), int(z['subject_count']), int(z['sample_count']))


def coronal_score(score, size=256):
    planes = np.asarray(score, np.float32).transpose(1, 0, 2)[:, ::-1, ::-1].copy()
    return F.interpolate(torch.from_numpy(planes[:, None]), size=(size, size),
                         mode='bilinear', align_corners=False)[:, 0].numpy()


def make_evidence(volume, models, bundle, device, batch_size=16, valid_indices=None):
    bundle = Path(bundle)
    config = json.loads((bundle / 'calibration.json').read_text())
    pet, ct, support = model_coronal_planes(volume, 256)
    refs = score_reference_volume(*models, pet, ct, device, batch_size)
    fused = fuse_references(refs['pet'], refs['mu_local'], refs['sigma_local'],
                            refs['mu_context'], refs['sigma_context'])
    arms = build_standardized_arms(fused, config['arms'])
    energy = soft_all_reference_energy(arms['local'], arms['context'])
    score = standardize_energy(energy, **config['energy'])
    if valid_indices is not None:
        invalid = np.ones(len(pet), bool)
        invalid[np.asarray(valid_indices, int)] = False
        score[invalid] = 0
        arms['local'][invalid] = 0
        refs['pet'][invalid] = 0
        refs['mu_local'][invalid] = 0
        refs['sigma_local'][invalid] = 1
    # The final experiments stored continuous score maps in float16.
    score = restore_coronal_values(score, volume).astype(np.float16).astype(np.float32)
    a0 = restore_coronal_values(arms['local'], volume).astype(np.float16).astype(np.float32)
    with np.load(bundle / 'priors.npz', allow_pickle=False) as z:
        hotspot = project_atlas_to_depth(z['hotspot_frequency'], len(pet))
        prior = restore_coronal_values(np.repeat(z['physiology_prior'][None], len(pet), axis=0), volume)
    corrected = correct_score_with_atlas(coronal_score(score), hotspot, config['beta'])
    t0 = restore_coronal_mask(allocate_supported_budget(corrected, support, config['body_fraction']).final_mask, volume)
    residual = restore_coronal_values(np.abs(refs['pet'] - refs['mu_local']), volume)
    if config.get('residual_float16', False):
        residual = residual.astype(np.float16).astype(np.float32)
    evidence = StrictAFBoundaryEvidence(score, a0, residual,
        restore_coronal_values(refs['pet'], volume), prior,
        restore_coronal_values(refs['sigma_local'], volume))
    return t0, evidence


def seed_episode(case_id, t0, evidence, spacing):
    cfg = BoundaryTTAConfig()
    signed = signed_boundary_distance(t0, spacing)
    positive, negative, stats = select_strict_af_seeds(t0, signed, evidence, spacing,
        core_mm=cfg.core_mm, band_mm=cfg.band_mm, min_seed_count=cfg.min_seed_count)
    if not stats['usable']:
        return None, positive, signed, stats
    rng = np.random.default_rng(int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16))
    pi = _subsample(np.nonzero(positive), cfg.max_seed_per_class, rng)
    ni = _subsample(np.nonzero(negative), cfg.max_seed_per_class, rng)
    x = np.concatenate([strict_af_feature_values(ix, evidence, signed, cfg.band_mm) for ix in [pi, ni]])
    y = np.concatenate([np.ones(len(pi[0]), np.float32), np.zeros(len(ni[0]), np.float32)])
    return (x, y, x.mean(0), np.maximum(x.std(0), 1e-4)), positive, signed, stats


def segment(case_id, t0, evidence, spacing, head):
    t0, removed = apply_q24(t0, evidence.astar, spacing)
    if not t0.any():
        return t0, {'fallback': 'empty_filtered_t0', 'components': removed}
    episode, positive, signed, stats = seed_episode(case_id, t0, evidence, spacing)
    if episode is None:
        return t0, {'fallback': 'insufficient_seeds', 'components': removed}
    _, _, mean, std = episode
    cfg = BoundaryTTAConfig()
    band = np.abs(signed) <= cfg.band_mm
    indices = np.nonzero(band)
    values = strict_af_feature_values(indices, evidence, signed, cfg.band_mm)
    probability = np.zeros(t0.shape, np.float32)
    probability[indices] = predict_shared_probability(head, (values - mean) / std)
    final = compose_narrow_band_prediction(t0, band, probability, positive,
                                           cfg.inside_threshold, cfg.outside_threshold)
    return final, {'components': removed, 'seeds': stats, 'mean': mean.tolist(), 'std': std.tolist()}
