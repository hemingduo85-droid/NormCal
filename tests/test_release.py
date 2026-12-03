import numpy as np
import pytest
import SimpleITK as sitk

from afseg.component_filter import apply_q24
from afseg.complete_volume_protocol import load_complete_petct, model_coronal_planes, restore_coronal_mask
from afseg.surface_metrics import surface_metrics
from afseg.pipeline import segment
from afseg.shared_head import SharedHeadState
from afseg.strict_af_boundary_tta import StrictAFBoundaryEvidence


def test_component_threshold_and_connectivity():
    # 50 mL at 10 mm isotropic spacing, including the equality boundary.
    mask = np.ones((2, 5, 5), bool)
    assert not apply_q24(mask, np.full(mask.shape, 23.), (10, 10, 10))[0].any()
    assert apply_q24(mask, np.full(mask.shape, 24.), (10, 10, 10))[0].all()
    smaller = mask.copy(); smaller[0, 0, 0] = False
    assert np.array_equal(apply_q24(smaller, np.zeros(mask.shape), (10, 10, 10))[0], smaller)


def test_empty_prediction_penalty_is_retained():
    gt = np.zeros((4, 5, 6), bool); gt[1:3, 1:3, 1:3] = True
    result = surface_metrics(np.zeros_like(gt), gt, (2., 3., 4.), tolerances_mm=())
    assert result['hd95_mm'] == result['assd_mm']
    assert result['hd95_mm'] > 0
    identical = surface_metrics(gt, gt, (2., 3., 4.), tolerances_mm=())
    assert identical['hd95_mm'] == identical['assd_mm'] == 0


def test_geometry_mismatch_is_rejected(tmp_path):
    a = sitk.GetImageFromArray(np.zeros((8, 8, 8), np.float32))
    b = sitk.Image(a); b.SetOrigin((1., 0., 0.))
    sitk.WriteImage(a, str(tmp_path / 'pet.nii.gz'))
    sitk.WriteImage(b, str(tmp_path / 'ct.nii.gz'))
    with pytest.raises(ValueError):
        load_complete_petct(tmp_path / 'pet.nii.gz', tmp_path / 'ct.nii.gz')


def test_empty_initial_mask_remains_empty():
    zero = np.zeros((8, 8, 8), np.float32)
    ev = StrictAFBoundaryEvidence(zero, zero, zero, zero, zero, np.ones_like(zero))
    head = SharedHeadState(np.zeros(7, np.float32), 0., 7, 1, 2)
    mask, audit = segment('synthetic', zero.astype(bool), ev, (2., 2., 2.), head)
    assert not mask.any()
    assert audit['fallback'] == 'empty_filtered_t0'
