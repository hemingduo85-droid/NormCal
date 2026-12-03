"""Fixed score-dependent filter; deliberately has no ground-truth argument."""
import numpy as np
from scipy import ndimage

def apply_q24(mask,score,spacing_zyx):
    mask=np.asarray(mask,bool);score=np.asarray(score)
    spacing=np.asarray(spacing_zyx,float)
    if mask.ndim!=3 or mask.shape!=score.shape or spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0):
        raise ValueError('Invalid shapes or physical spacing')
    if not np.isfinite(score[mask]).all():raise ValueError('Non-finite component score')
    labels,count=ndimage.label(mask,structure=np.ones((3,3,3),np.uint8))
    sizes=np.bincount(labels[mask],minlength=count+1)
    out=mask.copy();records=[];vml=float(np.prod(spacing))/1000
    for ident,sl in enumerate(ndimage.find_objects(labels),1):
        volume=float(sizes[ident])*vml
        if volume<50:continue
        region=labels[sl]==ident;q3=float(np.quantile(score[sl][region],.75))
        remove=q3<24
        if remove:out[sl][region]=False
        records.append(dict(component_id=ident,volume_ml=volume,q3=q3,removed=remove))
    return out,records
