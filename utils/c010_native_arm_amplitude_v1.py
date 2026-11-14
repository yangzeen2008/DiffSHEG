"""Reuse original native amplitude math for all14 arm readings, never a new loss."""
import sys
import numpy as np
from utils.c010_es_owned_process import require


def measure(motions,target,mean,std):
    import torch
    from scipy.spatial.transform import Rotation
    from utils.c010_range_finite_readback_v1 import layout
    if 'datasets' not in sys.modules:
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
        route_dataset_leaves()
    from utils.rollout_objectives import _amplitude
    require(set(motions)=={'baseline','plus','minus'} and not torch.cuda.is_initialized(),'CPU-only complete three-point amplitude reading')
    names,ids=layout();selected=[names[i] for i in ids]
    groups={side:tuple(i for i,n in enumerate(selected) if n in tuple(prefix+k for k in ('Shoulder','Arm','Arm1','Hand')))
        for side,prefix in [('left_arm','L'),('right_arm','R')]}
    table={};all_motion={**motions,'target':target}
    for point,x in all_motion.items():
        require(x.shape==(1,60,192) and np.isfinite(x).all(),'Same complete finite motion')
        aa=(x[0,:,:141].astype(np.float64)*np.maximum(np.asarray(std,dtype=np.float64),.01)+np.asarray(mean,dtype=np.float64)).reshape(60,47,3)
        r=Rotation.from_rotvec(aa[:,ids].reshape(-1,3)).as_matrix().reshape(1,60,8,3,3)
        # Actual face coordinates supply only frame count. With face_groups={},
        # no face score or invented physical face statistic enters this readout.
        face=torch.from_numpy(x[...,141:].astype(np.float64));values={}
        for width in (60,10):
            for row in _amplitude(torch.from_numpy(r),face,groups,{},width,1/15):
                for group,v in row['gesture_pairwise_rms_radians'].items():values[(row['start'],row['stop'],group)]=v
        table[point]=values
    rows=[]
    for start,stop,group in table['target']:
        activity={name:values[(start,stop,group)] for name,values in table.items()}
        error={name:abs(activity[name]-activity['target']) for name in motions}
        rows.append(dict(start=start,stop=stop,group=group,amplitude_radians=activity,absolute_GT_errors_radians=error,
            plus_error_change=error['plus']-error['baseline']))
    require(len(rows)==14,'Exactly two full-arm and12 block-arm readings')
    return rows


def classify(rows):
    expected={(a,b,g) for a,b in [(0,60)]+[(i,i+10) for i in range(0,60,10)] for g in ('left_arm','right_arm')}
    require(len(rows)==14 and {(r['start'],r['stop'],r['group']) for r in rows}==expected,'All14 original amplitude coordinates required')
    for r in rows:
        require(set(r['absolute_GT_errors_radians'])=={'baseline','plus','minus'}
            and all(np.isfinite(v) and v>=0 for v in r['absolute_GT_errors_radians'].values()),'Finite nonnegative amplitude errors')
    bad=[dict(start=r['start'],stop=r['stop'],group=r['group'],change=r['absolute_GT_errors_radians']['plus']-r['absolute_GT_errors_radians']['baseline'])
        for r in rows if r['absolute_GT_errors_radians']['plus']>r['absolute_GT_errors_radians']['baseline']]
    return dict(status='NATIVE14_NONREGRESSION' if not bad else 'NATIVE14_REGRESSION',coordinate_count=14,
        strict_no_increase=True,tolerance_added=0,regressions=bad,full_original_quality_evaluated=False)


def combine(core,native):
    supported=core['status']=='FINITE_LOCAL_SUPPORTED' and native['status']=='NATIVE14_NONREGRESSION'
    status=('PROJECTED_FINITE_LOCAL_AND_NATIVE14_SUPPORTED' if supported else
        'PROJECTED_FINITE_CORE_PASS_NATIVE14_COST_REMAINS' if core['status']=='FINITE_LOCAL_SUPPORTED' else 'PROJECTED_FINITE_CORE_NOT_SUPPORTED')
    return dict(status=status,core_five_status=core['status'],native14_status=native['status'],regressions=native['regressions'],
        local_support_only=True,full_quality_evaluated=False,training_admitted=False,default_promotion=False)
