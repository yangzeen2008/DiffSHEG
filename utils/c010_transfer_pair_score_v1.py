"""Paired transfer readout: unchanged five metrics and original14 amplitude math."""
import numpy as np
from utils.c010_es_owned_process import require
from utils.c010_range_finite_readback_v1 import values,layout


def amplitude_pair(motions,target,mean,std):
    import sys
    import torch
    from scipy.spatial.transform import Rotation
    if 'datasets' not in sys.modules:
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
        route_dataset_leaves()
    from utils.rollout_objectives import _amplitude
    require(set(motions)=={'baseline','plus'} and not torch.cuda.is_initialized(),'Two actual complete CPU captures')
    names,ids=layout();selected=[names[i] for i in ids]
    groups={side:tuple(i for i,n in enumerate(selected) if n in tuple(prefix+k for k in ('Shoulder','Arm','Arm1','Hand')))
        for side,prefix in [('left_arm','L'),('right_arm','R')]}
    table={}
    for point,x in dict(motions,target=target).items():
        require(x.shape==(1,60,192) and np.isfinite(x).all(),'Complete physical motion input')
        aa=(x[0,:,:141].astype(np.float64)*np.maximum(np.asarray(std,dtype=np.float64),.01)+np.asarray(mean,dtype=np.float64)).reshape(60,47,3)
        r=Rotation.from_rotvec(aa[:,ids].reshape(-1,3)).as_matrix().reshape(1,60,8,3,3)
        table[point]={}
        for width in (60,10):
            for row in _amplitude(torch.from_numpy(r),torch.from_numpy(x[...,141:].astype(np.float64)),groups,{},width,1/15):
                for group,v in row['gesture_pairwise_rms_radians'].items():table[point][row['start'],row['stop'],group]=v
    rows=[]
    for start,stop,group in table['target']:
        activity={k:v[start,stop,group] for k,v in table.items()};error={k:abs(activity[k]-activity['target']) for k in motions}
        rows.append(dict(start=start,stop=stop,group=group,amplitude_radians=activity,absolute_GT_errors_radians=error,plus_error_change=error['plus']-error['baseline']))
    return rows


def decide(metrics,rows,gate):
    expected={(a,b,g) for a,b in [(0,60)]+[(i,i+10) for i in range(0,60,10)] for g in ('left_arm','right_arm')}
    require(len(rows)==14 and {(r['start'],r['stop'],r['group']) for r in rows}==expected,'All14 coordinates in every source')
    require(set(metrics)=={'baseline','plus'},'Actual baseline and fixed candidate only')
    effects={}
    for name in ('range','jerk_left','jerk_right','jerk_right_hand','arm_pose'):
        base=metrics['baseline'][name];plus=metrics['plus'][name]
        require(np.isfinite(base) and np.isfinite(plus) and base>=0 and plus>=0,'Finite nonnegative original metrics')
        tau=gate['tau_absolute']+gate['tau_relative']*abs(base);change=plus-base
        effects[name]=dict(baseline=base,plus=plus,change=change,tau=tau,reduction_percent=-100*change/base if base else None)
    regressions=[]
    for row in rows:
        error=row['absolute_GT_errors_radians'];require(set(error)=={'baseline','plus'} and all(np.isfinite(v) and v>=0 for v in error.values()),'Two real nonnegative amplitude errors')
        if error['plus']>error['baseline']:regressions.append(dict(start=row['start'],stop=row['stop'],group=row['group'],change=error['plus']-error['baseline']))
    range_down=effects['range']['change'] < -effects['range']['tau']
    metric_regressions=[k for k,v in effects.items() if v['change']>v['tau']]
    supported=range_down and not metric_regressions and not regressions
    return dict(status='FIXED_DIRECTION_PAIR_SUPPORTED' if supported else 'FIXED_DIRECTION_PAIR_NOT_SUPPORTED',
        range_down=range_down,metric_regressions=metric_regressions,native_regressions=regressions,metric_effects=effects,
        native14_strict_tolerance_added=0,all_five_strictly_decrease=all(x['change']<0 for x in effects.values()),
        central_difference_test='NOT_APPLICABLE_NO_NEW_GRADIENT_OR_REVERSE_POINT',full_quality_evaluated=False,training_admitted=False)
