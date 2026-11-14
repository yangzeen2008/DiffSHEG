"""Physical per-case Pareto screen for a local paired intervention, no promotion.

Inputs must be metrics from the bound real compute_rollout_objectives and the
same raw targets/statistics. No normalized composite, threshold search, or
gradient tolerances are used. This screen does not estimate generalization.
"""
import math


def _numbers(value,prefix,output):
    if isinstance(value,dict):
        for key,child in value.items():_numbers(child,prefix+'/'+str(key),output)
    else:
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError('Finite nonnegative physical metric required: '+prefix)
        output[prefix]=float(value)


def profile(metrics):
    result={}
    _numbers(metrics['component_mse'],'component_mse',result)
    _numbers(metrics['max_adjacent_angle_radians']['prediction'],'max_adjacent_angle_radians',result)
    predicted=metrics['face_range']['prediction'];truth=metrics['face_range']['target']
    if set(predicted)!=set(truth):raise ValueError('Matched face range groups required')
    for group in predicted:
        for edge in ('min','max'):
            x,y=predicted[group][edge],truth[group][edge]
            if not math.isfinite(x) or not math.isfinite(y):raise ValueError('Finite face ranges required')
            result[f'face_range_absolute_error/{group}/{edge}']=abs(x-y)
    for label,blocks in [('block',metrics['amplitude']),('full',metrics['full_unit_amplitude'])]:
        predicted=blocks['prediction'];truth=blocks['target']
        if label=='full':predicted=[predicted];truth=[truth]
        if len(predicted)!=len(truth) or not predicted:
            raise ValueError('Matched real amplitude blocks required')
        for a,b in zip(predicted,truth):
            if (a['start'],a['stop'],a['sample_span_seconds'])!=(b['start'],b['stop'],b['sample_span_seconds']):
                raise ValueError('Matched physical frame ownership required')
            for kind in ('gesture_pairwise_rms_radians','face_temporal_std_coefficients'):
                if set(a[kind])!=set(b[kind]):raise ValueError('Matched amplitude groups required')
                for group,x in a[kind].items():
                    y=b[kind][group]
                    if not all(math.isfinite(v) and v>=0 for v in (x,y)):
                        raise ValueError('Finite physical activity required')
                    result[f'amplitude_absolute_error/{label}/{a["start"]}:{a["stop"]}/{kind}/{group}']=abs(x-y)
    return result


def compare_case(baseline,candidate):
    # GT amplitude/ranges must be exactly the same; pairing/clip identities are
    # additionally enforced by the runner's frozen raw input case manifest.
    for label in ('amplitude','full_unit_amplitude','max_adjacent_angle_radians','face_range'):
        if baseline[label]['target']!=candidate[label]['target']:
            raise ValueError('Candidate and baseline target metrics differ')
    a,b=profile(baseline),profile(candidate)
    if set(a)!=set(b):raise ValueError('All required per-case/region/group metrics must match')
    rows=[dict(metric=k,baseline=a[k],candidate=b[k],difference=b[k]-a[k]) for k in sorted(a)]
    regressions=[r for r in rows if r['difference']>0]
    continuity=[r for r in rows if r['metric'].startswith('component_mse/') and any('/'+n+'/' in r['metric'] for n in ('gesture_velocity','gesture_acceleration','gesture_jerk','face_velocity','face_acceleration','face_jerk')) and r['difference']<0]
    status='LOCAL_REGRESSION_STOP' if regressions else 'LOCAL_PARETO_DIRECTION_REVIEW_REQUIRED' if continuity else 'NO_LOCAL_CONTINUITY_IMPROVEMENT'
    return dict(status=status,rows=rows,profile_metric_count=len(rows),regression_count=len(regressions),continuity_improvements=len(continuity),comparison_tolerance=0,quality_admission='NOT_EVALUATED',independent_review=False,automatic_training_extension=False)
