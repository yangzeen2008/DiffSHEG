"""Summarize the one authorized run; never changes its strict gate decision."""
from pathlib import Path
import hashlib
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_arm_eight_update_screen_20261025/actual_run'


def read(path): return json.loads(Path(path).read_text('utf8'))
def mean(v): return math.fsum(v)/len(v)


def main():
    from utils import c010_arm_screen_gate as gate
    handoff=read(OUT/'current_handoff_and_result_v1.json')
    decision=read(OUT/'gate_result_v1.json')
    runtime=read(OUT/'gpu_result_v1.json')
    monitor={}
    for step in (0,4,8):
        path=OUT/('monitor_'+str(step)+'_v1.json')
        if path.exists():
            cases=read(path)['cases']
            monitor[str(step)]=dict(equal4_source_loss=mean([c['loss'] for c in cases]),
                cases=[dict(identity=c['identity'],loss=c['loss'],components=c['components']) for c in cases])
    regressions=decision.get('regressions',[])
    regression_families={}
    for row in regressions:
        family=row['metric'].split('/')[0]
        regression_families[family]=regression_families.get(family,0)+1
    result=dict(status=decision['gate_decision'],actual_optimizer_updates=handoff['actual_optimizer_updates'],
        actual_model_calls=handoff['actual_model_calls'],resources_closed=handoff['resources_closed'],
        runtime_errors=handoff['errors'],training_monitors=monitor,
        regression_count=len(regressions),regression_families=regression_families,
        regression_cases=len({(r['clip'],r['seed']) for r in regressions}),
        parent_parameters_and_buffers_unchanged=runtime.get('parent_parameters_and_buffers_unchanged'),
        candidate_full_history_gradient=runtime.get('candidate_full_history_gradient'),
        parent_parameter_VJPs=runtime.get('parent_parameter_VJPs'),
        world_hand_scope='Fixed-root wrist positions; not fingertip, orientation, contact or semantic coordination',
        frozen_gate_changed=False,default_promotion=False,independent_confirmation=False,
        convergence_proven=False,naturalness='NOT_MEASURED',queued_actions=[])
    if (OUT/'paired_metrics_v1.json').exists():
        packet=read(OUT/'paired_metrics_v1.json'); rows={(r['clip'],r['seed']):r for r in packet['cases']}
        sources=read(OUT/'runtime_protocol_v1.json')['fixed_spec']['data']['development']
        clips=[r['clip'] for r in sources]; seeds={r['clip']:r['noise_seeds'] for r in sources}
        outcomes={}
        for arm in ('left_arm','right_arm'):
            field='gesture_jerk/interior/'+arm
            baseline,candidate=[gate.nested_rms(rows,clips,seeds,lambda r,n=n:r[n]['self_motion'][field]['prediction_energy']) for n in ('baseline','candidate')]
            gt=gate.nested_rms(rows,clips,seeds,lambda r:r['baseline']['self_motion'][field]['target_energy'])
            amplitude=gate.FULL_AMPLITUDE+arm
            ba,ca=[gate.nested_mean(rows,clips,seeds,lambda r,n=n:r[n]['native173'][amplitude]) for n in ('baseline','candidate')]
            outcomes[arm]=dict(interior_self_jerk_RMS=dict(baseline=baseline,candidate=candidate,target=gt,
                relative_change_percent=100*(candidate/baseline-1) if baseline else None),
                full_amplitude_absolute_GT_error=dict(baseline=ba,candidate=ca,relative_change_percent=100*(ca/ba-1) if ba else None))
        field=lambda r,n:math.fsum(r[n]['native173']['component_mse/gesture_pose/full/'+a] for a in ('left_arm','right_arm'))/2
        bp,cp=[gate.nested_rms(rows,clips,seeds,lambda r,n=n:field(r,n)) for n in ('baseline','candidate')]
        result.update(descriptive_endpoint_outcomes=outcomes,combined_arm_pose_RMS=dict(baseline=bp,candidate=cp,relative_change_percent=100*(cp/bp-1) if bp else None),
            complete_development_cases=len(rows),protected_equal_cases=sum(r['protected_values_equal'] for r in rows.values()),
            descriptive_values_do_not_override_per_case_regression_gate=True)
    with (OUT/'readable_result_v1.json').open('x',encoding='utf8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='training_monitors'},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
