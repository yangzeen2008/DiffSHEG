"""Read the completed fixed pair's scores; no new motion/model/metric evaluation."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets.c010_known_expression_pair_protocol_v1 import GROUPS, read, check, binding, require


def summary(values):
    require(len(values)==16 and all(math.isfinite(v) for v in values),'All16 finite paired scalars')
    return dict(mean=math.fsum(values)/16,median=statistics.median(values),minimum=min(values),maximum=max(values))


def change(a,b):
    require(len(a)==len(b)==16,'All original pairs')
    if any(x is None or y is None for x,y in zip(a,b)):
        return dict(unresolved_pairs=sum(x is None or y is None for x,y in zip(a,b)),relative_mean=None,higher=None)
    return dict(baseline=summary(a),candidate=summary(b),
                difference_mean=math.fsum(y-x for x,y in zip(a,b))/16,
                relative_mean=None if math.fsum(a)==0 else math.fsum(b)/math.fsum(a)-1,
                lower=sum(y<x for x,y in zip(a,b)),equal=sum(y==x for x,y in zip(a,b)),higher=sum(y>x for x,y in zip(a,b)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='logs/c010_known_expression_pair_inference_20261024')
    args=parser.parse_args(); folder=(ROOT/args.run).resolve()
    protocol=read('logs/c010_known_expression_paired_preparation_20261024/paired_inference_protocol_v1.json')
    outcome=read(args.run+'/actual_outcome_v1.json')
    require(not outcome['errors'],'Cannot summarize incomplete inference as quality evidence')
    gpu=read(args.run+'/GPU_result_v1.json'); cpu=read(args.run+'/CPU_score_result_v1.json')
    require(gpu['forwards']==3200 and gpu['optimizer_updates']==0 and cpu['candidate_scores']==16 and cpu['baseline_reused']==16,'Complete fixed budget/coverage')
    for phase in ('GPU','CPU'):
        receipt=read(args.run+'/'+phase+'_owned_outcome_v1.json')
        require(not receipt['errors'] and receipt['resources_closed'],'Closed original phase resources')
    pairs=[]
    for item in cpu['case_bindings']:
        check(item); candidate=read(item['path'])
        base=next(b for b in protocol['baseline_scores'] if b['path'].endswith('seed{}_source{}_score_v1.json'.format(candidate['seed'],candidate['source_index'])))
        check(base); baseline=read(base['path']); pairs.append((baseline,candidate))
    require(len({(a['source_index'],a['seed']) for a,b in pairs})==16,'No missing or duplicate source/seed')
    results={}
    for field in ('pose_RMS_radians','face_RMSE_coefficients'):
        results[field]=change([a[field] for a,b in pairs],[b[field] for a,b in pairs])
    groups={}
    for group in GROUPS:
        amps=[]; scalars=[]
        for a,b in pairs:
            x,y=[r['original_metrics']['full_unit_amplitude']['prediction']['gesture_pairwise_rms_radians'][group] for r in (a,b)]
            target=a['original_metrics']['full_unit_amplitude']['target']['gesture_pairwise_rms_radians'][group]
            require(target>protocol['scoring']['numerical_resolution_floor'],'Resolved paired target activity')
            amps.append((x/target,y/target))
            scalars.append(dict(source_index=a['source_index'],seed=a['seed'],baseline_GT_ratio=x/target,candidate_GT_ratio=y/target,
                                baseline_distance=a['activity_log_distance'][group],candidate_distance=b['activity_log_distance'][group]))
        groups[group]=dict(prediction_GT_ratio=change([a for a,b in amps],[b for a,b in amps]),
                           log_distance=change([a['activity_log_distance'][group] for a,b in pairs],[b['activity_log_distance'][group] for a,b in pairs]),
                           raw_pairs=scalars)
    diagnostics={}
    for kind in ('gesture_pose','gesture_velocity','gesture_acceleration','gesture_jerk'):
        for region in ('full','interior','seam'):
            for group in ('all',)+GROUPS:
                key=f'component_mse/{kind}/{region}/{group}'
                diagnostics[key]=change([a['native173'][key] for a,b in pairs],[b['native173'][key] for a,b in pairs])
    count={}
    for key in pairs[0][0]['native173']:
        values=[b['native173'][key]-a['native173'][key] for a,b in pairs]
        count[key]=dict(lower=sum(v<0 for v in values),equal=sum(v==0 for v in values),higher=sum(v>0 for v in values),mean_difference=math.fsum(values)/16)
    protected={
      'article/thesis_draft.md':'35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
      'article/experiment_results.md':'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f'}
    for path,digest in protected.items():
        require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,'Protected manuscript unchanged')
    report=dict(status=cpu['status'],quality_admission='NOT_EVALUATED',fixed_pair_only=True,independent_sources=8,nested_seeds_per_source=2,
                full_network_calls=3200,optimizer_updates=0,summary_metrics=results,activity_groups=groups,
                component_GT_error_diagnostics=diagnostics,all173_direction_counts=count,
                native173_regressions=cpu['decision']['native173_regressions'],activity_regressions=cpu['decision']['activity_regressions'],
                source_differences=cpu['source_differences'],model_and_buffer_hashes=dict(state=gpu['state_hash'],buffer=gpu['buffer_hash']),
                all_expression_outputs_bitwise_equal=all(r['pair_identity']['expression_arrays_bitwise_equal'] for r in gpu['captures'] if r['route']=='suppress_known'),
                note='Descriptive exposed-development paired differences only; derivative MSE is error to GT, not predicted self-jitter. No naturalness, coordination or generalization claim.',
                old_manuscripts_unchanged=True,new_motion_metrics_computed=0,automatic_training=False,default_promotion=False,
                input_bindings=[binding(args.run+'/'+f) for f in ('actual_outcome_v1.json','GPU_result_v1.json','CPU_score_result_v1.json')])
    with (folder/'descriptive_report_v1.json').open('x',encoding='utf8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status=report['status'],summary=results,
          groups={g:{'ratio_medians':[groups[g]['prediction_GT_ratio'][k]['median'] for k in ('baseline','candidate')],
                     'distance_change':groups[g]['log_distance']['relative_mean'],'distance_higher':groups[g]['log_distance']['higher']} for g in GROUPS},
          native173_regressions=report['native173_regressions'],activity_regressions=report['activity_regressions']),ensure_ascii=False))


if __name__=='__main__':main()
