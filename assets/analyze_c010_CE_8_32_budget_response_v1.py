"""Saved 2x2 supervision/budget response; standard library, no experiments."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require

E=ROOT/'logs/c010_E32_authorized_single_20261026T060759Z'
OLD=ROOT/'logs/c010_ce2_fixed_single_attempt_20261024T212119Z/actual_run'
C=ROOT/'logs/c010_C32_resource_ready_20261025T043205Z/actual_run'
OUT=ROOT/'logs/c010_CE_8_32_budget_response_CPU_20261026'
RECIPES=dict(C='C_original_full_nine_term',E='E_complete_self_history_full_ES')
DOMAINS=('native173','segment_errors','world_hand_errors')


def read(path):
    path=Path(path);require(path.stat().st_size<8<<20,'Only bounded saved scalar metadata');return json.loads(path.read_text('utf8'))


def sources():
    p=read(E/'enabled_quality_protocol_v2.json')
    return dict(C8=OLD/'production_metrics_v1.json',E8=OLD/'production_metrics_v1.json',
        C32=Path(p['C32_metrics_binding']['path']),E32=E/'quality_actual/paired_metrics_v1.json')


def freeze():
    require(not OUT.exists(),'Unique fixed budget-response analysis')
    paths=list(sources().values())+[Path(__file__),E/'enabled_learning_protocol_v2.json',E/'enabled_quality_protocol_v2.json',
        E/'learning_actual/E8_replay_v1.json',C/'worker_result_v1.json',OLD/'production_completion_v1.json',
        OLD/'C_original_full_nine_term_head_0_receipt_v1.json',OLD/'E_complete_self_history_full_ES_head_0_receipt_v1.json',
        ROOT/'utils/c010_es_control_evaluation.py',ROOT/'paper-workbench/records/2026-10-26-c010-E32-actual-learning-fixed16-result.md']
    bindings=list({str(x):file_binding(x) for x in paths}.values())
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_saved_CE_budget_response_v1',inputs=bindings,
        endpoints=['C8','C32','E8','E32'],budgets=[8,32],same_family_parameter_count=34392,
        definition='Within each exact 8-step prefix lineage, compare step32 and step8. Interaction=((E32-E8)-(C32-C8))/E9*100 percentage points.',
        all_cases=True,all_original_costs=True,aggregation='Source balanced8, each two fixed seeds, RMS in energy domain.',
        original_quality_gates_unchanged=True,equal_updates_not_equal_compute=True,
        CPU_seconds=60,output_bytes=8<<20,real_model_calls=0,new_sampling=0,AD=0,updates=0,label_reads=0,queued_actions=[]))
    print('FIXED_C_E_8_32_ARCHIVE_ANALYSIS_FROZEN')


def banks():
    paths=sources();r=read(paths['C8'])['recipes'];raw=dict(C8=r[RECIPES['C']],E8=r[RECIPES['E']],C32=read(paths['C32'])['cases'],E32=read(paths['E32'])['cases'])
    return {name:{(x['clip'],x['seed']):x for x in rows} for name,rows in raw.items()}


def core(bank,keys,*,field='candidate'):
    # Existing pooled quality definition; independent reader reuses _core.
    avg=lambda f:math.fsum(f(bank[k][field]) for k in keys)/len(keys)
    result={}
    for side in ('left_arm','right_arm'):
        result['gesture_jerk/interior/'+side]=math.sqrt(avg(lambda m:m['self_motion']['gesture_jerk/interior/'+side]['prediction_energy']))
        key='amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/'+side
        result[key]=avg(lambda m:m['native173'][key])
    result['combined_arm_pose_RMS']=math.sqrt(avg(lambda m:math.fsum(m['native173']['component_mse/gesture_pose/full/'+s] for s in ('left_arm','right_arm'))/2))
    return result


def analyze():
    start=time.monotonic();p=read(OUT/'frozen_plan_v1.json')
    for b in p['inputs']:require(file_binding(b['path'])==b,'Exact frozen source')
    cw=read(C/'worker_result_v1.json');er=read(E/'learning_actual/E8_replay_v1.json');ep=read(E/'enabled_learning_protocol_v2.json')
    require(cw['prefix_step8_verified'] is True and cw['failure'] is None and cw['updates']==32,'C32 exact C8 prefix metadata')
    require(er['status']=='EXACT_E8_HEAD_REPLAY_PASS' and er['tolerance']==0 and er['Adam_reset_at8'] is False,'E32 exact E8 prefix metadata')
    require(cw['snapshots'][0]['head_sha256']==ep['initial_head_sha256'],'Same recorded common head initialization')
    a=read(OLD/'C_original_full_nine_term_head_0_receipt_v1.json');b=read(OLD/'E_complete_self_history_full_ES_head_0_receipt_v1.json')
    require(a['binding']['sha256']==b['binding']['sha256'],'Same zero-head initialization bytes in old C/E')
    data=banks();keys=sorted(data['C8']);require(len(keys)==16 and all(set(bank)==set(keys) for bank in data.values()),'Same complete16 source/seed identities')
    clips=sorted({x[0] for x in keys});require(len(clips)==8 and all(sorted(k[1] for k in keys if k[0]==clip)==[1234,4321] for clip in clips),'Eight complete fixed seed pairs')
    for name,bank in data.items():
        for key in keys:
            r=bank[key];ref=data['C8'][key]
            require(r['endpoint_update']==int(name[1:]) and r['source_speaker_id']==ref['source_speaker_id'] and r['window_indices']==ref['window_indices'],'Same source, varying intended step only')
            require(r['baseline']==ref['baseline'] and r['protected_values_equal'],'Identical full E9 metrics/conditions/noise/target metadata and protection')
            require(r['candidate']['conditions_sha256']==ref['candidate']['conditions_sha256'] and r['candidate']['noise_sha256']==ref['candidate']['noise_sha256'] and r['candidate']['target_sha256']==ref['candidate']['target_sha256'],'Same actual scored conditions/noise/target')
    baseline=core(data['C8'],keys,field='baseline');values={name:core(bank,keys) for name,bank in data.items()};require(all(v>0 for v in baseline.values()),'Positive shared denominators')
    relative={name:{k:100*(v/baseline[k]-1) for k,v in row.items()} for name,row in values.items()}
    response={}
    for family in ('C','E'):
        before,after=data[family+'8'],data[family+'32'];before_fail=set();after_fail=set();delta_counts=dict(increase=0,decrease=0,equal=0)
        for key in keys:
            for domain in DOMAINS:
                for metric,v in before[key]['candidate'][domain].items():
                    base=before[key]['baseline'][domain][metric];current=after[key]['candidate'][domain][metric];coordinate=(key[0],key[1],domain,metric)
                    if v>base:before_fail.add(coordinate)
                    if current>base:after_fail.add(coordinate)
                    delta_counts['increase' if current>v else 'decrease' if current<v else 'equal']+=1
        per_source=[]
        for clip in clips:
            kk=[k for k in keys if k[0]==clip];u=core(before,kk);v=core(after,kk)
            changes={k:v[k]-u[k] for k in u};per_source.append(dict(clip=clip,core_deltas=changes,all_five_strictly_improve=all(x<0 for x in changes.values())))
        response[family]=dict(core_8_to_32={k:dict(before=values[family+'8'][k],after=values[family+'32'][k],
            delta=values[family+'32'][k]-values[family+'8'][k],relative_change_percent=100*(values[family+'32'][k]/values[family+'8'][k]-1)) for k in baseline},
            local_cost_changes=delta_counts,relative_E9_cost_failures=dict(at8=len(before_fail),at32=len(after_fail),persistent=len(before_fail&after_fail),
                resolved=len(before_fail-after_fail),new=len(after_fail-before_fail)),per_source=per_source,
            all_five_aggregate_improve=all(values[family+'32'][k]<values[family+'8'][k] for k in baseline),
            source_all_five_improve_count=sum(x['all_five_strictly_improve'] for x in per_source))
    interaction={k:dict(absolute_difference_of_changes=(values['E32'][k]-values['E8'][k])-(values['C32'][k]-values['C8'][k]),
        percentage_points_of_E9=((values['E32'][k]-values['E8'][k])-(values['C32'][k]-values['C8'][k]))/baseline[k]*100) for k in baseline}
    require('torch' not in sys.modules and 'numpy' not in sys.modules,'Scalar metadata only, no frameworks/arrays')
    for b in p['inputs']:require(file_binding(b['path'])==b,'Old evidence retained')
    require(time.monotonic()-start<p['CPU_seconds'],'Bounded metadata analysis')
    result=dict(status='SAVED_2X2_SUPERVISION_BUDGET_RESPONSE_COMPLETE_NOT_CONVERGENCE',baseline_E9=baseline,endpoints=values,
        endpoints_change_percent_vs_E9=relative,budget_responses=response,supervision_budget_interaction=interaction,
        same_head_family=True,exact_prefix_metadata_verified=True,actual_training_or_inference_repeated=False,
        new_model_calls=0,new_sampling=0,AD=0,updates=0,label_reads=0,CPU_seconds=time.monotonic()-start,
        equal_compute=False,independent_confirmation=False,unique_root_cause=False,training_sufficient=False,
        interpretation='Existing finite budget response only. Supervision formula and input path are bundled, not a pure loss effect. No extrapolation beyond32, no significance, no new training scope.',queued_actions=[])
    bounded_json(OUT/'result_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('budget_responses','interpretation')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',action='store_true');g.add_argument('--analyze',action='store_true');a=parser.parse_args()
    if a.freeze:freeze()
    else:analyze()
