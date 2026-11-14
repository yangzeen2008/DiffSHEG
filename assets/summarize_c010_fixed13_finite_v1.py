"""Compare completed fixed13 output with fixed11 JSON; no new scoring/gates."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


def main(root):
    root=Path(root).resolve();a=root/'actual_run'
    new=read(a/'CPU_readback_v1.json');audit=read(root/'independent_quality_and_known_response_v1.json')
    oldpath=ROOT/'logs/c010_fixed11_finite_real_20261026T010503Z/actual_run/CPU_readback_v1.json'
    old=read(oldpath);rows=[];changes=[]
    for before,after in zip(old['source_results'],new['source_results']):
        require(before['identity']==after['identity'] and before['metrics']['baseline']==after['metrics']['baseline'],'Exact same immutable baselines and source order')
        def native_key(x):return x['start'],x['stop'],x['group']
        lookup={native_key(x):x for x in before['native_rows']};modes={};failure_rows=[]
        for x in after['native_rows']:
            b=lookup[native_key(x)]
            require(b['amplitude_radians']['baseline']==x['amplitude_radians']['baseline'] and b['amplitude_radians']['target']==x['amplitude_radians']['target'],'Same original native baseline and target scalar')
            bad_before=b['plus_error_change']>0;bad_after=x['plus_error_change']>0
            change=dict(identity=after['identity'],kind='native',coordinate=list(native_key(x)),old_failed=bad_before,new_failed=bad_after,
                old_change=b['plus_error_change'],new_change=x['plus_error_change'])
            changes.append(change)
            if bad_after:
                baseline=x['amplitude_radians']['baseline'];target=x['amplitude_radians']['target'];plus=x['amplitude_radians']['plus']
                mode='already_over_moves_further_up' if baseline>target and plus>baseline else 'already_under_moves_further_down' if baseline<target and plus<baseline else 'other'
                modes[mode]=modes.get(mode,0)+1;failure_rows.append(dict(**change,mode=mode))
        for key,e in after['decision']['metric_effects'].items():
            previous=before['decision']['metric_effects'][key]
            changes.append(dict(identity=after['identity'],kind='core',coordinate=key,
                old_failed=not before['decision']['range_down'] if key=='range' else key in before['decision']['metric_regressions'],
                new_failed=not after['decision']['range_down'] if key=='range' else key in after['decision']['metric_regressions'],
                old_change=previous['change'],new_change=e['change']))
        rows.append(dict(identity=after['identity'],old_passed=before['decision']['status']=='FIXED_DIRECTION_PAIR_SUPPORTED',
            new_passed=after['decision']['status']=='FIXED_DIRECTION_PAIR_SUPPORTED',effects=after['decision']['metric_effects'],
            metric_regressions=after['decision']['metric_regressions'],old_native_regressions=len(before['decision']['native_regressions']),
            new_native_regressions=len(failure_rows),native_failure_modes=modes,native_failure_rows=failure_rows))
    require(len(changes)==76 and len(audit['thirteen_known_responses'])==13,'Full76 coordinates and13 frozen predictions')
    focused=next(x for x in changes if x['identity']['source_speaker_id']==3 and x['kind']=='native' and x['coordinate']==[40,50,'right_arm'])
    payload=dict(status='FIXED13_VERSUS_OLD_FIXED11_SAVED_FULL76_COMPARISON',source_rows=rows,
        total_coordinates=76,old_failed_coordinates=sum(x['old_failed'] for x in changes),new_failed_coordinates=sum(x['new_failed'] for x in changes),
        prior_failures_resolved=[x for x in changes if x['old_failed'] and not x['new_failed']],
        new_failures_introduced=[x for x in changes if not x['old_failed'] and x['new_failed']],
        failures_retained=[x for x in changes if x['old_failed'] and x['new_failed']],
        focused_added_cost=focused,two_new_protected_costs=[x for x in changes if x['kind']=='native' and ((x['identity']['source_speaker_id']==2 and x['coordinate']==[20,30,'left_arm']) or (x['identity']['source_speaker_id']==4 and x['coordinate']==[0,10,'left_arm']))],known13_actual_decreases=audit['thirteen_known_actual_decrease_count'],
        maximum_known_relative_prediction_error=max(x['relative_prediction_error'] for x in audit['thirteen_known_responses']),
        interpretive_scope='Two fixed directions at same point/radius/conditions/noise. Descriptive coordinate changes, correlated supports; no new gate, significance or universal protection claim.',
        new_model_calls=0,new_AD=0,new_target_or_label_parses=0,updates=0,
        source_bindings=[file_binding(__file__),file_binding(oldpath),file_binding(a/'CPU_readback_v1.json'),file_binding(root/'independent_quality_and_known_response_v1.json')],queued_actions=[])
    bounded_json(root/'saved76_comparison_v1.json',payload)
    print(json.dumps({k:payload[k] for k in ('status','old_failed_coordinates','new_failed_coordinates','focused_added_cost','known13_actual_decreases','maximum_known_relative_prediction_error')},ensure_ascii=False))
    print(json.dumps([dict(identity=x['identity'],passed=x['new_passed'],range_reduction=x['effects']['range']['reduction_percent'],metric_bad=x['metric_regressions'],native_bad=x['new_native_regressions']) for x in rows],ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
