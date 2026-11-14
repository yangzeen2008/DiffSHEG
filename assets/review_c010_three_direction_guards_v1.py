"""Three frozen direction outcomes and guard coverage; saved JSON only."""
from collections import Counter
from pathlib import Path
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
SOURCE=ROOT/'logs/c010_fixed13_finite_real_20261026T041633Z'
OUT=ROOT/'logs/c010_three_direction_guard_review_CPU_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
NAMES=('Wayne','Scott','Solomon','Lawrence')


def main():
    started=time.monotonic();spec=read(SOURCE/'disabled_next_joint_guard_review_CPU_v1.json');inputs=[]
    def saved(binding):
        require(file_binding(binding['path'])==binding,'Frozen saved JSON input')
        require(Path(binding['path']).suffix=='.json','No array or label payloads')
        inputs.append(binding);return read(binding['path'])
    packets=[saved(b) for b in spec['readback_bindings']];inventory=saved(spec['known13_inventory_binding'])
    require(len(packets)==3 and len(inventory['rows'])==13 and not spec['execution_enabled'],'Named three-direction CPU review only')
    keys=[]
    for row in inventory['rows']:
        if 'amplitude_error' in row['name']:
            who=NAMES[row['source_identity']['source_speaker_id']-1];side=row.get('side','right_arm' if 'right40' in row['name'] else 'left_arm');a,b=row.get('span',[40,50])
            key=row.get('objective_key',who+'_'+side+f'_amplitude_error_{a}_{b}')
        else:key=row['name']
        keys.append(key)
    require(len(set(keys))==13,'Thirteen distinct original quality coordinates')
    known=set(keys);registry={};stages=[];known_sizes=(10,11,13);lifecycle_bindings=[]
    for stage,(packet,binding,known_size) in enumerate(zip(packets,spec['readback_bindings'],known_sizes)):
        column={};source_summaries=[]
        for i,s in enumerate(packet['source_results']):
            require(s['identity']==packets[0]['source_results'][i]['identity'] and s['metrics']['baseline']==packets[0]['source_results'][i]['metrics']['baseline'],'Fixed4 identities and core baselines')
            name=NAMES[i];native_lookup={(r['start'],r['stop'],r['group']):r for r in packets[0]['source_results'][i]['native_rows']}
            for metric,e in s['decision']['metric_effects'].items():
                key=name+'_'+metric;failure=e['change']>=-e['tau'] if metric=='range' else e['change']>e['tau']
                require(failure==(not s['decision']['range_down'] if metric=='range' else metric in s['decision']['metric_regressions']),'Original core gate exact')
                units='rad^4' if metric=='range' else 'rad/s^3' if metric.startswith('jerk') else 'rad'
                registry.setdefault(key,dict(key=key,index=i,identity=s['identity'],kind='range' if metric=='range' else 'core_cost',metric=metric,units=units,baseline=e['baseline'],tau=e['tau'],cells=[]))
                column[key]=dict(failed=failure,change=e['change'],plus=e['plus'],baseline=e['baseline'],relative_baseline_percent=100*e['change']/e['baseline'] if e['baseline'] else None)
            for r in s['native_rows']:
                a,b,side=r['start'],r['stop'],r['group'];key=name+'_'+side+f'_amplitude_error_{a}_{b}';first=native_lookup[a,b,side]
                require(r['amplitude_radians']['baseline']==first['amplitude_radians']['baseline'] and r['amplitude_radians']['target']==first['amplitude_radians']['target'],'Exact same original native target/base scalar')
                base=r['absolute_GT_errors_radians']['baseline'];plus=r['absolute_GT_errors_radians']['plus'];failure=plus>base
                require(failure==(r['plus_error_change']>0),'Original strict native gate')
                registry.setdefault(key,dict(key=key,index=i,identity=s['identity'],kind='native_amplitude',side=side,span=[a,b],units='rad',
                    baseline=base,target_amplitude_reused=r['amplitude_radians']['target'],tau=0,cells=[]))
                column[key]=dict(failed=failure,change=r['plus_error_change'],plus=plus,baseline=base,relative_baseline_percent=100*r['plus_error_change']/base if base else None)
            source_summaries.append(dict(identity=s['identity'],passed=s['decision']['status']=='FIXED_DIRECTION_PAIR_SUPPORTED',native_failures=len(s['decision']['native_regressions']),core_failures=s['decision']['metric_regressions']))
        require(len(column)==76 and (stage==0 or set(column)==set(registry)),'All original76 coordinates, no row selection')
        stage_known=set(keys[:known_size]);protected_failures=[k for k,c in column.items() if k in stage_known and c['failed']]
        require(not protected_failures,'Every measured protected coordinate passes its actual fixed candidate')
        for key,cell in column.items():registry[key]['cells'].append(dict(stage=known_size,measured_normal_in_this_stage=key in stage_known,**cell))
        life_binding=file_binding(Path(binding['path']).parent/'lifecycle_v1.json');life=saved(life_binding);require(life['resources_closed'],'Original completed finite job')
        stages.append(dict(name=f'fixed{known_size}',known_normals=known_size,unknown_normals=76-known_size,protected_failures=0,
            failed_coordinates=sum(c['failed'] for c in column.values()),native_failures=sum(c['failed'] for k,c in column.items() if registry[k]['kind']=='native_amplitude'),
            core_failures=sum(c['failed'] for k,c in column.items() if registry[k]['kind']!='native_amplitude'),
            passed_sources=packet['passed_source_count'],source_summaries=source_summaries,owner_seconds=life['owner_seconds'],finite_fields=6400))
    patterns=Counter();coverage_patterns=Counter()
    for row in registry.values():
        row['failure_pattern']=''.join('1' if c['failed'] else '0' for c in row['cells']);row['known_in_latest13']=row['key'] in known
        row['ever_failed']=any(c['failed'] for c in row['cells']);row['persistent_failed']=all(c['failed'] for c in row['cells'])
        patterns[row['failure_pattern']]+=1;coverage_patterns['known13' if row['known_in_latest13'] else 'unmeasured63']+=1
    ever={k for k,r in registry.items() if r['ever_failed']};persistent={k for k,r in registry.items() if r['persistent_failed']};observed_guard=known|ever;new_guard=ever-known
    require(len(registry)==76 and len(ever)==34 and len(persistent)==10 and len(observed_guard)==44 and len(new_guard)==31,'Exact observed envelope counts')
    by_source=[]
    for i,name in enumerate(NAMES):
        rr=[r for r in registry.values() if r['index']==i];ks={r['key'] for r in rr}
        by_source.append(dict(source=name,known_normals=len(known&ks),ever_failed=len(ever&ks),persistent_failed=len(persistent&ks),
            observed_guard_envelope=len(observed_guard&ks),unmeasured_inside_envelope=len(new_guard&ks)))
    latest_native=[r for r in registry.values() if r['kind']=='native_amplitude' and r['cells'][-1]['failed']]
    latest_jerk=[r for r in registry.values() if r['kind']=='core_cost' and r['metric'].startswith('jerk') and r['cells'][-1]['failed']]
    magnitude=dict(latest_native_positive_changes_rad=[dict(key=r['key'],change=r['cells'][-1]['change'],baseline_error=r['baseline'],relative_baseline_percent=r['cells'][-1]['relative_baseline_percent']) for r in latest_native],
        latest_core_jerk_failures=[dict(key=r['key'],change=r['cells'][-1]['change'],baseline=r['baseline'],relative_baseline_percent=r['cells'][-1]['relative_baseline_percent']) for r in latest_jerk],
        note='Original gate results and effect magnitudes are separate. No perceptual threshold, noise-floor estimate, cross-unit sum or new acceptance tolerance.')
    bindings=list({b['path']:b for b in inputs+[file_binding(__file__),file_binding(ROOT/'utils/c010_es_owned_process.py'),file_binding(SOURCE/'disabled_next_joint_guard_review_CPU_v1.json')]}.values())
    OUT.mkdir(exist_ok=False);bounded_json(OUT/'frozen_inputs_v1.json',dict(inputs=bindings,CPU_seconds=180,output_bytes=8<<20,read_mode='SavedJSON only;no normal arrays,target,motion or model parsing.'))
    bounded_json(OUT/'full76_three_direction_rows_v1.json',dict(rows=list(registry.values()),stages=stages,pattern_counts=dict(patterns),magnitudes=magnitude))
    bounded_json(OUT/'observed_guard_coverage_v1.json',dict(status='OBSERVED_FAILURE_UNION_NOT_SMALL_JOINT_PROTECTION_CERTIFICATE',known13_keys=sorted(known),
        ever_failed_keys=sorted(ever),persistent_failed_keys=sorted(persistent),observed_guard_keys=sorted(observed_guard),unmeasured_observed_guard_keys=sorted(new_guard),
        never_failed_but_unmeasured_keys=sorted(set(registry)-observed_guard),by_source=by_source,
        envelope_size=44,unmeasured_in_envelope=31,unmeasured_native_in_envelope=sum(registry[k]['kind']=='native_amplitude' for k in new_guard),unmeasured_core_in_envelope=sum(registry[k]['kind']=='core_cost' for k in new_guard),
        minimum_normals_required='NOT_ESTABLISHED;44 is a descriptive union of existing known rows and observed failures,not a sufficient set or information lower bound.',
        resource_scenario='Under the already verified separate one-cost graph contract,31 additional normals would be31*2400=74400 field cap. This is not a lower bound;shared-graph savings are not implemented or admitted here.',
        formerly_passing_rows_can_fail_later=True,remaining32_never_failed_rows_certified_safe=False))
    decision=dict(status='SHELVE_ROWWISE_NORMAL_ADD_THEN_FIXED_GPU_AS_CURRENT_QUALITY_ROUTE',
        decision_type='Engineering judgment from these three exposed-TRAIN probes,not a theorem against all joint methods.',
        evidence=dict(all_stage_known_rows_actual_pass=True,full_passed_sources=[s['passed_sources'] for s in stages],failed_coordinates=[s['failed_coordinates'] for s in stages],
            native_failures=[s['native_failures'] for s in stages],ever_failed=34,persistent_failed=10,observed_unmeasured_guard_rows=31),
        reason='Selected local controls work but complete quality has not improved;failure support spreads across sources,spans and jerk. Current evidence does not justify calling a small extra bundle adequate or continuing automatic single-row GPU repairs.',
        joint_method_not_declared_impossible=True,do_not_expand_to_all63=True,do_not_authorize31_normal_package=True,
        keep='All data,13 measured normals,known local transfer and plane/full-space proofs remain diagnostic evidence.',
        next='Read-only deduplication against existing original-FM training-objective/optimization diagnostics before proposing a different discriminating validation;no automatic new experiment.',
        queued_GPU=False,new_training_authorized=False,original_gates_unchanged=True)
    bounded_json(OUT/'route_decision_v1.json',decision)
    for b in bindings:require(file_binding(b['path'])==b,'Frozen review inputs preserved')
    require(time.monotonic()-started<180 and 'numpy' not in sys.modules and 'torch' not in sys.modules,'Bounded JSON-only route review')
    result=dict(status='THREE_DIRECTION_FULL76_REVIEW_COMPLETE_ROWWISE_ROUTE_SHELVED',stages=stages,pattern_counts=dict(patterns),
        ever_failed=34,persistent_failed=10,known_normals=13,observed_guard_envelope=44,unmeasured_observed_guard=31,never_failed_but_unmeasured=32,by_source=by_source,
        three_finite_validations_fields=19200,finite_owner_seconds_sum=sum(s['owner_seconds'] for s in stages),
        previous_gradient_measurement_cost_included=False,counts_are_quality_score=False,
        CPU_seconds=time.monotonic()-started,new_model_calls=0,new_sampling=0,new_parameter_VJPs=0,AD=0,updates=0,new_target_or_label_parses=0,new_normal_array_parses=0,
        training_admitted=False,source_bindings=[file_binding(OUT/x) for x in ('frozen_inputs_v1.json','full76_three_direction_rows_v1.json','observed_guard_coverage_v1.json','route_decision_v1.json')],queued_actions=[])
    bounded_json(OUT/'CPU_result_v1.json',result)
    print(json.dumps({k:result[k] for k in ('status','pattern_counts','ever_failed','persistent_failed','observed_guard_envelope','unmeasured_observed_guard','by_source','CPU_seconds')}))
    print(json.dumps(magnitude))


if __name__=='__main__':main()
