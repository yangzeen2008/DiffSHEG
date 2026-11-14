"""Independent C/E JSON evaluation; a finite unequal-compute comparison only.

No model, data recovery or training. Old A/B validation/decisions are not called.
Only frozen numeric profiles, aggregation and per-coordinate cost math are reused.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from utils import c010_arm_screen_gate as legacy
from utils.c010_ce2_contract import SCHEMA as PLAN_SCHEMA, TERMS, load_candidate as load_contract, protocol_sha, require_start
from utils.c010_original_endpoint_driver import C, E, RECIPES, tasks
from utils.c010_es_control_evaluation import DEFINITION, _metric, _core, _costs

SCHEMA='c010_ce2_evidence_v1'
require, number, integer, digest=legacy.require,legacy.number,legacy.integer,legacy.digest


def signed(value,label):
    require(type(value) in (int,float) and math.isfinite(value),'Finite signed value: '+label)
    return float(value)


def task_identity(t):
    row=vars(t).copy();row['seeds']=list(t.seeds)
    return row


def _runtime(payload,p):
    r=payload['runtime'];fixture=payload['origin']=='synthetic_fixture'
    require(r['errors']==[] and r['resources_closed'] is True,'Completed runtime and cleanup required')
    require(r['counter_kind']==('simulated' if fixture else 'observed'),'Explicit counter origin required')
    integer(r['real_model_calls'],0 if fixture else 153824,'actual model calls')
    integer(r['real_optimizer_updates'],0 if fixture else 16,'actual updates')
    integer(r['discarded_smoke_updates'],0,'discarded smoke updates')
    require(r['pending_optimizer_update'] is None,'Unresolved optimizer attempt')
    for name in ('original_nine_terms_unchanged','original_control_GT_bridge',
                 'candidate_full_history_gradient','reference_independent',
                 'parent_parameters_and_buffers_unchanged','input_payload_bindings_verified',
                 'shared_zero_bank_identity_verified','owner_tree_identity_verified',
                 'head_only_updates','no_carried_parent_moments','no_dummy_padding_calls'):
        require(r[name] is True,'Runtime invariant missing: '+name)
    require(r['equal_compute_claimed'] is False and p['equal_compute_claimed'] is False,'Unequal compute must remain explicit')
    limits=p['limits']
    for key,cap in (('owner_seconds','owner_seconds'),('worker_seconds','worker_seconds'),
                    ('CPU_scoring_seconds','CPU_scoring_seconds'),('owned_stages_completed_seconds','worker_seconds'),
                    ('peak_GPU_allocated_bytes','GPU_allocated_bytes'),('peak_GPU_reserved_bytes','GPU_reserved_bytes'),
                    ('peak_tree_RSS_bytes','worker_RSS_bytes'),('output_bytes','output_bytes'),('log_bytes','log_bytes')):
        require(number(r[key],key)<=limits[cap],'Runtime cap exceeded: '+key)
    require(r['owner_seconds']>=r['owned_stages_completed_seconds']>=r['worker_seconds']+r['CPU_scoring_seconds'],
            'One owner clock must cover both owned stages')
    require(set(r['phase_seconds'])==set(limits['phase_seconds']),'Exact five phases required')
    for phase,cap in limits['phase_seconds'].items():
        require(number(r['phase_seconds'][phase],phase)<=cap,'Phase cap exceeded: '+phase)
    require(math.fsum(r['phase_seconds'].values())<=r['worker_seconds'],'Phase times exceed worker')
    require(r['task_time_basis']=='elapsed_from_owner_start','Normalize monotonic ticks at producer boundary')
    schedule=tasks(p)
    require(type(r['tasks']) is list and len(r['tasks'])==len(schedule)==96,'Complete C/E schedule required')
    previous=0
    for row,t in zip(r['tasks'],schedule):
        for key,value in task_identity(t).items():
            require(type(row[key]) is type(value) and row[key]==value,'C/E task identity mismatch: '+key)
        require(all(type(x) is int for x in row['seeds']),'Integer task seeds required')
        integer(row['actual_fields'],t.field_cap,'task fields')
        now=number(row['completed_elapsed'],'task elapsed')
        require(previous<=now<=r['worker_seconds'],'Monotonic task times bounded by worker clock')
        previous=now
    integer(r['actual_full_field_calls_including_recompute'],153824,'whole field calls')
    require(sum(row['actual_fields'] for row in r['tasks'])==153824,'Task/whole totals differ')
    for field in ('optimizer_updates','update_attempts'):
        require(r[field]==dict.fromkeys(RECIPES,8) and all(type(x) is int for x in r[field].values()),'Exactly8 '+field+' each')
    init=r['initializations'];require(set(init)==set(RECIPES),'Both fresh initializations required')
    for recipe in RECIPES:
        row=init[recipe];digest(row['head_sha256'],'initial head')
        require(row['parent_model_sha256']==p['parent']['expected_model_state_sha256_from_archive'],'Original E9 state required')
        require(row['adam_state_empty'] is True and row['zero_last_affine'] is True,'Fresh zero-affine head / Adam required')
        integer(row['trainable_parameters'],34392,'head parameters')
        require(type(row['optimizer_instance']) is str and row['optimizer_instance'],'Optimizer identity required')
    require(init[C]['head_sha256']==init[E]['head_sha256'] and init[C]['optimizer_instance']!=init[E]['optimizer_instance'],
            'Same initial head; distinct optimizers required')
    expected={t.index:t for t in schedule if t.kind in ('original_monitor','endpoint_monitor')}
    require(type(r['monitors']) is list and len(r['monitors'])==len(expected)==40,'Both fixed monitor banks required')
    seen=set()
    for row in r['monitors']:
        index=row['task_index'];require(type(index) is int and index in expected and index not in seen,'Unknown/duplicate monitor task')
        seen.add(index);t=expected[index]
        for key in ('recipe','kind','step','source_index','seeds'):
            value=task_identity(t)[key]
            require(type(row[key]) is type(value) and row[key]==value,'Monitor identity mismatch: '+key)
        require(all(type(x) is int for x in row['seeds']),'Integer monitor seeds required')
        values=row['values']
        if t.kind=='original_monitor':
            require(set(values)==set(TERMS)|{'final_loss'},'Complete nine original loss terms required')
            for key,v in values.items():number(v,key)
            require(abs(math.fsum(values[k] for k in TERMS)-values['final_loss'])<=1e-3+2e-5*values['final_loss'],
                    'Original loss decomposition mismatch')
        else:
            require(set(values)=={'attraction','repulsion','full_ES'},'Full ES monitor decomposition required')
            number(values['attraction'],'attraction');number(values['repulsion'],'repulsion');signed(values['full_ES'],'full_ES')
            require(math.isclose(values['full_ES'],values['attraction']-values['repulsion'],abs_tol=1e-7,rel_tol=2e-6),
                    'ES decomposition mismatch')
            require(row['labels_read_after_both_returns'] is True,'ES label read ordering required')


def _validate(payload,p):
    require(type(p) is dict and p['schema']==PLAN_SCHEMA and p['recipes']==list(RECIPES),'Independent C/E plan required')
    require(type(payload) is dict and payload['schema']==SCHEMA,'Independent C/E evidence required')
    require(payload['protocol_sha256']==protocol_sha(p),'C/E protocol digest mismatch')
    require(payload['origin'] in ('synthetic_fixture','prospective_run'),'Explicit origin required')
    # Format/quality classification is read-only. Launch permission is separate;
    # an unadmitted or explicitly fictional observed record cannot certify a run.
    require(type(payload.get('validation_fixture',False)) is bool,'Typed fixture provenance marker')
    require(payload['precision']=='float32' and payload['definition']==DEFINITION,'Fixed FP32 physical definition required')
    require(payload['parent_checkpoint_sha256']==p['parent']['expected_checkpoint_sha256_from_archive'],'Original checkpoint required')
    require(payload['motion_cache_id']==p['data']['motion_cache_id'],'Original cache lineage required')
    _runtime(payload,p)
    dev=p['data']['development'];clips=[r['clip'] for r in dev];seeds={r['clip']:r['noise_seeds'] for r in dev}
    expected={(clip,seed) for clip in clips for seed in seeds[clip]}
    require(len(clips)==8 and len(expected)==16,'Exact opened development bank required')
    require(set(payload['recipes'])==set(RECIPES),'Both C/E recipes required')
    indexed={}
    for recipe in RECIPES:
        rows=payload['recipes'][recipe];require(type(rows) is list and len(rows)==16,'All16 endpoint cases required')
        result={}
        for row in rows:
            require(type(row['clip']) is str and type(row['seed']) is int,'Typed case identity required')
            key=row['clip'],row['seed'];require(key in expected and key not in result,'Unknown/duplicate case')
            source=dev[clips.index(row['clip'])]
            integer(row['source_speaker_id'],source['source_speaker_id'],'speaker')
            require(row['window_indices']==source['window_indices'] and all(type(n) is int for n in row['window_indices']),'Original source windows required')
            integer(row['endpoint_update'],8,'fixed endpoint')
            require(type(row['protected_values_equal']) is bool,'Protection boolean required')
            require(set(row['protected_coverage'])=={'committed','history','stages'},'Exact protection coverage required')
            for name,n in (('committed',60*168),('history',3*20*168),('stages',4*200*34*168)):
                integer(row['protected_coverage'][name],n,name+' coverage')
            for arm in ('baseline','candidate'):_metric(row[arm],recipe+'/'+arm)
            for field in ('target_sha256','conditions_sha256','noise_sha256'):
                require(row['baseline'][field]==row['candidate'][field],'Paired '+field+' differs')
            for name in legacy.self_fields():
                require(row['baseline']['self_motion'][name]['target_energy']==row['candidate']['self_motion'][name]['target_energy'],'Paired target energy differs')
            result[key]=row
        for clip in clips:
            first=result[clip,seeds[clip][0]]['baseline']
            for seed in seeds[clip][1:]:
                other=result[clip,seed]['baseline']
                for field in ('target_sha256','conditions_sha256'):
                    require(first[field]==other[field],'Source identity differs across noise seeds')
                for name in legacy.self_fields():
                    require(first['self_motion'][name]['target_energy']==other['self_motion'][name]['target_energy'],'Source energy differs across seeds')
        indexed[recipe]=result
    for key in expected:require(indexed[C][key]['baseline']==indexed[E][key]['baseline'],'Cross-recipe E9 metrics differ')
    return indexed,clips,seeds


def control_readout(payload,p):
    bank={(r['recipe'],r['step'],r['source_index'],r['kind']):r['values'] for r in payload['runtime']['monitors']}
    rows=[]
    for kind in ('original_monitor','endpoint_monitor'):
        for source in range(4):
            zero=bank['shared',0,source,kind]
            for recipe in RECIPES:
                for step in (4,8):
                    after=bank[recipe,step,source,kind]
                    rows.append(dict(kind=kind,source_index=source,recipe=recipe,step=step,baseline=zero,
                                     candidate=after,deltas={k:after[k]-zero[k] for k in zero}))
    checks=[];m=p['control_monitor']
    for source in range(4):
        a=bank['shared',0,source,'original_monitor']['final_loss'];b=bank[C,8,source,'original_monitor']['final_loss']
        threshold=m['per_source_absolute_resolution']+m['per_source_relative_resolution']*a
        checks.append(dict(source_index=source,baseline=a,candidate=b,drop=a-b,resolution=threshold,passed=a-b>threshold))
    return dict(original_control_optimized_at_fixed_slots=all(x['passed'] for x in checks),checks=checks,
                all_monitor_differences=rows,step4_diagnostic_only=True,convergence_established=False,
                old_E095_risk_grid_repeated=False,development_original_loss_measured=False)


def evaluate(payload,p):
    origin=payload.get('origin') if isinstance(payload,dict) else None
    out=dict(schema='c010_ce2_decision_v1',protocol_sha256=protocol_sha(p),evidence_origin=origin,
             producer_authenticated=False,motion_measurements_recomputed=False,independent_confirmation=False,
             naturalness='NOT_MEASURED',default_promotion=False,automatic_training_extension=False,
             convergence_established=False,unique_FM_root_cause_established=False,training_sufficiency_established=False,
             equal_compute=False,evaluator_model_calls=0,evaluator_optimizer_updates=0)
    try:
        indexed,clips,seeds=_validate(payload,p);individual={}
        for recipe in RECIPES:
            regressions,differences=_costs(indexed[recipe],'baseline','candidate');checks=_core(indexed[recipe],clips,seeds)
            decision='REGRESSION_STOP' if regressions else 'DEVELOPMENT_SCREEN_PASS_ONLY' if all(x['passed'] for x in checks) else 'NO_MEANINGFUL_JOINT_GAIN_STOP'
            individual[recipe]=dict(gate_decision=decision,regressions=regressions,all_cost_differences=differences,benefit_checks=checks)
        paired={k:dict(baseline=indexed[C][k]['candidate'],candidate=indexed[E][k]['candidate'],
                       protected_values_equal=indexed[C][k]['protected_values_equal'] and indexed[E][k]['protected_values_equal']) for k in indexed[C]}
        regressions,differences=_costs(paired,'baseline','candidate');checks=_core(paired,clips,seeds)
        monitor=control_readout(payload,p)
        cp,ep=(individual[k]['gate_decision']=='DEVELOPMENT_SCREEN_PASS_ONLY' for k in RECIPES)
        dominance=not regressions and all(x['no_worse'] for x in checks) and any(x['improves_five_percent'] for x in checks)
        support=ep and not cp and monitor['original_control_optimized_at_fixed_slots'] and dominance
        if cp and ep:category='BOTH_QUALIFIED_NO_NECESSITY_SHOWN'
        elif cp:category='ORIGINAL_CONTROL_ONLY_QUALIFIED_THIS_BUDGET'
        elif ep:
            category=('ENDPOINT_QUALIFIED_CONTROL_MANIPULATION_INCONCLUSIVE' if not monitor['original_control_optimized_at_fixed_slots'] else
                      'FINITE_SUPERVISION_PACKAGE_SUPPORT_UNEQUAL_COMPUTE' if support else
                      'ENDPOINT_QUALIFIED_C_E_TRADEOFF_NO_DOMINANCE' if regressions or not all(x['no_worse'] for x in checks) else
                      'ENDPOINT_QUALIFIED_NO_CLEAR_INCREMENTAL_SUPPORT')
        else:
            partial=any(row['regressions'] and any(c['delta']<0 for c in row['benefit_checks']) for row in individual.values())
            category='BENEFIT_WITH_REMAINING_REGRESSIONS_NO_PROMOTION' if partial else 'NEITHER_QUALIFIED_THIS_BUDGET_INCONCLUSIVE'
        out.update(decision=category,recipes=individual,control_monitor=monitor,
                   E_vs_C=dict(regressions=regressions,all_cost_differences=differences,core_checks=checks,
                               finite_package_support=support),source_count=8,seed_cases_per_recipe=16,errors=[])
    except (ValueError,TypeError,KeyError,IndexError,OverflowError,AttributeError) as exc:
        out.update(decision='INCOMPLETE_OR_RUNTIME_STOP',errors=[str(exc)])
    fixture=isinstance(payload,dict) and payload.get('validation_fixture',False)
    out.update(validation_fixture=fixture,execution_admitted=False)
    if origin=='synthetic_fixture' or fixture:
        out['status']='SYNTHETIC_TEST_ONLY'
    elif origin=='prospective_run' and out['decision']!='INCOMPLETE_OR_RUNTIME_STOP':
        try:
            require_start(p,payload.get('launch_admission'))
            out['execution_admitted']=True;out['status']=out['decision']
        except (ValueError,KeyError,OSError,TypeError) as exc:
            out['status']='PROSPECTIVE_RECORD_CHECK_ONLY_NOT_ADMITTED';out['admission_errors']=[str(exc)]
    else:out['status']=out['decision']
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--protocol',type=Path)
    args=parser.parse_args();require(args.input.suffix.lower()==args.out.suffix.lower()=='.json' and not args.out.exists(),'JSON input and exclusive output required')
    raw=legacy._read_raw(args.input);p=load_contract(args.protocol)
    try:result=evaluate(legacy._parse_json(raw),p)
    except (ValueError,UnicodeError) as exc:result=evaluate({},p);result['errors']=[str(exc)]
    result['input_sha256']=hashlib.sha256(raw).hexdigest()
    with args.out.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result['status'],decision=result['decision'])))


if __name__=='__main__':main()
