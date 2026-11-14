"""Independent full bound/reference and separated input readback, no framework."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e523_cross_clip_contract_r3 as p
from assets.audit_e522_passed_case_and_validation_v1 import npz
from assets.experimental_rollout_pair_quality_v1 import profile
from assets.audit_e273_single_real_field_precision_v1 import not_live


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    for key in ('adapter_binding','replay_binding','contract_binding'):p.verify(result[key])
    adapter=p.read(result['adapter_binding']['path']);replay=p.read(result['replay_binding']['path'])
    contract=p.read(result['contract_binding']['path']);original=p.read(plan['template_binding']['path'])
    refs=p.read(plan['saved_reference_metrics_binding']['path'])['metrics'];B1=profile(refs['baseline_B1']);CFM=profile(refs['CFM_proposed_point'])
    caps={r['metric']:r['original_native_cap'] for r in contract['native173_original_direct_guards']}
    p.c.require(caps=={k:min(B1[k],CFM[k]) for k in B1}
        =={r['metric']:r['original_native_cap'] for r in original['native173_original_direct_guards']},'All173 compiled case-local caps exactly original reference minima')
    changes=[];oldextras={r['metric']:r for r in original['retained_two_local_targets']}
    actual=p.read(plan['saved_E521_details_binding']['path']);values=[F(r['value']) for r in actual['all5985_actual_values']]
    p.c.require(len(contract['primitive_rows'])==len(original['primitive_rows'])==len(values)==5985,'Whole primitive coverage')
    for i,(old,new,v) in enumerate(zip(original['primitive_rows'],contract['primitive_rows'],values)):
        p.c.require((old['index'],old['key'],old['family'])==(new['index'],new['key'],new['family']),'No primitive identity substitution')
        lo=F(Decimal(new['lower_exact']));hi=F(Decimal(new['upper_exact']))
        if any(F(Decimal(old[k]))!=F(Decimal(new[k])) for k in ('lower_exact','upper_exact')):
            p.c.require(new['key'] in oldextras and new['family']=='MSE' and lo==0 and hi==F(caps[new['key']]),
                'Only old Scott local prediction extras differ; scientific173 cap unchanged')
            changes.append(new['key'])
        p.c.require(lo<=v<=hi,'All saved actual E521 physical values satisfy compiled original-native guard')
    p.c.require(set(changes)==set(oldextras) and len(changes)==2,'Both explicitly documented non-transferable local targets')
    for old,new in zip(original['existential_obligations'],contract['existential_obligations']):p.c.require(old==new,'All original OR definitions reproduced on original paired references')
    for old,new in zip(original['canonical42_original_direct_guards'],contract['canonical42_original_direct_guards']):p.c.require(old==new,'All42 canonical original thresholds reproduced')
    p.c.require(len(contract['original1440_floor_links'])==1440 and all(a['primitive_index']==b['primitive_index']
        and F(a['original_floor']['required_raw_floor'])==F(b['original_floor']['required_raw_floor'])
        for a,b in zip(original['original1440_floor_links'],contract['original1440_floor_links'])), 'All1440 floor identities/values retained')
    design=p.read(plan['design_binding']['path']);p.verify(adapter['generation_binding']);p.verify(adapter['scoring_only_binding'])
    generation=npz(adapter['generation_binding']['path']);scoring=npz(adapter['scoring_only_binding']['path']);bank=npz(design['bank_binding']['path'])
    p.c.require(set(generation)=={'audio','mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std'}
        and set(scoring)=={'gt_normalized','aa_mean','aa_std','face_mean','face_std'},'Strict generation/GT scoring separation')
    for key in ('audio','mel','hubert','speaker'):
        old_shape=bank[key][0]['shape'];width=1
        for d in old_shape[2:]:width*=d
        p.c.require(generation[key][0]['shape']==(1,4)+tuple(old_shape[2:])
            and generation[key][1].tobytes()==bank[key][1][:4*width].tobytes(),'First source/first four conditions exactly: '+key)
    for key in ('aa_mean','aa_std','face_mean','face_std'):
        p.c.require(generation[key][1].tobytes()==scoring[key][1].tobytes()==bank[key][1].tobytes(),'Original statistics bytes: '+key)
    p.c.require(scoring['gt_normalized'][0]['shape']==(1,64,192)
        and scoring['gt_normalized'][1].tobytes()==bank['target_joined'][1][:64*192].tobytes()
        and adapter['first_case_routed']['source_index']==0 and len(adapter['cases'])==8,'First scoring support and all8 source routes')
    exits=[];failed=[]
    for ns in ('logs/e523_cross_clip_adapter_and_contract_20261020','logs/e523_cross_clip_adapter_and_contract_20261020_r2',p.NS):
        out=p.read(ns+'/CPU_owned_outcome_v1.json');p.c.require(out['resources_closed'] and p.closed(out['owned_cleanup']),'Every original CPU attempt physically closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
        if ns!=p.NS:
            p.c.require(out['errors'] and not (ROOT/ns/'CPU_result_v1.json').exists(),'Original stopped attempt preserved')
            failed.append(dict(namespace=ns,status=out['status'],stderr_binding=p.c.snapshot(ns+'/CPU_stderr.txt')['binding']))
        else:p.c.require(not out['errors'],'Final repaired CPU stage completed')
    original_plan=p.read('logs/e521_fixed_reserve_candidate_20261020/execution_plan_v1.json')
    for row in original_plan['sources']+original_plan['protected']+original_plan['small_inputs']:p.c.verify(row)
    p.c.require(replay['all_guards_passed'] and replay['all173_original_caps_exact'] and replay['all5985_original_E521_values_exact']
        and not result['first_new_case_reference_outputs_exist'] and not result['GPU_execution_ready'],'Saved real replay is not new-case inference admission')
    p.save('independent_reference_bounds_and_separated_inputs_v1.json',dict(status='PASS_INDEPENDENT_E523_REAL_SAVED_REPLAY_AND_FIRST_INPUTS',
        all173_reference_minima_exact=True,all5985_physical_topology_checked=True,all11970_saved_actual_sides_pass=True,
        non_transferred_Scott_only_local_prediction_targets=changes,all42_canonical_caps_exact=True,all1440_floors_exact=True,all7_OR_definitions_exact=True,
        first_generation_has_no_GT=True,first_generation_and_scoring_bytes_exact=True,first_visible_GT_frames=64,
        failed_CPU_attempts_preserved=failed,original_process_exit_facts=exits,
        new_case_reference_outputs_exist=False,new_case_actual_contract_compiled=False,GPU_execution_ready=False,
        physical_native_binary64_boundary_equivalence_certified=False,
        current_actual_quality='173/173_SINGLE_TUNED_CASE_UNCHANGED',original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        new_GPU_calls=0,new_parameter_points=0,new_output_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E523',native_caps=173,physical_rows=5985,separated_first_inputs=True,
        stopped_CPU_attempts_preserved=2,original_process_exit_facts=exits)))


if __name__=='__main__':main()
