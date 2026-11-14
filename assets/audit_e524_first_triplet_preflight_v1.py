"""Independent static full-forward custody and real CPU deadline/STOP admission."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e524_first_triplet_executor_v1 as p
from assets import triplet_runtime_e524_v1 as r
from assets.audit_e273_single_real_field_precision_v1 import not_live


def functions(text):return {n.name:n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef)}


class WithoutDetach(ast.NodeTransformer):
    def visit_Call(self,node):
        node=self.generic_visit(node)
        if isinstance(node.func,ast.Attribute) and node.func.attr=='detach' and not node.args and not node.keywords:return node.func.value
        return node


def main():
    p.c.framework_free();prep=p.read(p.NS+'/CPU_preparation_plan_v1.json');result=p.read(p.NS+'/CPU_preparation_result_v1.json')
    for b in prep['input_bindings']:p.verify(b)
    p.verify(result['prepared_plan_binding']);plan=p.read(result['prepared_plan_binding']['path'])
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.c.verify(row)
    text=(ROOT/p.TARGET).read_text('utf8');p.c.require(text==p.build(),'Complete generated GPU executor matches deterministic reviewed-source wiring')
    old=(ROOT/'assets/execute_e521_fixed_reserve_candidate_v1.py').read_text('utf8');oldfunc=functions(old);newfunc=functions(text)
    for name in ('source_probe','observer','create_module','exec_module','find_spec'):
        p.c.require(ast.dump(oldfunc[name])==ast.dump(newfunc[name]),'Original complete restoration/observer/bootstrap function unchanged: '+name)
    gpu=newfunc['gpu_worker'];calls=[n for n in ast.walk(gpu) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    rollouts=[n for n in calls if n.func.id=='run_stage0_rollout'];p.c.require(len(rollouts)==1,'Exactly one real full four-window rollout per fixed method')
    kwargs={k.arg:ast.unparse(k.value) for k in rollouts[0].keywords}
    p.c.require(kwargs['shape']=='(1, 34, 192)' and kwargs['branch']=="'cold_start'" and kwargs['mode']=="'normal'"
        and kwargs['seed']=="plan['case']['seed']" and kwargs['before_forward']=='budget', 'Original full RK4 entry/seed/budget unchanged')
    def deterministic_block(source):
        start=source.index('    torch.set_num_threads(1);');end=source.index('    rows={',start)
        return ast.dump(ast.parse(source[start:end].replace('\n    ','\n').lstrip()))
    p.c.require(deterministic_block(text)==deterministic_block(old),'Original full deterministic/TF32/random setup unchanged')
    original=ast.parse((ROOT/'models/transformer.py').read_text('utf8'))
    complete=ast.parse((ROOT/'assets/diagnostic_transformer_full_generated_condition_e300_v1.py').read_text('utf8'))
    p.c.require(ast.dump(WithoutDetach().visit(original))==ast.dump(WithoutDetach().visit(complete)),
        'Full source forward/math identical except no-argument detach; all actual inference is under no_grad')
    runtime=(ROOT/'assets/triplet_runtime_e524_v1.py').read_text('utf8')
    state=(ROOT/'assets/fixed_triplet_state_e524_v1.py').read_text('utf8')
    needed=["point_hash==plan['expected_point_state_hashes'][point]","set(bank)=={'audio','mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std'}",
        'GPU cannot open new scoring GT or old generated outputs',"if point=='fixed_E521':require_reference_handoff(plan)",
        'verified_archived_prediction_reused=False','fresh_case_forward=True']
    p.c.require(all(s in text for s in needed) and "material['bank']" not in text and "material['anchor_raw']" not in text
        and "ordinary_B1" not in text,'GT-free new-case inputs, fixed states and no archived output substitution')
    p.c.require('sha.hexdigest()==row[\'binding\'][\'sha256\']' in state
        and "receipt['candidate_parameter_named_digest']==plan['expected_E521_named_digest']" in state
        and 'Full consumed CFM map SHA and EOF' in state,'Full CFM and exact E521 parameter identity required before forward')
    p.c.require(r.ORDER==['B1_GPU','CFM_GPU','REF_CPU','E521_GPU','FINAL_CPU']
        and r.WORK==dict(B1_GPU=420,CFM_GPU=420,REF_CPU=60,E521_GPU=780,FINAL_CPU=120)
        and sum(r.WORK.values())+150<2100 and sum(r.WATCH.values())+150==2100
        and 'sum(WORK[x] for x in ORDER[i:])+150' in runtime
        and 'independent=independent_readback(plan)' in runtime,'Shared execution/reference/candidate/independent audit and reserve wiring')
    exits=[]
    for mode in ('STOP','DEADLINE'):
        ready=p.read(p.NS+'/'+mode+'_guard_ready_v1.json');test=p.read(p.NS+'/'+mode+'_guard_result_v1.json')
        out=p.read(p.NS+'/'+mode+'_owned_outcome_v1.json');p.verify(result[mode+'_outcome_binding'])
        p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup'])
            and test['status']=='PASS_REAL_CPU_PRODUCTION_GUARD' and test['owner_descriptor_unchanged'], 'Real CPU shared stop/deadline and native closure')
        if mode=='STOP':p.c.require(2090<ready['shared_remaining_seconds']<=2100 and test['condition']=='FIRST_TRIPLET_SHARED_STOP','Full2100 descriptor accepted in actual child, no old cap')
        else:p.c.require(0<ready['shared_remaining_seconds']<1 and test['condition']=='FIRST_TRIPLET_SHARED_OWNER_DEADLINE','Shared raw monotonic deadline triggered in real child')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    p.c.require(not r.OUT.exists() and not plan['remaining_seven_cases_authorized']
        and len(plan['expected_point_state_hashes'])==3 and plan['new_unique_parameter_definitions']==0,
        'No actual new case consumed; only same three fixed states and first input')
    audit=p.save('independent_first_triplet_preflight_v1.json',dict(status='PASS_CPU_FIRST_TRIPLET_FULL_SOURCE_AND_REAL_GUARD_PREFLIGHT',
        pipeline_ready_for_one_case=True,actual_first_triplet_runtime_exercised=False,
        original_full_RK4_forward_and_restoration_preserved=True,full_model_AST_equal_modulo_no_grad_detach=True,
        original2100_descriptor_real_child_accepted=True,real_cross_process_STOP_and_deadline_passed=True,
        shared_clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',remaining_work_reserve_not_watchdog_equality=True,
        full_CFM_SHA_required_at_consumption=True,all_three_full_parameter_hashes_required_before_forward=True,
        current_CFM_map_full_SHA_reverified=False,no_scoring_GT_or_old_output_generation_input=True,
        fresh_B1_CFM_references_and_contract_handoff_required=True,direct_native_and_physical_checks_both_required=True,
        binary64_boundary_equivalence_certified=False,historical_val_exposure_disclosed=True,
        original_CPU_exit_facts=exits,new_GPU_calls=0,new_model_calls=0,new_output_points=0,new_unique_parameter_definitions=0,optimizer_updates=0))
    inputs=prep['input_bindings']+[result['prepared_plan_binding'],audit,result['STOP_outcome_binding'],result['DEADLINE_outcome_binding'],
        p.c.snapshot(p.NS+'/worker_environment_contract_v1.json')['binding']]
    p.save('next_one_GPU_first_triplet_scope_v1.json',dict(status='READY_ONE_RESOURCE_GATED_FIRST_CROSS_CLIP_TRIPLET',
        input_bindings=inputs,prepared_plan_binding=result['prepared_plan_binding'],independent_preflight_binding=audit,
        scope='One fresh first Wayne/144123 triplet after current GPU/host gates. Same fixed B1, original CFM and E521 parameter definitions; new matched references, CPU contract handoff, candidate, full finite review and independent readback within the original shared2100 owner. No refit, derivative, training, promotion, sealed output, retry or remaining seven cases. Current CPU preparation does not call this actual entry; existing user time authorization retained.',
        existing_user_time_authorization_retained=True,remaining_seven_cases_authorized=False,automatic_retries=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E524_READY_ONE_FIRST_TRIPLET',original_CPU_exit_facts=exits,actual_case_consumed=False)))


if __name__=='__main__':main()
