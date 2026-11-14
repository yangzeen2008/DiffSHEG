"""Bind original four archives and source leaves, then test actual owner guards."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e577_saved_output_audit_v1 as p
from assets.build_e577_saved_output_audit_executor_v1 import build
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE='assets/prepare_e577_saved_output_audit_v1.py'


def main():
    p.c.framework_free();scope_path='logs/e576_representation_audit_decision_20261020/next_one_CPU_saved_output_mechanism_audit_scope_v1.json';scope=p.read(scope_path)
    for b in scope['input_bindings']+scope['archive_bindings']:p.check(b)
    p.c.require(scope['maximum_attempts']==1 and scope['owner_seconds']==120 and scope['worker_RSS_bytes']==2<<30,'Original one bounded audit')
    p.c.require((ROOT/p.SOURCE).read_text('utf8')==build(),'Exact owned CPU lifecycle derivation')
    prior=p.read('logs/e525_first_cross_clip_triplet_20261020/execution_plan_v1.json')
    admission_path='logs/e526_saved_first_triplet_readback_20261020/independent_saved_triplet_readback_v1.json';admission=p.read(admission_path)
    p.c.require(scope['archive_bindings'][:3]==admission['all_raw_bindings'] and scope['archive_bindings'][3]==prior['scoring_only_inputs_binding']
        and admission['original_E525_stop_preserved'] and admission['passed_native173']==75,'Original admitted triplet, preserve terminal STOP and subsequent readback')
    original=[p.bind(admission_path),p.bind('logs/e525_first_cross_clip_triplet_20261020/REF_CPU/reference_handoff_v1.json')]
    handoff=p.read(original[1]['path']);p.check(handoff['contract_binding'])
    source_paths=[SOURCE,p.SOURCE,'assets/build_e577_saved_output_audit_executor_v1.py','assets/worker_e577_saved_output_audit_body_v1.py',
        'assets/execute_e575_wayne_obstruction_v1.py','assets/audit_e376_saved_anchor_fixed_point_v1.py',
        'assets/cross_clip_contract_e523_v1.py','assets/saved_output_proxy_e433_v1.py','assets/experimental_rollout_pair_quality_v1.py',
        'utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py']
    for path in source_paths:compile((ROOT/path).read_text('utf8'),path,'exec')
    protocol=prior['original_runtime_protocol_binding'];p.check(protocol)
    # Verify actual conversion leaf hashes and file identities before any scientific attempt.
    rows={r['binding']['path']:r for r in p.read(protocol['path'])['sources']}
    for path in ('utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py'):p.c.verify(rows[path])
    env=p.bind('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    (ROOT/p.PREP).mkdir(exist_ok=False);p.test_guard('STOP',p.read(env['path']));p.test_guard('DEADLINE',p.read(env['path']))
    exits=[]
    for mode,condition in (('STOP','CPU_PROOF_STOP'),('DEADLINE','CPU_PROOF_OWNER_DEADLINE')):
        out=p.read(p.PREP+'/'+mode+'_owned_outcome_v1.json');r=p.read(p.PREP+'/'+mode+'_guard_result_v1.json')
        p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']) and r['condition']==condition,'Actual original STOP/deadline and handle closure')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    inputs=[p.bind(scope_path)]+scope['input_bindings']+original+[protocol,handoff['contract_binding'],admission['details_binding'],env,prior['platform_binding']]+[p.bind(x) for x in source_paths]
    for b in inputs:p.check(b)
    save=lambda name,value:p.save(ROOT/p.PREP,name,value)
    ready=save('ready_one_CPU_archive_audit_plan_v1.json',dict(status='READY_ONE_E577_ARCHIVED_CPU_MECHANISM_AUDIT',input_bindings=inputs,
        archive_bindings=scope['archive_bindings'],methods=prior['case']['point_order'],case=prior['case'],
        environment_binding=env,platform_binding=prior['platform_binding'],physical_protocol_binding=protocol,
        reference_contract_binding=handoff['contract_binding'],E521_details_binding=admission['details_binding'],
        numeric_verification=dict(absolute=1e-10,relative=1e-11,purpose='Reduction identity only; not scientific threshold or network error bound'),
        owner_seconds=120,worker_seconds=90,worker_watchdog_seconds=100,worker_RSS_bytes=2<<30,
        archive_hashes_preflight_verified=True,all_original_native_reproduction_exact=True,new_GPU_calls=0,new_solver_calls=0,automatic_retries=0))
    reviewed=save('actual_CPU_preflight_v1.json',dict(status='PASS_E577_FOUR_ARCHIVE_HASHES_ORIGINAL_SOURCES_AND_ACTUAL_LIFECYCLE',
        original_archive_bytes=sum(x['bytes'] for x in scope['archive_bindings']),all_archive_hashes_verified=True,
        actual_guard_exit_facts=exits,guard_processes_closed=2,scientific_audit_calls=0,new_GPU_calls=0,plan_binding=ready))
    save('ready_one_CPU_archive_audit_scope_v1.json',dict(plan_binding=ready,input_bindings=[ready,reviewed]+inputs+scope['archive_bindings'],maximum_attempts=1))
    print(json.dumps(dict(status='PASS_E577_PREFLIGHT',archive_hashes=4,guards_closed=2,scientific_audit_calls=0)))


if __name__=='__main__':main()
