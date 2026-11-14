"""Only new evaluation handoffs, using fake identities/resources/transports.

No model, numerical arrays, metrics, processes or real IO audit installation.
"""
import copy
import io
import json
import os
from pathlib import Path
import runpy
import sys
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_full_evaluation_scope_v1 as M
from assets import c010_antithetic_full_evaluation_cpu_entry_v1 as E
from assets.c010_owned_dependency_io_v1 import OwnedDependencyIO


def rejected(fn):
    try:fn()
    except (RuntimeError,PermissionError):return
    raise AssertionError('Expected rejection')


def fixture(out):
    bind=lambda name:dict(path=str(out/name),bytes=1,sha256='a'*64)
    endpoints={'E9':bind('parent.tar')}
    for arm in ('I','AT'):
        endpoints[arm]=dict(bind('stages/'+arm+'/e014.tar'),source_arm=arm,family='CPU_FAKE_FAMILY',
            epoch=14,additional_updates=755,model_sha256='b'*64)
    labels=bind('reference/labels.npz')
    template=dict(archived_source_names=[],read_only_files=[dict(labels,readers=list(M.ROLES)),
        dict(bind('old_endpoint.tar'),readers=['worker'])],read_only_trees=['UNUSED_OLD_TREE'],
        generation_gated_files=[labels['path']])
    definition=dict(backend_spec_template=dict(parent=endpoints['E9'],loss_labels=labels),
        io_manifest_template=template,current_code_bindings=[],helper_bindings={},risk_source=bind('risk.py'))
    p=M.protocol_from_definition(definition,family='CPU_FAKE_FAMILY',family_root=out,endpoints=endpoints,
        saved_endpoints_binding=bind('current_endpoints.json'),training_closure_binding=bind('current_closure.json'),
        owner_started=0.,worker_active_started=1000.,nonce='CPU_FAKE_NONCE',formal_start_authorized=True)
    permit=dict(schema='c010_full_pair_evaluation_permit_v1',protocol_sha256=M.digest(p),
        single_attempt=True,family=p['family'])
    manifest=M.current_manifest(p,202)
    owner=dict(pid=101,create_time=1.);worker=dict(pid=202,create_time=2.)
    grant=dict(schema='c010_full_pair_evaluation_grant_v1',root=p['root'],role='worker',protocol=p,
        permit=permit,owner=owner,backend_spec=p['backend_spec'],io_manifest=manifest,
        worker_active_started=1000.,worker_active_deadline=5200.,worker_cleanup_deadline=5500.,
        entry_source=bind('entry.py'),attestation=dict(owner_pid=101,owner_create_time=1.,subject_pid=202,
            subject_create_time=2.,role='worker',nonce=p['nonce'],protocol_sha256=M.digest(p),registration='creator'))
    identity=lambda:dict(current=worker,ancestors=[owner])
    return definition,p,grant,identity


def main():
    out=ROOT/'logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1'
    out.mkdir(exist_ok=False);(out/'evaluation').mkdir()
    checks=[];definition,p,g,identity=fixture(out);clock=[1000.]
    M.closed_gate(p,g['permit'])
    for field,value in [('formal_start_authorized',False),('training_authorized',True),('worker_active_deadline',5380.)]:
        bad=copy.deepcopy(p);bad[field]=value
        rejected(lambda bad=bad:M.closed_gate(bad,dict(g['permit'],protocol_sha256=M.digest(bad))))
    manifest=g['io_manifest'];assert manifest['read_only_trees']==[]
    assert not any(Path(row['path']).name=='old_endpoint.tar' for row in manifest['read_only_files'])
    assert all(any(row['path']==endpoint['path'] and row['readers']==['worker'] for row in manifest['read_only_files'])
        for endpoint in p['current_endpoints'].values())
    checks.append('current_formal_schema_4200_deadline_isolated_manifest_and_only_new_readonly_endpoints')

    policy=M.EvaluationIO(g['root'],manifest,role='worker')
    rejected(lambda:policy._readonly_read(Path(p['backend_spec']['loss_labels']['path'])))
    rejected(lambda:policy._rule(Path(g['root'])/'A_nine/model/e014.tar'))
    rejected(lambda:policy._authorize_open(Path(p['current_endpoints']['I']['path']),'wb',os.O_WRONLY))
    assert policy.root==out/'evaluation'
    checks.append('isolated_evaluation_can_use_generation_rules_but_cannot_write_training_or_open_labels_early')

    class Process:
        def __init__(self,pid=None):self.pid=202 if pid is None else pid
        def create_time(self):return 1. if self.pid==101 else 2.
        def is_running(self):return True
        def parents(self):return [Process(101)]
    psutil=types.SimpleNamespace(Process=Process,virtual_memory=lambda:types.SimpleNamespace(available=8<<30))
    stdout=types.SimpleNamespace(buffer=io.BytesIO())
    with patch.dict(os.environ,C010_TRAINING_NONCE=p['nonce']),patch.dict(sys.modules,psutil=psutil),patch.object(sys,'stdout',stdout):
        installed=[];policy.inventory=lambda **kw:None
        def dependency_install(self):installed.append(str(self.root));self.installed=True
        with patch.object(OwnedDependencyIO,'install',dependency_install):policy.install(g['attestation'])
        assert installed==[g['root']] and policy.installed
        checks.append('subtree_install_preserves_original_identity_checks_and_calls_original_dependency_super_without_audit')

        receipts=[]
        for case in M.C.cases():
            for track in M.C.TRACKS:
                receipts.append(dict(case_id=case['id'],track=track,status='GENERATION_COMPLETE',frames=60,
                    label_payload_reads=0,conditions_sha256='c'*64,noise_sha256='d'*64))
        calls=[]
        def old_file_check(self,rows):calls.append(len(rows));self.generation_unlocked=True
        with patch.object(M.R.RuntimeIO,'unlock_generation_inputs',old_file_check):
            rejected(lambda:policy.unlock_generation_inputs(receipts[:-1]));assert calls==[]
            policy.unlock_generation_inputs(receipts);assert calls==[30]
            rejected(lambda:policy.unlock_generation_inputs(receipts))
        context=M.EvaluationContext(g,identity=identity,clock=lambda:clock[0]);context.io=policy
        services=M.EvaluationServices();services.context=context
        services.require_generation_unlock(policy.current_unlock)
        rejected(lambda:services.require_generation_unlock(dict(policy.current_unlock,family='OTHER_FAMILY')))
        checks.append('current_family_all30_mapping_before_reused_capture_SHA_check_and_exact_single_unlock')

        samples=[]
        def observe(self,*args,**kw):
            samples.append(clock[0]);self.observed_resources['torch_allocator'].update(
                status='OBSERVED',peak_allocated_bytes=1,peak_reserved_bytes=1,last_observed_monotonic=clock[0])
        context.observe_resources=types.MethodType(observe,context)
        for now,phase in [(1179.,'GENERATE_ALL30'),(3578.,'FIXED_RISK_E9_A_B'),
            (4177.,'PREPARE_CPU_SCORE_INPUTS'),(4296.,'CPU_SCORE_ONLY'),(5195.,'FINAL_EVIDENCE_AUDIT')]:
            clock[0]=now;context.enter_phase(phase)
        assert context.phase_deadline==5200.
        clock[0]=5196.;context.enter_phase('FINAL_EVIDENCE_AUDIT');assert context.phase_deadline==5200.
        clock[0]=5200.;rejected(lambda:context.check())
        checks.append('4380_subphase_sum_clamps_to_4200_issued_deadline_without_reentry_extension')

        clock[0]=2000.;context=M.EvaluationContext(g,identity=identity,clock=lambda:clock[0])
        context.io=types.SimpleNamespace(generation_unlocked=True,inventory=lambda **kw:None)
        context.phase='CPU_SCORE_ONLY';context.phase_deadline=2900.
        context.observe_resources=types.MethodType(observe,context)
        context.backend=types.SimpleNamespace(torch=object(),device=object(),_counts=lambda:dict(model_calls=24768,
            training_model_calls=0,generation_model_calls=24000,update_attempts=0,completed_updates=0))
        jobs=[dict(case_id=case['id'],track=track,bundle=dict(path=str(context.root/'scoring_inputs'/(case['id']+'_'+track+'.npz'))),
            metadata=dict(path=str(context.root/'scoring_inputs'/(case['id']+'_'+track+'.json'))))
            for case in M.C.cases() for track in M.C.TRACKS]
        before=len(samples)
        def fake_transport(parent,role,*,job=None):
            for _ in range(3):clock[0]+=.1;parent.check(force=True)
        with patch.object(M,'transport',fake_transport),patch.object(M.R,'checked',lambda x:Path(x['path'])):
            rejected(lambda:context.spawn_role('decision_consumer'))
            for job in jobs:context.spawn_role('physical_scorer',job=job)
            rejected(lambda:context.spawn_role('physical_scorer',job=jobs[0]))
            context.spawn_role('decision_consumer')
        assert len(context.role_completed)==31 and len(samples)-before>=31*3
        frames=[json.loads(line[len(M.R.PREFIX):]) for line in stdout.buffer.getvalue().splitlines()]
        assert frames[-1]['observed_resources']['torch_allocator']['last_observed_monotonic']==clock[0]
        checks.append('only_30_unique_current_score_jobs_then_one_consumer_and_main_telemetry_refreshes_during_fake_waits')

        clock[0]=2000.;failed=M.EvaluationContext(g,identity=identity,clock=lambda:clock[0])
        failed.io=context.io;failed.phase='CPU_SCORE_ONLY';failed.phase_deadline=2900.
        failed.observe_resources=types.MethodType(observe,failed)
        def stop(*args,**kwargs):raise RuntimeError('CPU synthetic child transport failure')
        with patch.object(M,'transport',stop),patch.object(M.R,'checked',lambda x:Path(x['path'])):
            rejected(lambda:failed.spawn_role('physical_scorer',job=jobs[0]))
            rejected(lambda:failed.spawn_role('physical_scorer',job=jobs[1]))
        assert failed.role_failed and len(failed.role_attempts)==1 and not failed.role_completed
        checks.append('failed_CPU_role_attempt_consumed_no_retry_or_next_role')

        runs=[];installs=[]
        class ChildContext:
            def __init__(self,grant):self.role=grant['role'];self.root=Path(g['root'])
            def install_io(self):installs.append(self.role)
        with patch.object(E,'EvaluationContext',ChildContext),patch.object(M.R,'current_identity',lambda:dict(pid=202,create_time=2.)),\
             patch.object(M.R,'checked',lambda x:Path(x['path'])),patch.object(runpy,'run_path',lambda *a,**kw:runs.append((a,sys.argv[:]))),\
             patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''),patch.object(sys,'argv',['entry.py','--child']):
            for role in ('worker','physical_scorer','decision_consumer'):
                packet=dict(role=role,job=jobs[0],assigned_metric=jobs[0]['case_id']+'_'+jobs[0]['track'],
                    backend_spec=dict(metric_producer=dict(path='producer.py'),quality_consumer=dict(path='consumer.py')))
                with patch.object(sys,'argv',['entry.py','--child']),patch.object(sys,'stdin',types.SimpleNamespace(buffer=io.BytesIO(json.dumps(packet).encode()+b'\n'))):
                    if role=='worker':rejected(E.child_main)
                    else:E.child_main()
        assert installs==['physical_scorer','decision_consumer'] and len(runs)==2
        checks.append('CPU_entry_only_binds_producer_and_JSON_consumer_after_IO_install_never_worker')
    assert len(checks)==8 and 'torch' not in sys.modules and 'numpy' not in sys.modules
    result=dict(status='PASS_NEW_EVALUATION_HANDOFFS_CPU_ONLY',new_control_groups=8,checks=checks,
        old_math_or_scope_suites_rerun=False,resource_and_identity_observations_are_synthetic=True,
        original_capture_file_SHA_verification_stubbed_not_retested=True,real_audit_installed=False,
        processes_launched=0,real_model_calls=0,real_VJPs=0,real_updates=0,generation=0,quality_scores=0,
        Torch_imported=False,NumPy_imported=False,GPU_queries=0,formal_activation_created=False,queue=[])
    with (out/'result_v1.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
