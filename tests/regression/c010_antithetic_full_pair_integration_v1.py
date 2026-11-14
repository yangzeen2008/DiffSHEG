"""Minimal new bridge integration: real stdlib actors, fake numerical ledgers.

Fixture grants have their own schema and cannot pass a real training lease.
No old scientific/CPU suites, models, arrays or quality producers are run.
"""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_full_pair_once_v1 as F
from assets import c010_antithetic_pair_supervision_v1 as S


def expected(c,stage):return dict(stage=stage,nonce=c['nonce'],contract_sha256=F.canonical_sha(c))


def fixture_grant(c,stage,worker):
    return dict(schema='c010_full_pair_transport_fixture_grant_v1',worker=worker,owner=c['owner'],
        training_authorized=False,evaluation_authorized=False,execution_enabled=False,**expected(c,stage))


def actor_cpu(wr):
    boot=F.read_packet(wr/'bootstrap.json');assert boot['contract']['schema']=='c010_full_pair_transport_fixture_v1'
    F.write_packet(wr/'cpu_hello.json',F.actual_identity()['current'])
    deadline=time.monotonic()+20
    while not Path(str(wr/'cpu_release.json')+'.ready').exists():
        assert time.monotonic()<deadline;time.sleep(.01)


def actor(wr):
    boot=F.read_packet(wr/'bootstrap.json');c=boot['contract'];stage=boot['stage']
    assert c['schema']=='c010_full_pair_transport_fixture_v1' and c['training_authorized'] is False
    me=F.actual_identity()['current'];ex=expected(c,stage)
    F.write_packet(wr/'registration.json',dict(me,**ex))
    while not Path(str(wr/'grant.json')+'.ready').exists():
        assert time.monotonic()<c['deadline'];time.sleep(.01)
    grant=F.read_packet(wr/'grant.json');assert grant['schema']=='c010_full_pair_transport_fixture_grant_v1'
    if boot.get('fail_after_registration'):raise SystemExit(7)
    F.await_monitor(wr,c,stage)
    if stage!='EVALUATE':
        arm=stage.removeprefix('TRAIN_');base=wr/'evidence/learning'/arm;base.mkdir(parents=True)
        files=[]
        for epoch in range(10,15):
            p=base/('e%03d.tar'%epoch);p.write_text('Synthetic control text only, no tensors',encoding='utf-8');files.append(F.binding(p))
        native=dict(counter_origin='REAL_BRANCH_HOOKS',completed_microbatches=1505,root_calls=3010,VJP_attempts=3010,
            VJPs_completed=3010,clip_calls=755,step_attempts=755,steps_completed=755,possible_partial_step=False,actual_research_updates=755)
        api=dict(optimizer_constructions=1,grad_attempts=3010,grad_completed=3010,clip_attempts=755,clip_completed=755,
            step_attempts=755,step_completed=755,save_attempts=5,save_completed=5,pairs_attempted=1505,pairs_completed=1505,
            checkpoints_attempted=5,epochs_completed=5,failed=False)
        result=dict(status='PASS_TRAINING_ARM_ONLY_NOT_QUALITY',worker=me,family=c['family_root'],native_counters=native,
            actual_updates_certified=755,possible_partial_step=False,
            raw_learning_result=dict(error=None,cleanup_error=None,clean_checkpoints=files),
            counts=dict(root_calls=3010,VJPs=3010,updates=755,Adam_step=2265),
            endpoint=dict(files[-1],epoch=14,additional_updates=755),all_numerical_fields_are_synthetic=True)
        p=wr/'evidence/telemetry';p.mkdir();(p/'000001.json').write_text(json.dumps(dict(ex,sequence=1,
            cuda_allocated_bytes=0,cuda_reserved_bytes=0)),encoding='utf-8')
        F.write_packet(wr/'completion.json',dict(ex,worker=me,error=None,result=result,observed_counters=native,
            API_counts=api,fixture_only=True));return
    import psutil
    ev=Path(c['family_root'])/'evaluation'
    child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--cpu',str(wr)],cwd=ROOT,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    known={};deadline=time.monotonic()+20
    try:
        while not Path(str(wr/'cpu_hello.json')+'.ready').exists():
            assert child.poll() is None and time.monotonic()<deadline;time.sleep(.01)
        hello=F.read_packet(wr/'cpu_hello.json');p=psutil.Process(hello['pid'])
        assert p.create_time()==hello['create_time'] and any(a.pid==child.pid for a in [p]+p.parents())
        for q in [p]+p.parents():
            if q.pid==me['pid']:break
            known[q.pid]=q.create_time()
        with (ev/'cpu_identities.jsonl').open('x',encoding='utf-8') as stream:
            for pid,created in known.items():
                stream.write(json.dumps(dict(pid=pid,create_time=created,worker_pid=me['pid'],nonce=c['nonce'],
                    contract_sha256=ex['contract_sha256'],role='physical_scorer'))+'\n')
        F.write_packet(wr/'cpu_release.json',dict(release=True));assert child.wait(timeout=20)==0
        exits=F.R._owned_exit_observation(known);assert exits['all_recorded_owned_identities_exited']
    finally:
        F.R.stop_known(known,time.monotonic()+5);child.wait(timeout=5)
    result=dict(status='COMPLETE_NUMERICAL_EVALUATION_NOT_QUALITY_PASS',worker=me,
        evaluation=dict(counts=dict(generation_root_calls=24000,risk_root_calls=768,generation_receipts=30,
            scoring_inputs=30,updates=0,VJPs=0)),all_numerical_fields_are_synthetic=True)
    # 31 is a deliberately fake completion-shape ledger. Only one stdlib CPU
    # role is launched here; no scorer or decision program is executed.
    terminal=dict(ex,worker=me,status=result['status'],result=result,rng_restored=True,runtime_flags_restored=True,
        CPU_roles_completed=31,CPU_exit_receipts=[dict(exits=exits)]*31,CPU_identities=known,fixture_only=True)
    (ev/'pair_completion.json').write_text(json.dumps(terminal),encoding='utf-8')
    now=time.monotonic()
    message=dict(kind='PROGRESS',nonce=c['nonce'],pid=me['pid'],seq=1,phase='FINAL_EVIDENCE_AUDIT',
        phase_deadline=now+30,child_deadline=None,observed_resources=dict(torch_allocator=dict(status='OBSERVED',
            peak_allocated_bytes=0,peak_reserved_bytes=0)),fixture_only=True)
    sys.stdout.buffer.write(F.R.PREFIX+json.dumps(message).encode()+b'\n');sys.stdout.buffer.flush()


class FixtureSupervisor:
    def __init__(self,quota):self.quota=quota
    def _watch_owned(self,job,controls,**kwargs):
        # The issued real-role admission is intentionally NOT activated. Its
        # guards were already tested. Exercise only the new actual transport,
        # telemetry normalization, completion checks and process exits.
        job.synthetic_only=True
        fn=F.E.clone(S.StageSupervisor._watch_body,owned_bytes=self.quota.scan)
        return fn(self,job,controls,**kwargs)


def bridge_checks(out,done):
    family=out.parent/(out.name+'_family');family.mkdir();quota=F.FamilyQuota(family)
    owner=F.actual_identity()['current'];started=time.monotonic();records=[]
    try:
        with patch.object(F,'__file__',str(Path(__file__).resolve())),patch.object(F,'grant_for',fixture_grant),\
             patch.object(F,'FullOwnerSupervisor',FixtureSupervisor):
            for stage in ('TRAIN_I','TRAIN_AT','EVALUATE'):
                if stage=='EVALUATE':(family/'evaluation').mkdir()
                c=dict(schema='c010_full_pair_transport_fixture_v1',owner=owner,nonce='CPU_FIXTURE_'+stage,
                    family_root=str(family),root=str(family/stage),training_authorized=False,
                    owner_started=started,deadline=started+120)
                observed=F.run_stage(family,stage,c,{},quota,F.Limits(**F.FULL_LIMITS),started)
                records.append(dict(stage=stage,observed=observed))
                with (out/('stage_'+stage+'.json')).open('x',encoding='utf-8') as f:json.dump(observed,f,indent=2)
                assert observed['status']=='PASS_STAGE_HANDOFF_ONLY',observed
                assert observed['exits']['all_recorded_owned_identities_exited']
            done('real_fresh_I_AT_eval_file_bootstrap_pipe_normalization_hash_readback_and_creation_matched_exits')
            assert records[-1]['observed']['exits']['recorded_identities']>=4
            done('real_CPU_descendant_registry_survives_fast_exit_and_is_in_owner_exit_verification')
            failure=out.parent/(out.name+'_failure_family');failure.mkdir()
            c=dict(schema='c010_full_pair_transport_fixture_v1',owner=owner,nonce='CPU_FAIL_ONCE',family_root=str(failure),
                root=str(failure/'TRAIN_I'),training_authorized=False,owner_started=started,deadline=started+120)
            failed=F.run_stage(failure,'TRAIN_I',c,dict(fail_after_registration=True),F.FamilyQuota(failure),
                F.Limits(**F.FULL_LIMITS),started)
            with (out/'failed_stage.json').open('x',encoding='utf-8') as f:json.dump(failed,f,indent=2)
            assert failed['status']=='STOP' and failed['worker_terminal'] is None
            assert F.training_activity([dict(stage='TRAIN_I',supervisor=failed)])['actual_updates_certified'] is None
            done('actual_failed_child_exits_without_retry_and_missing_native_completion_never_certifies_zero')
        return records
    except BaseException:
        with (out/'STOP_transport_v1.json').open('x',encoding='utf-8') as f:json.dump(dict(error=traceback.format_exc()),f,indent=2)
        raise


def main():
    out=ROOT/'logs/c010_antithetic_full_pair_integration_CPU_20261107_v1';out.mkdir(exist_ok=False)
    checks=[]
    def done(name):
        checks.append(name)
        with (out/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(completed=name))+'\n')
    def rejected(fn):
        try:fn()
        except RuntimeError:return
        raise AssertionError('Expected rejection')
    rejected(lambda:F.validate_start(dict(schema='c010_full_pair_explicit_start_v1',formal_start_authorized=False),{}))
    assert not F.OUTPUT.exists();done('default_formal_start_refused_before_claim_or_payload_IO')
    fake=F.PairTrainingServices();fake.root=out/'path_fixture';(fake.root/'evidence').mkdir(parents=True)
    fake.lease=types.SimpleNamespace(check=lambda _:None,contract=dict(stage='TRAIN_I'))
    path=fake.exclusive_learning_root('I');assert not path.exists()
    sink=F.OwnedOutput(path,types.SimpleNamespace());assert path.is_dir()
    done('exclusive_learning_root_left_absent_for_original_OwnedOutput_creation')
    b=types.SimpleNamespace(state={'rng':1},nested_hash=F.canonical_sha)
    b._rng=lambda:copy.deepcopy(b.state);b._restore_rng=lambda state:setattr(b,'state',copy.deepcopy(state))
    F.restoration_observer(b);original=b._rng();b.state={'rng':2};b._restore_rng(original)
    assert b.owner_restoration_checks==1 and b.nested_hash(b._rng())==b.owner_first_rng_hash
    done('restoration_observer_checks_actual_callback_target_without_drawing_noise')
    for n,want in [(None,None),(dict(counter_origin='REAL_BRANCH_HOOKS',steps_completed=4,possible_partial_step=True),None),
        (dict(counter_origin='REAL_BRANCH_HOOKS',steps_completed=5,possible_partial_step=False),5)]:
        r=F.training_activity([dict(stage='TRAIN_I',supervisor=dict(worker_terminal=dict(observed_counters=n)))])
        assert r['actual_updates_certified']==want and r['observed_native_counters']==[n]
    done('missing_or_partial_native_counts_stay_null_with_completed_prefix_preserved')
    try:
        records=bridge_checks(out,done)
        assert 'torch' not in sys.modules and 'numpy' not in sys.modules
        result=dict(status='PASS_NEW_FULL_BRIDGE_MINIMAL_INTEGRATION_NO_MODEL',checks=checks,
            real_stage_workers=4,real_CPU_role_workers=1,actual_process_identities_from_exit_receipts=True,
            all_numerical_footprints_and_31_role_ledger_are_fake=True,
            actual_training_roles_granted=False,fixture_grants_have_separate_schema=True,
            models_imported=False,Torch_imported=False,NumPy_imported=False,GPU_queries=0,
            model_calls=0,VJPs=0,updates=0,generation=0,quality_scores=0,
            old_suites_or_model_smoke_rerun=False,formal_full_root_created=False,queue=[])
        with (out/'result_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
        print(json.dumps(dict(status=result['status'],new_checks=len(checks),model_calls=0,updates=0)))
    except BaseException:
        with (out/'STOP_v1.json').open('x',encoding='utf-8') as f:json.dump(dict(error=traceback.format_exc(),completed_checks=checks,
            actual_model_calls=0,actual_updates=0),f,indent=2)
        raise


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--child':actor(Path(sys.argv[2]))
    elif len(sys.argv)==3 and sys.argv[1]=='--cpu':actor_cpu(Path(sys.argv[2]))
    else:main()
