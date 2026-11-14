"""New shared-family quota and issued owner deadlines, never neural work."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_full_owner_controls_v1 as M
from assets.c010_antithetic_learning_backend_v1 import Limits

spec=importlib.util.spec_from_file_location('synthetic_process_helpers',ROOT/'tests/regression/test_c010_antithetic_pair_flow_v1.py')
H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)  # Declarations only; no unittest.main.


def rejected(fn):
    try:fn()
    except RuntimeError:return
    raise AssertionError('Expected rejection')


def contract(root,stage):
    base=dict(family_root=str(root),nonce='CPU_FAKE_'+stage,owner_started=0.,limits=copy.deepcopy(M.FULL_LIMITS),
        formal_start_authorized=True,training_authorized=stage!='EVALUATE')
    if stage=='EVALUATE':
        base.update(schema='c010_full_pair_evaluation_scope_v1',evaluation_authorized=True,
            root=str(root/'evaluation'),worker_active_started=1000.,worker_active_deadline=5200.)
    else:
        base.update(schema='c010_full_pair_train_scope_v1',stage=stage,root=str(root/stage),
            stage_started=100.,deadline=2800.,generation_authorized=False,scoring_authorized=False)
    return base


def job(root,stage,clock,*,hang=False,base=100):
    c=contract(root,stage);expected=dict(stage=stage,nonce=c['nonce'],contract_sha256=M.digest(c))
    packet=dict(worker=dict(pid=base+1,create_time=float(base+1)),synthetic_only=True)
    j=H.Job(root,expected,packet,base=base,hang=hang);j.role_contract=c
    return j,H.Controls(j,clock),expected


def main():
    out=ROOT/'logs/c010_antithetic_full_owner_controls_CPU_20261107_v1'
    out.mkdir(exist_ok=False);checks=[]
    for name,raw in [('TRAIN_I/control.txt',b'I'),('TRAIN_AT/control.txt',b'AT'),('evaluation/control.txt',b'EVAL')]:
        path=out/name;path.parent.mkdir(exist_ok=True);path.write_bytes(raw)
    q=M.FamilyQuota(out);assert q.scan()==7 and q.receipt()['last']['files']==3
    checks.append('actual_metadata_scan_accounts_for_both_training_subtrees_and_separate_evaluation')

    rows=[dict(path=str(out/('snapshot_%02d.tar'%i)),bytes=3<<30) for i in range(10)]
    rows.append(dict(path=str(out/'next.tar.partial'),bytes=3<<30))
    failed=M.FamilyQuota(out);rejected(lambda:failed._check_rows(rows))
    assert failed.stopped and failed.receipt()['maximum_observed_named_bytes']==33<<30
    rejected(lambda:failed._check_rows([]))
    checks.append('10_checkpoints_plus_partial_at_33GiB_STOP_shared_32GiB_and_cannot_reset')

    per_file=M.FamilyQuota(out)
    rejected(lambda:per_file._check_rows([dict(path=str(out/'oversize.tar.partial'),bytes=(3<<30)+1)]))
    assert per_file.stopped
    checks.append('single_checkpoint_over_3GiB_STOP_even_when_family_below_32GiB')

    limits=Limits(**M.FULL_LIMITS);watch=M.FullOwnerSupervisor(q)
    for index,stage in enumerate(('TRAIN_I','TRAIN_AT','EVALUATE')):
        clock=H.Clock();clock.now=110. if stage!='EVALUATE' else 1010.
        j,controls,expected=job(out,stage,clock,base=100+index*10)
        result=watch.exercise_cpu_fixture(j,controls,expected=expected,limits=limits,
            owner_started=0.,clock=clock,sleep=clock.sleep)
        assert result['status']=='PASS_STAGE_HANDOFF_ONLY' and result['handoff']['synthetic_only']
        assert result['exits']['all_recorded_owned_identities_exited']
    assert q.samples>=4 and not q.stopped
    checks.append('same_shared_quota_instance_across_three_synthetic_stages_original_exit_handoff_retained')

    for stage,start,deadline in [('TRAIN_I',2790.,2800.),('EVALUATE',5190.,5200.)]:
        clock=H.Clock();clock.now=start;j,controls,expected=job(out,stage,clock,hang=True,base=200)
        result=watch.exercise_cpu_fixture(j,controls,expected=expected,limits=limits,
            owner_started=0.,clock=clock,sleep=clock.sleep)
        assert result['status']=='STOP' and result['failure'] and 'deadline' in result['failure']['message']
        assert deadline<=clock.now<deadline+3 and j.requested and result['exits']['all_recorded_owned_identities_exited']
    checks.append('late_monitor_cannot_restart_training_2700_or_evaluation_4200_budget')

    clock=H.Clock();clock.now=110.;j,controls,expected=job(out,'TRAIN_I',clock)
    j.role_contract['deadline']+=1
    result=watch.exercise_cpu_fixture(j,controls,expected=expected,limits=limits,
        owner_started=0.,clock=clock,sleep=clock.sleep)
    assert result['status']=='STOP' and j.requested and j.ticks==0
    checks.append('changed_issued_contract_denied_before_unregistered_tree_discovery')

    wrong=copy.copy(j);wrong.root=out/'TRAIN_I'
    rejected(lambda:watch.exercise_cpu_fixture(wrong,controls,expected=expected,limits=limits,
        owner_started=0.,clock=clock,sleep=clock.sleep))
    checks.append('per_worker_root_cannot_substitute_for_whole_family')

    source=out/'tiny_publication.txt.partial';target=out/'tiny_publication.txt'
    source.write_bytes(b'CPU publication metadata fixture only');os.link(source,target)
    publication=M.FamilyQuota(out)
    assert publication.scan()==7+2*source.stat().st_size
    wrong_link=out/'not_a_partial_publication_alias.txt';os.link(source,wrong_link)
    rejected(publication.scan);assert publication.stopped
    checks.append('legitimate_temporary_two_name_publication_counted_twice_and_extra_hardlink_STOP')
    assert len(checks)==8 and 'torch' not in sys.modules and 'numpy' not in sys.modules
    result=dict(status='PASS_NEW_OWNER_QUOTA_AND_ISSUED_DEADLINE_CPU_ONLY',new_control_groups=8,checks=checks,
        synthetic_byte_sizes_do_not_allocate_checkpoint_payloads=True,
        real_files_are_tiny_control_text_only=True,process_controls_and_identity_exits_are_synthetic=True,
        processes_launched=0,model_calls=0,VJPs=0,updates=0,generation=0,quality_scores=0,
        Torch_imported=False,NumPy_imported=False,GPU_queries=0,
        old_test_suites_executed=False,old_helper_classes_only=True,
        actual_owner_or_grant_or_claim_created=False,queue=[])
    with (out/'result_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(status=result['status'],new_control_groups=8,updates=0,real_processes=0)))


if __name__=='__main__':main()
