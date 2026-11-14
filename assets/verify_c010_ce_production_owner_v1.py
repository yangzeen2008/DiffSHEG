"""New production schemas + actual owned processes + unchanged evaluator.

Only metadata dependency doubles enter worker/scorer bodies. No model, tensor,
bank, real labels, raw motion, optimizer or AD. Old suites are not executed.
"""
from pathlib import Path
from dataclasses import asdict
import argparse
import copy
import json
import os
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import load_contract,protocol_sha,TERMS
from utils.c010_original_endpoint_driver import C,E,require,tasks
from utils.c010_es_owned_process import (await_release,watchdog,bounded_json,file_binding,python_command,Identity,WindowsJob,ResourceGuard)
from utils.c010_ce_sealed_attempt import read_binding
from utils.c010_ce_production_stages import _worker_stage,_scorer_stage
from utils.c010_ce_production_owner import owned_stages,finalize,read_completion
from utils.c010_ce_live_outputs import LiveResourceGuard,live_output_sizes
from assets.c010_ce_production_owner_v1 import run as disabled_run
from assets.verify_c010_ce_production_stages_v1 import FixturePorts,FakeBackend,FakeInputs

SCENARIOS=('normal','world_regression','control_unoptimized','wrong_predecessor','coherent_rewrite',
           'late_detail_mutation','missing_head','post_publish_tamper')
SEED=ROOT/'logs/c010_ce_contract_checks_20261025/attempt1/synthetic_CE_evidence_v1.json'


def mutate(path,change):
    value=json.loads(path.read_text('utf8'));change(value)
    path.rename(path.with_name(path.name+'.before_injected_fault'));bounded_json(path,value)


class IntegrationPorts(FixturePorts):
    def backend(self,plan,executor,sources,inputs,**callbacks):
        original=callbacks['readout']
        def readout(t,values,receipt):
            if t.kind.startswith('endpoint_'):
                receipt=dict(receipt,distinct_full_draws=2,cold_start_each=True,
                             own_observed_histories_checked=True,labels_read_after_both_returns=True,
                             synthetic_attestation_not_observed_AD=True)
            original(t,values,receipt)
        callbacks=dict(callbacks,readout=readout)
        b=FakeBackend(self,plan,executor,sources,inputs,callbacks);perform=b.perform
        def connected(t,l):
            perform(t,l)
            # The original connection verifier did not need update readouts;
            # owner now binds all16 of them as well as the40 monitor readouts.
            if t.kind.endswith('_update'):
                if t.kind=='original_update':
                    values=dict(next(m['values'] for m in self.seed['runtime']['monitors'] if m['kind']=='original_monitor'))
                    receipt=dict(objective='unchanged_full_original_nine_terms',graphs=8)
                else:
                    values=dict(attraction=1.,repulsion=.2,full_ES=.8);receipt={}
                values['gradient_L2']=.1
                b.cb['readout'](t,values,receipt)
        b.perform=connected;self.backend_object=b;return b


def child(stage,path,sha):
    if stage=='watchdog':bounded_json(path.parent/'watchdog_receipt_v1.json',watchdog(path,sha));return
    tok=await_release(path,sha,stage);root=Path(tok['output_dir']);plan=load_contract()
    require(tok['origin']=='synthetic_fixture' and tok['comparison_namespace']=='c010_ce_production_v1','Only synthetic production-chain test')
    opts=read_binding(file_binding(root/'fixture_options_v1.json'),root)
    require(opts['scenario'] in SCENARIOS,'Known production integration scenario')
    seed=read_binding(opts['seed_binding'],root);require(seed['origin']=='synthetic_fixture','Synthetic numbers only')
    scenario=opts['scenario']
    if scenario=='world_regression':
        k=next(iter(seed['recipes'][E][0]['candidate']['world_hand_errors']));seed['recipes'][E][0]['candidate']['world_hand_errors'][k]=1.1
    if scenario=='control_unoptimized':
        for m in seed['runtime']['monitors']:
            if m['recipe']==C and m['step']==8 and m['kind']=='original_monitor':
                m['values']=dict.fromkeys(TERMS,100/9);m['values']['final_loss']=100.
    job=WindowsJob(tok['job_name'],open_existing=True);guard=LiveResourceGuard(tok,job);last=[float('-inf')]
    try:
        def check():
            require(time.monotonic()<tok['worker_deadline'] and not (root/'STOP').exists(),'Fixture original deadline / STOP')
            if time.monotonic()-last[0]>=.25:guard.sample('worker_deadline');last[0]=time.monotonic()
        ports=IntegrationPorts(seed,None)
        with patch('utils.c010_es_bound_inputs.BoundInputs',FakeInputs):
            if stage=='worker':_worker_stage(plan,tok,ports,check=check,cancelled=lambda:(root/'STOP').exists())
            else:_scorer_stage(plan,tok,ports,check=check)
        if stage=='worker' and scenario=='missing_head':
            worker=json.loads((root/'production_worker_v1.json').read_text('utf8'))
            p=Path(worker['snapshots'][0]['binding']['path']);p.rename(p.with_name(p.name+'.before_injected_fault'))
        if stage=='scorer':
            seal=root/'scorer_production_seal_v1.json'
            if scenario=='wrong_predecessor':mutate(seal,lambda x:x['inputs']['worker_seal'].update(sha256='0'*64))
            if scenario=='coherent_rewrite':
                mutate(root/'production_worker_v1.json',lambda x:x.update(unaccepted_rewrite=True))
                mutate(root/'worker_production_seal_v1.json',lambda x:x['outputs'].update(worker=file_binding(root/'production_worker_v1.json')))
                mutate(seal,lambda x:x['inputs'].update(worker=file_binding(root/'production_worker_v1.json'),
                    worker_seal=file_binding(root/'worker_production_seal_v1.json')))
            if scenario=='late_detail_mutation':
                t=next(t for t in tasks(plan) if t.kind=='endpoint_update')
                mutate(root/('task_'+str(t.index)+'_readout_v1.json'),lambda x:x['values'].update(gradient_L2=999.))
        require(not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules),'No numerical/model packages in test child')
        bounded_json(root/(stage+'_integration_observation_v1.json'),dict(origin='synthetic_fixture',
            child=asdict(Identity.observe(os.getpid())),actual_model_calls=0,actual_optimizer_updates=0,numerical_packages_imported=False))
    finally:job.close()


def main(out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=False);plan=load_contract();checks=[];attempts=[]
    prior=json.loads((ROOT/'logs/c010_ce_contract_20261025/final_handoff_v1.json').read_text('utf8'))
    seed_binding=next(b for b in prior['artifacts'] if Path(b['path']).resolve()==SEED.resolve());assert file_binding(SEED)==seed_binding
    seed=json.loads(SEED.read_text('utf8'));assert seed['origin']=='synthetic_fixture'
    code=[file_binding(ROOT/p) for p in ('utils/c010_ce_production_owner.py','assets/c010_ce_production_owner_v1.py',
        'assets/verify_c010_ce_production_owner_v1.py','assets/verify_c010_ce_production_stages_v1.py',
        'utils/c010_ce_live_outputs.py','assets/c010_ce_production_runtime_v2.py')]
    # Deterministic regression for the actual atomic-publication scan race.
    scan=out/'live_scan_checks';scan.mkdir();published=scan/'published.json';published.write_text('{}',encoding='utf8')
    temp=published.name+'.partial_'+'a'*16
    def fake_walk(name):return lambda *args,**kwargs:[(str(scan),[],[name])]
    assert live_output_sizes(scan,walk=fake_walk(temp))==(2,0)
    checks.append(dict(name='vanished_exact_atomic_JSON_temp_counts_regular_published_counterpart',passed=True))
    for name in ('lost.npz','lost.json.partial_NOTHEX','missing.json.partial_'+'b'*16):
        try:live_output_sizes(scan,walk=fake_walk(name))
        except (ValueError,OSError):pass
        else:raise AssertionError('Missing arbitrary path ignored: '+name)
        checks.append(dict(name='live_scan_rejects_'+name,passed=True))
    (scan/'directory.json').mkdir()
    try:live_output_sizes(scan,walk=fake_walk('directory.json.partial_'+'c'*16))
    except ValueError:pass
    else:raise AssertionError('Directory accepted as published JSON')
    checks.append(dict(name='live_scan_rejects_directory_counterpart',passed=True))
    from assets.c010_ce_production_runtime_v2 import worker as runtime_v2_worker
    try:runtime_v2_worker(out/'FORBIDDEN_TOKEN',None)
    except ValueError as exc:assert 'execution-disabled' in str(exc)
    else:raise AssertionError('Live-scanner runtime enabled')
    checks.append(dict(name='new_runtime_v2_preserves_gate_before_token_read',passed=True))
    try:disabled_run(out/'FORBIDDEN_REAL')
    except ValueError as exc:assert 'execution-disabled' in str(exc)
    else:raise AssertionError('Production owner enabled')
    assert not (out/'FORBIDDEN_REAL').exists();checks.append(dict(name='public_owner_blocks_before_output_or_processes',passed=True))
    try:owned_stages(out/'FORBIDDEN_ORIGIN',plan,'prospective_run',lambda *args:None)
    except ValueError:pass
    else:raise AssertionError('Direct owner enabled real origin')
    assert not (out/'FORBIDDEN_ORIGIN').exists();checks.append(dict(name='direct_owner_blocks_real_origin_before_mkdir',passed=True))
    for scenario in SCENARIOS:
        folder=out/scenario
        def command(stage,path,sha):
            if not (path.parent/'fixture_options_v1.json').exists():
                bounded_json(path.parent/'fixture_seed_v1.json',seed)
                bounded_json(path.parent/'fixture_options_v1.json',dict(scenario=scenario,seed_binding=file_binding(path.parent/'fixture_seed_v1.json')))
            return python_command(Path(__file__),['--stage',stage,'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
        error=None;c=d=None
        try:
            tok,life=owned_stages(folder,plan,'synthetic_fixture',command,fixture_seconds=(20.,25.,30.),fixture_code_bindings=code[2:])
            c,d=finalize(folder,plan,tok,life)
        except (ValueError,OSError) as exc:error=str(exc)
        life=json.loads((folder/'production_lifecycle_v1.json').read_text('utf8'))
        assert life['resources_closed'] and life['remaining_job_PIDs']==[],(scenario,life)
        for stage in ('worker','scorer'):
            rp=folder/(stage+'_owner_receipt_v1.json')
            if rp.exists():
                rec=json.loads(rp.read_text('utf8'));assert not Identity(**rec['child']).alive() and rec['kernel_job_remaining']==[]
        positive=scenario in ('normal','world_regression','control_unoptimized','post_publish_tamper')
        if positive:
            assert error is None,(scenario,error)
            expected=('BENEFIT_WITH_REMAINING_REGRESSIONS_NO_PROMOTION' if scenario=='world_regression' else
                      'ENDPOINT_QUALIFIED_CONTROL_MANIPULATION_INCONCLUSIVE' if scenario=='control_unoptimized' else
                      'FINITE_SUPERVISION_PACKAGE_SUPPORT_UNEQUAL_COMPUTE')
            assert c['status']=='SYNTHETIC_COMPLETE_ONLY' and d['status']=='SYNTHETIC_TEST_ONLY' and d['decision']==expected
            assert c['actual_model_calls']==c['actual_optimizer_updates']==0 and c['quality_of_real_motion_evaluated'] is False
            assert read_completion(folder,plan,'synthetic_fixture')==(c,d)
            if scenario=='world_regression':assert d['recipes'][E]['gate_decision']=='REGRESSION_STOP'
            if scenario=='post_publish_tamper':
                mutate(folder/'production_decision_v1.json',lambda x:x.update(status='DEVELOPMENT_SCREEN_PASS_ONLY'))
                try:read_completion(folder,plan,'synthetic_fixture')
                except ValueError as exc:assert 'content changed' in str(exc)
                else:raise AssertionError('Published mutation accepted')
        else:
            assert error and not (folder/'production_completion_v1.json').exists(),(scenario,error)
            assert not (folder/'production_decision_v1.json').exists()
            if scenario=='missing_head':assert not (folder/'scorer_release_v1.json').exists()
            if scenario=='coherent_rewrite':assert 'Owner-pinned' in error
            if scenario=='late_detail_mutation':assert 'content changed' in error
        checks.append(dict(name='production_bodies_owner_evaluator_'+scenario,passed=True,error=error,
                           decision=None if d is None else d['decision']))
        attempts.append(dict(scenario=scenario,lifecycle=file_binding(folder/'production_lifecycle_v1.json'),
            completion_published=c is not None,completion_currently_valid=c is not None and scenario!='post_publish_tamper'))
        print(json.dumps(dict(scenario=scenario,passed=True,error=error)),flush=True)
    for b in code+plan['source_bindings']:assert file_binding(b['path'])==b,b['path']
    assert not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules)
    counts=dict(worker=0,scorer=0,watchdog=0)
    for a in attempts:
        folder=Path(a['lifecycle']['path']).parent
        for k in counts:
            filename=k+'_owner_receipt_v1.json' if k!='watchdog' else 'watchdog_receipt_v1.json'
            counts[k]+=int((folder/filename).exists())
    report=dict(schema='c010_ce_production_owner_review_v1',status='PRODUCTION_SCHEMAS_OWNED_BODIES_EVALUATOR_BRIDGE_PASS_REAL_EXECUTION_DISABLED',
        passed=len(checks),checks=checks,scenarios=len(SCENARIOS),attempts=attempts,code_bindings=code,
        protocol_sha256=protocol_sha(plan),actual_process_stage_counts=counts,all_owned_jobs_empty=True,watchers_reaped=True,
        actual_model_calls=0,actual_autodiff_calls=0,actual_optimizer_updates=0,real_checkpoint_or_bank_reads=0,
        real_labels_or_raw_motion_arrays_read=0,physical_metric_math_executed=False,producer_authenticated=False,
        old_suites_rerun=False,execution_enabled=False,execution_ready=False,training_authorized=False,queued_actions=[])
    bounded_json(out/'offline_review_v1.json',report)
    print(json.dumps({k:report[k] for k in ('status','passed','scenarios','actual_process_stage_counts')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);p.add_argument('--stage',choices=('worker','scorer','watchdog'))
    p.add_argument('--token',type=Path);p.add_argument('--token-sha');a=p.parse_args()
    if a.stage:child(a.stage,a.token,a.token_sha)
    else:
        require(a.out is not None,'Exclusive output required');main(a.out)
