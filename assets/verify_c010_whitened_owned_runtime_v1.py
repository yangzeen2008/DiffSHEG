"""Model-free checks of the NEW owner/ledger/readback integration only.

Cached arrays exercise the CPU scorer. Harmless child stages exercise actual
Windows Job/handshake wiring. No Torch, E9, labels, original graphs or learning.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_whitened_zero_update_v1 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require,await_release,watchdog,python_command,Identity


def fixture_stage(mode,path,sha):
    if mode=='watchdog':
        token=R.read(path);require(token.get('fixture_only') is True,'Fixture watchdog only')
        bounded_json(Path(path).parent/'watchdog_receipt_v1.json',watchdog(path,sha));return
    token=await_release(path,sha,mode);root=Path(token['output_dir'])
    require(token.get('fixture_only') is True and token['fixture_case'] in ('success','scorer_failure','stop'),'Explicit model-free child')
    require('torch' not in sys.modules and 'numpy' not in sys.modules,'No framework/model in harmless child')
    if mode=='worker':
        bounded_json(root/'worker_result_v1.json',dict(schema='synthetic_owned_stage_fixture_v1',model_calls=0,updates=0,fixture_only=True))
        if token['fixture_case']=='stop':
            (root/'STOP').touch(exist_ok=False)
            # Owner/watchdog must end this exact Job member; no descendant work.
            while time.monotonic()<token['worker_deadline']:time.sleep(.05)
            raise RuntimeError('Fixture STOP was not enforced')
    else:
        require(R.read(root/'worker_result_v1.json')['fixture_only'],'Only synthetic fixture data')
        if token['fixture_case']=='scorer_failure':raise RuntimeError('Intentional new scorer fixture failure')
        bounded_json(root/'CPU_readback_v1.json',dict(status='SYNTHETIC_STAGE_FIXTURE_ONLY',model_calls=0,updates=0))


def checks():
    start=time.monotonic();p=R.load();R.sources_check(p)
    out=R.OUT/'model_free_checks_v1';out.mkdir(exist_ok=False)
    import numpy as np
    import psutil
    tests=[];peak=[0]
    def budget():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<180 and peak[0]<512<<20,'Model-free integration check budget')
    def passed(name,**values):budget();tests.append(dict(name=name,passed=True,**values))
    def reject(name,fn):
        try:fn()
        except (ValueError,RuntimeError,KeyError):return
        raise AssertionError('Missing rejection: '+name)
    reject('disabled_scope',lambda:R.admit(p,None))
    denied=out/'disabled_real_CLI_must_not_exist'
    command=python_command(R.__file__,['--run','--out',str(denied)],venv_root=ROOT/'.venv')
    done=subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=30,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    require(done.returncode!=0 and 'Runtime disabled before token/output/model' in done.stderr and not denied.exists(),'Actual real CLI rejects before output creation')
    passed('disabled_real_CLI_cannot_allocate_attempt_or_load_model')

    ledger=R.Ledger(p['cases'],budget)
    reject('early AD',ledger.before_AD)
    reject('out of order',lambda:ledger.begin(p['cases'][1]))
    for case in p['cases']:
        ledger.begin(case);reject('reference field',lambda:ledger.field('reference'))
        ledger.field('candidate');reject('extra candidate field',lambda:ledger.field('candidate'));ledger.finish()
    ledger.before_AD();ledger.after_AD();reject('duplicate AD',ledger.before_AD)
    require((ledger.fields,ledger.completed,ledger.AD_attempts,ledger.AD_completed)==(8,8,1,1),'Exact ledger caps')
    passed('new_eight_case_ledger_has_no_extra_fields_reference_or_VJP')

    old=R.read(p['baseline_worker_binding']['path']);h=R.read(p['factory_handoff_binding']['path'])
    with np.load(p['cached_arrays_binding']['path'],allow_pickle=False) as cache,np.load(h['geometry_binding']['path'],allow_pickle=False) as geometry:
        raw=R.expected_gradients(np,p,cache,geometry)
        norm=float(np.sqrt(sum(np.square(v).sum() for v in raw)));scale=min(1.,.5/(norm+1e-6))
        arrays={c['prefix']+'_hidden':cache[c['prefix']+'_hidden'].copy() for c in p['cases']}
        for i,v in enumerate(raw):arrays[f'raw_{i}']=v.astype(np.float32);arrays[f'clipped_{i}']=(v*scale).astype(np.float32)
        # Emulated transport receipts test numerical acceptance/rejection only.
        # They are never published as an actual GPU worker/readback/completion.
        w=dict(failure=None,fields=8,completed_fields=8,VJP_attempts=1,VJP_completed=1,updates=0,optimizer_instances=0,
            old_bridge_replayed=True,all_states_unchanged=True,actual_parent_checkpoint_verified=True,
            gradient_L2=norm,clip_scale=scale,cases=[])
        for case in p['cases']:
            values=old['source_results'][case['source_index']]['cases'][case['draw']]['terms']
            logs={k:values[k]['weighted_loss_value'] for k in p['original_terms']};logs['final_loss']=sum(logs.values())
            w['cases'].append(dict(case=case,logs=logs))
        result=R.score_arrays(np,p,w,arrays,cache,geometry,old)
        require(max(result['V_block_relative_L2_errors'])<1e-6,'Cached scorer transport fixture passes')
        passed('new_scorer_accepts_expected_FP32_transport_fixture',V_block_relative_L2_errors=result['V_block_relative_L2_errors'],
            actual_GPU_worker_verified=False)
        wrong=copy.deepcopy(w);wrong['cases'][0]['logs'][p['original_terms'][0]]+=1
        reject('wrong old term',lambda:R.score_arrays(np,p,wrong,arrays,cache,geometry,old))
        wrong=copy.deepcopy(arrays);wrong['raw_1']=-wrong['raw_1']
        reject('wrong AC gradient',lambda:R.score_arrays(np,p,w,wrong,cache,geometry,old))
        wrong=copy.deepcopy(arrays);wrong['clipped_0']*=1.01
        reject('wrong clipping',lambda:R.score_arrays(np,p,w,wrong,cache,geometry,old))
        wrong=copy.deepcopy(w);wrong['completed_fields']=7
        reject('partial worker',lambda:R.score_arrays(np,p,wrong,arrays,cache,geometry,old))
        passed('new_scorer_rejects_loss_AC_clip_and_incomplete_worker_corruption')

    fixture_limits=dict(R.LIMITS,owner_seconds=45,worker_seconds=30,watchdog_seconds=35,CPU_scoring_seconds=10,
        worker_RSS_bytes=512<<20,output_bytes=4<<20,log_bytes=1<<20)
    for kind in ('success','scorer_failure','stop'):
        plan=dict(fixture_only=True,fixture_case=kind,limits=fixture_limits)
        folder=out/('owned_'+kind)
        def command(mode,path,sha):
            return python_command(__file__,['--fixture-'+mode,'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
        if kind=='success':
            R.owned_pair(plan,folder,command,extra_token=dict(fixture_only=True,fixture_case=kind))
        else:
            reject('owned '+kind,lambda:R.owned_pair(plan,folder,command,extra_token=dict(fixture_only=True,fixture_case=kind)))
        life=R.read(folder/'lifecycle_v1.json')
        require(life['resources_closed'] and not life['remaining_job_PIDs'],'All exact owned fixture members reaped')
        require((life['failure'] is None)==(kind=='success') and not (folder/'completion_v1.json').exists(),'Lifecycle is not scientific completion')
        for mode in ('worker','scorer'):
            receipt=folder/(mode+'_owner_receipt_v1.json')
            if receipt.exists():
                child=R.read(receipt)['child'];require(child is not None and not Identity(**child).alive(),'Exact fixture child exited')
        passed('new_owner_'+kind+'_wiring_and_cleanup',resources_closed=True,actual_model_calls=0)
    R.sources_check(p);budget()
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers','datasets') for n in sys.modules),'No real framework/model/data imports')
    report=dict(status='NEW_OWNED_RUNTIME_MODEL_FREE_CHECKS_PASS',tests=tests,passed=len(tests),
        real_E9_fields=0,real_original_loss_AD=0,real_updates=0,optimizer_instances=0,real_label_payload_reads=0,
        synthetic_neural_fields=0,synthetic_AD_requests=0,harmless_owned_stage_scenarios=3,
        old_connector_or_executor_tests_rerun=False,real_GPU_runtime_validated=False,quality_evaluated=False,
        elapsed_seconds=time.monotonic()-start,sampled_owner_RSS_bytes=peak[0],
        disabled_protocol_binding=file_binding(R.DEFAULT),queued_actions=[])
    bounded_json(out/'model_free_result_v1.json',report)
    print(json.dumps({k:report[k] for k in ('status','passed','harmless_owned_stage_scenarios','elapsed_seconds','real_E9_fields','real_updates')}))


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true')
    for name in ('worker','scorer','watchdog'):g.add_argument('--fixture-'+name,action='store_true')
    q.add_argument('--token',type=Path);q.add_argument('--token-sha');a=q.parse_args()
    if a.check:checks()
    else:fixture_stage('worker' if a.fixture_worker else 'scorer' if a.fixture_scorer else 'watchdog',a.token,a.token_sha)
