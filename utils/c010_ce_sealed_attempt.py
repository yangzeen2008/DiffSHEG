"""C/E owned, sealed METADATA lifecycle. Real model execution stays disabled.

Reuses generic Windows Job/handshake primitives, never A/B seals or runtime
decisions. Hashes identify bytes and predecessor versions, not an authenticated
scientific producer. Fixture counters and invariant claims remain simulated.
"""
import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path

from utils.c010_ce_contract import load_contract,protocol_sha
from utils.c010_original_endpoint_driver import RECIPES,require
from utils.c010_ce_evaluation import evaluate,SCHEMA,DEFINITION
from utils.c010_arm_screen_gate import _parse_json,integer
from utils.c010_es_owned_process import (Identity,WindowsJob,ResourceGuard,bounded_json,
    file_binding,make_token,supervise_stage,output_sizes)

ORIGIN='synthetic_fixture'
PROOF_FIELDS=('original_nine_terms_unchanged','original_control_GT_bridge',
    'candidate_full_history_gradient','reference_independent',
    'parent_parameters_and_buffers_unchanged','input_payload_bindings_verified',
    'shared_zero_bank_identity_verified','head_only_updates','no_carried_parent_moments','no_dummy_padding_calls')


def fixture_only(plan,origin):
    require(origin==ORIGIN,'C/E model-free assembly accepts only explicit synthetic fixtures')
    require(plan==load_contract(),'Exact unchanged saved C/E protocol required')
    require(plan['execution_enabled'] is plan['execution_ready'] is plan['training_authorized'] is False,
            'Disabled saved preparation required')


def read_binding(binding,root):
    path=Path(binding['path']).resolve(strict=True);root=Path(root).resolve(strict=True)
    require(root in path.parents,'C/E binding escaped owned attempt')
    require(type(binding['bytes']) is int and 0<=binding['bytes']<=32<<20,'Bounded JSON role required')
    with path.open('rb') as f:raw=f.read(binding['bytes']+1)
    require(len(raw)==binding['bytes'] and hashlib.sha256(raw).hexdigest()==binding['sha256'],
            'C/E bound content changed: '+path.name)
    return _parse_json(raw)


def identity(packet,plan,token):
    require(packet['origin']==ORIGIN and packet['protocol_sha256']==protocol_sha(plan)
            and packet['attempt_nonce']==token['nonce'],'C/E origin/protocol/attempt mismatch')


def seal_stage(root,plan,token,stage,outputs,*,complete,inputs=None,error=None):
    fixture_only(plan,ORIGIN);root=Path(root).resolve(strict=True)
    require(stage in ('worker','scorer') and type(complete) is bool,'Exact C/E stage/completion required')
    bindings={}
    for name,path in outputs.items():
        path=Path(path).resolve(strict=True);require(root in path.parents,'Output escaped C/E attempt')
        bindings[name]=file_binding(path)
    packet=dict(schema='c010_ce_stage_seal_v1',origin=ORIGIN,protocol_sha256=protocol_sha(plan),
        attempt_nonce=token['nonce'],stage=stage,status='COMPLETE' if complete else 'STOP',
        counters_kind='simulated',real_model_calls=0,real_optimizer_updates=0,
        outputs=bindings,inputs=inputs or {},error=error)
    bounded_json(root/(stage+'_seal_v1.json'),packet)
    return packet


def read_stage(root,plan,token,stage,*,expected_binding=None):
    root=Path(root).resolve(strict=True)
    binding=file_binding(root/(stage+'_seal_v1.json'))
    require(expected_binding is None or binding==expected_binding,'Owner-pinned C/E stage seal changed')
    packet=read_binding(binding,root);identity(packet,plan,token)
    require(packet['schema']=='c010_ce_stage_seal_v1' and packet['stage']==stage,'Independent C/E stage schema required')
    require(packet['status']=='COMPLETE' and packet['error'] is None,'Incomplete C/E stage')
    require(packet['counters_kind']=='simulated','Fixture counter role required')
    integer(packet['real_model_calls'],0,'fixture actual field calls');integer(packet['real_optimizer_updates'],0,'fixture actual updates')
    required={'worker_result','capture_index'} if stage=='worker' else {'metrics'}
    require(set(packet['outputs'])==required,'Exact C/E stage output roles required')
    require(set(packet['inputs'])==(set() if stage=='worker' else {'worker_seal','worker_result','capture_index'}),
            'Exact C/E predecessor roles required')
    for b in list(packet['outputs'].values())+list(packet['inputs'].values()):read_binding(b,root)
    return packet


def validate_worker(root,plan,token,*,expected_binding=None):
    packet=read_stage(root,plan,token,'worker',expected_binding=expected_binding)
    worker=read_binding(packet['outputs']['worker_result'],root);identity(worker,plan,token)
    require(worker['schema']=='c010_ce_fixture_worker_v1' and worker['status']=='SYNTHETIC_WORKER_COMPLETE'
            and worker['failure'] is None and worker['label_content_reads']==0,'Complete C/E metadata worker required')
    integer(worker['capture_cases'],32,'fixture capture count')
    for k in PROOF_FIELDS:require(worker['simulated_proof'][k] is True,'Explicit simulated invariant: '+k)
    index=read_binding(packet['outputs']['capture_index'],root);identity(index,plan,token)
    require(index['schema']=='c010_ce_fixture_capture_index_v1' and type(index['cases']) is list
            and len(index['cases'])==32,'Complete C/E synthetic capture index required')
    expected={(recipe,row['clip'],seed) for recipe in RECIPES for row in plan['data']['development'] for seed in row['noise_seeds']}
    seen=set()
    for case in index['cases']:
        i=case['identity'];require(set(i)=={'clip','seed','source_speaker_id','window_indices'},'Exact synthetic source identity')
        require(type(i['seed']) is int and type(i['source_speaker_id']) is int
                and all(type(n) is int for n in i['window_indices']),'Integer source fields')
        key=case['recipe'],i['clip'],i['seed'];require(key in expected and key not in seen,'Unknown/duplicate C/E capture')
        seen.add(key);integer(case['endpoint_update'],8,'fixed C/E endpoint')
        source=next(row for row in plan['data']['development'] if row['clip']==i['clip'])
        require(all(i[k]==source[k] for k in ('clip','source_speaker_id','window_indices')),'C/E capture source mismatch')
        require(case['origin']==ORIGIN and case.get('arrays_binding') is None,'Synthetic index cannot claim raw motion arrays')
    return packet,worker,index


def owned_lifecycle(root,plan,origin,command,*,after_stage,limits=None):
    """Real harmless OS ownership; synthetic numerical/scientific receipts only."""
    fixture_only(plan,origin)  # before mkdir, processes, payload or model access
    chosen=copy.deepcopy(plan['limits'] if limits is None else limits)
    require(set(chosen)==set(plan['limits']),'No missing/new fixture limit fields')
    for key in ('owner_seconds','worker_seconds','watchdog_seconds','CPU_scoring_seconds'):
        require(type(chosen[key]) in (int,float) and 0<chosen[key]<=plan['limits'][key],'Only shorter fixture time limits')
    require(chosen['worker_seconds']<chosen['watchdog_seconds']<chosen['owner_seconds'],'Ordered fixture deadlines')
    for key in set(chosen)-{'owner_seconds','worker_seconds','watchdog_seconds','CPU_scoring_seconds'}:
        require(chosen[key]==plan['limits'][key],'No fixture resource/budget relaxation')
    root=Path(root).resolve();root.mkdir(exist_ok=False)
    token=make_token(root,dict(protocol_sha256=protocol_sha(plan),limits=chosen))
    token.update(comparison_namespace='c010_ce_model_free_v1',origin=ORIGIN)
    token_path=root/'owner_token_v1.json';bounded_json(token_path,token);sha=file_binding(token_path)['sha256']
    job=WindowsJob(token['job_name']);guard=ResourceGuard(token,job)
    watcher=None;failure=None;bindings={};seals={};scorer_started=None;scorer_completed=None;worker_completed=None
    stage_now=None
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:
            watcher=subprocess.Popen(command('watchdog',token_path,sha),cwd=Path(__file__).resolve().parents[1],
                shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            prior_sample=guard.sample
            def sample(kind='worker_deadline'):
                require(watcher.poll() is None,'C/E watchdog exited before owned stages')
                require(time.monotonic()<token['worker_deadline'],'C/E absolute worker deadline includes CPU stage')
                if stage_now=='scorer':
                    require(time.monotonic()<scorer_started+chosen['CPU_scoring_seconds'],'C/E CPU scoring deadline')
                return prior_sample(kind)
            guard.sample=sample
            for stage in ('worker','scorer'):
                stage_now=stage
                if stage=='scorer':scorer_started=time.monotonic()
                supervise_stage(command(stage,token_path,sha),stage,token,token_path,job,
                                cwd=Path(__file__).resolve().parents[1],guard=guard)
                if stage=='worker':worker_completed=time.monotonic()
                else:scorer_completed=time.monotonic()
                bindings[stage]=file_binding(root/(stage+'_owner_receipt_v1.json'))
                after_stage(stage,root,token)
                seals[stage]=file_binding(root/(stage+'_seal_v1.json'))
                # The scorer must consume the owner-pinned worker version.
                if stage=='scorer':
                    read_stage(root,plan,token,'worker',expected_binding=seals['worker'])
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        if job.members():job.terminate()
        until=time.monotonic()+10
        while job.members() and time.monotonic()<until:time.sleep(.05)
        remaining=sorted(job.members())
        (root/'OWNER_FINISHED').touch(exist_ok=False)
        if watcher is not None:
            try:watcher.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watcher.kill();watcher.wait(timeout=5)
                failure=failure or dict(type='WatchdogCleanup',message='C/E forced watchdog cleanup')
        job.close()
        life=dict(schema='c010_ce_owned_lifecycle_v1',origin=ORIGIN,protocol_sha256=protocol_sha(plan),attempt_nonce=token['nonce'],
            failure=failure,remaining_job_PIDs=remaining,resources_closed=not remaining and watcher is not None and watcher.poll()==0,
            peak_tree_RSS_bytes=guard.peak_RSS,completed_elapsed=time.monotonic()-token['start'],
            worker_completed_elapsed=None if worker_completed is None else worker_completed-token['start'],
            CPU_scoring_seconds=None if scorer_completed is None else scorer_completed-scorer_started,
            stage_receipts=bindings,owner_pinned_seals=seals,real_model_calls=0,real_optimizer_updates=0,queued_actions=[])
        bounded_json(root/'owner_lifecycle_v1.json',life)
    require(failure is None and life['resources_closed'],'C/E owned lifecycle incomplete')
    return token,life


def validate_lifecycle(root,plan,token,life):
    identity(life,plan,token)
    require(life['schema']=='c010_ce_owned_lifecycle_v1' and life['failure'] is None and life['resources_closed'] is True
            and life['remaining_job_PIDs']==[],'C/E lifecycle not complete/closed')
    require(set(life['stage_receipts'])==set(life['owner_pinned_seals'])=={'worker','scorer'},'Both C/E owned stage receipts required')
    for stage,b in life['stage_receipts'].items():
        receipt=read_binding(b,root);release=read_binding(file_binding(Path(root)/(stage+'_release_v1.json')),root)
        require(receipt['stage']==stage and receipt['failure'] is None and receipt['return_code']==0
                and receipt['kernel_job_remaining']==[] and receipt['child']==release['child']
                and release['stage']==stage and release['nonce']==token['nonce'] and release['owner']==token['owner'],
                'C/E child/release/cleanup mismatch')
        require(not Identity(**receipt['child']).alive(),'C/E stage still alive at terminal readback')
        read_stage(root,plan,token,stage,expected_binding=life['owner_pinned_seals'][stage])
    watch=read_binding(file_binding(Path(root)/'watchdog_receipt_v1.json'),root)
    require(watch['reason'] is None and watch['owner_identity']==token['owner'],'C/E watchdog did not finish normally')


def finalize(root,plan,token,life,origin,*,clock=time.monotonic):
    root=Path(root).resolve(strict=True)
    try:
        fixture_only(plan,origin);validate_lifecycle(root,plan,token,life)
        require(clock()<token['worker_deadline'],'C/E owned-stage deadline includes final handoff')
        ws,worker,index=validate_worker(root,plan,token,expected_binding=life['owner_pinned_seals']['worker'])
        ss=read_stage(root,plan,token,'scorer',expected_binding=life['owner_pinned_seals']['scorer'])
        require(ss['inputs']['worker_seal']==life['owner_pinned_seals']['worker'],'Scorer consumed a different worker seal')
        require(all(ss['inputs'][k]==ws['outputs'][k] for k in ('worker_result','capture_index')),'Scorer consumed different worker outputs')
        metrics=read_binding(ss['outputs']['metrics'],root);identity(metrics,plan,token)
        require(metrics['schema']=='c010_ce_fixture_metrics_v1' and metrics['status']=='SYNTHETIC_METRICS_ONLY','C/E synthetic metrics role')
        integer(metrics['real_model_calls'],0,'scorer model calls');integer(metrics['real_optimizer_updates'],0,'scorer updates')
        total,logs=output_sizes(root)
        runtime=dict(counter_kind='simulated',errors=[],resources_closed=True,real_model_calls=0,real_optimizer_updates=0,
            discarded_smoke_updates=0,pending_optimizer_update=worker['pending_optimizer_update'],equal_compute_claimed=False,
            **worker['simulated_proof'],owner_tree_identity_verified=True,owner_seconds=clock()-token['start'],
            worker_seconds=life['worker_completed_elapsed'],CPU_scoring_seconds=life['CPU_scoring_seconds'],
            owned_stages_completed_seconds=life['completed_elapsed'],peak_GPU_allocated_bytes=0,peak_GPU_reserved_bytes=0,
            peak_tree_RSS_bytes=life['peak_tree_RSS_bytes'],output_bytes=total,log_bytes=logs,
            phase_seconds=worker['simulated_phase_seconds'],tasks=worker['simulated_tasks'],
            task_time_basis='elapsed_from_owner_start',optimizer_updates=worker['simulated_optimizer_updates'],
            update_attempts=worker['simulated_update_attempts'],initializations=worker['simulated_initializations'],
            monitors=worker['simulated_monitors'],actual_full_field_calls_including_recompute=worker['simulated_field_calls'])
        require(life['CPU_scoring_seconds']<=token['limits']['CPU_scoring_seconds'],'Measured C/E scoring cap')
        payload=dict(schema=SCHEMA,protocol_sha256=protocol_sha(plan),origin=ORIGIN,precision='float32',definition=copy.deepcopy(DEFINITION),
            parent_checkpoint_sha256=plan['parent']['expected_checkpoint_sha256_from_archive'],motion_cache_id=plan['data']['motion_cache_id'],
            runtime=runtime,recipes=metrics['recipes'])
        result=evaluate(payload,plan)
        require(result['decision']!='INCOMPLETE_OR_RUNTIME_STOP','C/E final evaluator rejected evidence: '+str(result['errors']))
        require(result['status']=='SYNTHETIC_TEST_ONLY' and result['default_promotion'] is False,'No synthetic promotion')
        bounded_json(root/'ce_evidence_v1.json',payload);bounded_json(root/'ce_decision_v1.json',result)
        complete=dict(schema='c010_ce_attempt_completion_v1',origin=ORIGIN,protocol_sha256=protocol_sha(plan),attempt_nonce=token['nonce'],
            status='SYNTHETIC_COMPLETE_ONLY',resources_closed=True,real_model_calls=0,real_optimizer_updates=0,
            quality_of_real_motion_evaluated=False,producer_authenticated=False,queued_actions=[],
            bindings={name:file_binding(root/filename) for name,filename in dict(token='owner_token_v1.json',
                lifecycle='owner_lifecycle_v1.json',worker_seal='worker_seal_v1.json',scorer_seal='scorer_seal_v1.json',
                evidence='ce_evidence_v1.json',decision='ce_decision_v1.json').items()})
        require(clock()<token['owner_deadline'],'C/E owner publication deadline')
        total,logs=output_sizes(root);size=len(json.dumps(complete,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8'))
        require(total+size<=token['limits']['output_bytes'] and logs<=token['limits']['log_bytes'],'C/E terminal output headroom')
        bounded_json(root/'attempt_completion_v1.json',complete)
        return complete,result
    except BaseException as exc:
        bounded_json(root/'bundle_failure_v1.json',dict(status='INCOMPLETE_NOT_ELIGIBLE',origin=origin,
            type=type(exc).__name__,message=str(exc),partial_decision_not_completion=True,queued_actions=[]))
        raise


def read_completion(root,plan,origin):
    fixture_only(plan,origin);root=Path(root).resolve(strict=True)
    require(not (root/'bundle_failure_v1.json').exists(),'C/E attempt has failure marker')
    complete=read_binding(file_binding(root/'attempt_completion_v1.json'),root)
    require(complete['schema']=='c010_ce_attempt_completion_v1' and complete['status']=='SYNTHETIC_COMPLETE_ONLY',
            'C/E terminal completion required')
    require(set(complete['bindings'])=={'token','lifecycle','worker_seal','scorer_seal','evidence','decision'},'Exact terminal binding roles')
    parts={k:read_binding(b,root) for k,b in complete['bindings'].items()}
    token=parts['token'];identity(complete,plan,token)
    require(token['comparison_namespace']=='c010_ce_model_free_v1' and Path(token['output_dir']).resolve()==root,
            'C/E terminal token scope mismatch')
    validate_lifecycle(root,plan,token,parts['lifecycle'])
    ws,worker,index=validate_worker(root,plan,token,expected_binding=complete['bindings']['worker_seal'])
    ss=read_stage(root,plan,token,'scorer',expected_binding=complete['bindings']['scorer_seal'])
    require(ss['inputs']['worker_seal']==complete['bindings']['worker_seal']
            and all(ss['inputs'][k]==ws['outputs'][k] for k in ('worker_result','capture_index')),'Completed C/E predecessor mismatch')
    metrics=read_binding(ss['outputs']['metrics'],root)
    require(parts['evidence']['recipes']==metrics['recipes'] and evaluate(parts['evidence'],plan)==parts['decision'],
            'Completed C/E evidence/decision mismatch')
    require(complete['resources_closed'] is True and complete['quality_of_real_motion_evaluated'] is False
            and parts['decision']['status']=='SYNTHETIC_TEST_ONLY','Synthetic completion cannot represent real quality')
    integer(complete['real_model_calls'],0,'terminal actual fields');integer(complete['real_optimizer_updates'],0,'terminal updates')
    return complete,parts['decision']
