"""Owner and evaluator bridge for C/E production stage schemas.

No model imports. The saved protocol rejects all prospective runs before any
output/process access. Synthetic integration uses the SAME production bodies
with explicit metadata ports, preserving synthetic origin to the terminal.
"""
import copy
import json
import subprocess
import time
from pathlib import Path

from utils.c010_ce2_contract import load_candidate as load_contract,protocol_sha,require_start as require_execution_admission
from utils.c010_ce2_contract import TERMS
from utils.c010_original_endpoint_driver import RECIPES,require,tasks
from utils.c010_ce2_evaluation import evaluate,SCHEMA,DEFINITION
from utils.c010_ce2_stages import _read_worker
from utils.c010_ce_sealed_attempt import read_binding
from utils.c010_arm_screen_gate import integer,number
from utils.c010_es_owned_process import (Identity,WindowsJob,ResourceGuard,bounded_json,
    file_binding,make_token,supervise_stage,output_sizes)
from utils.c010_ce_live_outputs import LiveResourceGuard


def scope(plan,origin,authorization=None):
    require(plan==load_contract(plan['protocol_file']),'Exact unchanged C/E protocol required')
    require(origin in ('synthetic_fixture','prospective_run'),'Explicit production-chain origin')
    if origin=='prospective_run':require_execution_admission(plan,authorization)


def packet_identity(value,plan,token):
    require(value['origin']==token['origin'] and value['protocol_sha256']==protocol_sha(plan)
            and value['attempt_nonce']==token['nonce'],'C/E production origin/protocol/attempt mismatch')


def inspect_stage(root,plan,token,stage,*,pinned=None):
    root=Path(root).resolve(strict=True);binding=file_binding(root/(stage+'_production_seal_v1.json'))
    require(pinned is None or binding==pinned,'Owner-pinned production seal changed')
    if stage=='worker':
        _,seal,worker,index=_read_worker(root,plan,token)
        require(worker['quality_certificate'] is False and worker['kernel_job_cleanup_certified_by_worker'] is False,
                'Worker cannot self-certify quality or owner cleanup')
        require({(s['recipe'],s['step']) for s in worker['snapshots']}=={(r,s) for r in RECIPES for s in (0,4,8)},
                'Six distinct fixed head snapshots required')
        # Binary checkpoint/NPZ bindings are verified, never loaded by owner.
        for b in [s['binding'] for s in worker['snapshots']]+[c['arrays_binding'] for c in index['cases']]:
            path=Path(b['path']).resolve(strict=True)
            require(root in path.parents and file_binding(path)==b,'Bound head/capture bytes changed or escaped')
        labels=worker['ES_label_receipts'];expected={t.index:t for t in tasks(plan) if t.kind in ('endpoint_monitor','endpoint_update')}
        require(len(labels)==len(expected)==28 and {r['task_index'] for r in labels}==set(expected),'Full ES label callback coverage')
        for row in labels:
            t=expected[row['task_index']];source=plan['data']['train'][t.source_index]
            target={k:source[k] for k in ('clip','source_speaker_id','window_indices')};target['seed']=source['noise_seed']
            require(row['role']=='ES_post_both_returns' and row['identity']==target and row['fields_at_read']==3200
                    and row['recipe']==t.recipe and row['kind']==t.kind and row['pair_seed']==t.seeds[0]
                    and row['lookup_seed']==source['noise_seed'],'Bound ES label source/draw/read-order mismatch')
        require(worker['original_join_label_reads']==4,'Separate four-source supervised-label join')
        monitor_by_index={m['task_index']:m for m in worker['monitors']}
        require(len(monitor_by_index)==40,'Distinct original/endpoint monitor tasks')
        for t in tasks(plan):
            if not t.kind.endswith('_monitor'):continue
            readout=read_binding(file_binding(root/('task_'+str(t.index)+'_readout_v1.json')),root)
            require(readout['task_index']==t.index and readout['kind']==t.kind and readout['recipe']==t.recipe
                    and readout['step']==t.step and readout['values']==monitor_by_index[t.index]['values'],'Monitor/readout identity or value mismatch')
            receipt=readout['receipt']
            if t.kind=='original_monitor':
                require(receipt['objective']=='unchanged_full_original_nine_terms' and receipt['graphs']==8,'Full original objective receipt')
            else:
                require(receipt['distinct_full_draws']==2 and receipt['cold_start_each'] is True
                        and receipt['own_observed_histories_checked'] is True and receipt['labels_read_after_both_returns'] is True,
                        'Two full own-history endpoint draws before labels required')
        return binding,seal,worker,index
    seal=read_binding(binding,root);packet_identity(seal,plan,token)
    require(seal['schema']=='c010_ce2_stage_seal_v1' and seal['stage']=='scorer'
            and seal['status']=='COMPLETE' and seal['error'] is None and seal['quality_certificate'] is False,'Complete CPU production seal')
    require(set(seal['outputs'])=={'metrics'} and set(seal['inputs'])=={'worker_seal','worker','captures'},'Exact CPU stage binding roles')
    for b in list(seal['outputs'].values())+list(seal['inputs'].values()):read_binding(b,root)
    metrics=read_binding(seal['outputs']['metrics'],root);packet_identity(metrics,plan,token)
    require(metrics['schema']=='c010_ce2_metrics_v1' and metrics['status']=='METRICS_ONLY_NOT_QUALITY_OR_RUNTIME_ADMISSION',
            'C/E production metric role')
    integer(metrics['actual_model_calls'],0,'CPU model calls');integer(metrics['actual_optimizer_updates'],0,'CPU updates')
    integer(metrics['CPU_label_reads'],32,'CPU opened label count');number(metrics['CPU_seconds'],'CPU measured duration')
    return binding,seal,metrics,None


def detail_bindings(root,plan):
    paths=[Path(root)/'runtime_original_join_v1.json']
    paths += [Path(root)/('task_'+str(t.index)+'_readout_v1.json') for t in tasks(plan)
              if t.kind.endswith('_monitor') or t.kind.endswith('_update')]
    return [file_binding(p) for p in paths]


def attestations(root,plan,token,worker):
    """Bound producer statements + checked implementation, not independent AD proof."""
    for b in token['assembly_source_bindings']+plan['source_bindings']:
        require(file_binding(b['path'])==b,'Production assembly/source changed')
    original=[];endpoint=[];gradients=[]
    for t in tasks(plan):
        if not (t.kind.endswith('_monitor') or t.kind.endswith('_update')):continue
        row=read_binding(file_binding(Path(root)/('task_'+str(t.index)+'_readout_v1.json')),root)
        require(row['task_index']==t.index and row['recipe']==t.recipe and row['kind']==t.kind and row['step']==t.step,'Producer readout task identity')
        r=row['receipt']
        if t.kind.startswith('original_'):
            original.append(r.get('objective')=='unchanged_full_original_nine_terms' and r.get('graphs')==8
                            and set(TERMS)|{'final_loss'} <= set(row['values']))
        else:
            endpoint.append(r.get('distinct_full_draws')==2 and r.get('cold_start_each') is True
                            and r.get('own_observed_histories_checked') is True and r.get('labels_read_after_both_returns') is True)
        if t.kind.endswith('_update'):number(row['values']['gradient_L2'],'producer head derivative norm');gradients.append(t.recipe)
    join=read_binding(file_binding(Path(root)/'runtime_original_join_v1.json'),root)
    init=worker['initializations']
    proof=dict(original_nine_terms_unchanged=len(original)==28 and all(original),
        original_control_GT_bridge=join['materialized_selected_original_rows']==16 and join['label_payloads_read']==4,
        candidate_full_history_gradient=len(endpoint)==28 and all(endpoint) and gradients.count(RECIPES[1])==8,
        reference_independent=len(endpoint)==28 and all(endpoint),
        parent_parameters_and_buffers_unchanged=worker['parent_parameters_and_buffers_unchanged'],
        input_payload_bindings_verified=len(worker['ES_label_receipts'])==28 and bool(token['assembly_source_bindings']),
        shared_zero_bank_identity_verified=init[RECIPES[0]]['head_sha256']==init[RECIPES[1]]['head_sha256']
            and all(v['zero_last_affine'] is True for v in init.values()),
        head_only_updates=gradients.count(RECIPES[0])==gradients.count(RECIPES[1])==8
            and all(v['trainable_parameters']==34392 for v in init.values()),
        no_carried_parent_moments=all(v['adam_state_empty'] is True for v in init.values()),
        no_dummy_padding_calls=sum(t['actual_fields'] for t in worker['tasks'])==153824)
    require(all(value is True for value in proof.values()),'Production implementation-bound attestation incomplete')
    return proof


def owned_stages(root,plan,origin,command,*,fixture_seconds=None,fixture_code_bindings=(),launch_admission=None):
    """Versioned owner for production-schema stages; no implicit real admission."""
    scope(plan,origin,launch_admission)
    require(not fixture_code_bindings or origin=='synthetic_fixture','No real fixture code bindings')
    require(fixture_seconds is None or origin=='synthetic_fixture','No real deadline override')
    if fixture_seconds is not None:
        require(len(fixture_seconds)==3 and 0<fixture_seconds[0]<fixture_seconds[1]<fixture_seconds[2],
                'Ordered shortened worker/watchdog/owner fixture deadlines')
        for v,k in zip(fixture_seconds,('worker_seconds','watchdog_seconds','owner_seconds')):
            require(number(v,k)<=plan['limits'][k],'Fixture deadline cannot extend frozen bounds')
    root=Path(root).resolve();root.mkdir(exist_ok=False)
    token=make_token(root,dict(protocol_sha256=protocol_sha(plan),limits=plan['limits']))
    token.update(origin=origin,comparison_namespace='c010_ce2_v1',launch_admission=launch_admission,protocol_file=plan['protocol_file'])
    base=Path(__file__).resolve().parents[1]
    token['assembly_source_bindings']=[file_binding(base/p) for p in ('utils/c010_ce2_owner.py',
        'utils/c010_ce2_stages.py','assets/c010_ce2_owner_v1.py','assets/c010_ce2_runtime_v1.py',
        'utils/c010_ce_live_outputs.py')]+list(fixture_code_bindings)
    if fixture_seconds is not None:
        for key,seconds in zip(('worker_deadline','watchdog_deadline','owner_deadline'),fixture_seconds):token[key]=token['start']+seconds
    tp=root/'owner_token_v1.json';bounded_json(tp,token);sha=file_binding(tp)['sha256']
    job=WindowsJob(token['job_name']);guard=LiveResourceGuard(token,job);watcher=None;failure=None
    seals={};receipts={};details=[];worker_done=None;scorer_start=None;scorer_done=None;stage=None
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:
            watcher=subprocess.Popen(command('watchdog',tp,sha),cwd=Path(__file__).resolve().parents[1],
                shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            sample_original=guard.sample
            def sample(kind='worker_deadline'):
                require(watcher.poll() is None,'Production watchdog exited before owned stages completed')
                require(time.monotonic()<token['worker_deadline'],'Production absolute worker deadline includes scorer')
                if stage=='scorer':require(time.monotonic()<scorer_start+plan['limits']['CPU_scoring_seconds'],'Production CPU stage deadline')
                return sample_original(kind)
            guard.sample=sample
            for stage in ('worker','scorer'):
                # Re-verify the owner-accepted predecessor immediately before
                # starting the scorer, not just the scorer's mutable input list.
                if stage=='scorer':
                    inspect_stage(root,plan,token,'worker',pinned=seals['worker']);scorer_start=time.monotonic()
                supervise_stage(command(stage,tp,sha),stage,token,tp,job,cwd=Path(__file__).resolve().parents[1],guard=guard)
                if stage=='worker':worker_done=time.monotonic()
                else:scorer_done=time.monotonic()
                receipts[stage]=file_binding(root/(stage+'_owner_receipt_v1.json'))
                if stage=='scorer':inspect_stage(root,plan,token,'worker',pinned=seals['worker'])
                seals[stage]=inspect_stage(root,plan,token,stage)[0]
                if stage=='worker':details=detail_bindings(root,plan)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        if job.members():job.terminate()
        until=time.monotonic()+10
        while job.members() and time.monotonic()<until:time.sleep(.05)
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watcher is not None:
            try:watcher.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watcher.kill();watcher.wait(timeout=5);failure=failure or dict(type='WatchdogCleanup',message='Forced production watcher cleanup')
        job.close()
        life=dict(schema='c010_ce2_lifecycle_v1',origin=origin,protocol_sha256=protocol_sha(plan),attempt_nonce=token['nonce'],
            failure=failure,resources_closed=not remaining and watcher is not None and watcher.poll()==0,remaining_job_PIDs=remaining,
            peak_tree_RSS_bytes=guard.peak_RSS,completed_elapsed=time.monotonic()-token['start'],
            worker_completed_elapsed=None if worker_done is None else worker_done-token['start'],
            CPU_scoring_seconds=None if scorer_done is None else scorer_done-scorer_start,
            stage_receipts=receipts,owner_pinned_seals=seals,owner_pinned_worker_details=details,queued_actions=[])
        bounded_json(root/'production_lifecycle_v1.json',life)
    require(failure is None and life['resources_closed'],'Production lifecycle incomplete')
    return token,life


def validate_chain(root,plan,token,life):
    root=Path(root).resolve(strict=True);scope(plan,token['origin'],token.get('launch_admission'));packet_identity(life,plan,token)
    require(token['comparison_namespace']=='c010_ce2_v1' and Path(token['output_dir']).resolve()==root
            and token['limits']==plan['limits'],'Production token scope/limits')
    require(life['schema']=='c010_ce2_lifecycle_v1' and life['resources_closed'] is True
            and life['failure'] is None and life['remaining_job_PIDs']==[],'Owner-verified closure before evaluation')
    require(set(life['stage_receipts'])==set(life['owner_pinned_seals'])=={'worker','scorer'},'Both production stages required')
    require(len(life['owner_pinned_worker_details'])==57,'Original join + all56 producer readouts required')
    for b in life['owner_pinned_worker_details']:
        read_binding(b,root)
    for stage,b in life['stage_receipts'].items():
        rec=read_binding(b,root);release=read_binding(file_binding(root/(stage+'_release_v1.json')),root)
        require(rec['stage']==stage and rec['failure'] is None and rec['return_code']==0 and rec['kernel_job_remaining']==[]
                and rec['child']==release['child'] and release['owner']==token['owner'] and release['nonce']==token['nonce']
                and release['stage']==stage and not Identity(**rec['child']).alive(),'Production child/release/cleanup mismatch')
    watcher=read_binding(file_binding(root/'watchdog_receipt_v1.json'),root)
    require(watcher['reason'] is None and watcher['owner_identity']==token['owner'],'Production watcher completion')
    wb,ws,w,index=inspect_stage(root,plan,token,'worker',pinned=life['owner_pinned_seals']['worker'])
    sb,ss,m,_=inspect_stage(root,plan,token,'scorer',pinned=life['owner_pinned_seals']['scorer'])
    require(ss['inputs']==dict(worker_seal=wb,**ws['outputs']),'CPU consumed a different accepted worker version')
    require(w['elapsed_from_owner']<=life['worker_completed_elapsed'] and m['CPU_seconds']<=life['CPU_scoring_seconds'],
            'Producer times cannot exceed observed owner stage times')
    return w,index,m


def assemble_evidence(root,plan,token,life,owner_elapsed):
    """Pure bridge: producer invariants remain unauthenticated attestations.

    Actual source/origin and counters are never converted from simulated to
    observed. The unchanged evaluator still rejects all prospective evidence.
    """
    w,index,m=validate_chain(root,plan,token,life);total,logs=output_sizes(root)
    proof=attestations(root,plan,token,w)
    r=dict(counter_kind=w['counters_kind'],errors=[],resources_closed=True,
        real_model_calls=w['actual_model_calls'],real_optimizer_updates=w['actual_optimizer_updates'],
        discarded_smoke_updates=0,pending_optimizer_update=w['pending_optimizer_update'],equal_compute_claimed=False,
        **proof,owner_tree_identity_verified=True,
        owner_seconds=owner_elapsed,worker_seconds=life['worker_completed_elapsed'],CPU_scoring_seconds=life['CPU_scoring_seconds'],
        owned_stages_completed_seconds=life['completed_elapsed'],phase_seconds=w['phase_seconds'],
        peak_GPU_allocated_bytes=w['peak_GPU_allocated_bytes'],peak_GPU_reserved_bytes=w['peak_GPU_reserved_bytes'],
        peak_tree_RSS_bytes=life['peak_tree_RSS_bytes'],output_bytes=total,log_bytes=logs,
        task_time_basis='elapsed_from_owner_start',tasks=w['tasks'],optimizer_updates=w['optimizer_updates'],
        update_attempts=w['update_attempts'],initializations=w['initializations'],monitors=w['monitors'],
        actual_full_field_calls_including_recompute=w['field_ledger_total'])
    return dict(schema=SCHEMA,origin=token['origin'],protocol_sha256=protocol_sha(plan),precision='float32',definition=copy.deepcopy(DEFINITION),
        parent_checkpoint_sha256=plan['parent']['expected_checkpoint_sha256_from_archive'],motion_cache_id=plan['data']['motion_cache_id'],
        runtime=r,recipes=m['recipes'],launch_admission=token.get('launch_admission'))


def terminal_counter_fields(origin,runtime):
    require(origin in ('synthetic_fixture','prospective_run'),'Explicit CE2 terminal counter origin')
    real=origin=='prospective_run'
    require(runtime['counter_kind']==('observed' if real else 'simulated'),'No simulated-to-observed counter upgrade')
    integer(runtime['real_model_calls'],153824 if real else 0,'terminal source model calls')
    integer(runtime['real_optimizer_updates'],16 if real else 0,'terminal source optimizer updates')
    return dict(status='OWNED_PROSPECTIVE_COMPLETE' if real else 'SYNTHETIC_COMPLETE_ONLY',
                actual_model_calls=runtime['real_model_calls'],actual_optimizer_updates=runtime['real_optimizer_updates'],
                quality_of_real_motion_evaluated=real)


def finalize(root,plan,token,life,*,clock=time.monotonic):
    root=Path(root).resolve(strict=True)
    try:
        require(clock()<token['worker_deadline'],'Production final handoff within original worker deadline')
        payload=assemble_evidence(root,plan,token,life,clock()-token['start']);result=evaluate(payload,plan)
        require(result['decision']!='INCOMPLETE_OR_RUNTIME_STOP','Production final evaluator rejected evidence: '+str(result['errors']))
        require(not payload.get('validation_fixture',False),'A validation fixture cannot certify an owned prospective attempt')
        require((token['origin']=='synthetic_fixture' and result['status']=='SYNTHETIC_TEST_ONLY') or
                (token['origin']=='prospective_run' and result['execution_admitted'] is True and result['status']==result['decision']),
                'Origin-preserving admitted CE2 terminal result required')
        bounded_json(root/'production_evidence_v1.json',payload);bounded_json(root/'production_decision_v1.json',result)
        names=dict(token='owner_token_v1.json',lifecycle='production_lifecycle_v1.json',worker='worker_production_seal_v1.json',
            scorer='scorer_production_seal_v1.json',evidence='production_evidence_v1.json',decision='production_decision_v1.json')
        complete=dict(schema='c010_ce2_completion_v1',origin=token['origin'],protocol_sha256=protocol_sha(plan),attempt_nonce=token['nonce'],
            **terminal_counter_fields(token['origin'],payload['runtime']),
            resources_closed=True,producer_authenticated=False,
            invariants_are_implementation_bound_producer_attestations=True,queued_actions=[],
            bindings={k:file_binding(root/v) for k,v in names.items()})
        total,logs=output_sizes(root);extra=len(json.dumps(complete,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8'))
        require(clock()<token['owner_deadline'] and total+extra<=plan['limits']['output_bytes'] and logs<=plan['limits']['log_bytes'],
                'Production owner publication time/output cap')
        bounded_json(root/'production_completion_v1.json',complete)
        return complete,result
    except BaseException as exc:
        bounded_json(root/'production_bundle_failure_v1.json',dict(status='INCOMPLETE_NOT_ELIGIBLE',type=type(exc).__name__,message=str(exc),queued_actions=[]))
        raise


def read_completion(root,plan,origin):
    require(plan==load_contract(plan['protocol_file']) and origin in ('synthetic_fixture','prospective_run'),'Exact CE2 readback scope');root=Path(root).resolve(strict=True)
    require(not (root/'production_bundle_failure_v1.json').exists(),'Production attempt has bundle failure')
    c=read_binding(file_binding(root/'production_completion_v1.json'),root)
    require(c['schema']=='c010_ce2_completion_v1' and c['status']==('SYNTHETIC_COMPLETE_ONLY' if origin=='synthetic_fixture' else 'OWNED_PROSPECTIVE_COMPLETE')
            and c['origin']==origin and c['quality_of_real_motion_evaluated'] is (origin=='prospective_run'),'Origin-preserving production completion')
    require(set(c['bindings'])=={'token','lifecycle','worker','scorer','evidence','decision'},'Exact production terminal roles')
    parts={k:read_binding(b,root) for k,b in c['bindings'].items()};token=parts['token'];packet_identity(c,plan,token)
    w,index,m=validate_chain(root,plan,token,parts['lifecycle'])
    require(c['bindings']['worker']==parts['lifecycle']['owner_pinned_seals']['worker']
            and c['bindings']['scorer']==parts['lifecycle']['owner_pinned_seals']['scorer'],'Terminal owner seal mismatch')
    payload=parts['evidence'];r=payload['runtime']
    require(payload['origin']==origin and payload['recipes']==m['recipes']
            and r['tasks']==w['tasks'] and r['monitors']==w['monitors'] and r['initializations']==w['initializations'],
            'Published evidence differs from accepted production receipts')
    require(evaluate(payload,plan)==parts['decision'] and parts['decision']['status']==('SYNTHETIC_TEST_ONLY' if origin=='synthetic_fixture' else parts['decision']['decision']),'Published CE2 decision mismatch')
    integer(c['actual_model_calls'],0 if origin=='synthetic_fixture' else 153824,'terminal model calls');integer(c['actual_optimizer_updates'],0 if origin=='synthetic_fixture' else 16,'terminal optimizer updates')
    require(c['resources_closed'] is True and c['producer_authenticated'] is False,'No producer authentication or cleanup upgrade')
    return c,parts['decision']
