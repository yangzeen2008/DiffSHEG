"""C/E production worker/scorer connections, inert until explicit admission.

Only dependency-injected, explicitly synthetic ports are used by offline tests.
Real ports import models/arrays lazily; no option changes the saved admission.
Stage completion means component completion, never quality or Job cleanup.
"""
import copy
import gc
import json
import time
from pathlib import Path

from utils.c010_ce2_contract import load_candidate as load_contract,protocol_sha,require_start as require_execution_admission
from utils.c010_original_endpoint_driver import RECIPES,Ledger,_drive,require,tasks
from utils.c010_es_owned_process import bounded_json,file_binding
from utils.c010_ce_sealed_attempt import read_binding
from utils.c010_ce2_capture import validate_capture_manifests
from assets.c010_ce_owned_runtime_v1 import normalize_completed,monitor_row


class ProductionPorts:
    """Actual component wiring. Constructing this object does not load data."""
    origin='prospective_run'

    def verify_sources(self,plan,check):
        from utils.c010_es_bound_inputs import stream_verify
        for b in plan['source_bindings']+[plan['original_candidate_binding'],plan['input_join_binding']]:
            stream_verify(b,check_budget=check)

    def startup(self,plan,root,check):
        check()
        import psutil
        require(psutil.virtual_memory().available>=plan['limits']['minimum_available_host_bytes'],'Startup available host RAM')
        require(psutil.disk_usage(root).free>=plan['limits']['minimum_free_output_disk_bytes'],'Startup free output disk')
        import torch
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=plan['limits']['minimum_free_GPU_bytes'],'Startup free GPU')
        torch.cuda.reset_peak_memory_stats();check()

    def join_sources(self,plan,check):
        from utils.c010_es_bound_inputs import checked_bytes
        from utils.c010_arm_screen_gate import _parse_json
        from utils.c010_original_source_adapter import load_joined_training
        candidate=_parse_json(checked_bytes(plan['original_candidate_binding'],cap=1<<20,check_budget=check))
        require(candidate['training_source_metadata']==plan['data']['train'],'Exact C/E joined-source metadata')
        return load_joined_training(candidate,check_budget=check)

    def load_executor(self,plan,check):
        from utils.c010_es_bound_inputs import load_original_parents
        # This view only supplies the old fixed E9 loader's configuration/state
        # lineage. It does not reuse its A/B admission, schedule or optimizer.
        view=dict(common=dict(parent=plan['parent']),source_bindings=plan['source_bindings'])
        return load_original_parents(view,check_budget=check)

    def inputs(self,plan,check,read_receipt,ledger=None):
        from utils.c010_es_bound_inputs import BoundInputs
        if ledger is None:return BoundInputs(plan,check_budget=check,read_receipt=read_receipt)
        class TracedEndpointInputs(BoundInputs):
            def _label(self,row,identity):
                task=ledger.active
                require(task is not None and task.kind in ('endpoint_update','endpoint_monitor')
                        and ledger.active_calls==3200 and row==plan['data']['train'][task.source_index],
                        'Only current ES callback after both generation returns')
                label=super()._label(row,identity)
                self.read_receipt(dict(role='ES_post_both_returns',task_index=task.index,recipe=task.recipe,
                    kind=task.kind,pair_seed=task.seeds[0],lookup_seed=identity['seed'],identity=identity,
                    fields_at_read=ledger.active_calls))
                return label
        return TracedEndpointInputs(plan,check_budget=check,read_receipt=read_receipt)

    def backend(self,plan,executor,sources,inputs,**callbacks):
        from utils.c010_original_endpoint_driver import SuppliedBackend
        return SuppliedBackend(plan,executor,sources,inputs,**callbacks)

    def snapshot(self,executor,backend,state,path):
        import torch
        from utils.c010_arm_zero_update_pipeline import _tree_hash
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        with Path(path).open('xb') as f:torch.save(state,f)
        # Initial architecture is also checked by the real SuppliedBackend.
        layer=executor.residual.layers[-1]
        return dict(head_sha256=_tree_hash(dict(state)),parent_model_sha256=model_hash(executor.reference),
            adam_state_empty=not backend.optimizer.state,zero_last_affine=bool(torch.count_nonzero(layer.weight)==0 and torch.count_nonzero(layer.bias)==0),
            trainable_parameters=sum(p.numel() for p in executor.residual.parameters()),
            optimizer_instance=str(id(backend.optimizer)))

    def capture(self,executor,task,ledger,features,identity,**kwargs):
        from utils.c010_ce2_capture import capture_endpoint
        return capture_endpoint(executor,task,ledger,features,identity,**kwargs)

    def parents_unchanged(self,executor,plan):
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        return model_hash(executor.reference)==model_hash(executor.candidate)==plan['parent']['expected_model_state_sha256_from_archive']

    def peaks(self):
        import sys
        torch=sys.modules.get('torch')
        if torch is None:return dict(GPU_allocated_bytes=0,GPU_reserved_bytes=0)
        return dict(GPU_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
                    GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0)

    def release(self,executor):
        if executor is not None:
            for p in executor.residual.parameters():p.grad=None

    def score(self,manifests,**kwargs):
        from utils.c010_ce2_capture import score_captures
        return score_captures(manifests,**kwargs)


def _scope(plan,token,ports):
    require(plan==load_contract(plan['protocol_file']),'Unchanged frozen C/E preparation required')
    require(token['protocol_sha256']==protocol_sha(plan),'C/E production token mismatch')
    require(token['limits']==plan['limits'],'Production stage cannot reset/override limits')
    require(token['origin']==ports.origin and token['origin'] in ('synthetic_fixture','prospective_run'),'Explicit port/counter origin')
    require(type(token['nonce']) is str and len(token['nonce'])==48 and all(c in '0123456789abcdef' for c in token['nonce']),'Owned nonce')
    if ports.origin=='prospective_run':require_execution_admission(plan,token.get('launch_admission'))
    root=Path(token['output_dir']).resolve(strict=True)
    return root


def _worker_core(plan,token,ports,*,check,cancelled,clock=time.monotonic):
    """One body for actual ports and explicit test doubles; no automatic entry."""
    root=_scope(plan,token,ports);ledger=None;backend=None;executor=None;inputs=None;sources=None
    drive_entered=False;backend_closed=False;released=False;parents_ok=False
    monitors=[];initializations={};captures=[];snapshots=[];label_receipts=[];failure=None;caught=None
    peaks=dict(GPU_allocated_bytes=0,GPU_reserved_bytes=0);join_receipt=None
    event_file=label_file=None
    try:
        event_file=(root/'field_events_v1.jsonl').open('x',encoding='utf8',buffering=1)
        label_file=(root/'ES_label_events_v1.jsonl').open('x',encoding='utf8',buffering=1)
        def event(row):event_file.write(json.dumps(row,allow_nan=False)+'\n')
        def labels(row):
            label_receipts.append(copy.deepcopy(row));label_file.write(json.dumps(row,allow_nan=False)+'\n')
        check();ports.verify_sources(plan,check);ports.startup(plan,root,check)
        sources,join_receipt=ports.join_sources(plan,check)
        require(len(sources)==4 and join_receipt['materialized_selected_original_rows']==16,'Exact four-source original join')
        bounded_json(root/'runtime_original_join_v1.json',join_receipt)
        executor=ports.load_executor(plan,check)
        ledger=Ledger(plan,deadline=token['worker_deadline'],phase_seconds=plan['limits']['phase_seconds'],
            clock=clock,cancelled=cancelled,resource_check=check,event=event)
        inputs=ports.inputs(plan,check,labels,ledger)
        def snapshot(recipe,step,state,purpose):
            check();require(recipe in RECIPES and step in (0,4,8),'Only fixed C/E snapshots')
            path=root/(recipe+'_head_'+str(step)+'.pt')
            row=ports.snapshot(executor,backend,state,path)
            if step==0:
                require(row['adam_state_empty'] is True and row['zero_last_affine'] is True,'Fresh initial head / Adam')
                require(row['trainable_parameters']==34392 and row['parent_model_sha256']==plan['parent']['expected_model_state_sha256_from_archive'],
                        'Initial E9 and same-capacity head')
                initializations[recipe]=dict(row,optimizer_instance=token['nonce']+':'+row['optimizer_instance'])
            record=dict(recipe=recipe,step=step,purpose=purpose,binding=file_binding(path))
            snapshots.append(record);bounded_json(root/(recipe+'_head_'+str(step)+'_receipt_v1.json'),record);check()
        def capture(ex,t,live):
            check();source=plan['data']['development'][t.source_index]
            # Conditions() defaults to the first lookup seed: explicitly pass
            # the second seed too, without mutating the frozen source row.
            features,identity=inputs.conditions(dict(source,noise_seed=t.seeds[0]),device=ex.device)
            expected={k:source[k] for k in ('clip','source_speaker_id','window_indices')};expected['seed']=t.seeds[0]
            require(identity==expected,'Exact development condition lookup and draw identity')
            before=inputs.payload_reads
            manifest=ports.capture(ex,t,live,features,identity,output_dir=root/'captures'/str(t.index),
                deadline=token['worker_deadline'],cancelled=cancelled,attempt_nonce=token['nonce'])
            require(inputs.payload_reads==before,'Capture read a target label')
            captures.append(manifest);check()
        def readout(t,values,receipt):
            check()
            if t.kind.endswith('_monitor'):monitors.append(monitor_row(t,values,receipt))
            bounded_json(root/('task_'+str(t.index)+'_readout_v1.json'),dict(task_index=t.index,recipe=t.recipe,
                kind=t.kind,step=t.step,values=values,receipt=receipt))
        def closed(reason):
            nonlocal backend_closed
            require(not backend_closed,'Backend closed twice');backend_closed=True
        backend=ports.backend(plan,executor,sources,inputs,deadline=token['worker_deadline'],cancelled=cancelled,
            snapshot=snapshot,capture=capture,readout=readout,close_owned=closed)
        drive_entered=True;_drive(plan,backend,ledger)
        require(backend_closed,'Driver must close backend before worker completes')
        parents_ok=ports.parents_unchanged(executor,plan);require(parents_ok,'Original E9 parents changed')
        require(len(captures)==32 and len(monitors)==40 and len(snapshots)==6,'C/E output coverage')
        require(initializations[RECIPES[0]]['head_sha256']==initializations[RECIPES[1]]['head_sha256']
                and initializations[RECIPES[0]]['optimizer_instance']!=initializations[RECIPES[1]]['optimizer_instance'],
                'Shared initial head and distinct Adam instances')
        require(len(label_receipts)==inputs.payload_reads==28,'Twenty endpoint monitors + eight ES updates label receipts')
        expected_tasks={t.index:t for t in tasks(plan) if t.kind in ('endpoint_monitor','endpoint_update')}
        require({r['task_index'] for r in label_receipts}==set(expected_tasks),'Exact ES read task coverage')
        for row in label_receipts:
            t=expected_tasks[row['task_index']];source=plan['data']['train'][t.source_index]
            require(row['role']=='ES_post_both_returns' and row['fields_at_read']==3200
                    and row['pair_seed']==t.seeds[0] and row['lookup_seed']==source['noise_seed'],
                    'ES draw seed and old label-lookup seed have different roles')
        validate_capture_manifests(captures,plan=plan,attempt_nonce=token['nonce'],output_root=root)
        bounded_json(root/'production_captures_v1.json',dict(schema='c010_ce2_capture_index_v1',
            origin=ports.origin,protocol_sha256=protocol_sha(plan),attempt_nonce=token['nonce'],cases=captures))
        check()
    except BaseException as exc:
        caught=exc;failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        try:
            if backend is not None and not drive_entered:backend.close(failure)
            peaks=ports.peaks()
            require(peaks['GPU_allocated_bytes']<=plan['limits']['GPU_allocated_bytes']
                    and peaks['GPU_reserved_bytes']<=plan['limits']['GPU_reserved_bytes'],'Worker GPU peaks exceed caps')
        except BaseException as exc:
            if caught is None:caught=exc;failure=dict(type=type(exc).__name__,message=str(exc))
        try:ports.release(executor);released=True
        except BaseException as exc:
            if caught is None:caught=exc;failure=dict(type=type(exc).__name__,message=str(exc))
        if event_file is not None:event_file.close()
        if label_file is not None:label_file.close()
        backend=executor=inputs=sources=None;gc.collect()
        finished=clock();completed=[] if ledger is None else normalize_completed(ledger.completed,owner_start=token['start'],worker_completed=finished)
        phases={}
        if ledger is not None:
            for phase,started in ledger.phase_started.items():
                ends=[r['completed_elapsed'] for r in ledger.completed if r['phase']==phase]
                phases[phase]=max(0.,max(ends,default=started)-started)
        result=dict(schema='c010_ce2_worker_v1',origin=ports.origin,protocol_sha256=protocol_sha(plan),attempt_nonce=token['nonce'],
            status='WORKER_COMPONENTS_COMPLETE' if caught is None else 'WORKER_COMPONENTS_STOP',failure=failure,
            counters_kind='observed' if ports.origin=='prospective_run' else 'simulated',
            actual_model_calls=0 if ledger is None or ports.origin=='synthetic_fixture' else ledger.total,
            actual_optimizer_updates=0 if ledger is None or ports.origin=='synthetic_fixture' else sum(ledger.updates.values()),
            field_ledger_total=0 if ledger is None else ledger.total,tasks=completed,phase_seconds=phases,
            optimizer_updates={} if ledger is None else ledger.updates,update_attempts={} if ledger is None else ledger.update_attempts,
            pending_optimizer_update=None if ledger is None else ledger.pending_update,initializations=initializations,
            monitors=monitors,snapshots=snapshots,capture_cases=len(captures),ES_label_receipts=label_receipts,
            original_join_label_reads=None if join_receipt is None else join_receipt['label_payloads_read'],
            parent_parameters_and_buffers_unchanged=parents_ok,backend_cleanup_called=backend_closed,
            local_components_released=released,peak_GPU_allocated_bytes=peaks['GPU_allocated_bytes'],
            peak_GPU_reserved_bytes=peaks['GPU_reserved_bytes'],elapsed_from_owner=finished-token['start'],
            kernel_job_cleanup_certified_by_worker=False,quality_certificate=False)
        bounded_json(root/'production_worker_v1.json',result)
    if caught is not None:raise caught
    return result


def _seal(root,plan,token,stage,outputs,*,inputs=None,error=None):
    packet=dict(schema='c010_ce2_stage_seal_v1',origin=token['origin'],protocol_sha256=protocol_sha(plan),
        attempt_nonce=token['nonce'],stage=stage,status='COMPLETE' if error is None else 'STOP',error=error,
        inputs=inputs or {},outputs={k:file_binding(p) for k,p in outputs.items()},quality_certificate=False)
    bounded_json(Path(root)/(stage+'_production_seal_v1.json'),packet)
    return packet


def _worker_stage(plan,token,ports,**kwargs):
    root=_scope(plan,token,ports);failure=None
    try:return _worker_core(plan,token,ports,**kwargs)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        outputs={k:root/name for k,name in dict(worker='production_worker_v1.json',captures='production_captures_v1.json').items() if (root/name).exists()}
        _seal(root,plan,token,'worker',outputs,error=failure)


def _read_worker(root,plan,token):
    sb=file_binding(root/'worker_production_seal_v1.json');seal=read_binding(sb,root)
    require(seal['schema']=='c010_ce2_stage_seal_v1' and seal['stage']=='worker'
            and seal['origin']==token['origin'] and seal['protocol_sha256']==protocol_sha(plan)
            and seal['attempt_nonce']==token['nonce'] and seal['status']=='COMPLETE' and seal['error'] is None,'Complete C/E production worker seal')
    require(set(seal['outputs'])=={'worker','captures'} and seal['inputs']=={},'Exact worker output roles')
    worker=read_binding(seal['outputs']['worker'],root);index=read_binding(seal['outputs']['captures'],root)
    for value in (worker,index):
        require(value['origin']==token['origin'] and value['protocol_sha256']==protocol_sha(plan)
                and value['attempt_nonce']==token['nonce'],'C/E worker/capture identity')
    require(worker['schema']=='c010_ce2_worker_v1' and worker['status']=='WORKER_COMPONENTS_COMPLETE'
            and worker['failure'] is None and worker['local_components_released'] is True and worker['backend_cleanup_called'] is True,
            'Only complete released C/E components may enter CPU scorer')
    require(index['schema']=='c010_ce2_capture_index_v1','C/E production capture index')
    require(worker['counters_kind']==('observed' if token['origin']=='prospective_run' else 'simulated'),'Worker counter origin')
    from utils.c010_arm_screen_gate import integer
    integer(worker['field_ledger_total'],153824,'C/E complete field ledger')
    integer(worker['actual_model_calls'],153824 if token['origin']=='prospective_run' else 0,'actual field calls')
    integer(worker['actual_optimizer_updates'],16 if token['origin']=='prospective_run' else 0,'actual optimizer updates')
    require(worker['pending_optimizer_update'] is None and worker['parent_parameters_and_buffers_unchanged'] is True,'No unresolved update or changed parents')
    for field in ('optimizer_updates','update_attempts'):
        require(worker[field]==dict.fromkeys(RECIPES,8) and all(type(v) is int for v in worker[field].values()),'Exactly8 worker '+field)
    require(len(worker['tasks'])==96 and len(worker['monitors'])==40 and len(worker['snapshots'])==6
            and len(worker['ES_label_receipts'])==28 and worker['capture_cases']==32,'Complete C/E producer coverage')
    previous=0.
    for row,t in zip(worker['tasks'],tasks(plan)):
        for key,value in vars(t).items():
            value=list(value) if key=='seeds' else value
            require(type(row[key]) is type(value) and row[key]==value,'C/E worker task identity')
        integer(row['actual_fields'],t.field_cap,'per-task fields')
        require(previous<=row['completed_elapsed']<=worker['elapsed_from_owner'],'C/E owner-relative task clock')
        previous=row['completed_elapsed']
    validate_capture_manifests(index['cases'],plan=plan,attempt_nonce=token['nonce'],output_root=root)
    return sb,seal,worker,index


def _scorer_stage(plan,token,ports,*,check,clock=time.monotonic):
    root=_scope(plan,token,ports);started=clock();error=None;inputs={};outputs={}
    def budget():
        require(clock()<min(token['worker_deadline'],started+plan['limits']['CPU_scoring_seconds']),
                'CPU scoring within original worker and scoring deadlines')
        check()
    try:
        budget();ports.verify_sources(plan,budget)
        sb,seal,worker,index=_read_worker(root,plan,token)
        inputs=dict(worker_seal=sb,**seal['outputs']);before={k:dict(v) for k,v in inputs.items()}
        def label_event(row):
            with (root/'CPU_label_events_v1.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        bound=ports.inputs(plan,budget,label_event)
        recipes=ports.score(index['cases'],plan=plan,attempt_nonce=token['nonce'],output_root=root,
                            load_labels=bound.development_label,check_budget=budget)
        require(bound.payload_reads==32,'Exactly32 opened development labels after captured trajectories')
        require(set(recipes)==set(RECIPES) and all(len(recipes[r])==16 for r in RECIPES),'Complete C/E metric cases')
        # The inherited complete-profile validator is used without inventing a
        # prospective runtime or bypassing the disabled scientific evaluator.
        from utils.c010_ce2_evaluation import _metric
        for rows in recipes.values():
            for row in rows:
                for name in ('baseline','candidate'):_metric(row[name],'production CPU/'+name)
        expected={(s['clip'],seed) for s in plan['data']['development'] for seed in s['noise_seeds']}
        indexed={}
        for recipe in RECIPES:
            seen={}
            for row in recipes[recipe]:
                require(type(row['seed']) is int,'Typed metric seed')
                key=row['clip'],row['seed'];require(key in expected and key not in seen,'Unknown/duplicate CPU metric case')
                source=next(s for s in plan['data']['development'] if s['clip']==row['clip'])
                require(row['source_speaker_id']==source['source_speaker_id'] and row['window_indices']==source['window_indices']
                        and type(row['endpoint_update']) is int and row['endpoint_update']==8,'Exact fixed endpoint metric identity')
                for field in ('target_sha256','conditions_sha256','noise_sha256'):
                    require(row['baseline'][field]==row['candidate'][field],'Paired CPU metric '+field)
                seen[key]=row
            require(set(seen)==expected,'Complete C/E CPU source/noise bank');indexed[recipe]=seen
        for key in expected:
            require(indexed[RECIPES[0]][key]['baseline']==indexed[RECIPES[1]][key]['baseline'],'Same E9 CPU reference across recipes')
        for b in before.values():read_binding(b,root)
        budget()
        metrics=dict(schema='c010_ce2_metrics_v1',origin=ports.origin,protocol_sha256=protocol_sha(plan),
            attempt_nonce=token['nonce'],status='METRICS_ONLY_NOT_QUALITY_OR_RUNTIME_ADMISSION',recipes=recipes,
            actual_model_calls=0,actual_optimizer_updates=0,CPU_label_reads=bound.payload_reads,
            CPU_seconds=clock()-started,producer_authenticated=False)
        path=root/'production_metrics_v1.json';bounded_json(path,metrics);outputs=dict(metrics=path)
        return metrics
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:_seal(root,plan,token,'scorer',outputs,inputs=inputs,error=error)
