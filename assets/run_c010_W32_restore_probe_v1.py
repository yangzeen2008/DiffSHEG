"""Single owned W32 restore/32-field replay, no VJP/step/quality generation."""
import argparse
from pathlib import Path
import os
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_W32_restore_probe_v1 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command,await_release,WindowsJob,watchdog,output_sizes,Identity
from utils.c010_ce_live_outputs import LiveResourceGuard
from assets.run_c010_whitened_zero_update_v2 import owned_pair


def prepare():
    C.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(C.DEFAULT,C.build(C.DEFAULT));C.load()
    print(dict(status='W32_RESTORE_PROBE_IMPLEMENTED_DISABLED',fields=32,VJPs=0,updates=0))


def preflight(p):
    import psutil,subprocess
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())<<20
    available=psutil.virtual_memory().available;disk=psutil.disk_usage(str(ROOT)).free
    require(free>=p['limits']['minimum_free_GPU_bytes'] and available>=p['limits']['minimum_available_host_bytes'] and disk>=p['limits']['minimum_free_output_disk_bytes'],'Original9GiB GPU/12GiB host startup floors')
    return dict(free_GPU_bytes=free,available_host_bytes=available,free_disk_bytes=disk)


def worker(p,token,root,check):
    state=dict(schema='c010_W32_restore_probe_worker_v1',origin='actual_zero_update_restore_probe',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
        failure=None,fields=0,completed_tasks=0,VJPs=0,updates=0,optimizer_instances=0,optimizer_step_attempts=0,training_label_payload_reads=0,
        development_label_payload_reads=0,sealed_label_payload_reads=0,monitors=[],all_states_unchanged=False,forbidden_attempts=dict(AD=0,step=0,update=0,labels=0))
    torch=None;e=ports=stepper=None
    try:
        C.admit(p,token['launch_scope']);preflight(p);check()
        import torch
        import numpy as np
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Worker GPU floor before model');torch.cuda.reset_peak_memory_stats()
        from utils.c010_original_source_adapter import load_joined_training
        from utils.c010_repeat_parent_loader_v1 import load_original_parents
        from utils.c010_split_V_optimizer_v1 import load_scheme_components
        from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
        from utils.c010_W32_restore_probe_state_v1 import ReadOnlyW32State
        from utils.c010_W32_continuation_ports_v2 import RealPorts
        from utils.c010_es_bound_inputs import BoundInputs
        from utils.c010_arm_zero_update_pipeline import _tree_hash
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        def deny(kind):
            def call(*a,**kw):
                state['forbidden_attempts'][kind]+=1
                if kind=='step':state['optimizer_step_attempts']+=1
                raise ValueError('Forbidden W32 restore probe operation: '+kind)
            return call
        with patch.object(torch.autograd,'grad',deny('AD')),patch.object(torch.autograd,'backward',deny('AD')),patch.object(torch.Tensor,'backward',deny('AD')),patch.object(torch.optim.Adam,'step',deny('step')),patch.object(BoundInputs,'_label',deny('labels')):
            sources,join=load_joined_training(C.read(p['original_candidate_binding']['path']),check_budget=check)
            state['training_label_payload_reads']=join['label_payloads_read'];bounded_json(root/'original_training_join_v1.json',join)
            old=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=check)
            base,adapter,lineage=load_scheme_components(C.W,p['factory_handoff_binding']);lineage['actual_parent_checkpoint_verified']=True
            require(lineage==p['source_lineage'],'Original ownW32 component lineage')
            e=WhitenedArmExecutor(old.reference,old.candidate,base_head=base,adapter=adapter,origin='prospective_component');del old
            stepper=ReadOnlyW32State(e,p,token['launch_scope'],check);state['optimizer_instances']=1;state['restoration']=stepper.restoration
            initial=stepper.state();base_hash=_tree_hash(e.base_head.state_dict());adapter_hash=_tree_hash(e.adapter.state_dict())
            state_hashes={k:_tree_hash(initial[k]) for k in ('new_parameters','optimizer')};bounded_json(root/'restore_receipt_v1.json',stepper.restoration)
            # Reuse precisely the monitor graph/observation body, without its
            # training initialize, apply, ticket, snapshot or controller paths.
            ports=RealPorts(C.T.load(),token,root,check);ports.e=e;ports.source=sources
            def tick():
                check();require(state['fields']<32,'Fixed32 candidate fields only');state['fields']+=1
                bounded_json(root/f'field_{state["fields"]:02d}.json',dict(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],attempted_candidate_fields=state['fields']))
            for task,baseline in zip(p['tasks'],p['baseline_monitors']):
                require(task['kind']=='monitor' and task['absolute_step']==32,'Only restored initial monitors')
                values,payload=ports.graphs(task,tick,deny('AD'));require(payload is None and values==baseline['values'],'Initial W32 original losses exactly replay')
                state['monitors'].append(dict(task=task,values=values));state['completed_tasks']+=1;stepper.guard()
                bounded_json(root/f'monitor_{task["source_index"]}.json',state['monitors'][-1])
            torch.cuda.synchronize();check();stepper.guard();final=stepper.state()
            require(all(_tree_hash(final[k])==state_hashes[k] for k in state_hashes) and _tree_hash(e.base_head.state_dict())==base_hash and _tree_hash(e.adapter.state_dict())==adapter_hash,'No parameter/base/moment mutation')
            require(model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive'] and all(q.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for q in m.parameters()),'Frozen parents and no gradient buffers')
            require(not e.candidate._forward_pre_hooks and not e.reference._forward_pre_hooks and not e.candidate.encoder_ges.out._forward_pre_hooks and e._session is None,'Monitor hooks/sessions removed')
            with (root/'restored_state_v1.pt').open('xb') as f:torch.save(final,f)
            with (root/'replayed_arrays_v1.npz').open('xb') as f:np.savez_compressed(f,**ports.observations)
            state.update(restored_state_binding=file_binding(root/'restored_state_v1.pt'),arrays_binding=file_binding(root/'replayed_arrays_v1.npz'),all_states_unchanged=True,
                parent_hashes_verified=True,temporary_hooks_removed=True,parameter_and_moment_hashes=state_hashes)
            C.worker_gate(p,state);C.sources(p);check()
    except BaseException as exc:state['failure']=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        state.update(quality_evaluated=False,elapsed_from_owner=time.monotonic()-token['start'],queued_actions=[],
            peak_GPU_allocated_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_reserved())
        bounded_json(root/'worker_result_v1.json',state)


def audit(p,root,w,check):
    C.worker_gate(p,w)
    import numpy as np
    import torch
    from utils.c010_W32_Adam_restore_v1 import validate_bundle
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(not torch.cuda.is_initialized(),'CPU readback only')
    for key,name in (('arrays_binding','replayed_arrays_v1.npz'),('restored_state_binding','restored_state_v1.pt')):
        b=w[key];require(Path(b['path']).resolve()==Path(root).resolve()/name and file_binding(b['path'])==b,'Unique owned probe output')
    old=torch.load(p['source_endpoint']['binding']['path'],map_location='cpu',weights_only=True)
    proof=validate_bundle(old,lineage=p['source_lineage'],rate=p['source_rate'],origin='prospective_learning',parameter_sha=p['source_endpoint']['new_parameter_sha256'])
    actual=torch.load(w['restored_state_binding']['path'],map_location='cpu',weights_only=True)
    require(actual['schema']=='c010_W32_read_only_state_v1' and actual['origin']=='actual_zero_update_restore_probe' and actual['absolute_step']==32,'Diagnostic state, not a new training checkpoint')
    require(_tree_hash(actual['new_parameters'])==proof['parameter_sha256']==w['parameter_and_moment_hashes']['new_parameters']
        and _tree_hash(actual['optimizer'])==proof['optimizer_sha256']==w['parameter_and_moment_hashes']['optimizer'],'Independent parameter AND complete Adam exactness')
    require(w['restoration']['parameter_sha256']==proof['parameter_sha256'] and w['restoration']['optimizer_sha256']==proof['optimizer_sha256'],'Restore receipt agrees')
    suffixes=('hidden','mask','xt','time','prefix','pred','base','DC','AC');count=0
    with np.load(w['arrays_binding']['path'],allow_pickle=False) as z,np.load(p['old_observations_binding']['path'],allow_pickle=False) as cached:
        require(set(z.files)=={f'Wcont_a32_r{s}_d{d}_{k}' for s in range(4) for d in range(8) for k in suffixes},'Exactly32 sets of9 observed arrays')
        for source in range(4):
            for draw in range(8):
                check()
                for suffix in suffixes:
                    a=z[f'Wcont_a32_r{source}_d{draw}_{suffix}'];b=cached[f'{C.W}_s32_r{source}_d{draw}_{suffix}']
                    require(a.dtype==b.dtype and a.shape==b.shape and np.isfinite(a).all() and np.array_equal(a,b),'Exact savedW32 replay: '+suffix);count+=1
    join=C.read(Path(root)/'original_training_join_v1.json');require(join['label_payloads_read']==4 and join['materialized_selected_original_rows']==16,'Original joined training support only')
    C.sources(p);check()
    return dict(schema='c010_W32_restore_probe_CPU_readback_v1',status='ACTUAL_W32_RESTORE_AND_INITIAL_REPLAY_PASS_NOT_TRAINING_OR_QUALITY_ADMISSION',
        actual_fields=32,observed_sets=32,arrays_exact=count,monitor_sources_exact=4,parameters_exact=True,complete_Adam_state_exact=True,
        VJPs=0,updates=0,optimizer_instances=1,optimizer_steps=0,training_label_payload_reads=4,development_label_payload_reads=0,sealed_label_payload_reads=0,quality_evaluated=False,queued_actions=[])


def scorer(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1';w=C.read(root/'worker_result_v1.json')
    require(w['protocol_sha256']==C.digest(p) and w['attempt_nonce']==token['nonce'],'Exact new worker identity')
    result=audit(p,root,w,check);result.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'worker_result_v1.json'))
    bounded_json(root/'CPU_readback_v1.json',result)


def stage(p,path,sha,kind):
    require(p['execution_enabled'] is p['execution_ready'] is True,'Disabled before stage release')
    token=await_release(path,sha,kind);C.admit(p,token['launch_scope']);C.sources(p)
    require(token['protocol_sha256']==C.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact bounded diagnostic stage')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job);started=time.monotonic();last=[0.]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Absolute deadline and STOP')
        if kind=='scorer':require(now-started<p['limits']['CPU_scoring_seconds'],'Independent60s CPU readback cap')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Original6/8GiB GPU caps')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:scorer(p,token,root,check)
    finally:job.close()


def finalize(p,root,token):
    root=Path(root);C.admit(p,token['launch_scope']);C.sources(p);w=C.read(root/'worker_result_v1.json');r=C.read(root/'CPU_readback_v1.json');life=C.read(root/'lifecycle_v1.json');C.worker_gate(p,w)
    require(life['failure'] is None and life['resources_closed'] is True and not life['remaining_job_PIDs'],'Fully closed owned diagnostic')
    require(all(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'] for x in (w,r,life)) and r['worker_binding']==file_binding(root/'worker_result_v1.json')
        and r['status']=='ACTUAL_W32_RESTORE_AND_INITIAL_REPLAY_PASS_NOT_TRAINING_OR_QUALITY_ADMISSION' and r['arrays_exact']==288 and r['updates']==r['VJPs']==0,'Exact complete independent readback')
    for name in ('worker','scorer'):
        receipt=C.read(root/(name+'_owner_receipt_v1.json'));require(receipt['failure'] is None and receipt['return_code']==0 and not receipt['kernel_job_remaining'] and not Identity(**receipt['child']).alive(),'Owned stage exited normally')
    for b in (w['arrays_binding'],w['restored_state_binding']):require(file_binding(b['path'])==b,'Probe artifacts unchanged')
    result=dict(schema='c010_W32_restore_probe_completion_v1',status='W32_GPU_RESTORE_AND_INITIAL32_REPLAY_COMPLETE_NOT_TRAINING_ADMISSION',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
        actual_fields=32,VJPs=0,updates=0,optimizer_instances=1,optimizer_steps=0,arrays_exact=288,resources_closed=True,quality_evaluated=False,training_authorized=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','restore_receipt_v1.json','original_training_join_v1.json','replayed_arrays_v1.npz','restored_state_v1.pt')])
    total,logs=output_sizes(root);require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'],'Diagnostic completion publication budget')
    bounded_json(root/'completion_v1.json',result);return result


def run(p,output,scope):
    C.admit(p,scope);C.sources(p);resources=preflight(p)
    b=Path(scope['path']);bounded_json(b.with_name(b.name+'.used.json'),dict(protocol_sha256=C.digest(p),scope=scope,automatic_retry=False))
    def command(kind,path,sha):return python_command(__file__,['--'+kind,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    try:
        token=owned_pair(p,output,command,extra_token=dict(launch_scope=scope,prelaunch_resources=resources));result=finalize(p,output,token)
        print(dict(status=result['status'],actual_fields=32,updates=0,arrays_exact=288),flush=True)
    except BaseException as exc:
        root=Path(output)
        if root.exists():
            w=C.read(root/'worker_result_v1.json') if (root/'worker_result_v1.json').exists() else None
            attempted=len(list(root.glob('field_*.json')))
            bounded_json(root/'failure_summary_v1.json',dict(status='RESTORE_PROBE_STOP_NO_AUTOMATIC_RETRY',failure=dict(type=type(exc).__name__,message=str(exc)),
                attempted_fields=w['fields'] if w is not None else attempted,completed_tasks=w['completed_tasks'] if w is not None else None,
                updates=0,VJPs=0,quality_evaluated=False,automatic_retry=False,queued_actions=[]))
        raise


if __name__=='__main__':
    q=argparse.ArgumentParser();g=q.add_mutually_exclusive_group(required=True)
    for key in ('prepare','run','worker','scorer','watchdog'):g.add_argument('--'+key,action='store_true')
    for key in ('protocol','scope','out','token'):q.add_argument('--'+key,type=Path)
    q.add_argument('--token-sha');a=q.parse_args()
    if a.prepare:prepare()
    else:
        p=C.load(C.DEFAULT if a.protocol is None else a.protocol);require(p['execution_enabled'] is p['execution_ready'] is True,'Disabled diagnostic template')
        if a.run:run(p,a.out,file_binding(a.scope))
        elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
