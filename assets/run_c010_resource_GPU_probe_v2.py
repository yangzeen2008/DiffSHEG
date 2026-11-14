"""W32 zero-update GPU resource-cadence comparison, at most40 fields."""
import argparse
import copy
from pathlib import Path
import os
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_resource_GPU_probe_v2 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command,await_release,WindowsJob,watchdog,output_sizes,Identity
from utils.c010_completed_sample_guard_v1 import CompletedSampleGuard as LiveResourceGuard

from assets.run_c010_whitened_zero_update_v2 import owned_pair


def preflight(p):
    import psutil,subprocess
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())<<20
    available=psutil.virtual_memory().available;disk=psutil.disk_usage(str(ROOT)).free
    require(free>=p['limits']['minimum_free_GPU_bytes'] and available>=p['limits']['minimum_available_host_bytes'] and disk>=p['limits']['minimum_free_output_disk_bytes'],'Zero-update6GiB GPU/12GiB host startup floors')
    return dict(free_GPU_bytes=free,available_host_bytes=available,free_disk_bytes=disk)


class PhaseCeiling(ValueError):pass


def prepare():
    C.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(C.DEFAULT,C.build(C.DEFAULT));C.load();print(dict(status='GPU_VOLUME_COMPARISON_DISABLED',fields_cap=40,updates=0))


def worker(p,token,root,check):
    state=dict(schema='c010_resource_GPU_probe_worker_v1',origin='actual_zero_update_GPU_volume_probe',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],failure=None,
        attempted_fields=0,VJPs=0,updates=0,optimizer_instances=0,training_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        phases=[],forbidden_attempts=dict(AD=0,step=0,optimizer=0,labels=0),all_states_unchanged=False)
    torch=None;volume_job=None;arrays={}
    try:
        C.admit(p,token['launch_scope']);preflight(p);C.fixtures(p);check()
        import torch
        import numpy as np
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original GPU floor');torch.cuda.reset_peak_memory_stats()
        from utils.c010_original_source_adapter import load_joined_training
        from utils.c010_repeat_parent_loader_v1 import load_original_parents
        from utils.c010_split_V_optimizer_v1 import load_scheme_components
        from utils.c010_W32_Adam_restore_v1 import validate_bundle
        from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
        from utils.c010_W32_continuation_ports_v2 import RealPorts
        from utils.c010_es_bound_inputs import BoundInputs
        from utils.c010_arm_zero_update_pipeline import _tree_hash
        from utils.c010_ce_live_outputs import LiveResourceGuard as LegacyGuard
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        def deny(kind):
            def call(*a,**kw):state['forbidden_attempts'][kind]+=1;raise ValueError('Forbidden GPU volume probe operation: '+kind)
            return call
        with patch.object(torch.autograd,'grad',deny('AD')),patch.object(torch.autograd,'backward',deny('AD')),patch.object(torch.Tensor,'backward',deny('AD')),patch.object(torch.optim.Optimizer,'__init__',deny('optimizer')),patch.object(torch.optim.Adam,'step',deny('step')),patch.object(BoundInputs,'_label',deny('labels')):
            source,join=load_joined_training(C.read(p['original_candidate_binding']['path']),check_budget=check)
            state['training_label_payload_reads']=join['label_payloads_read'];bounded_json(root/'original_training_join_v1.json',join)
            old=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=check)
            base,adapter,lineage=load_scheme_components(C.W,p['factory_handoff_binding']);lineage['actual_parent_checkpoint_verified']=True;require(lineage==p['source_lineage'],'Own W32 lineage')
            e=WhitenedArmExecutor(old.reference,old.candidate,base_head=base,adapter=adapter,origin='prospective_component');del old
            bundle=torch.load(p['source_endpoint']['binding']['path'],map_location='cpu',weights_only=True)
            proof=validate_bundle(bundle,lineage=p['source_lineage'],rate=p['source_rate'],origin='prospective_learning',parameter_sha=p['source_endpoint']['new_parameter_sha256'])
            with torch.no_grad():
                e.adapter.V_DC.copy_(bundle['new_parameters']['V_DC']);e.adapter.V_AC.copy_(bundle['new_parameters']['V_AC'])
            del bundle
            require(_tree_hash(dict(zip(('V_DC','V_AC'),e.adapter_parameters())))==proof['parameter_sha256'],'Exact parameter-only inference copy, no optimizer')
            initial_base=_tree_hash(e.base_head.state_dict());initial_adapter=_tree_hash(e.adapter.state_dict());state['restored_parameter_sha256']=proof['parameter_sha256']
            volume_job=WindowsJob(token['job_name'],open_existing=True)
            for phase in p['phases']:
                check();fixture=next(x for x in p['fixtures'] if x['files']==phase['files']);vt=copy.deepcopy(token);vt['output_dir']=fixture['path']
                guard=(LegacyGuard if phase['policy']=='legacy' else LiveResourceGuard)(vt,volume_job)
                row=dict(**phase,complete=False,attempted_fields=0,phase_ceiling=False,resource_requests=0,full_resource_samples=0,resource_sample_wall_seconds=0.)
                torch.cuda.synchronize();started=time.perf_counter();deadline=time.monotonic()+p['phase_seconds'];last=[-float('inf')]
                def phase_check():
                    check();now=time.monotonic()
                    if now>=deadline:raise PhaseCeiling('PHASE_THROUGHPUT_CEILING')
                    if now-last[0]>=.25:
                        before=time.perf_counter();guard.sample();row['resource_sample_wall_seconds']+=time.perf_counter()-before;row['resource_requests']+=1
                        row['full_resource_samples']=row['resource_requests'] if phase['policy']=='legacy' else guard.full_sample_count
                        last[0]=now if phase['policy']=='legacy' else time.monotonic()
                def tick():
                    check();require(state['attempted_fields']<40 and row['attempted_fields']<8,'Explicit phase/global field caps')
                    state['attempted_fields']+=1;row['attempted_fields']+=1
                ports=RealPorts(C.D.T.load(),token,root,phase_check);ports.e=e;ports.source=source
                try:
                    values,payload=ports.graphs(p['monitor_task'],tick,deny('AD'));require(payload is None and values==p['baseline']['values'],'Exact repeated W32 monitor under each resource policy')
                    torch.cuda.synchronize();row.update(complete=True,values=values)
                    for k,v in ports.observations.items():arrays[phase['name']+'__'+k]=v
                except PhaseCeiling:
                    require(phase['policy']=='legacy' and not phase['warmup'],'Only legacy comparison may time out as an observed throughput result');row['phase_ceiling']=True
                    torch.cuda.synchronize()
                finally:row['elapsed_seconds']=time.perf_counter()-started
                require(e._session is None and not e.candidate._forward_pre_hooks and not e.reference._forward_pre_hooks and not e.candidate.encoder_ges.out._forward_pre_hooks,'Phase cleanup before next comparison')
                require(initial_base==_tree_hash(e.base_head.state_dict()) and initial_adapter==_tree_hash(e.adapter.state_dict()),'No state writes during comparison')
                state['phases'].append(row);bounded_json(root/('phase_'+phase['name']+'.json'),row);check()
            e._guard_fixed(values=True);require(model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive'] and all(q.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for q in m.parameters()),'Frozen parent state and no gradients')
            with (root/'observations_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays)
            state.update(arrays_binding=file_binding(root/'observations_v1.npz'),all_states_unchanged=True,temporary_hooks_removed=True,parent_hashes_verified=True)
            C.sources(p);C.fixtures(p);check()
    except BaseException as exc:state['failure']=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        if volume_job is not None:volume_job.close()
        state.update(quality_evaluated=False,elapsed_from_owner=time.monotonic()-token['start'],queued_actions=[],
            peak_GPU_allocated_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_reserved())
        bounded_json(root/'worker_result_v1.json',state)


def scorer(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import numpy as np
    w=C.read(root/'worker_result_v1.json');require(w['protocol_sha256']==C.digest(p) and w['attempt_nonce']==token['nonce'] and w['origin']=='actual_zero_update_GPU_volume_probe'
        and w['failure'] is None and 24<=w['attempted_fields']<=40 and w['updates']==w['VJPs']==w['optimizer_instances']==0 and not any(w['forbidden_attempts'].values())
        and w['all_states_unchanged'] is True and w['training_label_payload_reads']==4 and w['development_label_payload_reads']==w['sealed_label_payload_reads']==0,'Complete actual no-update comparison')
    require([{k:r[k] for k in phase} for r,phase in zip(w['phases'],p['phases'])]==p['phases'] and len(w['phases'])==5,'Exact declared comparison order')
    expected=set();count=0;complete=[]
    for row in w['phases']:
        if row['complete']:
            require(row['attempted_fields']==8 and row['values']==p['baseline']['values'] and row['phase_ceiling'] is False,'Complete exact W32 monitor')
            complete.append(row['name']);expected|={row['name']+f'__Wcont_a32_r0_d{d}_{k}' for d in range(8) for k in ('hidden','mask','xt','time','prefix','pred','base','DC','AC')}
        else:require(row['policy']=='legacy' and row['phase_ceiling'] is True and 0<=row['attempted_fields']<=8,'Only a bounded legacy timeout is a comparison result')
    require({'warmup','paced_772','paced_4654'}<=set(complete),'Warmup and both paced volumes must complete')
    require(file_binding(w['arrays_binding']['path'])==w['arrays_binding'] and Path(w['arrays_binding']['path']).resolve()==root/'observations_v1.npz','Owned observed arrays')
    with np.load(w['arrays_binding']['path'],allow_pickle=False) as z,np.load(p['old_observations_binding']['path'],allow_pickle=False) as old:
        require(set(z.files)==expected,'No synthetic arrays may replace actual phase observations')
        for key in sorted(expected):
            check();phase,suffix=key.split('__');d,suffix=suffix.split('_d')[1].split('_',1);a=z[key];b=old[f'{C.W}_s32_r0_d{d}_{suffix}']
            require(a.dtype==b.dtype and a.shape==b.shape and np.isfinite(a).all() and np.array_equal(a,b),'Every complete phase exactly replays W32');count+=1
    comparisons=[]
    for n in (772,4654):
        a=next(r for r in w['phases'] if r['name']=='legacy_'+str(n));b=next(r for r in w['phases'] if r['name']=='paced_'+str(n))
        comparisons.append(dict(files=n,legacy_complete=a['complete'],paced_complete=b['complete'],legacy_seconds=a['elapsed_seconds'],paced_seconds=b['elapsed_seconds'],
            speed_ratio_for_complete8_fields=a['elapsed_seconds']/b['elapsed_seconds'] if a['complete'] else None,
            legacy_attempted_fields=a['attempted_fields'],legacy_full_scans=a['full_resource_samples'],paced_full_scans=b['full_resource_samples'],
            legacy_sampler_wall_seconds=a['resource_sample_wall_seconds'],paced_sampler_wall_seconds=b['resource_sample_wall_seconds']))
    C.sources(p);C.fixtures(p);check()
    bounded_json(root/'CPU_readback_v1.json',dict(status='ACTUAL_ZERO_UPDATE_GPU_GUARD_VOLUME_COMPARISON_PASS_NOT_TRAINING_THROUGHPUT_GUARANTEE',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
        worker_binding=file_binding(root/'worker_result_v1.json'),actual_fields=w['attempted_fields'],arrays_exact=count,complete_phases=complete,comparisons=comparisons,
        updates=0,VJPs=0,optimizer_instances=0,quality_evaluated=False,full512_runtime_estimated=False,limitations=['Single ordered comparison with8-field warmup','File fixtures contain no model payload','No VJP, optimizer update, progressive production I/O, or volume-loaded owner process in GPU comparison'],queued_actions=[]))


def finalize(p,root,token):
    root=Path(root);C.admit(p,token['launch_scope']);C.sources(p);C.fixtures(p)
    w=C.read(root/'worker_result_v1.json');r=C.read(root/'CPU_readback_v1.json');life=C.read(root/'lifecycle_v1.json')
    require(life['failure'] is None and life['resources_closed'] is True and not life['remaining_job_PIDs'],'Resources fully closed')
    require(all(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'] for x in (w,r,life))
        and r['worker_binding']==file_binding(root/'worker_result_v1.json') and r['status']=='ACTUAL_ZERO_UPDATE_GPU_GUARD_VOLUME_COMPARISON_PASS_NOT_TRAINING_THROUGHPUT_GUARANTEE'
        and r['actual_fields']==w['attempted_fields']==sum(row['attempted_fields'] for row in w['phases']) and r['updates']==r['VJPs']==r['optimizer_instances']==0,'Exact independent no-update readback')
    for stage in ('worker','scorer'):
        child=C.read(root/(stage+'_owner_receipt_v1.json'));require(child['failure'] is None and child['return_code']==0 and not child['kernel_job_remaining'] and not Identity(**child['child']).alive(),'Normal stage exit')
    require(file_binding(w['arrays_binding']['path'])==w['arrays_binding'],'Immutable observations')
    result=dict(schema='c010_resource_GPU_probe_completion_v1',status='GPU_GUARD_VOLUME_COMPARISON_COMPLETE_ZERO_UPDATES',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
        actual_fields=w['attempted_fields'],updates=0,VJPs=0,optimizer_instances=0,arrays_exact=r['arrays_exact'],comparisons=r['comparisons'],resources_closed=True,
        quality_evaluated=False,training_authorized=False,full512_runtime_estimated=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','original_training_join_v1.json','observations_v1.npz')])
    total,logs=output_sizes(root);require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'],'Completion publication budget')
    bounded_json(root/'completion_v1.json',result);return result


def stage(p,path,sha,kind):
    require(p['execution_enabled'] is p['execution_ready'] is True,'Disabled before stage release')
    token=await_release(path,sha,kind);C.admit(p,token['launch_scope']);C.sources(p)
    require(token['protocol_sha256']==C.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact bounded diagnostic stage')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job);started=time.monotonic();last=[0.]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Absolute deadline and STOP')
        if kind=='scorer':require(now-started<p['limits']['CPU_scoring_seconds'],'Independent60s CPU readback cap')
        if now-last[0]>=.25:guard.sample();last[0]=time.monotonic()
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Dedicated zero-update3/4GiB allocator caps')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:scorer(p,token,root,check)
    finally:job.close()




def run(p,output,scope):
    C.admit(p,scope);C.sources(p);resources=preflight(p)
    b=Path(scope['path']);bounded_json(b.with_name(b.name+'.used.json'),dict(protocol_sha256=C.digest(p),scope=scope,automatic_retry=False))
    def command(kind,path,sha):return python_command(__file__,['--'+kind,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    try:
        token=owned_pair(p,output,command,extra_token=dict(launch_scope=scope,prelaunch_resources=resources));result=finalize(p,output,token)
        print(dict(status=result['status'],actual_fields=result['actual_fields'],updates=0,comparisons=result['comparisons']),flush=True)
    except BaseException as exc:
        root=Path(output)
        if root.exists():
            w=C.read(root/'worker_result_v1.json') if (root/'worker_result_v1.json').exists() else None
            attempted=None
            bounded_json(root/'failure_summary_v1.json',dict(status='RESTORE_PROBE_STOP_NO_AUTOMATIC_RETRY',failure=dict(type=type(exc).__name__,message=str(exc)),
                attempted_fields=w['attempted_fields'] if w is not None else None,completed_phases=len(w['phases']) if w is not None else None,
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
