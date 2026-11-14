"""Three identical W544 TRAIN-source chains and five parameter VJPs, zero updates.

Existing graph_session, restore, native owner/Job/watchdog and resource scanner
are reused. No optimizer, parameter perturbation, coefficient search or retry.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding,make_token,python_command,await_release,WindowsJob,supervise_stage,watchdog,Identity
from utils.c010_pinned_output_scan_v2 import FastCompletedSampleGuard as Guard
from utils import c010_W544_quality_contract_v1 as Q
from utils.c010_forearm_range_label_contract_v1 import checked_training_binding
DEFAULT=ROOT/'logs/c010_forearm_range_parameter_runtime_v5_20261026/disabled_protocol_v5.json'
OLDQ=ROOT/'logs/c010_W544_quality_real_20261025T181929Z/enabled_protocol_v1.json'
CPU=ROOT/'logs/c010_forearm_range_live_CPU_20261026/CPU_result_v1.json'
LABEL_CPU=ROOT/'logs/c010_forearm_range_label_repair_20261026/CPU_result_v1.json'
CONTEXT_CPU=ROOT/'logs/c010_forearm_range_grad_context_CPU_20261026/CPU_result_v1.json'
PREVIOUS=ROOT/'logs/c010_forearm_range_parameter_v3_real_20261025T204925Z/actual_run'
FLAGS=('execution_enabled','execution_ready')
OBS=('range','jerk_left','jerk_right','jerk_right_hand','arm_pose')
read=lambda path:json.loads(Path(path).read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


from assets import run_c010_forearm_range_parameter_v4 as V4
from utils.c010_forearm_range_split_worker_v1 import run as worker
PREPARATION=DEFAULT.parent/'split_schedule_preparation_v1.json'
FAILED=ROOT/'logs/c010_forearm_range_parameter_v4_real_20261025T210129Z'
CHAINS=[dict(index=0,observables=['range','jerk_left'],field_cap=3200),
        dict(index=1,observables=['jerk_right','jerk_right_hand'],field_cap=3200),
        dict(index=2,observables=['arm_pose'],field_cap=2400)]


def build(path):
    p=V4.build(path)
    prep=read(PREPARATION)
    require(prep['status']=='SPLIT_SCHEDULE_CPU_STATIC_PREPARATION_PASS_NOT_REAL_EXECUTION'
            and prep['chains']==CHAINS and prep['total_fields']==8800 and prep['model_VJPs']==5,'New split schedule preparation')
    for b in prep['source_bindings']:require(file_binding(b['path'])==b,'Bound split preparation sources')
    p.update(schema='c010_forearm_range_split_parameter_protocol_v1',chains=copy.deepcopy(CHAINS),per_chain_seconds=600,
        field_cap=8800,forward_fields=4800,rematerialization_field_cap=4000,
        label_policy='One TRAIN label parsed after first full generation; cached constant target used only in subsequent post-generation losses, never passed to conditions/noise/history.',
        derivative_persistence='Flush and fsync each derivative NPZ, then exclusively publish its bound receipt before the next VJP.',
        cross_chain_policy='Same W544 parameters, original source and fixed noise. Each complete candidate/reference must equal frozen v3 output exactly; these are repeated reads, not independent samples.')
    p['limits'].update(worker_seconds=900,watchdog_seconds=960,owner_seconds=1020)
    extra=[Path(__file__),ROOT/'utils/c010_forearm_range_split_worker_v1.py',PREPARATION,
        FAILED/'native_exit_audit_v1.json',FAILED/'actual_run/worker_failure_v1.json',FAILED/'actual_run/forward_complete_v1.json']
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+[file_binding(x) for x in extra]}.values())
    return p


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Exact fixed one-source derivative protocol')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed new execution flags')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen derivative source bytes')
    return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Parameter diagnostic disabled before resources/model/child')
    require(p==load(p['protocol_file']) and file_binding(scope['path'])==scope,'Exact saved protocol and separate scope')
    s=read(scope['path']);require(s['schema']=='c010_forearm_range_split_parameter_start_v1' and s['source']=='direct_user_message' and bool(s['user_instruction'])
        and s['intent']=='three_same_point_W544_chains_five_parameter_VJPs_zero_update'
        and s['protocol_sha256']==digest(p) and s['fields']==8800 and s['model_VJPs']==5 and s['updates']==0
        and s['limits']==p['limits'] and s['allow_retry'] is s['allow_extension'] is False,'One named bounded parameter diagnostic only')


def readback(p,root):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from utils.c010_forearm_cross_range_numpy_v1 import paired_training_discrepancy,features as range_features
    w=read(root/'worker_result_v1.json');forward=read(root/'forward_complete_v1.json')
    require(w['failure'] is None and w['actual_fields']==8800 and w['model_VJPs']==5 and w['label_payload_reads']==1 and w['all_states_unchanged'],'Full immutable worker before readback')
    for k in ('derivatives_binding','endpoint_binding'):require(file_binding(w[k]['path'])==w[k],'Exact worker arrays')
    with np.load(w['derivatives_binding']['path'],allow_pickle=False) as z:grad={name:[z[name+'_'+b].astype(np.float64) for b in ('DC','AC')] for name in OBS}
    require(all(a.shape==(24,65 if b==0 else 64) and np.isfinite(a).all() for gg in grad.values() for b,a in enumerate(gg)),'All five full3096 parameter derivatives')
    with np.load(w['endpoint_binding']['path'],allow_pickle=False) as z:
        aa=[(z[k][0,:,:141].astype(np.float64)*np.maximum(z['std'].astype(np.float64),.01)+z['mean'].astype(np.float64)).reshape(60,47,3) for k in ('candidate','target')]
        # Canonical arm positions are taken from the same bound metadata source.
        import ast
        tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text(encoding='utf-8'))
        names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
        ids=[i for i,n in enumerate(names) if n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
        Rs=[Rotation.from_rotvec(a[:,ids].reshape(-1,3)).as_matrix().reshape(60,8,3,3) for a in aa]
        canonical=[names[i] for i in ids]
        R=Rs[0];v=Rotation.from_matrix((R[:-1].swapaxes(-1,-2)@R[1:]).reshape(-1,3,3)).as_rotvec().reshape(59,8,3)*15
        J=np.diff(v,n=2,axis=0)*225;mask=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
        rms=lambda select:float(np.sqrt(np.mean(np.sum(J[mask][:,select]**2,axis=-1))))
        independent_range=[]
        for RR in Rs:
            rv=Rotation.from_matrix((RR[:,None].swapaxes(-1,-2)@RR[None,:]).reshape(-1,3,3)).as_rotvec().reshape(60,60,8,3)
            independent_range.append(range_features(np.sum(rv*rv,axis=-1),canonical))
        require(all(np.allclose(a,z[k],atol=2e-5,rtol=2e-5) for a,k in zip(independent_range,('predicted_features','target_features'))),'Actual new live features match independent SO3 CPU geometry')
        expected=dict(range=paired_training_discrepancy(*independent_range)['loss'],
            jerk_left=rms([i for i,n in enumerate(canonical) if n.startswith('L')]),jerk_right=rms([i for i,n in enumerate(canonical) if n.startswith('R')]),
            jerk_right_hand=rms([canonical.index('RHand')]),arm_pose=float(np.sqrt(np.mean(np.sum(Rotation.from_matrix((Rs[1].swapaxes(-1,-2)@Rs[0]).reshape(-1,3,3)).as_rotvec()**2,axis=-1)))))
    require(w['model_VJP_attempts']==5 and len(w['chains'])==3 and len(w['gradient_receipts'])==5,'All three chains and five durable reads')
    for i,(got,want) in enumerate(zip(w['chains'],p['chains'])):
        require(got['index']==want['index'] and got['fields']==want['field_cap'] and got['observables']==want['observables']
            and got['seconds']<p['per_chain_seconds'] and got['same_point_forward_exact'] and got['parameters_unchanged'],'Unchanged complete bounded chain')
        require(file_binding(got['forward_binding']['path'])==got['forward_binding'],'Frozen chain observation receipt')
        ff=read(got['forward_binding']['path'])
        require(ff['scalar_values']==forward['scalar_values'] and ff['identity']==forward['identity'] and ff['same_point_forward_exact'],'Same scalar point and identity')
        require(file_binding(ff['endpoint_binding']['path'])==ff['endpoint_binding'],'Exact same-point observation archive')
        with np.load(w['endpoint_binding']['path'],allow_pickle=False) as first,np.load(ff['endpoint_binding']['path'],allow_pickle=False) as current:
            require(set(first.files)==set(current.files) and all(np.array_equal(first[k],current[k]) for k in first.files),'All archived chain arrays exactly identical')
    for i,name in enumerate(OBS):
        row=read(root/f'derivative_{i:02d}.json');bb=row['vector_binding']
        require(row==w['gradient_receipts'][i] and row['observable']==name and row['VJP']==i+1
            and row['phase_fields']==dict(reference=0,candidate=800) and row['updates']==0,'Durable derivative receipt identity')
        require(file_binding(bb['path'])==bb,'Durable completed derivative source')
        with np.load(bb['path'],allow_pickle=False) as saved:
            require(set(saved.files)=={'DC','AC'} and all(np.array_equal(saved[b].astype(np.float64),grad[name][j]) for j,b in enumerate(('DC','AC'))),'Durable vectors exactly equal aggregate')
    parity={k:dict(live=forward['scalar_values'][k],CPU=expected[k],absolute_error=abs(forward['scalar_values'][k]-expected[k])) for k in OBS}
    require(all(v['absolute_error']<=2e-4+2e-5*abs(v['CPU']) for v in parity.values()),'FP32 actual observables match CPU physical values')
    directions={}
    for label,blocks in (('all',(0,1)),('DC_only',(0,)),('AC_only',(1,))):
        norm=math.sqrt(math.fsum(float(a*a) for b in blocks for a in grad['range'][b].flat))
        directions[label]=dict(range_gradient_L2=norm,parameter_update_applied=False,
            metric_slopes_per_parameter_L2={k:None if norm==0 else -math.fsum(float(a)*float(b) for j in blocks for a,b in zip(grad[k][j].flat,grad['range'][j].flat))/norm for k in OBS})
    bounded_json(root/'CPU_readback_v1.json',dict(status='SAVED_REAL_DERIVATIVES_AND_OBSERVABLES_READBACK_PASS',observable_parity=parity,directions=directions,
        new_model_calls=0,new_label_payload_reads=0,updates=0,source_binding=file_binding(__file__)))
    return directions


def run(p,out,scope):
    admit(p,scope);require('torch' not in sys.modules,'CPU-only native owner')
    import psutil
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())<<20
    require(free>=p['limits']['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'] and psutil.disk_usage(str(ROOT)).free>=1<<30,'Original zero-update resource floor')
    used=Path(scope['path']);bounded_json(used.with_name(used.name+'.used.json'),dict(scope=scope,automatic_retry=False))
    root=Path(out).resolve();root.mkdir(exist_ok=False);token=make_token(root,dict(protocol_sha256=digest(p),limits=p['limits']));token.update(protocol_file=p['protocol_file'],launch_scope=scope)
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    def command(kind):return python_command(__file__,['--'+kind,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    job=WindowsJob(token['job_name']);guard=Guard(token,job);watch=None;failure=None;directions=None
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        supervise_stage(command('worker'),'worker',token,path,job,cwd=ROOT,guard=guard)
        cpu_start=time.monotonic();directions=readback(p,root);require(time.monotonic()-cpu_start<p['limits']['CPU_scoring_seconds'],'CPU readback cap')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Watchdog timeout')
        job.close();bounded_json(root/'lifecycle_v1.json',dict(failure=failure,resources_closed=not remaining and watch is not None and watch.returncode==0,
            remaining_job_PIDs=remaining,owner_seconds=time.monotonic()-token['start'],peak_job_RSS_bytes=guard.peak_RSS,automatic_retry=False,queued_actions=[]))
    require(failure is None and read(root/'lifecycle_v1.json')['resources_closed'],'Fixed parameter diagnostic stopped; no automatic retry')
    require(time.monotonic()<token['owner_deadline'],'Original owner publication deadline')
    bounded_json(root/'completion_v1.json',dict(status='THREE_SAME_POINT_CHAINS_FIVE_PARAMETER_DIRECTIONS_COMPLETE_NOT_QUALITY_OR_TRAINING',
        fields=8800,model_VJPs=5,updates=0,optimizer_instances=0,training_label_payload_reads=1,development_label_payload_reads=0,sealed_label_payload_reads=0,
        directions=directions,resources_closed=True,quality_evaluated=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json')]))
    print(dict(status='THREE_SAME_POINT_CHAINS_FIVE_PARAMETER_DIRECTIONS_COMPLETE_NOT_QUALITY_OR_TRAINING',updates=0),flush=True)


def child(p,path,sha):
    require(all(p[k] is True for k in FLAGS),'Disabled before stage handshake');token=await_release(path,sha,'worker');admit(p,token['launch_scope'])
    require(token['protocol_sha256']==digest(p) and token['limits']==p['limits'],'Exact worker identity and budget')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=Guard(token,job);last=[0.]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Absolute worker deadline/STOP')
        if now-last[0]>=.25:guard.sample();last[0]=now
        t=sys.modules.get('torch')
        if t is not None and t.cuda.is_initialized():require(t.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and t.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Original zero-update GPU caps')
    try:worker(p,token,check)
    finally:job.close()


if __name__=='__main__':
    a=argparse.ArgumentParser();g=a.add_mutually_exclusive_group(required=True)
    for mode in ('prepare','run','worker','watchdog'):g.add_argument('--'+mode,action='store_true')
    for name in ('protocol','out','scope','token'):a.add_argument('--'+name,type=Path)
    a.add_argument('--token-sha');args=a.parse_args()
    if args.prepare:
        require(DEFAULT.parent.is_dir() and PREPARATION.is_file(),'CPU schedule preparation required');bounded_json(DEFAULT,build(DEFAULT));load();print('NEW_SPLIT_PARAMETER_DIAGNOSTIC_PREPARED_DISABLED')
    else:
        p=load(args.protocol)
        if args.run:run(p,args.out,file_binding(args.scope))
        elif args.worker:child(p,args.token,args.token_sha)
        else:bounded_json(Path(args.token).parent/'watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
