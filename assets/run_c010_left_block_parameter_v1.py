"""One new left-arm40:50 parameter derivative; reuse six saved gradients."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import math

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding,make_token,python_command,await_release,WindowsJob,supervise_stage,watchdog
from utils.c010_pinned_output_scan_v2 import FastCompletedSampleGuard as Guard
from utils.c010_left_block_parameter_worker_v1 import run as worker
from assets import run_c010_range_finite_inference_v2 as PREVIOUS

DEFAULT=ROOT/'logs/c010_left_block_parameter_runtime_20261026/disabled_protocol_v1.json'
CPU=ROOT/'logs/c010_left_block_amplitude_CPU_20261026/CPU_result_v1.json'
FINITE=ROOT/'logs/c010_range_finite_v2_real_20261025T220637Z'
OLD_GRAD=ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z/actual_run'
RIGHT=ROOT/'logs/c010_right_block_parameter_real_20261025T223048Z/actual_run'
PROJECTED=ROOT/'logs/c010_projected_finite_real_20261025T224648Z'
FLAGS=('execution_enabled','execution_ready')
OBS=('range','jerk_left','jerk_right','jerk_right_hand','arm_pose')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build(path):
    p=PREVIOUS.build(path);cpu=read(CPU)
    require(cpu['status']=='LEFT_ARM40_50_AMPLITUDE_AND_JOINT_KKT_CPU13_PASS_NOT_PARAMETER_VJP' and cpu['check_count']==13,'New left scalar and simultaneous constraint CPU proof')
    for b in cpu['source_bindings']:require(file_binding(b['path'])==b,'Frozen new cost math sources')
    previous=read(OLD_GRAD/'worker_result_v1.json')
    require(previous['all_states_unchanged'] and previous['restored_parameter_hash']==p['expected_original_parameter_hash'],'Existing gradients at the same immutable point')
    p['finite_witness_point_package_binding']=p.pop('point_package_binding')
    p['finite_witness_rule_binding']=p.pop('rule_binding')
    for k in ('points','candidate','point_parameter_hashes','preparation_binding'):p.pop(k)
    p.update(schema='c010_left_block_parameter_protocol_v1',AD=1,model_parameter_VJPs=1,temporary_finite_parameter_points=0,parameter_perturbations=0,
        field_cap=2400,forward_fields=1600,rematerialization_field_cap=800,
        budget=dict(field_cap=2400,full_graphs=1,model_parameter_VJPs=1,committed_updates=0,parameter_perturbations=0),
        old_parameter_gradients_binding=previous['derivatives_binding'],
        finite_sideband_binding=file_binding(FINITE/'native_arm_amplitude_sideband_v1.json'),
        finite_legacy_readback_binding=file_binding(FINITE/'native_amplitude_legacy_readback_v1.json'),
        original_projection_research_binding=file_binding(ROOT/'assets/experimental_activity_cotangent_projection_e293_v1.py'))
    p['limits'].update(worker_seconds=360,watchdog_seconds=420,owner_seconds=480)
    right=read(RIGHT/'worker_result_v1.json')
    require(right['all_states_unchanged'] and read(RIGHT/'generation_receipt_v1.json')['source_parameter_hash']==p['expected_original_parameter_hash'],'Reuse measured right normal at same point')
    projected=read(PROJECTED/'enabled_protocol_v1.json')
    p.update(right_parameter_gradient_binding=right['gradient_binding'],
        projected_point_package_binding=projected['point_package_binding'],
        projected_amplitude_readback_binding=file_binding(PROJECTED/'actual_run/native_amplitude_readback_v1.json'))
    paths=[Path(__file__),ROOT/'utils/c010_left_block_parameter_worker_v1.py',ROOT/'utils/c010_left_block_amplitude_v1.py',
        ROOT/'assets/verify_c010_left_block_amplitude_v1.py',CPU,FINITE/'final_handoff_v1.json',p['old_parameter_gradients_binding']['path'],
        p['finite_sideband_binding']['path'],p['finite_legacy_readback_binding']['path'],p['original_projection_research_binding']['path']]
    paths += [ROOT/'utils/c010_joint_arm_constraints_v1.py',p['right_parameter_gradient_binding']['path'],RIGHT/'worker_result_v1.json',
        RIGHT/'generation_receipt_v1.json',p['projected_point_package_binding']['path'],p['projected_amplitude_readback_binding']['path']]
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+[file_binding(x) for x in paths]}.values())
    return p


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Exact one-cost parameter protocol')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed execution flags')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen one-cost sources')
    return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'One-cost VJP disabled before resources/model/child')
    require(p==load(p['protocol_file']) and file_binding(scope['path'])==scope,'Exact protocol and independent single-use scope')
    s=read(scope['path'])
    require(s['schema']=='c010_left_block_parameter_start_v1' and s['source']=='direct_user_message' and bool(s['user_instruction'])
        and s['intent']=='one_W544_left_arm40_50_amplitude_parameter_VJP_zero_update' and s['protocol_sha256']==digest(p)
        and s['field_cap']==2400 and s['model_parameter_VJPs']==1 and s['committed_updates']==s['parameter_perturbations']==0
        and s['limits']==p['limits'] and s['allow_retry'] is s['allow_extension'] is False,'One new local constraint gradient only')


def readback(p,root):
    import numpy as np
    from utils.c010_left_block_amplitude_v1 import numpy_cost
    from utils.c010_arm_zero_update_pipeline import _verify_arrays
    w=read(root/'worker_result_v1.json');token=read(root/'owner_token_v1.json')
    require(w['failure'] is None and w['protocol_sha256']==digest(p)==token['protocol_sha256'] and w['attempt_nonce']==token['nonce']
        and 1600<w['fields']<=2400 and w['model_parameter_VJPs']==1 and w['all_states_unchanged'] and w['committed_updates']==0,'Completed immutable one-cost VJP')
    b=w['gradient_binding'];require(file_binding(b['path'])==b,'Exact archived new gradient')
    with np.load(b['path'],allow_pickle=False) as z:cost=[z[k].astype(np.float64) for k in ('DC','AC')]
    require(all(a.shape==(24,65 if i==0 else 64) and np.isfinite(a).all() for i,a in enumerate(cost)),'Full3096 finite parameter derivative')
    generation=read(w['generation_binding']['path']);require(generation['source_parameter_hash']==p['expected_original_parameter_hash'] and generation['same_point_forward_exact'],'Same W544 parameter point')
    b=generation['arrays_binding'];require(file_binding(b['path'])==b,'Exact complete new graph output')
    with np.load(b['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    require(_verify_arrays(arrays,np)==generation['protection'],'Saved history and protection')
    b=p['target_archive_binding'];require(file_binding(b['path'])==b,'Same saved TRAIN target')
    with np.load(b['path'],allow_pickle=False) as z:
        require(np.array_equal(z['candidate'],arrays['candidate_committed']),'Same old baseline and new graph output')
        native=numpy_cost(arrays['candidate_committed'],z['target'],z['mean'],z['std'])
    before=read(root/'cost_before_VJP_v1.json');require(abs(before['scalar']-native['error'])<=2e-6,'FP32 new scalar equals independent original metric')
    b=p['old_parameter_gradients_binding'];require(file_binding(b['path'])==b,'Five existing parameter gradients unchanged')
    with np.load(b['path'],allow_pickle=False) as z:old={name:[z[name+'_'+k].astype(np.float64) for k in ('DC','AC')] for name in OBS}
    flatten=lambda blocks:np.concatenate([a.ravel() for a in blocks])
    c=flatten(cost);g=flatten(old['range']);norm=float(np.linalg.norm(g));unit=-g/norm
    b=p['finite_witness_point_package_binding'];require(file_binding(b['path'])==b,'Existing actual FP32 finite points')
    with np.load(b['path'],allow_pickle=False) as z:
        dp=flatten([z['plus_'+k].astype(np.float64)-z['baseline_'+k].astype(np.float64) for k in ('DC','AC')])
        dm=flatten([z['minus_'+k].astype(np.float64)-z['baseline_'+k].astype(np.float64) for k in ('DC','AC')])
    witness=read(p['finite_sideband_binding']['path']);row=next(x for x in witness['rows'] if x['group']=='left_arm' and x['start']==40 and x['stop']==50)
    observed=row['absolute_GT_errors_radians']['plus']-row['absolute_GT_errors_radians']['minus']
    predicted=math.fsum(float(a)*float(b) for a,b in zip(c,dp-dm))
    rule=read(p['finite_witness_rule_binding']['path'])['numeric_gate'];tau=rule['tau_absolute']+rule['tau_relative']*native['error']
    limit=2*tau+rule['central_remainder_relative']*abs(predicted);consistent=abs(predicted)>rule['span_resolution_factor']*2*tau and abs(observed-predicted)<=limit
    cn=float(np.linalg.norm(c));require(cn>0,'Nonzero actual local cost normal')
    b=p['projected_point_package_binding'];require(file_binding(b['path'])==b,'Frozen right-constrained finite points')
    with np.load(b['path'],allow_pickle=False) as z:
        span2=flatten([z['plus_'+k].astype(np.float64)-z['minus_'+k].astype(np.float64) for k in ('DC','AC')])
    b=p['projected_amplitude_readback_binding'];require(file_binding(b['path'])==b,'Frozen transferred-cost reading')
    row2=next(x for x in read(b['path'])['rows'] if x['group']=='left_arm' and x['start']==40 and x['stop']==50)
    observed2=row2['absolute_GT_errors_radians']['plus']-row2['absolute_GT_errors_radians']['minus']
    predicted2=math.fsum(float(a)*float(b) for a,b in zip(c,span2))
    limit2=2*tau+rule['central_remainder_relative']*abs(predicted2)
    consistent2=abs(predicted2)>rule['span_resolution_factor']*2*tau and abs(observed2-predicted2)<=limit2
    b=p['right_parameter_gradient_binding'];require(file_binding(b['path'])==b,'Reuse actual right gradient without VJP')
    with np.load(b['path'],allow_pickle=False) as z:right=flatten([z[k].astype(np.float64) for k in ('DC','AC')])
    require(right.shape==c.shape and np.isfinite(right).all(),'Same full parameter coordinates')
    projection=None;direction_binding=None;benefits=False
    slopes=lambda d:{**{name:float(flatten(gg)@d) for name,gg in old.items()},'right_arm40_50_amplitude_error':float(right@d),'left_arm40_50_amplitude_error':float(c@d)}
    if consistent and consistent2:
        from utils.c010_joint_arm_constraints_v1 import project
        projected,proof=project(-g,np.stack((right,c)))
        pn=float(np.linalg.norm(projected));candidate=projected/pn;new_slopes=slopes(candidate)
        benefits=all(new_slopes[name]<0 for name in OBS)
        if benefits:
            direction_path=root/'joint_projected_local_direction_v1.npz'
            with direction_path.open('xb') as f:np.savez_compressed(f,DC=candidate[:24*65].reshape(24,65),AC=candidate[24*65:].reshape(24,64))
            direction_binding=file_binding(direction_path)
        projection=dict(**proof,normal_order=['right_arm40:50','left_arm40:50'],normal_cosine=float(c@right)/(cn*float(np.linalg.norm(right))),
            original_unit_slopes=slopes(unit),joint_projected_unit_slopes=new_slopes,
            five_benefits_retained=benefits,retained_direction_L2_fraction=pn/norm,direction_binding=direction_binding,
            finite_joint_direction_evaluated=False,full_native14_nonregression_established=False)
    payload=dict(status=('LEFT_REAL_GRADIENT_JOINT_TWO_COST_FIRST_ORDER_SUPPORTED' if benefits else
        'LEFT_REAL_GRADIENT_JOINT_NO_FIVE_BENEFIT_DIRECTION' if consistent and consistent2 else 'LEFT_REAL_GRADIENT_FINITE_WITNESS_DISAGREEMENT'),
        cost_parity=dict(FP32=before['scalar'],CPU=native['error']),
        finite_witness=dict(observed_span=observed,predicted_span=predicted,absolute_error=abs(observed-predicted),limit=limit,consistent=consistent),
        transferred_cost_witness=dict(observed_span=observed2,predicted_span=predicted2,absolute_error=abs(observed2-predicted2),limit=limit2,consistent=consistent2),
        cost_gradient_L2=cn,original_unit_cost_slope=float(c@unit),projection=projection,
        new_model_calls=0,model_parameter_VJPs_in_readback=0,cached_TRAIN_target_archive_parses=1,original_label_payload_reads=0,committed_updates=0,
        training_admitted=False,default_promotion=False,full_quality_evaluated=False,
        source_bindings=[file_binding(__file__),w['gradient_binding'],p['old_parameter_gradients_binding'],p['finite_sideband_binding'],
            p['right_parameter_gradient_binding'],p['projected_point_package_binding'],p['projected_amplitude_readback_binding'],file_binding(ROOT/'utils/c010_joint_arm_constraints_v1.py')])
    bounded_json(root/'CPU_readback_v1.json',payload);return payload


def run(p,out,scope):
    admit(p,scope);require('torch' not in sys.modules,'CPU-only native owner before worker')
    import psutil
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())<<20
    require(free>=p['limits']['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes']
        and psutil.disk_usage(str(ROOT)).free>=p['limits']['minimum_free_output_disk_bytes'],'Original zero-update resource floors')
    used=Path(scope['path']);bounded_json(used.with_name(used.name+'.used.json'),dict(scope=scope,automatic_retry=False))
    root=Path(out).resolve();root.mkdir(exist_ok=False)
    token=make_token(root,dict(protocol_sha256=digest(p),limits=p['limits']));token.update(protocol_file=p['protocol_file'],launch_scope=scope)
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    def command(kind):return python_command(__file__,['--'+kind,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    job=WindowsJob(token['job_name']);guard=Guard(token,job);watch=None;failure=None;decision=None
    try:
        with (root/'watchdog_stdout.txt').open('x') as stdout,(root/'watchdog_stderr.txt').open('x') as stderr:
            watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        supervise_stage(command('worker'),'worker',token,path,job,cwd=ROOT,guard=guard)
        start=time.monotonic();decision=readback(p,root)
        require(time.monotonic()-start<p['limits']['CPU_scoring_seconds'],'CPU finite readback deadline')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Watchdog timeout')
        job.close();bounded_json(root/'lifecycle_v1.json',dict(failure=failure,resources_closed=not remaining and watch is not None and watch.returncode==0,
            remaining_job_PIDs=remaining,owner_seconds=time.monotonic()-token['start'],peak_job_RSS_bytes=guard.peak_RSS,automatic_retry=False,queued_actions=[]))
    require(failure is None and read(root/'lifecycle_v1.json')['resources_closed'],'Finite inference stopped; no automatic retry')
    require(time.monotonic()<token['owner_deadline'],'Original owner publication deadline')
    bounded_json(root/'completion_v1.json',dict(status='SINGLE_BLOCK_PARAMETER_VJP_COMPLETE_NOT_QUALITY_OR_TRAINING',
        fields=read(root/'worker_result_v1.json')['fields'],field_cap=2400,AD=1,committed_updates=0,optimizer_instances=0,model_parameter_VJPs=1,parameter_perturbations=0,
        local_decision=decision,training_target_archive_reads=2,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        original_model_preserved=True,resources_closed=True,quality_evaluated=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json')]))
    print(dict(status='SINGLE_BLOCK_PARAMETER_VJP_COMPLETE',local_decision=decision['status'],committed_updates=0),flush=True)


def child(p,path,sha):
    require(all(p[k] is True for k in FLAGS),'Disabled before stage handshake')
    token=await_release(path,sha,'worker');admit(p,token['launch_scope'])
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
        DEFAULT.parent.mkdir(exist_ok=False);bounded_json(DEFAULT,build(DEFAULT));load();print('ONE_BLOCK_PARAMETER_VJP_PREPARED_DISABLED')
    else:
        p=load(args.protocol)
        if args.run:run(p,args.out,file_binding(args.scope))
        elif args.worker:child(p,args.token,args.token_sha)
        else:bounded_json(Path(args.token).parent/'watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
