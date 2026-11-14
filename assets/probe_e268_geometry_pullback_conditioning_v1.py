# -*- coding: utf-8 -*-
"""Isolate the original8 endpoint backward on actual archived Scott output."""
from pathlib import Path
import hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME=common.BASE,common.UUID,common.GPU_NAME
NS='logs/e268_geometry_pullback_conditioning_20261013';OUT=ROOT/NS
SOURCE='assets/probe_e268_geometry_pullback_conditioning_v1.py'
OLD='logs/rollout_component_diagnostic_remote_20261011/collected_v1/run/component_evidence'
PROTO='bvh_output/root_motion_validation/principal_v5_temporalA/rollout_component_diagnostic_v1'


def export_bytes():return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file()) if OUT.exists() else 0
def load(name):return json.loads((OUT/name).read_bytes())
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<=2<<20 and export_bytes()+len(raw)+(1<<20)<=8<<20,'Bounded export metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']


def prepare():
    import subprocess
    common.framework_free();require(not OUT.exists(),'Fresh geometry audit namespace')
    prior='logs/e267_shared_operator_cuts_20261013';old=json.loads((ROOT/prior/'protocol_v1.json').read_bytes())
    actual=json.loads((ROOT/prior/'actual_outcome_v1.json').read_bytes())
    require(actual['status']=='COMPLETE_SHARED_OPERATOR_CUTS_DIAGNOSIS' and not actual['errors'],'Completed actual operator cuts')
    materials=list(old['materials'])
    materials.append(dict(role='physical_cut_gradients',**snapshot(prior+'/physical_cut_gradients_v1.npz')))
    materials.append(dict(role='physical_cut_report',**snapshot(prior+'/worker_physical_result.json')))
    for row in materials:verify(dict(binding=row['binding'],identity=row['identity']))
    helpers=['utils/rollout_objectives.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py']
    paths=set(common.HELPERS)|{SOURCE,'assets/probe_e250_cold_sampling_cost_v2.py'}|set(helpers)
    sources=[snapshot(x) for x in sorted(paths)]
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    protected=[snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/prior).iterdir()) if x.is_file()]
    protected.append(snapshot('article/thesis_draft.md'))
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(inventory.returncode==0,'Physical GPU inventory');gpu=[x.strip() for x in inventory.stdout.decode('utf8').strip().split(',')]
    require(gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=1024,'Bound GPU for geometry-only audit')
    OUT.mkdir();save('protocol_v1.json',dict(status='FROZEN_POINTWISE_ROTATION_JACOBIAN_AND_ACTUAL_PULLBACK',sources=sources,materials=materials,protected=protected,
        original_case=old['original_case'],order=['jacobian'],input_shape=[1,60,192],jacobian_shape=[1,60,47,9,3],
        axis_angle_channels=141,face_channels=51,all_frames_and_joints=True,pointwise_coloring_VJPs=9,
        direct_pullback_VJPs=2,coefficient=.125,gradient_atol=old['gradient_atol'],gradient_rtol=old['gradient_rtol'],
        pointwise_assumption='The bound _physical only broadcasts constant per-channel stats and converts each axis-angle3 independently to matrix3x3; nine output-cell sums color independent blocks.',
        exact_math_Jacobian_claim=False,float64_dot_scope='Diagnostic sums of actual float32 autograd Jacobian and float32 cotangents; not a high-precision or exact derivative oracle',
        posthoc_exemplar=dict(frame=23,joint_index=27,joint='LArm1',axis=0,normalized_channel=81),
        owner_seconds=180,worker_seconds=60,watchdog_seconds=75,host_rss_bytes=2<<30,cuda_allocated_bytes=512<<20,
        export_bytes=8<<20,reserve_bytes=1<<20,gpu_uuid=UUID,gpu_name=GPU_NAME,
        model_calls=0,parameter_VJPs=0,checkpoint_deserialization=False,optimizer_updates=0,training_authorized=False,
        training_admission='NO_GO',old_RK4_gradient_gates_complete='0/2 unchanged',quality='NOT_EVALUATED',independent_review=False,
        preflight_GPU=inventory.stdout.decode('utf8')))
    print('PREPARED_E268_REAL_GEOMETRY_JACOBIAN_AUDIT')


def run():
    import subprocess
    common.framework_free();p=load('protocol_v1.json')
    for row in p['sources']:verify(row)
    require(not (OUT/'run_consumed_v1.json').exists(),'One execution, no automatic retry')
    qpc,jobs,closer,support=common.helpers();clock=qpc.clock_module().NativeQPC();first=clock.sample();birth,birth_seconds=common.native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=p['owner_seconds'])
    save('run_consumed_v1.json',dict(pid=os.getpid(),native_birth_100ns=birth,descriptor=descriptor,attempt=1,automatic_retries=0))
    active=None;job=None;construction_error=None;errors=[];results=[];peak=0;last=first['tick'];cleanup=None;began=time.monotonic()
    def budget():
        nonlocal peak,last
        now=clock.sample();tick=qpc.require_domain(descriptor,now);require(last<=tick<descriptor['owner_deadline_tick'],'Original owner QPC deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP requested')
        if job is not None:
            members=job.members();require(len(members)<=3,'Bounded owned processes');rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss);require(rss<=p['host_rss_bytes'],'Owned tree RSS cap')
        require(export_bytes()+p['reserve_bytes']<=p['export_bytes'],'Original output reserve')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as e:construction_error=e;raise
        for device in p['order']:
            budget();start=clock.sample();command=[BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker',device]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            with (OUT/f'{device}_stdout.txt').open('xb') as stdout,(OUT/f'{device}_stderr.txt').open('xb') as stderr:
                active=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=4)
                save(f'request_{device}.json',dict(worker_pid=active.pid,parent_pid=os.getpid(),device=device,descriptor=descriptor,
                    case_start_sample=start,case_deadline_tick=min(descriptor['owner_deadline_tick'],start['tick']+p['worker_seconds']*start['frequency_hz']),
                    command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
                job.attach_and_resume(active)
                while active.poll() is None:
                    budget();now=clock.sample();require(now['tick']<start['tick']+p['watchdog_seconds']*now['frequency_hz'],'Original worker watchdog');time.sleep(.1)
                require(active.returncode==0,'Actual endpoint worker completed')
                signal=support.wait_original_process_signal(active,time.monotonic()+2);close=closer.close_original_popen_handle(active);active=None
                require(close['physical_handle_closed'] and close['primary_failure'] is None,'Physical original handle closed')
                result=load(f'worker_{device}_result.json');require(result['status']=='COMPLETE_REAL_GEOMETRY_PULLBACK_AUDIT' and result['model_calls']==0,'Exact endpoint-only observation')
                require(snapshot(result['gradient_arrays_binding']['path'])['binding']==result['gradient_arrays_binding'],'Complete actual endpoint gradient artifact')
                result.update(parent_popen_close=close,parent_process_signal_wait=signal);results.append(result)
        budget()
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if construction_error is not None:
            try:job=jobs.recover_failed_job(construction_error)
            except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
        if job is not None:cleanup=support.cleanup_original(active,job,closer.close_original_popen_handle,lambda stage,e:errors.append(dict(stage=stage,type=type(e).__name__,message=str(e))))
    if cleanup is None or not cleanup['job_empty'] or not (cleanup['job_close'] or {}).get('closed') or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Owned resources must close'))
    for row in p['sources']+p['protected']:
        try:verify(row)
        except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    status='COMPLETE_REAL_GEOMETRY_PULLBACK_AUDIT' if not errors and len(results)==len(p['order']) else 'FAIL_REAL_GEOMETRY_PULLBACK_AUDIT'
    summary=dict(status=status,results=results,errors=errors,owned_cleanup=cleanup,owner_descriptor=descriptor,peak_tree_RSS_bytes=peak,outer_elapsed_seconds=time.monotonic()-began,
        model_calls=0,new_parameter_vjps=0,optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',independent_review=False,old_RK4_gradient_gates_complete='0/2 unchanged')
    print(json.dumps(dict(status=status,binding=save('actual_outcome_v1.json',summary),errors=errors)));return 0 if not errors else 1


def worker(label):
    p=load('protocol_v1.json');request=load(f'request_{label}.json')
    require(label=='jacobian' and os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'] and sys.argv==request['command'][6:],'Original direct worker identity and argv')
    qpc,unused,unused,unused=common.helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
    def budget():
        nonlocal last
        now=clock.sample();tick=qpc.require_domain(request['descriptor'],now);require(last<=tick<request['case_deadline_tick'],'Original QPC worker deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['cuda_allocated_bytes'],'CUDA allocator cap')
    for row in p['sources']+p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch as actual_torch
    torch=actual_torch
    require(str(torch.__version__)=='2.1.0+cu121' and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Actual same GPU runtime')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(p['cuda_allocated_bytes']/torch.cuda.get_device_properties(0).total_memory)
    rows={x['binding']['path']:x for x in p['sources']};leaves={x[:-3].replace('/','.'):x for x in rows if x.startswith(('utils/','datasets/')) and not x.endswith('/__init__.py')};executed=[]
    for package in ('utils','datasets'):
        require(package not in sys.modules,'Fresh namespace');m=types.ModuleType(package);m.__path__=[];m.__package__=package;m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];verify(rows[path],budget);module.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),module.__file__,'exec',dont_inherit=True),module.__dict__);verify(rows[path],budget);executed.append(path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            require(name in leaves and target is None,'Bound helper imports only')
            return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder());obj=importlib.import_module('utils.rollout_objectives')
    materials={x['role']:x['binding']['path'] for x in p['materials']}
    generated=np.load(ROOT/materials['generated'],allow_pickle=False)
    with np.load(ROOT/materials['bank'],allow_pickle=False) as z:stats={k:z[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std')}
    with np.load(ROOT/materials['physical_cut_gradients'],allow_pickle=False) as z:cut={k:z[k].copy() for k in ('joint__rotation','reference__rotation','joint__face','reference__face','lifted_joint','lifted_reference')}
    keyword=dict(mean_axis_angle=stats['aa_mean'],std_axis_angle=stats['aa_std'],face_mean=stats['face_mean'],face_std=stats['face_std'])
    x=torch.from_numpy(generated.copy()).to('cuda:0').requires_grad_(True);rotation,face=obj._physical(x,**keyword)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=clock.sample();jacobian=[]
    for row in range(3):
        for col in range(3):
            budget();g=torch.autograd.grad(rotation[...,row,col].sum(),x,retain_graph=True)[0]
            require(bool((g[...,141:]==0).all()),'Rotation map independent of face channels')
            jacobian.append(g[...,:141].reshape(1,60,47,3).detach().cpu().numpy().copy())
    arrays={'pointwise_Jacobian':np.stack(jacobian,axis=-2)}
    require(list(arrays['pointwise_Jacobian'].shape)==p['jacobian_shape'],'Complete9-by3 blocks for all2820 rotations')
    for method in ['joint','reference']:
        seed_rotation=torch.from_numpy(cut[method+'__rotation'].copy()).to('cuda:0');seed_face=torch.from_numpy(cut[method+'__face'].copy()).to('cuda:0')
        g=torch.autograd.grad((rotation,face),x,grad_outputs=(seed_rotation,seed_face),retain_graph=method=='joint')[0]
        arrays['direct_'+method]=g.detach().cpu().numpy().copy()
        require(np.array_equal(arrays['direct_'+method],cut['lifted_'+method]),'Independent actual geometry pullback exactly replays E267')
    torch.cuda.synchronize();end=clock.sample();require(all(np.isfinite(v).all() for v in arrays.values()),'Finite actual Jac/pullbacks')
    path=OUT/'geometry_arrays_v1.npz';require(not path.exists(),'Exclusive publication');np.savez_compressed(path,**arrays)
    require(export_bytes()+(1<<20)<=8<<20,'Export reserve');budget()
    # This dot uses measured float32 Jacobian entries, not exact derivatives.
    j=arrays['pointwise_Jacobian'].astype(np.float64);observations={};dot_arrays={}
    for method in ['joint','reference']:
        seed=cut[method+'__rotation'].astype(np.float64).reshape(1,60,47,9)
        terms=seed[...,None]*j;dot=terms.sum(axis=-2);absolute=abs(terms).sum(axis=-2)
        dot_arrays[method]=np.concatenate((dot.reshape(1,60,141),cut[method+'__face'].astype(np.float64)*stats['face_std'].astype(np.float64)),axis=-1)
        frame,joint,axis=23,27,0
        local_terms=terms[0,frame,joint,:,axis];net=float(dot[0,frame,joint,axis])
        observations[method]=dict(exemplar=p['posthoc_exemplar'],terms=local_terms.tolist(),sum_float64=net,
            sum_abs_float64=float(absolute[0,frame,joint,axis]),cancellation_ratio=None if net==0 else float(absolute[0,frame,joint,axis]/abs(net)),
            actual_GPU_pullback=float(arrays['direct_'+method][0,frame,joint*3+axis]),
            float64_dot_minus_actual_GPU=float(net-arrays['direct_'+method][0,frame,joint*3+axis]),
            all_dot_values_finite=bool(np.isfinite(dot_arrays[method]).all()))
    delta=cut['joint__rotation'].astype(np.float64)-cut['reference__rotation'].astype(np.float64)
    local=delta[0,23,27].reshape(9);ref=cut['reference__rotation'][0,23,27].reshape(9).astype(np.float64)
    permitted=p['gradient_atol']+p['gradient_rtol']*abs(ref)
    observations['seed_exemplar']=dict(reference_matrix_cotangent=ref.tolist(),joint_minus_reference=local.tolist(),allowed=permitted.tolist(),
        all9_matrix_entries_within_tolerance=bool((abs(local)<=permitted).all()),
        difference_projected_by_measured_Jacobian=float((local*j[0,23,27,:,0]).sum()),
        actual_direct_pullback_difference=float(arrays['direct_joint'][0,23,81]-arrays['direct_reference'][0,23,81]))
    require(not any(n.split('.')[0]=='models' for n in sys.modules),'No model imports')
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    result=dict(status='COMPLETE_REAL_GEOMETRY_PULLBACK_AUDIT',device='gpu',label=label,case=p['original_case'],gradient_arrays_binding=snapshot(NS+'/'+path.name)['binding'],
        observations=observations,Jacobian_blocks=2820,Jacobian_entries=76140,all_frames_and_joints=True,
        actual_Jacobian_VJPs=9,actual_direct_pullback_VJPs=2,pullbacks_exactly_replay_E267=True,
        start=start,end=end,geometry_seconds=(end['tick']-start['tick'])/end['frequency_hz'],CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        exact_Jacobian_or_math_gradient_oracle=False,model_calls=0,parameter_VJPs=0,checkpoint_deserialization=False,optimizer_updates=0,
        training_authorized=False,quality='NOT_EVALUATED',source_modules_executed=executed,independent_review=False,old_RK4_gradient_gates_complete='0/2 unchanged')
    torch.cuda.empty_cache();torch.cuda.synchronize();save('worker_jacobian_result.json',result)
    print(json.dumps(dict(status=result['status'],observations=observations)));return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_REAL_GEOMETRY_PULLBACK')


