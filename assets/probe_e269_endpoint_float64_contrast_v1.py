# -*- coding: utf-8 -*-
"""Isolate the original8 endpoint backward on actual archived Scott output."""
from pathlib import Path
import hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME=common.BASE,common.UUID,common.GPU_NAME
NS='logs/e269_endpoint_float64_contrast_20261013';OUT=ROOT/NS
SOURCE='assets/probe_e269_endpoint_float64_contrast_v1.py'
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
    common.framework_free();require(not OUT.exists(),'New float64 diagnosis namespace')
    prior='logs/e266_saved_endpoint_vjps_20261013';p=json.loads((ROOT/prior/'protocol_v1.json').read_bytes())
    materials=list(p['materials']);materials.append(dict(role='old_float32_gradients',**snapshot(prior+'/gpu_leaf_gradients_v1.npz')))
    for row in materials:verify(dict(binding=row['binding'],identity=row['identity']))
    helpers=['utils/rollout_objectives.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py']
    paths=set(common.HELPERS)|{SOURCE,'assets/probe_e250_cold_sampling_cost_v2.py'}|set(helpers)
    sources=[snapshot(x) for x in sorted(paths)]
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    protected=[snapshot(x.relative_to(ROOT).as_posix()) for old in (prior,'logs/e267_shared_operator_cuts_20261013','logs/e268_geometry_pullback_conditioning_20261013') for x in sorted((ROOT/old).iterdir()) if x.is_file()]
    protected.append(snapshot('article/thesis_draft.md'))
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(inventory.returncode==0,'Physical GPU inventory');gpu=[x.strip() for x in inventory.stdout.decode('utf8').strip().split(',')]
    require(gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=1024,'Bound GPU for precision contrast')
    OUT.mkdir();p.update(status='FROZEN_SAME_SAVED_OUTPUT_FLOAT64_ENDPOINT_CONTRAST',sources=sources,materials=materials,protected=protected,
        order=['gpu'],input_dtype='Original archived float32 values exactly cast to float64',autograd_dtype='float64',
        endpoint_reference_accumulation_dtype='CPU float64',owner_seconds=180,worker_seconds=60,watchdog_seconds=75,
        host_rss_bytes=2<<30,cuda_allocated_bytes=512<<20,export_bytes=8<<20,reserve_bytes=1<<20,
        same_physical_formula_and_component_coefficients=True,old_float32_gate_is_not_replaced=True,
        posthoc_precision_diagnostic=True,no_training_default_or_dtype_change=True,
        floor_semantics='Unchanged _physical clamp_min(.01) evaluated at float64; measure effective floor difference against float32. No stats files rewritten.',
        preflight_GPU=inventory.stdout.decode('utf8'))
    save('protocol_v1.json',p);print('PREPARED_E269_SAME_FORMULA_FLOAT64_CONTRAST')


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
                result=load(f'worker_{device}_result.json');require(result['status']=='COMPLETE_SAME_FORMULA_FLOAT64_DIAGNOSIS' and result['model_calls']==0,'Exact endpoint-only observation')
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
    status='COMPLETE_SAME_FORMULA_FLOAT64_DIAGNOSIS' if not errors and len(results)==len(p['order']) else 'FAIL_SAME_FORMULA_FLOAT64_DIAGNOSIS'
    summary=dict(status=status,results=results,errors=errors,owned_cleanup=cleanup,owner_descriptor=descriptor,peak_tree_RSS_bytes=peak,outer_elapsed_seconds=time.monotonic()-began,
        model_calls=0,new_parameter_vjps=0,optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',independent_review=False,old_RK4_gradient_gates_complete='0/2 unchanged')
    print(json.dumps(dict(status=status,binding=save('actual_outcome_v1.json',summary),errors=errors)));return 0 if not errors else 1


def worker(label):
    p=load('protocol_v1.json');request=load(f'request_{label}.json');require(label in p['order'],'Exact device case')
    require(os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'] and sys.argv==request['command'][6:],'Original worker identity/args')
    qpc,unused,unused,unused=common.helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
    def budget():
        nonlocal last
        now=clock.sample();tick=qpc.require_domain(request['descriptor'],now);require(last<=tick<request['case_deadline_tick'],'Worker QPC deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP requested')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['cuda_allocated_bytes'],'Actual CUDA allocator cap')
    for row in p['sources']+p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch as actual_torch
    torch=actual_torch;require(str(torch.__version__)=='2.1.0+cu121','Original local Torch runtime')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if label=='gpu':
        require(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Actual GPU identity')
        torch.cuda.set_per_process_memory_fraction(p['cuda_allocated_bytes']/torch.cuda.get_device_properties(0).total_memory)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    else:require(not torch.cuda.is_initialized(),'CPU case no CUDA initialization')
    rows={x['binding']['path']:x for x in p['sources']};leaves={x[:-3].replace('/','.'):x for x in rows if x.startswith(('utils/','datasets/')) and not x.endswith('/__init__.py')}
    executed=[]
    for package in ('utils','datasets'):
        require(package not in sys.modules,'Fresh package');m=types.ModuleType(package);m.__path__=[];m.__package__=package;m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];verify(rows[path],budget);module.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),module.__file__,'exec',dont_inherit=True),module.__dict__);verify(rows[path],budget);executed.append(path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            require(name in leaves and target is None,'Only unchanged bound endpoint leaves')
            return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder());objectives_module=importlib.import_module('utils.rollout_objectives')
    material={x['role']:x['binding']['path'] for x in p['materials']}
    generated=np.load(ROOT/material['generated'],allow_pickle=False);reference=np.load(ROOT/material['generated_reference'],allow_pickle=False)
    require(generated.shape==(1,60,192) and generated.dtype==np.float32 and np.array_equal(generated,reference),'Actual stored generated pair identity')
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={key:z[key].copy() for key in ('gt_normalized','aa_mean','aa_std','face_mean','face_std')}
    device=torch.device('cpu' if label=='cpu' else 'cuda:0');target=torch.from_numpy(bank['gt_normalized'][0,:60].copy()).unsqueeze(0).to(device,dtype=torch.float64)
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    losses_by_path={};arrays={};costs=[]
    for method in p['methods']:
        budget();prediction=torch.from_numpy(generated.copy()).to(device,dtype=torch.float64).requires_grad_(True)
        if label=='gpu':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=clock.sample();result=objectives_module.compute_rollout_objectives(prediction,target,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)
        losses=result['losses'];require(tuple(losses)==tuple(p['components']),'Original8 endpoint order')
        losses_by_path[method]={k:float(v.detach().cpu()) for k,v in losses.items()}
        if method=='joint_weighted_VJP':
            value=sum(losses[k]*.125 for k in p['components']);gradient=torch.autograd.grad(value,prediction)[0]
            arrays['joint']=gradient.detach().cpu().numpy().copy();vjps=1
        else:
            total=None
            for index,key in enumerate(p['components']):
                budget();gradient=torch.autograd.grad(losses[key],prediction,retain_graph=index<7)[0].detach().cpu()
                arrays[key]=gradient.numpy().copy()
                if total is None:total=gradient.clone().mul_(.125)
                else:total.add_(gradient,alpha=.125)
            arrays['reference']=total.numpy().copy();vjps=8
        if label=='gpu':torch.cuda.synchronize()
        end=clock.sample();costs.append(dict(method=method,VJP_count=vjps,start=start,end=end,elapsed_seconds=(end['tick']-start['tick'])/end['frequency_hz'],
            CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated() if label=='gpu' else 0))
        del prediction,result,losses,gradient
    require(losses_by_path[p['methods'][0]]==losses_by_path[p['methods'][1]],'Same local endpoint scalars')
    require(all(x.shape==(1,60,192) and x.dtype==np.float64 and np.isfinite(x).all() for x in arrays.values()),'All actual leaf gradients exported')
    ref=arrays['reference'].astype(np.float64);joint=arrays['joint'].astype(np.float64);diff=np.abs(ref-joint);allowed=p['gradient_atol']+p['gradient_rtol']*np.abs(ref);failure=diff>allowed
    flat=np.flatnonzero(failure);first=[dict(flat_index=int(i),reference=float(ref.ravel()[i]),joint=float(joint.ravel()[i]),difference=float(diff.ravel()[i]),allowed=float(allowed.ravel()[i])) for i in flat[:12]]
    grouped={}
    for name,sl in [('gesture',slice(0,141)),('face',slice(141,192))]:
        grouped[name]=dict(coordinates=int(failure[...,sl].size),over_original_tolerance=int(failure[...,sl].sum()),bitwise_different=int(np.count_nonzero(arrays['reference'][...,sl]!=arrays['joint'][...,sl])),max_abs=float(diff[...,sl].max()))
    output=OUT/f'{label}_leaf_gradients_v1.npz';require(not output.exists(),'Exclusive gradient export');np.savez_compressed(output,**arrays)
    budget();require(export_bytes()+(1<<20)<=8<<20,'Export cap')
    require(not any(k.split('.')[0]=='models' for k in sys.modules),'No model module imported')
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    report=dict(status='COMPLETE_SAME_FORMULA_FLOAT64_DIAGNOSIS',device=label,case=p['case'],input_coordinates=11520,gradient_array_count=len(arrays),
        endpoint_losses=losses_by_path[p['methods'][0]],old_scalar_differences={k:losses_by_path[p['methods'][0]][k]-p['old_endpoint_losses'][k] for k in p['components']},
        costs=costs,comparison=dict(reference='fixed8 endpoint CPU float32 alpha-add',rtol=p['gradient_rtol'],atol=p['gradient_atol'],
            coordinates=11520,over_tolerance=int(failure.sum()),bitwise_different=int(np.count_nonzero(arrays['reference']!=arrays['joint'])),
            maximum_abs_difference=float(diff.max()),groups=grouped,first_failure_coordinates=first),
        gradient_arrays_binding=snapshot(NS+'/'+output.name)['binding'],source_modules_executed=executed,model_calls=0,parameter_vjps=0,
        endpoint_VJPs=9,cuda_initialized=torch.cuda.is_initialized(),checkpoint_deserialization=False,optimizer_updates=0,training_authorized=False,
        diagnostic_not_original_parameter_gate=True,independent_review=False,old_RK4_gradient_gates_complete='0/2 unchanged')
    with np.load(ROOT/material['old_float32_gradients'],allow_pickle=False) as z:old={key:z[key].copy() for key in ('joint','reference')}
    report['versus_old_float32']={}
    for method in ('joint','reference'):
        ref=old[method].astype(np.float64);value=arrays[method];difference=np.abs(ref-value);allowed=p['gradient_atol']+p['gradient_rtol']*np.abs(ref)
        report['versus_old_float32'][method]=dict(over_tolerance=int((difference>allowed).sum()),coordinates=ref.size,
            maximum_abs_difference=float(difference.max()),posthoc_exemplar_value=float(value[0,23,81]),
            old_float32_exemplar_value=float(ref[0,23,81]))
    floor32=np.maximum(bank['aa_std'],np.float32(.01)).astype(np.float64)
    floor64=np.maximum(bank['aa_std'].astype(np.float64),.01)
    report['effective_std_floor_difference_max']=float(abs(floor64-floor32).max())
    report['gradient_dtype']='float64';report['statistical_or_quality_acceptance']=False
    if label=='gpu':torch.cuda.empty_cache();torch.cuda.synchronize()
    save(f'worker_{label}_result.json',report);print(json.dumps(dict(status=report['status'],device=label,comparison=report['comparison'])));return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_SAVED_ENDPOINT_DIAGNOSTICS')
