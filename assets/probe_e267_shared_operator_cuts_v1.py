# -*- coding: utf-8 -*-
"""Isolate the original8 endpoint backward on actual archived Scott output."""
from pathlib import Path
import hashlib,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME=common.BASE,common.UUID,common.GPU_NAME
NS='logs/e267_shared_operator_cuts_20261013';OUT=ROOT/NS
SOURCE='assets/probe_e267_shared_operator_cuts_v1.py'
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
    common.framework_free();require(not OUT.exists(),'Fresh graph-cut namespace')
    prior='logs/e266_saved_endpoint_vjps_20261013'
    plan=json.loads((ROOT/prior/'next_shared_operator_cut_design_v1.json').read_bytes())
    old=json.loads((ROOT/prior/'protocol_v1.json').read_bytes())
    actual=json.loads((ROOT/prior/'actual_outcome_v1.json').read_bytes())
    require(actual['status']=='COMPLETE_CPU_GPU_ENDPOINT_VJP_ISOLATION' and not actual['errors'],'Completed previous same-output diagnosis')
    require(snapshot(plan['parent_binding']['path'])['binding']==plan['parent_binding'],'Parent review unchanged')
    for row in plan['source_bindings']:require(snapshot(row['path'])['binding']==row,'Original production helpers unchanged')
    materials=list(old['materials'])
    for role,path in [('old_gradients',prior+'/gpu_leaf_gradients_v1.npz'),('old_GPU_report',prior+'/worker_gpu_result.json')]:
        materials.append(dict(role=role,**snapshot(path)))
    for row in materials:verify(dict(binding=row['binding'],identity=row['identity']))
    paths=set(common.HELPERS)|{SOURCE,'assets/probe_e250_cold_sampling_cost_v2.py'}|{x['path'] for x in plan['source_bindings']}
    sources=[snapshot(path) for path in sorted(paths)]
    for row in sources:compile((ROOT/row['binding']['path']).read_bytes(),row['binding']['path'],'exec',dont_inherit=True)
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    require(inventory.returncode==0,'Actual physical GPU inventory')
    gpu=[x.strip() for x in inventory.stdout.decode('utf8').strip().split(',')]
    require(gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=1024,'Original GPU for small operator cuts')
    protected=[snapshot(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/prior).iterdir()) if x.is_file()]
    protected.append(snapshot('article/thesis_draft.md'))
    OUT.mkdir()
    save('protocol_v1.json',dict(status='FROZEN_ALL_FRAME_REAL_SHARED_OPERATOR_CUTS',sources=sources,materials=materials,protected=protected,
        parent_binding=snapshot(prior+'/final_receipt_v1.json')['binding'],original_case=old['case'],order=['physical','angular'],
        components=old['components'],coefficient=.125,gradient_atol=old['gradient_atol'],gradient_rtol=old['gradient_rtol'],
        input_shape=[1,60,192],cuts={'physical':{'rotation':[1,60,47,3,3],'face':[1,60,51]},
            'angular':{'rotation':[1,60,47,3,3],'angular':[1,59,47,3],'face':[1,60,51]}},
        expected_endpoint_losses=next(x for x in actual['results'] if x['device']=='gpu')['endpoint_losses'],
        expected_leaf_VJPs=9,expected_upstream_output_VJPs=2,
        numerical_gate_scope='Same values used only descriptively on different intermediate units; original parameter gate not substituted',
        use_real_helpers=['_physical','_temporal','_rotation_log','_groups','_summarize','rollout_support'],
        export_all_connected_components_and_lifted_arrays=True,posthoc_diagnostic=True,no_coordinate_selection=True,
        owner_seconds=180,worker_seconds=60,watchdog_seconds=75,host_rss_bytes=2<<30,cuda_allocated_bytes=512<<20,
        export_bytes=8<<20,reserve_bytes=1<<20,gpu_uuid=UUID,gpu_name=GPU_NAME,
        model_calls=0,new_parameter_VJPs=0,checkpoint_deserialization=False,optimizer_updates=0,training_authorized=False,
        training_admission='NO_GO',old_RK4_gradient_gates_complete='0/2 unchanged',quality='NOT_EVALUATED',independent_review=False,
        timing_scope='Loss-only helper graph, raw leaf VJPs, CPU alpha-add, upstream geometry pullbacks and exports; no network',
        preflight_GPU=inventory.stdout.decode('utf8')))
    print('PREPARED_E267_SAME_OUTPUT_SHARED_OPERATOR_CUTS')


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
                result=load(f'worker_{device}_result.json');require(result['status']=='COMPLETE_SHARED_OPERATOR_CUT_DIAGNOSIS' and result['model_calls']==0,'Exact endpoint-only observation')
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
    status='COMPLETE_SHARED_OPERATOR_CUTS_DIAGNOSIS' if not errors and len(results)==2 else 'FAIL_SHARED_OPERATOR_CUTS_DIAGNOSIS'
    summary=dict(status=status,results=results,errors=errors,owned_cleanup=cleanup,owner_descriptor=descriptor,peak_tree_RSS_bytes=peak,outer_elapsed_seconds=time.monotonic()-began,
        model_calls=0,new_parameter_vjps=0,optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',independent_review=False,old_RK4_gradient_gates_complete='0/2 unchanged')
    print(json.dumps(dict(status=status,binding=save('actual_outcome_v1.json',summary),errors=errors)));return 0 if not errors else 1


def worker(label):
    p=load('protocol_v1.json');request=load(f'request_{label}.json')
    require(label in p['order'] and os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'],'Exact direct owned worker')
    require(sys.argv==request['command'][6:] and snapshot(NS+'/protocol_v1.json')['binding']==request['protocol_binding'],'Exact argv and frozen protocol')
    qpc,unused,unused,unused=common.helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
    def budget():
        nonlocal last
        now=clock.sample();tick=qpc.require_domain(request['descriptor'],now);require(last<=tick<request['case_deadline_tick'],'Original QPC deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP requested')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['cuda_allocated_bytes'],'CUDA allocator cap')
    for row in p['sources']+p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch as actual_torch
    torch=actual_torch
    require(str(torch.__version__)=='2.1.0+cu121' and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Actual bound local GPU runtime')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(p['cuda_allocated_bytes']/torch.cuda.get_device_properties(0).total_memory)
    rows={x['binding']['path']:x for x in p['sources']};leaves={x[:-3].replace('/','.'):x for x in rows if x.startswith(('utils/','datasets/')) and not x.endswith('/__init__.py')};executed=[]
    for package in ('utils','datasets'):
        require(package not in sys.modules,'Fresh project namespace');m=types.ModuleType(package);m.__path__=[];m.__package__=package;m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];verify(rows[path],budget);module.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),module.__file__,'exec',dont_inherit=True),module.__dict__);verify(rows[path],budget);executed.append(path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            require(name in leaves and target is None,'Only bound production helpers')
            return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder());obj=importlib.import_module('utils.rollout_objectives')
    material={x['role']:x['binding']['path'] for x in p['materials']}
    generated=np.load(ROOT/material['generated'],allow_pickle=False)
    reference=np.load(ROOT/material['generated_reference'],allow_pickle=False)
    require(np.array_equal(generated,reference) and generated.shape==(1,60,192),'Same archived real output')
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={key:z[key].copy() for key in ('gt_normalized','aa_mean','aa_std','face_mean','face_std')}
    with np.load(ROOT/material['old_gradients'],allow_pickle=False) as z:old_grads={key:z[key].copy() for key in ('joint','reference')}
    x=torch.from_numpy(generated.copy()).to('cuda:0');target=torch.from_numpy(bank['gt_normalized'][0,:60].copy()).unsqueeze(0).to('cuda:0')
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std']);dt=1/15
    with torch.no_grad():
        original_rotation,original_face=obj._physical(x,**stats);target_rotation,target_face=obj._physical(target,**stats)
        actual_angular,actual_face=obj._temporal(original_rotation,original_face,dt)
        target_angular,target_faces=obj._temporal(target_rotation,target_face,dt)
    groups,face_groups=obj._groups(obj.CANONICAL_SPINE_NECK_141_JOINTS)
    def cut_graph():
        inp={'rotation':original_rotation.detach().clone().requires_grad_(True),'face':original_face.detach().clone().requires_grad_(True)}
        if label=='physical':
            angular,faces=obj._temporal(inp['rotation'],inp['face'],dt)
        else:
            inp['angular']=actual_angular[0].detach().clone().requires_grad_(True)
            angular=[inp['angular']]
            for unused in range(2):angular.append(torch.diff(angular[-1],dim=1)/dt)
            faces=[inp['face']]
            for unused in range(3):faces.append(torch.diff(faces[-1],dim=1)/dt)
        errors=[obj._rotation_log(inp['rotation'].transpose(-1,-2)@target_rotation).square().sum(-1)]
        errors.extend((a-b).square().sum(-1) for a,b in zip(angular,target_angular))
        errors.extend((a-b).square() for a,b in zip(faces,target_faces))
        losses={}
        for index,(name,error) in enumerate(zip(p['components'],errors)):
            regions=obj._summarize(error,obj.rollout_support('cold_start',index%4),groups if index<4 else face_groups)
            losses[name]=regions['full']['all' if index<4 else 'face']
        require({k:float(v.detach().cpu()) for k,v in losses.items()}==p['expected_endpoint_losses'],'All8 scalar losses exactly match unchanged originalGPU evaluation')
        return inp,losses
    def compare(ref,joint):
        require(ref.shape==joint.shape and ref.dtype==joint.dtype==np.float32,'Comparable raw gradients')
        delta=np.abs(ref.astype(np.float64)-joint.astype(np.float64));allowed=p['gradient_atol']+p['gradient_rtol']*np.abs(ref.astype(np.float64));bad=delta>allowed
        positions=np.flatnonzero(bad)
        return dict(coordinates=ref.size,over_tolerance=int(bad.sum()),bitwise_different=int(np.count_nonzero(ref!=joint)),
            maximum_abs_difference=float(delta.max()),rtol=p['gradient_rtol'],atol=p['gradient_atol'],
            first_failures=[dict(flat_index=int(i),reference=float(ref.ravel()[i]),joint=float(joint.ravel()[i]),difference=float(delta.ravel()[i]),allowed=float(allowed.ravel()[i])) for i in positions[:12]])
    arrays={};presence={};costs=[];scalar_losses=None
    for method in ['joint','reference']:
        budget();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=clock.sample()
        inp,losses=cut_graph();keys=list(p['cuts'][label]);require(set(inp)==set(keys),'All declared cut inputs')
        require(all(list(inp[key].shape)==p['cuts'][label][key] for key in keys),'Actual intermediate shape contract')
        scalar_losses={k:float(v.detach().cpu()) for k,v in losses.items()}
        if method=='joint':
            value=sum(losses[key]*.125 for key in p['components']);grads=torch.autograd.grad(value,[inp[k] for k in keys],allow_unused=True)
            for key,g in zip(keys,grads):
                require(g is not None,'Joint connects all graph-cut leaves');arrays['joint__'+key]=g.detach().cpu().numpy().copy()
            vjps=1
        else:
            total={key:None for key in keys}
            for index,component in enumerate(p['components']):
                budget();grads=torch.autograd.grad(losses[component],[inp[k] for k in keys],retain_graph=index<7,allow_unused=True)
                presence[component]={}
                for key,g in zip(keys,grads):
                    presence[component][key]=g is not None
                    if g is None:continue
                    cpu=g.detach().cpu();arrays[component+'__'+key]=cpu.numpy().copy()
                    if total[key] is None:total[key]=cpu.clone().mul_(.125)
                    else:total[key].add_(cpu,alpha=.125)
            for key in keys:require(total[key] is not None,'Reference connects leaf');arrays['reference__'+key]=total[key].numpy().copy()
            vjps=8
        torch.cuda.synchronize();end=clock.sample();costs.append(dict(method=method,VJPs=vjps,start=start,end=end,elapsed_seconds=(end['tick']-start['tick'])/end['frequency_hz'],CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        del inp,losses,grads
    comparisons={key:compare(arrays['reference__'+key],arrays['joint__'+key]) for key in p['cuts'][label]}
    for method in ['joint','reference']:
        budget();leaf=x.detach().clone().requires_grad_(True);rot,face=obj._physical(leaf,**stats)
        outputs={'rotation':rot,'face':face}
        if label=='angular':outputs['angular']=obj._temporal(rot,face,dt)[0][0]
        keys=list(p['cuts'][label])
        seed=[torch.from_numpy(arrays[method+'__'+key].copy()).to('cuda:0') for key in keys]
        gradient=torch.autograd.grad([outputs[k] for k in keys],leaf,grad_outputs=seed)[0]
        arrays['lifted_'+method]=gradient.detach().cpu().numpy().copy()
        del leaf,rot,face,outputs,seed,gradient
    lifted_comparison=compare(arrays['lifted_reference'],arrays['lifted_joint'])
    old_comparisons={method:compare(old_grads[method],arrays['lifted_'+method]) for method in ['joint','reference']}
    require(all(a.dtype==np.float32 and np.isfinite(a).all() for a in arrays.values()),'Complete finite actual cut and pullback gradients')
    path=OUT/f'{label}_cut_gradients_v1.npz';require(not path.exists(),'New arrays only');np.savez_compressed(path,**arrays)
    require(export_bytes()+(1<<20)<=8<<20,'Original export cap');budget()
    require(not any(name.split('.')[0]=='models' for name in sys.modules),'No network module imported')
    for row in p['materials']:verify(dict(binding=row['binding'],identity=row['identity']),budget)
    result=dict(status='COMPLETE_SHARED_OPERATOR_CUT_DIAGNOSIS',cut=label,device='gpu',case=p['original_case'],
        input_shapes=p['cuts'][label],endpoint_losses=scalar_losses,scalar_losses_exactly_match_original=True,
        comparisons=comparisons,component_leaf_connections=presence,upstream_geometry_pullback_comparison=lifted_comparison,
        pullbacks_versus_old_normalized_leaf_gradients=old_comparisons,
        gradient_arrays_binding=snapshot(NS+'/'+path.name)['binding'],array_count=len(arrays),costs=costs,
        actual_cut_leaf_VJPs=9,actual_upstream_geometry_VJPs=2,model_calls=0,parameter_VJPs=0,optimizer_updates=0,
        checkpoint_deserialization=False,source_modules_executed=executed,training_authorized=False,
        independent_review=False,quality='NOT_EVALUATED',old_RK4_gradient_gates_complete='0/2 unchanged')
    torch.cuda.empty_cache();torch.cuda.synchronize();save(f'worker_{label}_result.json',result)
    print(json.dumps(dict(status=result['status'],cut=label,comparisons=comparisons,pullback=lifted_comparison)));return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:raise SystemExit(run())
    elif len(args)==2 and args[0]=='--worker':raise SystemExit(worker(args[1]))
    else:print('DESCRIBE_ONLY_SHARED_OPERATOR_CUTS')


