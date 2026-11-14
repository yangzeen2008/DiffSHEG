# -*- coding: utf-8 -*-
"""CPU-only physical cell derivatives and a prospective bounded VJP specification."""
from pathlib import Path
import hashlib, importlib.abc, importlib.machinery, importlib.util
import json, math, os, subprocess, sys, time, types, uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/preflight_e339_three_face_floors_v1.py'
NS='logs/e339_three_face_floors_prepared_20261018';OUT=ROOT/NS
PREV='logs/e338_face_min_preflight_20261018'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<4<<20,'Small CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU-only three-cell preparation')
    old=read(PREV+'/CPU_plan_v1.json');a=read(PREV+'/execution_summary_20261018_v1.json');next_=read(PREV+'/next_three_floor_parameter_preparation_v1.json')
    c.require(a['original_CPU_handle_closed'] and not a['finite_range_repair_certified'] and len(next_['critical_cells'])==3,'Completed previous CPU case with three explicit floor violations')
    paths={k:v['binding']['path'] for k,v in old['inputs'].items() if k in ('anchor_raw','candidate_raw','bank','numeric_protocol','numeric_worker','numeric_review','numeric_raw','known45_manifest','joint52_certificate','joint52_summary')}
    paths.update(requirements=PREV+'/next_three_floor_parameter_preparation_v1.json',covectors=next_['critical_output_covector_binding']['path'],floors=next_['full_floor_obligations_binding']['path'],min_numeric=PREV+'/cached_parameter_numeric_reference_v1.json',min_review=PREV+'/author_review_v1.json',previous_summary=PREV+'/execution_summary_20261018_v1.json',previous_gpu_protocol='logs/e336_left_arm_seam_pose_parameter_20261018/protocol_v1.json',previous_gpu_summary='logs/e336_left_arm_seam_pose_parameter_20261018/execution_summary_20261018_v1.json')
    sources=[x for x in old['sources'] if x['binding']['path'].startswith(('utils/','datasets/'))]+[c.snapshot(p) for p in (SOURCE,'assets/probe_e250_cold_sampling_cost_v2.py')]
    for row in sources+old['protected']:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_CPU_THREE_PHYSICAL_FACE_CELLS_NO_GPU',sources=sources,protected=old['protected'],inputs={k:c.snapshot(v) for k,v in paths.items()},CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=16<<20,fixed_output_h=[1e-7,5e-8],derivative_abs=1e-7,derivative_rel=1e-4,value_abs=1e-12,value_rel=1e-12,fixed_direction_seed=339,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_updates=0))
    print(json.dumps(dict(status='PASS_FROZEN_CPU_THREE_FACE_FLOORS',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E339_NONCE')==load('run_consumed_v1.json')['nonce'],'Owned CPU nonce')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No model import or CUDA initialization')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<plan['output_bytes'],'CPU output16MiB cap')
    bound={x['binding']['path']:x for x in plan['sources']};leaves={}
    for package in ('utils','datasets'):
        c.require(package not in sys.modules,'Fresh physical-conversion package');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.startswith(('utils/','datasets/')):leaves[path[:-3].replace('/','.')]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];c.verify(bound[path],budget);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            c.require(name in leaves and target is None,'Only original frozen physical leaves');return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import _physical
    from utils.deployment_contract import FACIAL_CHANNELS
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    requirements=get('requirements');floors=get('floors');known=get('known45_manifest');protocol=get('numeric_protocol');numeric_worker=get('numeric_worker');numeric_review=get('numeric_review');min_numeric=get('min_numeric');cells=requirements['critical_cells']
    c.require(plan['inputs']['covectors']['binding']==requirements['critical_output_covector_binding'] and plan['inputs']['floors']['binding']==requirements['full_floor_obligations_binding'],'Exact inherited output normals and complete range gate')
    c.require(known['anchor_hash']==protocol['temporary_anchor_hash']==numeric_worker['temporary_anchor_hash']==min_numeric['anchor_hash'] and known['B1_hash']==min_numeric['B1_hash'],'Same actual anchor and B1')
    c.require(numeric_review['passed_checks']==numeric_review['total_checks']==3 and numeric_review['raw_binding']==numeric_worker['raw_binding']==plan['inputs']['numeric_raw']['binding'],'Previously reviewed four real parameter outputs')
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['anchor_raw']['binding']['path'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy()
    with np.load(ROOT/plan['inputs']['candidate_raw']['binding']['path'],allow_pickle=False) as z:candidate=z['restored_proposed_point'].copy()
    with np.load(ROOT/plan['inputs']['numeric_raw']['binding']['path'],allow_pickle=False) as z:probes={k:z[k+'_committed'].copy() for k in protocol['point_order']}
    with np.load(ROOT/plan['inputs']['covectors']['binding']['path'],allow_pickle=False) as z:expected=z['critical_floor_normals'].copy();min_q=z['min_cotangent'].copy();alias_q=z['whole_face_alias'].copy()
    c.require(anchor.shape==(1,60,192) and anchor.dtype==np.float64 and expected.shape==(3,11520),'Original Float64 output coordinates')
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    points=dict(anchor=anchor,candidate=candidate,**probes);normals=[];scalar_checks=[];output_checks=[];resolution_checks=[];records=[]
    rng=np.random.RandomState(plan['fixed_direction_seed']);random_direction=rng.normal(size=anchor.shape);random_direction/=np.linalg.norm(random_direction)
    for i,cell in enumerate(cells):
        budget();frame=cell['frame'];channel=cell['channel_index'];flat=frame*192+141+channel
        c.require(flat==cell['flattened_output_index'] and FACIAL_CHANNELS[channel]==cell['channel_name'],'Original zero-based frame/channel/flattened coordinate')
        # The real physical evaluator supplies the autograd scalar; the NumPy
        # reference below independently indexes and denormalizes the raw output.
        x=torch.from_numpy(anchor.copy()).requires_grad_(True);face=_physical(x,**stats)[1];P=face[0,frame,channel]
        q=torch.autograd.grad(P,x)[0].detach().numpy().copy();analytic=np.zeros_like(anchor);analytic.reshape(-1)[flat]=float(bank['face_std'][channel])
        c.require(np.array_equal(q.reshape(-1),expected[i]) and np.array_equal(q,analytic) and np.count_nonzero(q)==1,'All11520 native/cached/closed-form coordinates exactly equal')
        normals.append(q.reshape(-1));values={}
        def scalar(point):return float(point[0,frame,141+channel]*float(bank['face_std'][channel])+float(bank['face_mean'][channel]))
        for label,point in points.items():
            budget()
            with torch.no_grad():actual=float(_physical(torch.from_numpy(point),**stats)[1][0,frame,channel])
            independent=scalar(point);passed=math.isclose(actual,independent,abs_tol=plan['value_abs'],rel_tol=plan['value_rel']);c.require(passed,'Each original physical cell value equals independent scalar')
            values[label]=independent;scalar_checks.append(dict(cell=i,point=label,native=actual,independent=independent,error=abs(actual-independent),passed=bool(passed)))
        c.require(values['anchor']==cell['anchor_value'] and values['anchor']<floors['required_raw_floor'],'Same fixed currently violating physical cell')
        for label,d in (('frozen_random_output_direction',random_direction),('own_coordinate',q/np.linalg.norm(q))):
            for h in plan['fixed_output_h']:
                numeric=(scalar(anchor+h*d)-scalar(anchor-h*d))/(2*h);dot=float(np.sum(q*d));tol=plan['derivative_abs']+plan['derivative_rel']*abs(dot);passed=abs(numeric-dot)<=tol
                c.require(passed,'Independent affine output finite difference')
                output_checks.append(dict(cell=i,direction=label,h=h,numeric=numeric,output_dot=dot,error=abs(numeric-dot),tolerance=tol,passed=bool(passed)))
        derivatives=dict(h=(values['joint_Adam_h_plus']-values['joint_Adam_h_minus'])/2e-4,half_h=(values['joint_Adam_half_h_plus']-values['joint_Adam_half_h_minus'])/1e-4)
        tol=plan['derivative_abs']+plan['derivative_rel']*max(map(abs,derivatives.values()));error=abs(derivatives['h']-derivatives['half_h']);c.require(error<=tol,'Both cached true parameter step resolutions agree')
        resolution_checks.append(dict(cell=i,error=error,tolerance=tol,passed=True))
        records.append(dict(order=i,label=f"face_floor_f{frame}_{cell['channel_name']}",coordinate=cell,values=values,cached_true_parameter_derivatives=derivatives,parameter_gradient_dot_measured=False,all11520_coordinate_max_error=0.0,physical_scalar_formula='normalized_output[0,frame,141+channel] * face_std[channel] + face_mean[channel]'))
    normals=np.stack(normals);c.require(np.array_equal(normals[0],-min_q.reshape(-1)) and np.array_equal(min_q,alias_q),'First cell map can recover both local min aliases by negation')
    alias_checks=[]
    for metric,reference in min_numeric['derivatives'].items():
        for h,value in reference.items():
            error=abs(value+records[0]['cached_true_parameter_derivatives'][h]);c.require(error<=1e-12,'Cached min-error derivative equals negative first cell derivative on the previously verified branch')
            alias_checks.append(dict(metric=metric,resolution=h,error=error,passed=True))
    c.require(len(scalar_checks)==18 and len(output_checks)==12 and len(floors['all_lower_floor_records'])==1440 and len(floors['currently_violating_cells'])==3,'Exact scalar/output checks and all original range guards retained')
    with (OUT/'three_physical_face_floor_cotangents_v1.npz').open('xb') as f:np.savez_compressed(f,critical_floor_normals=normals);f.flush();os.fsync(f.fileno())
    covectors=c.snapshot(NS+'/three_physical_face_floor_cotangents_v1.npz')['binding']
    numeric=save('three_cell_cached_parameter_reference_v1.json',dict(status='THREE_PHYSICAL_CELL_REFERENCES_NO_NEW_PARAMETER_DOT',anchor_hash=known['anchor_hash'],B1_hash=known['B1_hash'],cells=records,raw_binding=plan['inputs']['numeric_raw']['binding'],direction_binding=protocol['direction_binding'],fixed_parameter_steps=[1e-4,5e-5],two_resolution_checks=resolution_checks,local_min_alias_checks=alias_checks,new_parameter_points=0))
    prior=get('previous_gpu_summary');gpu=get('previous_gpu_protocol');n=156042224;mapbytes=n*8
    # This is a frozen prospective specification, not an executable admission or
    # a claim that a three-backward batch has already been timed or validated.
    proposal=save('prospective_three_cell_parameter_batch_v1.json',dict(status='CPU_PREPARED_SPECIFICATION_GPU_EXECUTOR_NOT_YET_ADMITTED',GPU_launch_authorized=False,execution_allowed_now=False,anchor_hash=known['anchor_hash'],B1_hash=known['B1_hash'],fixed_output_sha256=hashlib.sha256(anchor.tobytes()).hexdigest(),cell_order=[r['label'] for r in records],cells=cells,cotangent_binding=covectors,numeric_reference_binding=numeric,known45_manifest_binding=plan['inputs']['known45_manifest']['binding'],full_range_obligations_binding=plan['inputs']['floors']['binding'],
        model_graph='Original full-generated-condition complete reference at fixed theta1/B1, exact archived ordinary/checkpoint outputs, live generated history',expected_internal_prefix_grad_flags=[False,True,True,True],checkpoint_early_stop=False,parameter_VJPs=3,parameter_tensor_count=552,parameter_coordinates_per_map=n,parameter_dtype='float64',VJP_retain_graph=[True,True,False],
        field_stages=[dict(stage=s,expected_field_calls_per_network=800) for s in ['ordinary_B1','checkpoint_B1']+[r['label'] for r in records]],field_cap_per_network=4000,field_networks=['joint','audio','expression','gesture'],expected_complete_map_files=3,expected_map_bytes=3*mapbytes,map_export_cap_bytes=4<<30,metadata_export_cap_bytes=32<<20,metadata_reserve_bytes=1<<20,
        owner_seconds=900,GPU_worker_seconds=660,GPU_watchdog_seconds=680,CPU_review_seconds=180,cleanup_reserve_seconds=40,deadline_rule='One NativeQPC owner deadline covers preflight, GPU, export, CPU and cleanup. GPU must stop by min(worker_start+660, owner_start+660); independent watchdog kills owned Job by owner_start+680. CPU deadline=min(cpu_start+180, owner_start+860). Cleanup must finish by owner_start+900. Stop on any exhausted phase budget; no automatic extension or retry.',
        host_owned_RSS_bytes=gpu['host_rss_bytes'],CUDA_allocated_cap_bytes=gpu['cuda_allocated_bytes'],CPU_review_RSS_bytes=2<<30,minimum_free_host_bytes=16<<30,minimum_free_disk_bytes=16<<30,minimum_free_GPU_bytes=8<<30,resource_inventory_deferred_to_actual_start=True,
        expected_CPU_stream_files=dict(old_raw42=42,known_extra_jerk_body_pose=3,new_cells=3,cached_parameter_direction=1,total=49),expected_CPU_full_stream_bytes=49*mapbytes,CPU_stream_protocol='Verify original552 names/shapes/offsets, every Float64 coordinate finite and all49 file SHAs in a single chunked pass; hash each once and compute three new x old45 cross products, symmetric new3x3 Gram and three direction products. Transform raw42 cross products by original canonical recovery C; retain existing verified Gram45 without rereading every old pair. No zero replacement for unknown gradients.',
        parameter_numeric_checks=dict(total=9,dot_checks=6,two_resolution_checks=3,absolute_tolerance=plan['derivative_abs'],relative_tolerance=plan['derivative_rel']),rank_sensitivity=[1e-8,1e-10,1e-12],parameter_rank_unmeasured=True,actual_batch_cost_unmeasured=True,prior_single_case_evidence=dict(binding=plan['inputs']['previous_gpu_summary']['binding'],total_seconds=prior['whole_case_seconds'],CPU_seconds=prior['CPU_seconds'],not_a_three_VJP_cost_measurement=True),
        required_resource_stop='Framework-free parent; suspended worker attached to owned Windows Job before resume; KILL_ON_JOB_CLOSE and independent watchdog; durable per-stage/map receipts, STOP polling, source/theta1/B1/options/RNG/object restoration; original GPU worker/parent and CPU Popen handles physically closed and Job empty/closed even on failure. Incomplete outputs quarantined, never admitted.',
        mandatory_startup_checks_pending=['Implement and bind the three-native-cell GPU collector and49-file streaming CPU reviewer to this exact specification','Check exact complete-reference initialization, restoration, three backward order and field accounting without running GPU','Validate one shared NativeQPC owner clock, suspended Job/watchdog handoff and original-handle cleanup paths','Verify all frozen small sources and original large-file identities, then fresh GPU/host/disk availability immediately before actual launch'],
        preserve_all1440_lower_floors=True,preserve_existential_min_upper_guard=True,three_cells_not_a_complete_finite_quality_gate=True,minimum_required_VJP_count_not_claimed=True,known_original_parameter_conditions=52,remaining_original_parameter_conditions=121,new_model_parameter_points=0,new_solutions=0,model_updates=0,optimizer_updates=0,training_authorized=False,paper_files_edited=False,automatic_later_batches=False,quality='LOCAL_REGRESSION_STOP'))
    budget()
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    report=dict(status='PASS_CPU_THREE_PHYSICAL_FACE_FLOORS_PREPARED_NO_GPU',cotangent_binding=covectors,numeric_reference_binding=numeric,prospective_batch_binding=proposal,scalar_checks=scalar_checks,independent_output_derivative_checks=output_checks,parameter_resolution_checks=resolution_checks,local_min_alias_checks=alias_checks,passed_scalar_checks=18,passed_output_checks=12,passed_parameter_resolution_checks=3,passed_local_alias_checks=4,all11520_per_cell_coordinate_max_error=[0.0]*3,native_CPU_autograd_calls=3,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,CUDA_initialized=False,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_QP_solves=0,new_updates=0,paper_files_edited=False,known_original_parameter_conditions=52,remaining_original_parameter_conditions=121,finite_range_repair_certified=False,GPU_executor_startup_checks_completed=False,quality='LOCAL_REGRESSION_STOP')
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU preparation')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',scope='CPU prepare three cells and budget; no GPU',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E339_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_THREE_PHYSICAL_FACE_FLOORS_PREPARED_NO_GPU','Actual CPU three-cell preflight passed')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original owned CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original CPU process handle physically closed');result=dict(status='PASS_CPU_THREE_FLOORS_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_THREE_FLOORS_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
