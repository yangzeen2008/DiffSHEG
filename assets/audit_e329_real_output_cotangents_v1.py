# -*- coding: utf-8 -*-
"""CPU-only real output cotangents and reuse audit at the frozen theta1 output."""
from pathlib import Path
import hashlib,importlib.abc,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/audit_e329_real_output_cotangents_v1.py'
NS='logs/e329_real_output_cotangents_20261018';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU-only metric-cotangent namespace')
    pre='logs/e328_dual_reference_feasibility_20261018/';final=read(pre+'final_delivery_verification_v1.json');summary=read(pre+'execution_summary_20261018_v1.json');inventory=summary['remaining_inventory_binding']
    c.require(final['status']=='PASS_PARTIAL_CONSTRAINT_FEASIBILITY_AND_SCOPE_PRESERVATION' and c.snapshot(inventory['path'])['binding']==inventory,'Actual previous inventory and scope')
    bank_manifest=read('logs/e310_individual_intervals_20261015_r2/output_normal_bank_manifest_v1.json');old=read('logs/e310_individual_intervals_20261015_r2/CPU_plan_v1.json')
    protocol=read('logs/e326_single_full42_candidate_20261018/protocol_v1.json');worker=read('logs/e302_six_full_finite_20261014/worker_result_v1.json');candidate=read('logs/e326_single_full42_candidate_20261018/worker_result_v1.json')
    paths=dict(inventory=inventory['path'],anchor_raw=worker['raw_binding']['path'],anchor_worker='logs/e302_six_full_finite_20261014/worker_result_v1.json',candidate_raw=candidate['raw_binding']['path'],
        native_metrics='logs/e302_six_full_finite_20261014/metrics_native_v1.json',old_normals=bank_manifest['gradient_binding']['path'],bank_manifest='logs/e310_individual_intervals_20261015_r2/output_normal_bank_manifest_v1.json',
        bank=next(x['binding']['path'] for x in protocol['materials'] if x['role']=='bank'),complete42='logs/e323_sixth_basis_batch_20261018/complete42_parameter_basis_manifest_v1.json')
    for role,b in [('anchor_raw',worker['raw_binding']),('candidate_raw',candidate['raw_binding']),('old_normals',bank_manifest['gradient_binding'])]:c.require(c.snapshot(paths[role])['binding']==b,'Original raw output/normal bank')
    material_paths=['utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py']
    for path in material_paths:
        expected=next(x for x in old['sources'] if x['binding']['path']==path);c.verify(expected)
    sources=[c.snapshot(p) for p in [SOURCE,'assets/output_quality_cotangents_e329_v1.py','assets/individual_activity_intervals_e310_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/probe_e250_cold_sampling_cost_v2.py']+material_paths]
    protected=read('logs/e325_full42_bounded_correction_20261018/CPU_plan_v1.json')['protected']
    for row in protected:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_REAL_CPU_OUTPUT_COTANGENTS_AND_SPAN_AUDIT',inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=protected,
        CPU_seconds=240,parent_timeout_seconds=260,CPU_RSS_bytes=2<<30,output_bytes=64<<20,
        maximum_output_autograd_calls=166,expected_primitive_rows=79,expected_known_normal_rows=42,expected_derived_rows=45,
        fixed_h_smooth=[1e-4,5e-5],fixed_h_max_range=[1e-7,5e-8],derivative_abs=1e-7,derivative_rel=1e-4,expected_finite_difference_checks=316,
        directions=['unit_actual_saved_candidate_minus_anchor_output','unit_own_cotangent_for_calibration_only'],rank_relative_threshold=1e-10,rank_sensitivity=[1e-8,1e-10,1e-12],reconstruction_relative_L2=1e-8,
        source_policy='Original compute_rollout_objectives differentiable group_losses; identical differentiable energy/max/range formulas for scalar-only native statistics; independent SciPy numeric checks',
        no_model_import_or_forward=True,no_parameter_pullback=True,new_GPU_calls=0,new_model_evaluations=0,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status='PASS_PREPARED_REAL_CPU_OUTPUT_COTANGENTS',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E329_NONCE')==load('run_consumed_v1.json')['nonce'],'Original CPU worker only')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    from scipy.linalg import qr
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU240sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No model or CUDA initialization')
        c.require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<plan['output_bytes'],'Output64MiB cap')
    # Load exactly the four real physical-conversion leaves, without Dataset init.
    bound={x['binding']['path']:x for x in plan['sources']};leaves={}
    for package in ('utils','datasets'):
        c.require(package not in sys.modules,'Fresh conversion package');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.startswith(('utils/','datasets/')):leaves[path[:-3].replace('/','.')]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];c.verify(bound[path],budget);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            c.require(name in leaves and target is None,'Only frozen physical-conversion leaves');return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import _groups,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.output_quality_cotangents_e329_v1 import differentiable_values,IndependentScalars
    from assets.individual_activity_intervals_e310_v1 import individual_activity_energies,KEYS
    from assets.experimental_rollout_pair_quality_v1 import profile
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    inventory=get('inventory');manifest=get('bank_manifest');complete=get('complete42');primitives=[r['metric'] for r in inventory['primitives']];derived=inventory['derived'];c.require(len(primitives)==79 and len(derived)==45 and tuple(manifest['region_keys'])==KEYS,'Original79/45 and canonical42 order')
    with np.load(ROOT/plan['inputs']['anchor_raw']['binding']['path'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy()
    with np.load(ROOT/plan['inputs']['candidate_raw']['binding']['path'],allow_pickle=False) as z:saved=z['restored_proposed_point'].copy()
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['old_normals']['binding']['path'],allow_pickle=False) as z:old_q=np.stack([z[k].copy() for k in KEYS]).reshape(42,-1)
    c.require(hashlib.sha256(anchor.tobytes(order='C')).hexdigest()==manifest['committed_float64_bytes_sha256'] and complete['anchor_hash']==manifest['temporary_parameter_anchor_hash'],'Identical actual theta1 output and earned parameter-map anchor')
    target=bank['gt_normalized'][0,:60][None].astype(np.float64);stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std']);x=torch.from_numpy(anchor.copy()).requires_grad_(True);truth=torch.from_numpy(target)
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);independent=IndependentScalars(np,Rotation,bank,target,gestures,faces)
    values,native,meta=differentiable_values(x,truth,stats);archived=get('native_metrics')['metrics']['six_full_group_proposed_point'];c.require(native==archived,'Entire native metric dictionary matches saved anchor exactly')
    energies=individual_activity_energies(x,stats);known=[];known_max=0.;autograd_calls=0
    for i,key in enumerate(KEYS):
        budget();q=torch.autograd.grad(energies[key],x,retain_graph=True)[0].detach().numpy().reshape(-1).copy();autograd_calls+=1;known_max=max(known_max,float(np.abs(q-old_q[i]).max()));c.require(np.allclose(q,old_q[i],atol=1e-12,rtol=1e-9),'Every coordinate of all42 old normal rows reproduced');known.append(q)
    known=np.stack(known);stored_profile=profile(archived);cotangents=[];checks=[];value_checks=[];row_meta=[];direction=saved-anchor;direction/=np.linalg.norm(direction)
    for i,key in enumerate(primitives):
        budget();value=values[key];q=torch.autograd.grad(value,x,retain_graph=True)[0].detach().numpy().copy();autograd_calls+=1;c.require(q.shape==(1,60,192) and np.isfinite(q).all(),'Every real primitive cotangent finite Float64')
        actual=float(value.detach());parts=key.split('/');expected=stored_profile[key]
        if parts[0]=='amplitude_absolute_error':
            begin,end=map(int,parts[2].split(':'));scope=archived['full_unit_amplitude']['prediction'] if parts[1]=='full' else archived['amplitude']['prediction'][begin//10];expected=scope[parts[3]][parts[4]]**2
        independent_value=independent.scalar(key,anchor);c.require(math.isclose(actual,expected,abs_tol=1e-9,rel_tol=1e-10) and math.isclose(actual,independent_value,abs_tol=1e-7,rel_tol=1e-9),'Original native and independent scalar parity for all79 expressions')
        value_checks.append(dict(metric=key,representation='physical_energy_band' if parts[0]=='amplitude_absolute_error' else 'original_metric',native=expected,autograd_value=actual,independent_value=independent_value))
        norm=float(np.linalg.norm(q));own=q/norm if norm else direction;hvalues=plan['fixed_h_max_range'] if parts[0] in ('max_adjacent_angle_radians','face_range_absolute_error') else plan['fixed_h_smooth']
        for label,d in [('saved_output_direction',direction),('own_output_cotangent',own)]:
            exact=float(np.sum(q*d))
            for h in hvalues:
                budget();numeric=(independent.scalar(key,anchor+h*d)-independent.scalar(key,anchor-h*d))/(2*h);error=abs(numeric-exact);tolerance=plan['derivative_abs']+plan['derivative_rel']*abs(exact);checks.append(dict(metric=key,direction=label,h=h,autograd=exact,independent_numeric=numeric,error=error,tolerance=tolerance,passed=error<=tolerance))
        cotangents.append(q.reshape(-1));row_meta.append(dict(metric=key,norm=norm,branch=meta.get(key),stationary_zero_gradient=norm==0))
        if (i+1)%10==0:print(json.dumps(dict(stage='REAL_CPU_COTANGENTS',completed=i+1,total=79,seconds=time.monotonic()-start)),flush=True)
    Y=np.stack(cotangents);all_q={key:Y[i] for i,key in enumerate(primitives)};derived_checks=[]
    def recover(key):
        if key in all_q:return all_q[key]
        d=derived[key]
        if d['kind']=='nonnegative_weighted_sum':q=sum(v*recover(k) for k,v in d['terms'].items())
        else:
            terms=list(d['terms']);nums=[float(values[k].detach()) for k in terms];c.require(nums[0]!=nums[1],'No tied seam/interior branch in derived maximum');q=recover(terms[int(np.argmax(nums))])
        all_q[key]=q;return q
    for key in derived:
        budget();direct=torch.autograd.grad(values[key],x,retain_graph=True)[0].detach().numpy().reshape(-1);autograd_calls+=1;recovered=recover(key);relative=float(np.linalg.norm(direct-recovered)/max(np.linalg.norm(direct),1e-30));c.require(relative<=1e-9,'Every45 exact reduction reproduces the real output cotangent');derived_checks.append(dict(metric=key,relative_L2=relative))
    c.require(autograd_calls==166 and len(checks)==316 and len(value_checks)==79 and len(derived_checks)==45,'Exact declared output differentiation and numeric coverage')
    passed=sum(row['passed'] for row in checks);c.require(passed==316,'Every independent finite-difference check must pass before span reuse')
    c.require(all(m.get('branch') is None or m['branch']['differentiable_active_branch'] for m in row_meta),'All max/range branches uniquely active and absolute errors nonzero at this anchor')
    # Normalize each actual covector; new QR rows are selected from these real primitives.
    kn=np.linalg.norm(known,axis=1);yn=np.linalg.norm(Y,axis=1);c.require(np.all(kn>0),'Existing42 nonzero normals');Q0=known/kn[:,None];Yn=Y/np.where(yn>0,yn,1.)[:,None]
    U,old_s,V=np.linalg.svd(Q0,full_matrices=False);old_rank=int(np.count_nonzero(old_s>plan['rank_relative_threshold']*old_s[0]));c.require(old_rank==42,'Same independent42 output cotangents')
    residual=Yn-(Yn@V.T)@V;res_s=np.linalg.svd(residual,compute_uv=False);rank=int(np.count_nonzero(res_s>plan['rank_relative_threshold']*res_s[0]));sensitivity={str(t):int(np.count_nonzero(res_s>t*res_s[0])) for t in plan['rank_sensitivity']}
    unused,qr_R,pivots=qr(residual.T,mode='economic',pivoting=True);selected=[int(i) for i in pivots[:rank]];combined=np.vstack([Q0,Yn[selected]]);coeff=np.linalg.lstsq(combined.T,Yn.T,rcond=1e-12)[0].T
    reconstructed=coeff@combined;relative=np.linalg.norm(Yn-reconstructed,axis=1);c.require(float(relative.max())<=plan['reconstruction_relative_L2'],'All79 full11520-coordinate cotangents recover from old42 plus selected residual basis')
    raw_norms=np.r_[kn,yn[selected]];raw_coeff=coeff*np.where(yn>0,yn,1.)[:,None]/raw_norms[None,:];raw_combined=np.vstack([known,Y[selected]]);raw_relative=np.linalg.norm(Y-raw_coeff@raw_combined,axis=1)/np.where(yn>0,yn,1.);c.require(float(raw_relative.max())<=plan['reconstruction_relative_L2'],'Raw-unit coefficients reconstruct actual covectors')
    with (OUT/'real_output_cotangents_v1.npz').open('xb') as f:np.savez_compressed(f,known42=known,primitive79=Y,raw_recovery_coefficients=raw_coeff)
    bank_binding=c.snapshot(NS+'/real_output_cotangents_v1.npz',budget)['binding']
    reuse=dict(status='CPU_OUTPUT_COTANGENT_REUSE_PLAN_ONLY_NO_GPU_AUTHORIZATION',anchor_hash=manifest['temporary_parameter_anchor_hash'],B1_hash=manifest['B1_hash'],committed_output_sha256=manifest['committed_float64_bytes_sha256'],known_region_order=list(KEYS),primitive_metric_order=primitives,selected_new_primitive_indices=selected,selected_new_primitive_metrics=[primitives[i] for i in selected],raw_recovery_coefficients=raw_coeff.tolist(),cotangent_bank_binding=bank_binding,
        extra_output_directions_sufficient_at_this_anchor=rank,not_a_parameter_Jacobian_rank_or_minimum_VJP_claim=True,requirements='Same complete-reference model graph, parameter layout, theta1/B1, dtype and generated-history dependencies; future actual parameter maps and recovery need full-coordinate/numerical checks',full_model_parameter_equivalence_verified=False,new_GPU_authorized=False,training_authorized=False)
    reuse_binding=save('prospective_parameter_pullback_reuse_v1.json',reuse)
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();result=dict(status='PASS_REAL_CPU_OUTPUT_COTANGENTS_AND_SPAN_REUSE_ONLY',cotangent_bank_binding=bank_binding,reuse_plan_binding=reuse_binding,primitive_rows=row_meta,scalar_value_checks=value_checks,independent_derivative_checks=checks,passed_derivative_checks=passed,expected_derivative_checks=316,derived_gradient_checks=derived_checks,
        old42_reproduced_coordinates=42*11520,old42_max_coordinate_error=known_max,output_autograd_calls=166,output_coordinates_per_row=11520,known_output_rank=42,extra_output_rank=rank,extra_rank_sensitivity=sensitivity,extra_singular_values=res_s.tolist(),selected_new_primitive_metrics=reuse['selected_new_primitive_metrics'],normalized_reconstruction_max_relative_L2=float(relative.max()),raw_reconstruction_max_relative_L2=float(raw_relative.max()),
        outside_known42_norm_fractions={key:float(np.linalg.norm(residual[i])) for i,key in enumerate(primitives)},all_max_range_unique_active=True,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,
        new_GPU_calls=0,actual_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,CUDA_initialized=torch.cuda.is_initialized(),full_model_parameter_equivalence_verified=False,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=result['status'],binding=save('author_review_v1.json',result),passed=passed,extra_output_rank=rank,seconds=result['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU run')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E329_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_REAL_CPU_OUTPUT_COTANGENTS_AND_SPAN_REUSE_ONLY','Actual CPU cotangent audit completed')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original CPU process handle closed');result=dict(status='PASS_CPU_OUTPUT_COTANGENTS_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_OUTPUT_COTANGENT_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
