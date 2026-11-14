# coding: utf-8
"""Prepare14 residual extensions; preflight exports no full factor bank or Gram."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e433_saved_output_proxy_v1 as prior
c=prior.c;SOURCE='assets/prepare_e443_residual_extension_v1.py';HELPER='assets/curvature_model_e436_v1.py'
NS='logs/e443_residual_extension_preparation_20261019';OUT=ROOT/NS
SCOPE='logs/e442_phase_I_execution_review_20261019/next_CPU_residual_extension_preparation_scope_v1.json'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh curvature-model preparation');scope=read(SCOPE);old=prior.load('CPU_plan_v1.json')
    for k,b in scope.items():
        if k.endswith('_binding') and isinstance(b,dict):c.require(c.snapshot(b['path'])['binding']==b,'Accepted scope SHA')
    model=read(scope['original_model_binding']['path']);indices=scope['primitive_indices'];existing=read(scope['existing69_model_binding']['path'])
    c.require(len(indices)==len(set(indices))==14 and not set(indices)&{r['primitive_index'] for r in existing['rows']},'Exactly14 disjoint original squared rows')
    failed={r['original_side_index']//2 for r in read(scope['exact_review_binding']['path'])['violations']};c.require(set(indices)=={i for i in failed if model['primitive_rows'][i]['family']!='raw_face' and i not in {r['primitive_index'] for r in existing['rows']}},'Selection fixed by previous exact failure archive, not search')
    c.require(sum(model['primitive_rows'][i]['family']=='transition_energy' for i in indices)==11 and sum(model['primitive_rows'][i]['family']=='amplitude_energy' for i in indices)==2 and sum(model['primitive_rows'][i]['family']=='MSE' for i in indices)==1,'11 transition+2 amplitude+1 velocity')
    extras=[SOURCE,HELPER,'assets/proxy_curvature_e435_v1.py','assets/saved_direction_protection_e383_v2.py']
    tree=ast.parse((ROOT/SOURCE).read_bytes());c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','make_dual','dual_level','step','linprog','minimize','solve','lstsq')) or (isinstance(n.func,ast.Name) and n.func.id=='build_diagnostic_model')) for n in ast.walk(tree)),'No optimizer/AD or Gram construction call')
    inputs=[c.snapshot(SCOPE)]+list(old['inputs'].values())+[c.snapshot(b['path']) for k,b in scope.items() if k.endswith('_binding') and isinstance(b,dict)]
    for row in old['sources']+old['protected']+inputs:c.verify(row)
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E443_PREPARE14_SLOPES_NO_MODEL_OR_GRAM',inputs=inputs,sources=old['sources']+[c.snapshot(p) for p in extras],protected=old['protected'],captures=old['captures'],indices=indices,preflight_worker_seconds=180,preflight_parent_seconds=210,future_worker_seconds=180,future_parent_seconds=210,CPU_RSS_bytes=2<<30,preflight_output_bytes=32<<20,future_output_bytes=64<<20,preflight_Gram_constructions=0,future_Gram_constructions=0,future_new_squared_rows=14,future_total_squared_rows=83,future_unknown_squared_rows=2842,future_model_formula='E(c)=sum_k(a_k+sum_j J_kj*c_j)^2/N, only local SO3 residual Gauss-Newton approximation',preflight_saved_vectors='Only14 anchors and14 first-existing-direction residuals; no23-column factor bank',automatic_retries=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,original_numeric_slope_abs=1e-8,original_numeric_slope_rel=1e-7,original_numeric_value_abs=1e-10,original_numeric_value_rel=1e-9,scientific_tolerance=0))
    return launch(False)

def worker(actual=False):
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_';token=load(prefix+'consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E443_NONCE')==token['nonce'],'Original owned CPU worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter-map/checkpoint opens')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(prior.load('platform_metadata_v1.json')['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Original CPU budget/RSS/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No network or CUDA')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<(64 if actual else 32)<<20,'Output budget')
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r,budget)
    old=prior.load('CPU_plan_v1.json');get=lambda k:read(old['inputs'][k]['binding']['path'])
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    model=get('model');native={r['metric']:r for r in model['native173_original_direct_guards']};bank=archive(old['inputs']['bank']['binding']['path']);anchor=archive(old['inputs']['anchor_raw']['binding']['path'])['fixed_candidate_committed'];truth=bank['gt_normalized'][0,:60][None].astype(np.float64)
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    from utils.rollout_objectives import _groups,CANONICAL_SPINE_NECK_141_JOINTS,rollout_support
    from assets.proxy_curvature_e435_v1 import value_core,linear_core
    from assets.saved_direction_protection_e383_v2 import scipy_geometry
    from assets.curvature_model_e436_v1 import select_residual,energy,slope
    from assets.saved_output_proxy_e433_v1 import validate_capture
    indices=plan['indices'];scope=read(SCOPE);existing=read(scope['existing69_model_binding']['path'])
    spans=sorted({tuple(map(int,model['primitive_rows'][i]['key'].split('/')[-1].split(':'))) for i in indices if model['primitive_rows'][i]['family']=='amplitude_energy'})
    first=value_core(np,torch,anchor,truth,bank,spans,budget);groups,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);masks={i:{k:v.numpy().copy() for k,v in rollout_support('cold_start',i)['masks'].items()} for i in range(4)}
    data=archive(old['inputs']['arrays']['binding']['path']);anchor_raw=archive(old['inputs']['anchor_raw']['binding']['path']);archived={k[len('fixed_candidate_'):]:v for k,v in anchor_raw.items() if k.startswith('fixed_candidate_')}
    bases={};denominators={};columns={} if actual else None;checks=[];base_checks=[];maximum_error=0.;max_normalized=0.;sample={}
    for j,entry in enumerate(plan['captures']):
        budget();c.require(entry['index']==j,'Original23 direction order');c.verify(entry['capture'],budget);tangent=validate_capture(np,archive(entry['capture']['binding']['path']),archived,c.require)
        geometry=scipy_geometry(np,Rotation,anchor,tangent,truth,bank,budget,c.require);rotation_linear=linear_core(np,geometry)
        for i in indices:
            row=model['primitive_rows'][i];a,d,n=select_residual(np,row,native,first,rotation_linear,groups,faces,masks)
            c.require(len(a)==len(d) and len(a)==3*n,'Original3D vector-energy normalization; transitions N=1')
            if j==0:
                bases[i]=a;denominators[i]=n
                if actual:columns[i]=[]
                value=energy(a,n);want=row['base'];limit=1e-10+1e-9*abs(want);c.require(abs(value-want)<=limit,'All14 original residual anchor energies')
                base_checks.append(dict(primitive_index=i,key=row['key'],family=row['family'],residual_coordinates=len(a),normalization_denominator=n,residual_base_energy=value,original_base=want,numeric_limit=limit))
                sample[f'anchor_residual_{i}']=a.copy();sample[f'first_existing_direction_residual_{i}']=d.copy()
            else:c.require(n==denominators[i] and a.tobytes()==bases[i].tobytes(),'Same immutable anchor across all23 columns')
            got=slope(a,d,n);want=float(data['primitive_response'][i,j]);error=abs(got-want);limit=1e-8+1e-7*abs(want)
            c.require(error<=limit,'All322 residual projections agree with archived primitive column, original numerical gate');maximum_error=max(maximum_error,error);max_normalized=max(max_normalized,error/limit)
            checks.append(dict(primitive_index=i,direction_index=j,replayed_slope=got,original_slope=want,error=error,numeric_limit=limit))
            if actual:columns[i].append(d)
        del geometry,rotation_linear,tangent
    c.require(len(checks)==322 and len(base_checks)==14,'All14x23 slopes and14 anchor energies')
    with (OUT/(prefix+'residual_readback_v1.npz')).open('xb') as f:np.savez(f,**sample);f.flush();os.fsync(f.fileno())
    sample_binding=c.snapshot(NS+'/'+prefix+'residual_readback_v1.npz',budget)['binding']
    if actual:
        new_rows=[];factor_arrays={}
        for i in indices:
            budget();row=model['primitive_rows'][i];a=bases[i];n=denominators[i];J=np.stack(columns[i],axis=1)
            factor_arrays[f'anchor_residual_{i}']=a;factor_arrays[f'residual_jacobian_{i}']=J;factor_arrays[f'linear_float64_{i}']=np.asarray([slope(a,J[:,j],n) for j in range(23)])
            new_rows.append(dict(primitive_index=i,key=row['key'],kind='SO3_residual_Gauss_Newton_only',normalization_denominator=n,residual_coordinates=len(a),constant_float64=energy(a,n),factor_definition='Exact real serialized-factor E(c)=sum_k(a[k]+sum_j J[k,j]*c[j])^2/N; local SO3 approximation only',original_scientific_bounds_unchanged=True,no_Gram_constructed=True))
        with (OUT/'actual14_residual_factors_v1.npz').open('xb') as f:np.savez(f,**factor_arrays);f.flush();os.fsync(f.fileno())
        merged=sorted(existing['rows']+new_rows,key=lambda r:r['primitive_index']);c.require(len(merged)==83 and len({r['primitive_index'] for r in merged})==83,'Old69 plus exactly14 new factors')
        save('actual83_partial_curvature_model_v1.json',dict(status='PARTIAL83_RESIDUAL_MODEL_ONLY_NO_POINT_OR_SOLVE',rows=merged,existing69_model_binding=scope['existing69_model_binding'],existing69_factor_binding=scope['existing69_factors_binding'],new14_factor_binding=c.snapshot(NS+'/actual14_residual_factors_v1.npz',budget)['binding'],full_original_model_binding=scope['original_model_binding'],modeled_squared_rows=83,unknown_squared_curvature_rows=2842,raw_face_affine_rows=3060,all_original11970_sides_native173_canonical42_floor1440_OR7_mandatory=True,SO3_Gauss_Newton_is_not_exact_physical_curvature=True,raw_face_floor_failure_not_repaired_by_factor_extension=True,Gram_constructions=0,no_real_parameter_admission=True))
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r,budget)
    budget();save(prefix+'CPU_review_v1.json',dict(status='PASS_E443_ACTUAL14_FACTOR_EXTENSION_NO_SOLVE' if actual else 'PASS_E443_REAL14_RESIDUAL_SLOPE_PREFLIGHT_NO_MODEL',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,real_residual_slope_checks=checks,real_residual_slope_count=322,anchor_energy_checks=base_checks,maximum_slope_error=maximum_error,maximum_slope_error_over_original_numeric_gate=max_normalized,residual_readback_binding=sample_binding,Gram_constructions=0,partial_model_constructions=int(actual),parameter_map_open_attempts=attempts,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,new_updates=0,original_quality='147/173_NOT_REEVALUATED'))

def launch(actual=False):
    c.framework_free();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_'
    if actual:
        ready=load('startup_acceptance_v1.json');c.require(ready['status']=='PASS_E443_PREPARED14_EXTENSION_NO_MODEL_BUILT' and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'],'Accepted14-factor preparation')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    c.require(not (OUT/(prefix+'consumed_v1.json')).exists(),'Once-only CPU phase, no automatic retry');nonce=uuid.uuid4().hex;save(prefix+'consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'CPU parent deadline/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(prefix+'stdout.txt')).open('xb') as out,(OUT/(prefix+'stderr.txt')).open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--actual-worker' if actual else '--preflight-worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E443_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Original curvature-model CPU worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    save(prefix+'CPU_outcome_v1.json',dict(status='PASS_E443_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E443_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E443_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E443_NO_RETRY',actual=actual,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:sys.exit(prepare())
    elif sys.argv[1:]==['--run']:sys.exit(launch(True))
    elif sys.argv[1:]==['--preflight-worker']:worker(False)
    elif sys.argv[1:]==['--actual-worker']:worker(True)
    else:raise SystemExit('Use --prepare or --run')
