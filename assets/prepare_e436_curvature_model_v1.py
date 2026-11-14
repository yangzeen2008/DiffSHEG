# coding: utf-8
"""Prepare69 residual models; preflight never constructs a23x23 Gram."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e433_saved_output_proxy_v1 as prior
c=prior.c;SOURCE='assets/prepare_e436_curvature_model_v1.py';HELPER='assets/curvature_model_e436_v1.py'
NS='logs/e436_curvature_model_preparation_20261019';OUT=ROOT/NS
SCOPE='logs/e435_proxy_curvature_audit_20261019/next_CPU_curvature_model_preparation_scope_v1.json'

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
    model=read(old['inputs']['model']['binding']['path']);face=[r['index'] for r in model['primitive_rows'] if (r['family']=='MSE' and r['key'].startswith('component_mse/face_')) or (r['family']=='amplitude_energy' and r['key'].startswith('face_temporal'))]
    c.require(face==scope['face_squared_primitive_indices'] and len(face)==57 and len(scope['observed_SO3_failure_primitive_indices'])==12,'Original57+12 selection')
    extras=[SOURCE,HELPER,'assets/proxy_curvature_e435_v1.py','assets/saved_direction_protection_e383_v2.py','assets/audit_e435_proxy_curvature_v1.py']
    for path in extras[:2]:
        tree=ast.parse((ROOT/path).read_bytes());c.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','make_dual','dual_level','step','linprog','minimize','solve','lstsq') for n in ast.walk(tree)),'No AD/optimizer/solve path')
    inputs=[c.snapshot(SCOPE)]+list(old['inputs'].values())+[c.snapshot(b['path']) for k,b in scope.items() if k.endswith('_binding') and isinstance(b,dict)]
    paths=['logs/e435_proxy_curvature_audit_20261019/CPU_review_v1.json','logs/e435_proxy_curvature_audit_20261019/observed_residuals_and_analytic_projections_v1.npz','logs/e434_existing_output_proxy_review_20261019/metric_and_primitive_diagnostics_v1.json']
    inputs += [c.snapshot(p) for p in paths]
    for row in old['sources']+old['protected']+inputs:c.verify(row)
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='PREPARED_E436_NO_GRAM_PREFLIGHT',inputs=inputs,sources=old['sources']+[c.snapshot(p) for p in extras],protected=old['protected'],captures=old['captures'],saved_proxy=c.snapshot(scope['saved_proxy_binding']['path']),face_indices=face,rotation_indices=scope['observed_SO3_failure_primitive_indices'],preflight_worker_seconds=90,preflight_parent_seconds=110,future_worker_seconds=180,future_parent_seconds=210,CPU_RSS_bytes=2<<30,preflight_output_bytes=32<<20,future_output_bytes=64<<20,preflight_Gram_constructions=0,future_quadratic_rows=69,automatic_retries=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,original_numeric_slope_abs=1e-8,original_numeric_slope_rel=1e-7,original_numeric_value_abs=1e-10,original_numeric_value_rel=1e-9,scientific_tolerance=0))
    return launch(False)

def worker(actual=False):
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_';token=load(prefix+'consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E436_NONCE')==token['nonce'],'Original owned CPU worker')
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
        c.require(time.monotonic()-began<(180 if actual else 90) and peak<2<<30 and not (OUT/'STOP.json').exists(),'Original CPU budget/RSS/STOP')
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
    from assets.curvature_model_e436_v1 import face_linear,select_residual,energy,slope,build_diagnostic_model,symbolic_face_contract
    from assets.saved_output_proxy_e433_v1 import validate_capture
    face_set=set(plan['face_indices']);indices=plan['face_indices']+plan['rotation_indices'];c.require(len(indices)==len(set(indices))==69,'69 distinct original squared primitives')
    spans=sorted({tuple(map(int,model['primitive_rows'][i]['key'].split('/')[-1].split(':'))) for i in plan['rotation_indices'] if model['primitive_rows'][i]['family']=='amplitude_energy'})
    first=value_core(np,torch,anchor,truth,bank,spans,budget);groups,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);masks={i:{k:v.numpy().copy() for k,v in rollout_support('cold_start',i)['masks'].items()} for i in range(4)}
    data=archive(old['inputs']['arrays']['binding']['path']);coefficients=get('candidate')['x'];anchor_raw=archive(old['inputs']['anchor_raw']['binding']['path']);archived={k[len('fixed_candidate_'):]:v for k,v in anchor_raw.items() if k.startswith('fixed_candidate_')}
    bases={};denominators={};projected={};columns={} if actual else None;checks=[];maximum_error=0.;max_normalized=0.;symbolic=[];sample={}
    for j,entry in enumerate(plan['captures']):
        budget();c.require(entry['index']==j,'Original direction order');c.verify(entry['capture'],budget);tangent=validate_capture(np,archive(entry['capture']['binding']['path']),archived,c.require)
        # Physical first derivatives applied to EXISTING observed network JVPs;
        # no forward AD, new network differentiation, or finite differences.
        geometry=scipy_geometry(np,Rotation,anchor,tangent,truth,bank,budget,c.require);rotation_linear=linear_core(np,geometry);facial=face_linear(np,tangent,bank)
        for i in indices:
            row=model['primitive_rows'][i];a,d,n=select_residual(np,row,native,first,facial if i in face_set else rotation_linear,groups,faces,masks)
            if j==0:
                bases[i]=a;denominators[i]=n;projected[i]=np.zeros_like(d)
                if actual:columns[i]=[]
                value=energy(a,n);want=row['base'];limit=1e-10+1e-9*abs(want);c.require(abs(value-want)<=limit,'Original residual energy base parity')
                if i in face_set:symbolic.append(symbolic_face_contract(row,native.get(row['lineage'].get('native'))))
                sample[f'anchor_residual_{i}']=a.copy()
            else:c.require(n==denominators[i] and a.tobytes()==bases[i].tobytes(),'Same immutable residual base')
            got=slope(a,d,n);want=float(data['primitive_response'][i,j]);error=abs(got-want);limit=1e-8+1e-7*abs(want)
            c.require(error<=limit,'Every original residual-JVP slope agrees with its genuine archived column');maximum_error=max(maximum_error,error);max_normalized=max(max_normalized,error/limit)
            checks.append(dict(primitive_index=i,direction_index=j,replayed_slope=got,original_slope=want,error=error,numeric_limit=limit))
            projected[i]+=coefficients[j]*d
            if actual:columns[i].append(d)
        del geometry,rotation_linear,facial,tangent
    c.require(len(checks)==1587,'69x23 real slope checks')
    old_curvature=read('logs/e435_proxy_curvature_audit_20261019/CPU_review_v1.json');old_rows={r['primitive_index']:r for r in old_curvature['physical_failure_decompositions']};old_raw=archive(old_curvature['raw_residual_binding']['path']);stored_proxy=read('logs/e434_existing_output_proxy_review_20261019/metric_and_primitive_diagnostics_v1.json')['all5985_primitive_comparisons'];replays=[];model_rows=[];factor_arrays={}
    for i in indices:
        budget();row=model['primitive_rows'][i];a=bases[i];n=denominators[i];d=projected[i];quadratic=energy(d,n);linear=math.fsum(float(data['primitive_response'][i,j])*coefficients[j] for j in range(23));prediction=row['base']+linear+quadratic
        replay=dict(primitive_index=i,key=row['key'],kind='face_real_quadratic_identity_with_float_evaluation' if i in face_set else 'SO3_residual_Gauss_Newton_only',original_base=row['base'],residual_base_energy=energy(a,n),fixed_archived_linear_change=linear,fixed_projected_residual_quadratic=quadratic,fixed_quadratic_prediction=prediction,same_saved_output_proxy_value=stored_proxy[i]['physical_output_proxy_value'],proxy_minus_quadratic_prediction=stored_proxy[i]['physical_output_proxy_value']-prediction,does_not_admit_a_new_or_real_point=True)
        if i in old_rows:
            previous=old_raw[f'analytic_projected_residual_{i}'];error=float(np.max(np.abs(d-previous)));limit=float(np.max(1e-8+2e-7*np.abs(previous)));c.require(np.all(np.abs(d-previous)<=1e-8+2e-7*np.abs(previous)),'Same fixed coefficients reproduce prior analytic projected residual within original physical-coordinate numeric gate')
            replay.update(prior16_projection_max_error=error,prior_physical_coordinate_numeric_limit=limit,quadratic_upper_violation=prediction>float(row['upper_exact']))
        replays.append(replay);sample[f'fixed_existing_coeff_projected_residual_{i}']=d.copy()
        if actual:
            built=build_diagnostic_model(np,a,columns[i],n);factor_arrays[f'anchor_residual_{i}']=a;factor_arrays[f'residual_jacobian_{i}']=built['residual_jacobian'];factor_arrays[f'linear_float64_{i}']=built['linear'];factor_arrays[f'Gram_float64_diagnostic_{i}']=built['gram_float64_diagnostic']
            prediction_from_factors=energy(a+built['residual_jacobian']@np.asarray(coefficients,dtype=np.float64),n)
            model_rows.append(dict(primitive_index=i,key=row['key'],kind=replay['kind'],normalization_denominator=n,residual_coordinates=len(a),constant_float64=built['constant'],factor_definition='Exact real E(c)=sum_k(r0[k]+sum_j J[k,j]*c[j])^2/N for the serialized FLOAT factors',Gram_exact_real_definition='sum_k J[k,i]*J[k,j]/N',exact_real_factor_Gram_is_PSD=True,rounded_Gram_is_diagnostic_not_exact_PSD_certificate=True,float_factor_face_polynomial_has_operator_rounding=True,original_scientific_bounds_unchanged=True,fixed_coefficient_factor_prediction=prediction_from_factors))
    with (OUT/(prefix+'residual_replay_v1.npz')).open('xb') as f:np.savez(f,**sample);f.flush();os.fsync(f.fileno())
    sample_binding=c.snapshot(NS+'/'+prefix+'residual_replay_v1.npz',budget)['binding']
    if actual:
        with (OUT/'actual69_residual_factors_v1.npz').open('xb') as f:np.savez(f,**factor_arrays);f.flush();os.fsync(f.fileno())
        save('actual69_partial_curvature_model_v1.json',dict(status='PARTIAL_OUTPUT_CURVATURE_MODEL_ONLY_NO_CANDIDATE',rows=model_rows,exact_real_face_operator_contracts=symbolic,factor_arrays_binding=c.snapshot(NS+'/actual69_residual_factors_v1.npz',budget)['binding'],full_original_model_binding=old['inputs']['model']['binding'],all_original11970_sides_native173_canonical42_floor1440_OR7_mandatory=True,other_curvature_and_network_remainders_unmodeled=True,positive_energy_lower_bounds_and_OR_make_no_convexity_claim=True,no_real_parameter_admission=True))
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r,budget)
    budget();save(prefix+'CPU_review_v1.json',dict(status='PASS_E436_ACTUAL69_PARTIAL_CURVATURE_MODEL' if actual else 'PASS_E436_REAL69_RESIDUAL_SLOPE_PREFLIGHT_NO_GRAM',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,real_residual_slope_checks=checks,real_residual_slope_count=len(checks),maximum_slope_error=maximum_error,maximum_slope_error_over_original_numeric_gate=max_normalized,face_exact_real_operator_contracts=symbolic,fixed_existing_coefficient_replays=replays,residual_replay_binding=sample_binding,original16_quadratic_violations=sum(r.get('quadratic_upper_violation',False) for r in replays),Gram_constructions=69 if actual else 0,partial_model_constructions=int(actual),parameter_map_open_attempts=attempts,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,new_updates=0,original_quality='147/173_NOT_REEVALUATED'))

def launch(actual=False):
    c.framework_free();plan=load('CPU_plan_v1.json');prefix='actual_' if actual else 'preflight_'
    if actual:
        ready=load('startup_acceptance_v1.json');c.require(ready['status']=='PASS_E436_PREPARED69_CURVATURE_EXECUTOR_NO_MODEL_BUILT' and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'],'Accepted69-model preparation')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    c.require(not (OUT/(prefix+'consumed_v1.json')).exists(),'Once-only CPU phase, no automatic retry');nonce=uuid.uuid4().hex;save(prefix+'consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<(210 if actual else 110) and not (OUT/'STOP.json').exists(),'CPU parent deadline/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(prefix+'stdout.txt')).open('xb') as out,(OUT/(prefix+'stderr.txt')).open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--actual-worker' if actual else '--preflight-worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E436_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Original curvature-model CPU worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    save(prefix+'CPU_outcome_v1.json',dict(status='PASS_E436_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E436_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E436_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E436_NO_RETRY',actual=actual,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:sys.exit(prepare())
    elif sys.argv[1:]==['--run']:sys.exit(launch(True))
    elif sys.argv[1:]==['--preflight-worker']:worker(False)
    elif sys.argv[1:]==['--actual-worker']:worker(True)
    else:raise SystemExit('Use --prepare or --run')
