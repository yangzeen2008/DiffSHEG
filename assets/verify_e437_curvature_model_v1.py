# coding: utf-8
"""Independent scalar/factor/Gram readback of the one completed69-row model."""
from pathlib import Path
from fractions import Fraction as F
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e436_curvature_model_v1 as build
from assets.finalize_e400_composite_output_v1 import arrays
c=build.c;SOURCE='assets/verify_e437_curvature_model_v1.py'
NS='logs/e437_curvature_model_readback_20261019';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))

def gamma(k):
    u=2.**-53;c.require(k*u<.01,'Normal bounded Float64 operation count');return k*u/(1-k*u)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E437_NONCE')==token['nonce'],'Owned independent review')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter or checkpoint opens')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.framework_free();c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Independent CPU180sec/2GiB/STOP')
        c.require(not any(k.split('.')[0] in ('scipy','torch') for k in sys.modules),'No framework,AD,solver or model import')
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r,budget)
    old=build.prior.load('CPU_plan_v1.json');prepared=build.load('CPU_plan_v1.json');actual=build.load('actual_CPU_review_v1.json');model=build.load('actual69_partial_curvature_model_v1.json');original=read(old['inputs']['model']['binding']['path']);matrix=arrays(old['inputs']['arrays']['binding']['path'])['primitive_response'][1];coefficients=read(old['inputs']['candidate']['binding']['path'])['x']
    factors=arrays(model['factor_arrays_binding']['path']);pre=arrays(build.load('preflight_CPU_review_v1.json')['residual_replay_binding']['path']);replay=arrays(actual['residual_replay_binding']['path']);numeric=read('logs/e434_existing_output_proxy_review_20261019/metric_and_primitive_diagnostics_v1.json')['all5985_primitive_comparisons']
    indices=prepared['face_indices']+prepared['rotation_indices'];face=set(prepared['face_indices']);c.require(len(model['rows'])==69 and [r['primitive_index'] for r in model['rows']]==indices and len(factors)==276,'Original69 factor arrays and row order')
    c.require(build.load('preflight_CPU_review_v1.json')['residual_replay_binding']['sha256']==actual['residual_replay_binding']['sha256'],'Actual69 fixed-coefficient replay bytes match the independently admitted preflight')
    slope_count=gram_count=exact_count=coordinates=0;worst_gram=0.;worst_slope=0.;rows=[];exact_samples=[];slope_rows=[]
    for row in model['rows']:
        budget();i=row['primitive_index'];s,a,t=factors[f'anchor_residual_{i}'];shape,J,jtype=factors[f'residual_jacobian_{i}'];sl,linear,lt=factors[f'linear_float64_{i}'];sg,G,gt=factors[f'Gram_float64_diagnostic_{i}'];N=len(a);n=N if i in face else N//3
        c.require(s==(N,) and t==jtype==lt==gt=='<f8' and shape==(N,23) and sl==(23,) and sg==(23,23) and row['normalization_denominator']==n and row['residual_coordinates']==N,'Original shapes,types and scalar/vector normalization')
        c.require(a.tobytes()==pre[f'anchor_residual_{i}'][1].tobytes()==replay[f'anchor_residual_{i}'][1].tobytes(),'Every residual base bit preserved')
        columns=[[float(J[k*23+j]) for k in range(N)] for j in range(23)]
        base=math.fsum(float(v)*float(v) for v in a)/n
        c.require(base.hex()==row['constant_float64'].hex(),'Independent constant from all serialized factor coordinates')
        for j,col in enumerate(columns):
            derived=2*math.fsum(float(u)*v for u,v in zip(a,col))/n;want=matrix[i*23+j];limit=1e-8+1e-7*abs(want)
            c.require(derived.hex()==float(linear[j]).hex() and abs(derived-want)<=limit,'All1587 factor/linear/original scalar slopes')
            worst_slope=max(worst_slope,abs(derived-want)/limit);slope_count+=1;slope_rows.append(dict(primitive_index=i,direction_index=j,derived_factor_slope=derived,original_slope=want,numeric_error=abs(derived-want),original_numeric_limit=limit))
        row_worst=0.
        for j in range(23):
            budget()
            for k in range(j,23):
                products=[u*v for u,v in zip(columns[j],columns[k])]
                c.require(all(v==0 or abs(v)>=sys.float_info.min for v in products),'No subnormal products in numeric Gram error-bound assumptions')
                reference=math.fsum(products)/n;absolute=math.fsum(abs(v) for v in products)/n
                limit=2*gamma(2*N+8)*absolute+8*math.ulp(reference)
                got=float(G[j*23+k]);c.require(got==float(G[k*23+j]) and abs(got-reference)<=limit,'All rounded Gram entries agree with independent factor dots within floating-operation bound')
                ratio=0. if limit==0 else abs(got-reference)/limit;row_worst=max(row_worst,ratio);worst_gram=max(worst_gram,ratio);gram_count+=1
                if (j,k) in ((0,0),(0,22),(22,22)):
                    exact=sum((F(u)*F(v) for u,v in zip(columns[j],columns[k])),F(0))/n
                    c.require(abs(F(got)-exact)<=F(limit),'Exact selected serialized factor inner product lies within computed numerical bound')
                    exact_samples.append(dict(primitive_index=i,column_i=j,column_j=k,exact_real_inner_product=pack(exact),rounded_Gram_value=got,numeric_bound=limit,Gram_minus_exact=float(F(got)-exact)));exact_count+=1
        components=[];component_error=[]
        for k in range(N):
            products=[float(J[k*23+j])*coefficients[j] for j in range(23)];dot=math.fsum(products);v=float(a[k])+dot
            components.append(v);component_error.append(2*gamma(2*23+8)*math.fsum(abs(x) for x in products)+8*math.ulp(v))
        reference=math.fsum(v*v for v in components)/n;energy_error=math.fsum(2*abs(v)*e+e*e for v,e in zip(components,component_error))/n+2*gamma(2*N+8)*math.fsum(v*v for v in components)/n+8*math.ulp(reference)
        c.require(abs(reference-row['fixed_coefficient_factor_prediction'])<=energy_error,'Same fixed coefficient factor prediction independently reproduced within computed reduction bound')
        # These are diagnostics of the SAME fixed coefficients only, no search.
        polynomial=base+math.fsum(float(linear[j])*coefficients[j] for j in range(23))+math.fsum(coefficients[j]*float(G[j*23+k])*coefficients[k] for j in range(23) for k in range(23))
        poly_bound=energy_error+2*gamma(23*23+23+8)*(abs(base)+math.fsum(abs(float(linear[j])*coefficients[j]) for j in range(23))+math.fsum(abs(coefficients[j]*float(G[j*23+k])*coefficients[k]) for j in range(23) for k in range(23)))+8*math.ulp(polynomial)
        c.require(abs(polynomial-reference)<=poly_bound,'Rounded69 quadratic polynomials agree with their residual factors')
        actual_proxy=numeric[i]['physical_output_proxy_value'];value_limit=1e-10+1e-9*abs(actual_proxy);face_match=abs(reference-actual_proxy)<=value_limit
        if i in face:c.require(face_match,'All57 face-model predictions agree with SAME saved proxy within original physical-value numerical gate')
        upper=float(original['primitive_rows'][i]['upper_exact']);rows.append(dict(primitive_index=i,key=row['key'],kind=row['kind'],residual_coordinates=N,normalization_denominator=n,independent_fixed_factor_prediction=reference,fixed_prediction_numeric_bound=energy_error,rounded_polynomial_prediction=polynomial,polynomial_numeric_bound=poly_bound,same_saved_proxy_physical_value=actual_proxy,proxy_minus_factor_prediction=actual_proxy-reference,face_numeric_parity_with_same_saved_proxy=face_match if i in face else None,original_upper_exact=original['primitive_rows'][i]['upper_exact'],fixed_factor_prediction_violates_upper=F(reference)>F(original['primitive_rows'][i]['upper_exact']),original_bound_tolerance=0,max_Gram_consistency_error_over_numeric_bound=row_worst,not_a_real_parameter_point_or_model_quality_result=True))
        coordinates+=N
    c.require(slope_count==1587 and gram_count==19044 and exact_count==207 and coordinates==125403,'Complete agreed factor/Gram/readback coverage')
    c.require(len(original['primitive_rows'])==5985 and len(original['conjunctive_rhs_exact'])==11970 and len(original['native173_original_direct_guards'])==173 and len(original['canonical42_original_direct_guards'])==42 and len(original['original1440_floor_links'])==1440 and len(original['existential_obligations'])==7 and sum(len(g['candidate_primitive_indices']) for g in original['existential_obligations'])==13680,'Original full model/native/floor/OR structure unchanged')
    c.require(model['full_original_model_binding']==old['inputs']['model']['binding'] and model['all_original11970_sides_native173_canonical42_floor1440_OR7_mandatory'] and model['no_real_parameter_admission'],'Partial curvature model retains original full guard obligations')
    samples=save('exact_selected_factor_inner_products_v1.json',dict(status='PASS_207_EXACT_REAL_SELECTED_FACTOR_PRODUCTS',samples=exact_samples,all69_rounded_Gram_matrices_are_diagnostics_only=True,exact_real_PSD_is_by_factor_definition_not_eigendecomposition=True))
    scalar=save('all1587_factor_slope_readbacks_v1.json',dict(status='PASS_ALL1587_ORIGINAL_SLOPES_FROM_SERIALIZED_RESIDUAL_FACTORS',rows=slope_rows,scientific_tolerance_unchanged=0))
    comparisons=save('all69_same_coefficient_factor_polynomial_proxy_replay_v1.json',dict(status='PASS_SAME_FIXED_COEFFICIENT_ONLY_FACTOR_AND_POLYNOMIAL_REPLAY',rows=rows,face57_same_saved_proxy_numeric_parity=True,SO3_12_remain_approximate=True,new_coefficients_or_points=0))
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E437_ALL69_SERIALIZED_CURVATURE_MODELS_INDEPENDENT_READBACK',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,models=69,face_models=57,SO3_models=12,factor_coordinates=coordinates,scalar_slope_checks=slope_count,unique_Gram_dot_checks=gram_count,full_Gram_entries_with_symmetry=36501,exact_selected_factor_dot_checks=exact_count,maximum_Gram_error_over_computed_numeric_bound=worst_gram,maximum_factor_slope_error_over_original_numeric_gate=worst_slope,exact_factor_product_binding=samples,all_slope_binding=scalar,same_coefficient_replay_binding=comparisons,all_original_guards_retained=True,parameter_map_open_attempts=attempts,new_curvature_models=0,new_Gram_constructions=0,new_proxy_points=0,new_parameter_points=0,new_AD_calls=0,new_GPU_calls=0,new_solves=0,new_updates=0,original_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh readback namespace');prepared=build.load('CPU_plan_v1.json');actual=build.load('actual_CPU_review_v1.json');out=build.load('actual_CPU_outcome_v1.json');model=build.load('actual69_partial_curvature_model_v1.json')
    c.require(actual['status']=='PASS_E436_ACTUAL69_PARTIAL_CURVATURE_MODEL' and actual['Gram_constructions']==69 and actual['partial_model_constructions']==1 and actual['CPU_seconds']<180 and out['status']=='PASS_E436_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and out['parent_seconds']<210,'One actual69 model built within fixed budget')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(closed(out['owned_cleanup']),'Original builder resources closed before readback')
    for row in prepared['inputs']+prepared['sources']+prepared['protected']:c.verify(row)
    c.require(c.snapshot(model['factor_arrays_binding']['path'])['binding']==model['factor_arrays_binding'],'Actual factor archive SHA')
    extra=[build.NS+'/actual_CPU_review_v1.json',build.NS+'/actual_CPU_outcome_v1.json',build.NS+'/actual69_partial_curvature_model_v1.json',model['factor_arrays_binding']['path'],actual['residual_replay_binding']['path'],build.NS+'/next_CPU_build69_partial_curvature_scope_v1.json']
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E437_INDEPENDENT_FACTOR_AND_GRAM_READBACK',inputs=prepared['inputs']+[c.snapshot(path) for path in extra],sources=prepared['sources']+[c.snapshot(SOURCE)],protected=prepared['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,exact_pairs_per_model=[[0,0],[0,22],[22,22]],all_upper_Gram_pairs_per_model=276,numeric_Gram_bound='2*gamma(2*N+8)*sum(abs(rounded_products))/N+8*ulp(independent_dot/N); no subnormal products',scientific_tolerance=0,automatic_retries=0,new_proxy_points=0,new_parameter_points=0,new_AD_calls=0,new_GPU_calls=0,new_solves=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Parent210sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'One independent CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E437_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Independent readback completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resource cleanup')
    save('CPU_outcome_v1.json',dict(status='PASS_E437_READBACK_AND_RESOURCES_CLOSED' if not errors else 'STOP_E437_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E437_READBACK_AND_RESOURCES_CLOSED' if not errors else 'STOP_E437_NO_RETRY',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
