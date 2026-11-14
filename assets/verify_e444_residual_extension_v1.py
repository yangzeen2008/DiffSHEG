# coding: utf-8
"""Independent full14 factor readback and unchanged69 references; no Gram or point."""
from pathlib import Path
from fractions import Fraction as F
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e443_residual_extension_v1 as build
from assets.finalize_e400_composite_output_v1 import arrays
c=build.c;SOURCE='assets/verify_e444_residual_extension_v1.py'
NS='logs/e444_residual_extension_readback_20261019';OUT=ROOT/NS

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
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E444_NONCE')==token['nonce'],'Owned independent review')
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
    prepared=build.load('CPU_plan_v1.json');actual=build.load('actual_CPU_review_v1.json');merged=build.load('actual83_partial_curvature_model_v1.json');scope=read(build.SCOPE);previous=read(scope['existing69_model_binding']['path']);original=read(scope['original_model_binding']['path']);matrix=arrays(scope['original_arrays_binding']['path'])['primitive_response'][1]
    factors=arrays(merged['new14_factor_binding']['path']);pre=arrays(build.load('preflight_CPU_review_v1.json')['residual_readback_binding']['path']);replay=arrays(actual['residual_readback_binding']['path']);indices=prepared['indices']
    old_rows={r['primitive_index']:r for r in previous['rows']};all_rows={r['primitive_index']:r for r in merged['rows']};new_rows={i:all_rows[i] for i in indices}
    c.require(len(previous['rows'])==len(old_rows)==69 and len(merged['rows'])==len(all_rows)==83 and set(all_rows)==set(old_rows)|set(indices) and not set(old_rows)&set(indices),'Exactly69 old plus14 selected new rows')
    c.require(all(all_rows[i]==row for i,row in old_rows.items()) and merged['existing69_model_binding']==scope['existing69_model_binding'] and merged['existing69_factor_binding']==scope['existing69_factors_binding'],'Original69 metadata and immutable factor archive bindings exactly preserved')
    expected_keys={prefix+str(i) for i in indices for prefix in ('anchor_residual_','residual_jacobian_','linear_float64_')};c.require(set(factors)==expected_keys and len(factors)==42,'Exactly14 anchor/Jacobian/linear triples; no Gram arrays')
    recorded={(r['primitive_index'],r['direction_index']):r for r in actual['real_residual_slope_checks']};native={g['metric']:g for g in original['native173_original_direct_guards']}
    slope_count=exact_count=coordinates=0;worst_slope=0.;rows=[];exact_samples=[];slope_rows=[]
    for i in indices:
        budget();row=new_rows[i];primitive=original['primitive_rows'][i];sa,a,ta=factors[f'anchor_residual_{i}'];sj,J,tj=factors[f'residual_jacobian_{i}'];sl,linear,tl=factors[f'linear_float64_{i}'];N=len(a)
        if primitive['family']=='transition_energy':n=1
        elif primitive['family']=='MSE':
            guard=native[primitive['lineage']['native']];n=len(guard['group_indices'])*len(guard['committed_endpoints'])
        else:
            unused,group,span=primitive['key'].split('/');start,stop=map(int,span.split(':'));guard=next(g for g in native.values() if g['kind']=='native_component_MSE' and g['component']=='gesture_pose' and g['group']==group);n=(stop-start)**2*len(guard['group_indices'])
        c.require(sa==(N,) and sj==(N,23) and sl==(23,) and ta==tj==tl=='<f8' and N==3*n==row['residual_coordinates'] and n==row['normalization_denominator'],'All14 complete shapes/C-order Float64 layout and original family normalization')
        c.require(row['kind']=='SO3_residual_Gauss_Newton_only' and row['key']==primitive['key'] and row['original_scientific_bounds_unchanged'] and row['no_Gram_constructed'],'Original row identity and local SO3 approximation boundary')
        c.require(a.tobytes()==pre[f'anchor_residual_{i}'][1].tobytes()==replay[f'anchor_residual_{i}'][1].tobytes(),'Every anchor residual bit preserved in actual export')
        base=math.fsum(float(v)*float(v) for v in a)/n;value_limit=1e-10+1e-9*abs(primitive['base']);c.require(base.hex()==row['constant_float64'].hex() and abs(base-primitive['base'])<=value_limit,'Full anchor energy reproduced with original numerical gate')
        for j in range(23):
            budget();col=[float(J[k*23+j]) for k in range(N)];c.require(all(math.isfinite(v) for v in col),'No nonfinite or padded factor column')
            if j==0:c.require(all(v==float(w) for v,w in zip(col,pre[f'first_existing_direction_residual_{i}'][1])) and all(v==float(w) for v,w in zip(col,replay[f'first_existing_direction_residual_{i}'][1])),'Full first-column factor bits match admitted preflight and actual readback')
            products=[float(u)*v for u,v in zip(a,col)];derived=2*math.fsum(products)/n;want=float(matrix[i*23+j]);limit=1e-8+1e-7*abs(want)
            c.require(derived.hex()==float(linear[j]).hex()==recorded[i,j]['replayed_slope'].hex() and abs(derived-want)<=limit,'All322 serialized factors/linear coefficients/recorded actual slopes/original archived columns agree')
            worst_slope=max(worst_slope,abs(derived-want)/limit);slope_count+=1;slope_rows.append(dict(primitive_index=i,direction_index=j,derived_factor_slope=derived,original_slope=want,numeric_error=abs(derived-want),original_numeric_limit=limit))
            if j in (0,22):
                c.require(all(v==0 or abs(v)>=sys.float_info.min for v in products),'No subnormal rounded products in reduction bound')
                exact=2*sum((F(float(u))*F(v) for u,v in zip(a,col)),F(0))/n;bound=4*gamma(2*N+8)*math.fsum(abs(v) for v in products)/n+8*math.ulp(derived)
                c.require(abs(F(derived)-exact)<=F(bound),'Exact-real selected anchor-factor derivative within computed reduction bound')
                exact_samples.append(dict(primitive_index=i,direction_index=j,exact_real_derivative=pack(exact),rounded_factor_derivative=derived,numeric_reduction_bound=bound));exact_count+=1
        coordinates+=N;rows.append(dict(primitive_index=i,key=row['key'],residual_coordinates=N,normalization_denominator=n,independent_anchor_energy=base,original_anchor_energy=primitive['base'],all23_factor_slopes_verified=True,SO3_Gauss_Newton_not_exact_physical_curvature=True))
    c.require(slope_count==322 and exact_count==28 and coordinates==195795,'Complete14-factor coverage')
    c.require(merged['full_original_model_binding']==scope['original_model_binding'] and merged['modeled_squared_rows']==83 and merged['unknown_squared_curvature_rows']==2842 and merged['raw_face_affine_rows']==3060 and merged['Gram_constructions']==0 and merged['all_original11970_sides_native173_canonical42_floor1440_OR7_mandatory'] and merged['no_real_parameter_admission'],'Accurate83/2842/3060 accounting and no scientific admission')
    c.require(len(original['primitive_rows'])==5985 and len(original['conjunctive_rhs_exact'])==11970 and len(original['native173_original_direct_guards'])==173 and len(original['canonical42_original_direct_guards'])==42 and len(original['original1440_floor_links'])==1440 and len(original['existential_obligations'])==7 and sum(len(g['candidate_primitive_indices']) for g in original['existential_obligations'])==13680,'All original11970/173/42/1440/7OR13680 obligations unchanged')
    failed=read(scope['exact_review_binding']['path']);c.require(not failed['exact_mixed_surrogate_passed'] and len(failed['violations'])==20 and any(v['family']=='raw_face' and v['original_side_index']%2==1 for v in failed['violations']),'Prior20 failed sides and raw-face lower rejection archive retained, not reevaluated')
    samples=save('exact_selected_anchor_factor_derivatives_v1.json',dict(status='PASS_28_EXACT_REAL_ANCHOR_FACTOR_DERIVATIVES',samples=exact_samples,not_Gram_or_Hessian=True))
    scalar=save('all322_serialized_factor_slope_readbacks_v1.json',dict(status='PASS_ALL322_ORIGINAL_SLOPES_FROM_SERIALIZED_FACTORS',rows=slope_rows,scientific_tolerance_unchanged=0))
    summary=save('all14_factor_shapes_energies_and69_reference_review_v1.json',dict(status='PASS14_COMPLETE_FACTORS_AND69_IMMUTABLE_REFERENCES',rows=rows,existing69_rows_metadata_identical=True,existing69_factor_binding_unchanged=True,new_factor_arrays=42,total_model_rows=83,unknown_squared_curvature_rows=2842,raw_face_affine_rows=3060,stored_coefficient_point_not_evaluated=True))
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E444_ALL14_SERIALIZED_FACTORS_AND69_REFERENCES_READ_BACK',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_factor_rows=14,total_model_rows=83,factor_coordinates=coordinates,scalar_slope_checks=slope_count,exact_selected_anchor_factor_derivative_checks=exact_count,maximum_factor_slope_error_over_original_numeric_gate=worst_slope,exact_derivative_binding=samples,all_slope_binding=scalar,factor_summary_binding=summary,all_original_guards_retained=True,parameter_map_open_attempts=attempts,new_curvature_models=0,new_Gram_constructions=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_AD_calls=0,new_GPU_calls=0,new_solves=0,new_updates=0,original_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh14-factor readback namespace');prepared=build.load('CPU_plan_v1.json');actual=build.load('actual_CPU_review_v1.json');out=build.load('actual_CPU_outcome_v1.json');model=build.load('actual83_partial_curvature_model_v1.json')
    c.require(actual['status']=='PASS_E443_ACTUAL14_FACTOR_EXTENSION_NO_SOLVE' and actual['Gram_constructions']==0 and actual['partial_model_constructions']==1 and actual['CPU_seconds']<180 and out['status']=='PASS_E443_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and out['parent_seconds']<210,'One actual14 extension and83 reference built within fixed budget')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(closed(out['owned_cleanup']),'Original builder resources closed before readback')
    for row in prepared['inputs']+prepared['sources']+prepared['protected']:c.verify(row)
    c.require(c.snapshot(model['new14_factor_binding']['path'])['binding']==model['new14_factor_binding'],'Actual14 factor archive digest')
    extra=[build.NS+'/'+n for n in ['CPU_plan_v1.json','actual_CPU_review_v1.json','actual_CPU_outcome_v1.json','actual83_partial_curvature_model_v1.json','next_single_CPU14_extension_build_scope_v1.json','startup_acceptance_v1.json']]+[model['new14_factor_binding']['path'],actual['residual_readback_binding']['path'],build.load('preflight_CPU_review_v1.json')['residual_readback_binding']['path'],'logs/e438_curvature_correction_preparation_20261019/CPU_plan_v1.json','logs/e438_curvature_correction_preparation_20261019/preflight_real_constraint_values_and_jacobian_v1.npz']
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E444_FULL14_FACTOR_AND69_REFERENCE_READBACK',inputs=prepared['inputs']+[c.snapshot(path) for path in extra],sources=prepared['sources']+[c.snapshot(SOURCE)],protected=prepared['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,exact_anchor_factor_columns_per_model=[0,22],scientific_tolerance=0,automatic_retries=0,new_Gram_constructions=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_AD_calls=0,new_GPU_calls=0,new_solves=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Parent210sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'One independent CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E444_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Independent readback completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resource cleanup')
    save('CPU_outcome_v1.json',dict(status='PASS_E444_READBACK_AND_RESOURCES_CLOSED' if not errors else 'STOP_E444_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E444_READBACK_AND_RESOURCES_CLOSED' if not errors else 'STOP_E444_NO_RETRY',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
