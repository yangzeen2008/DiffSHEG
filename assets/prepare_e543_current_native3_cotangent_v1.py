"""One actual CPU output-leaf AD with analytic and same-point JVP review."""
from pathlib import Path
from fractions import Fraction as F
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import strict_common_anchor_runtime_e537_v1 as p
from assets.build_e543_native3_output_geometry_v1 import build,TARGET as GEOMETRY
c=p.c
NS='logs/e543_current_Wayne_native3_output_cotangent_20261020';OUT=ROOT/NS
PREV='logs/e542_current_certificate_information_design_20261020'
SOURCE='assets/prepare_e543_current_native3_cotangent_v1.py'
read=p.read;bind=lambda path:c.snapshot(path)['binding'];check=p.binding_check


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def worker():
    c.framework_free();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E543_NONCE')==token['nonce'] and bind(NS+'/CPU_plan_v1.json')==token['plan_binding'],'Original isolated output-only CPU child')
    forbidden={str((ROOT/x).resolve()).casefold() for x in plan['blocked_parameter_paths']}
    allowed={str((ROOT/b['path']).resolve()).casefold() for b in plan['array_bindings']}
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'No output worker children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve();c.require(str(path).casefold() not in forbidden,'No model/checkpoint/map access')
            if path.suffix.lower() in ('.npz','.bin','.tar','.pth','.pt'):c.require(str(path).casefold() in allowed,'Only four actual current-Wayne scientific archives')
    sys.addaudithook(audit)
    for b in plan['input_bindings']:check(b)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    began=time.monotonic();proc=psutil.Process();peak=0;AD_calls=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists()
            and not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU90s/2GiB/STOP/no network or CUDA')
        c.require(time.monotonic_ns()<token['owner_deadline_ns'],'Original CPU owner120s')
    def arrays(b):
        check(b,budget)
        with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    design=read(plan['design_binding']['path']);bank=arrays(plan['array_bindings'][1]);reference=arrays(plan['array_bindings'][0])
    archived={k[len('fixed_candidate_'):]:v for k,v in reference.items()}
    from assets.common_anchor_direction01_e537_v1 import validate_capture
    captures=[];primal_count=0
    for b in plan['array_bindings'][2:]:
        raw=arrays(b);primal={k[7:]:v for k,v in raw.items() if k.startswith('primal_')};tangent={k[8:]:v for k,v in raw.items() if k.startswith('tangent_')}
        validate_capture(np=np,primal=primal,tangent=tangent,archived=archived,require=c.require)
        captures.append(raw['tangent_committed']);primal_count+=len(primal)
    y=archived['committed'];truth=bank['gt_normalized'][0,:60][None].astype(np.float64)
    c.require(y.shape==truth.shape==(1,60,192) and y.dtype==np.float64 and primal_count==26,'Same current output and complete two captures')
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(read(plan['original_runtime_protocol_binding']['path']),budget)
    from assets.native3_output_geometry_e543_v1 import torch_scalar,analytic_adjoint
    current=read(plan['current_response_bindings'][1]['path']);native={r['metric']:r for r in current['current_branch_context']['native_guard_rows']}
    packet=read(plan['scalar_packet_binding']['path']);rules=plan['numeric_rules'];weights=[t['actual_signed_Float64_scalar_coefficient'] for t in packet['primitive_terms']]
    c.require(len(packet['primitive_terms'])==3 and packet['primitive_terms'][2]['key']=='component_mse/face_velocity/seam/other_face'
        and len(native[packet['primitive_terms'][2]['key']]['group_indices'])==24,'Three actual native conditions and24 face channels')
    independent=analytic_adjoint(np,Rotation,y,truth,bank,packet,native,budget,c.require)
    with torch.no_grad():scalar0,values0=torch_scalar(torch,torch.from_numpy(y),torch.from_numpy(truth),bank,packet,native,budget)
    expected=[t['actual_native_value'] for t in packet['primitive_terms']];value_checks=[]
    for i,want in enumerate(expected):
        limit=rules['value_abs']+rules['value_rel']*abs(want)
        error=max(abs(float(values0[i])-want),abs(float(independent['primitive_values'][i])-want))
        c.require(error<=limit,'Every true native scalar agrees with own saved value')
        value_checks.append(dict(term_index=i,expected=want,torch=float(values0[i]),independent=float(independent['primitive_values'][i]),maximum_error=error,numeric_limit=limit))
    responses=[read(b['path']) for b in plan['current_response_bindings']]
    expected_slopes=[];term_pairs=[]
    for j,(v,response) in enumerate(zip(captures,responses)):
        by_key={r['metric']:r for r in response['native_rows']};slopes=[]
        for i,t in enumerate(packet['primitive_terms']):
            want=by_key[t['key']]['plus_derivative'];got=float(independent['primitive_cotangents'][i].reshape(-1)@v.reshape(-1))
            limit=rules['primitive_slope_abs']+rules['primitive_slope_rel']*abs(want)
            c.require(abs(got-want)<=limit,'All six independent native output-adjoint/current-JVP pairings')
            slopes.append(want);term_pairs.append(dict(term_index=i,direction_index=j,expected=want,independent=got,error=abs(got-want),numeric_limit=limit))
        expected_slopes.append(slopes)
    expected_scalar=math.fsum(w*(value-t['native_cap']) for w,value,t in zip(weights,expected,packet['primitive_terms']))
    scalar_limit=rules['value_abs']+rules['value_rel']*abs(expected_scalar)
    c.require(max(abs(float(scalar0)-expected_scalar),abs(independent['scalar']-expected_scalar))<=scalar_limit,'Same native3 violation scalar, not linear seed value')
    save('pre_AD_actual_native3_values_and_six_pairings_v1.json',dict(status='PASS_ACTUAL_CURRENT_NATIVE3_NO_AD_PREFLIGHT',value_checks=value_checks,
        independent_native_JVP_pairs=term_pairs,CPU_output_AD_calls=0,original26_primal_arrays_byte_exact=True))
    budget();leaf=torch.from_numpy(y.copy()).requires_grad_(True)
    scalar,values=torch_scalar(torch,leaf,torch.from_numpy(truth),bank,packet,native,budget)
    c.require(AD_calls==0,'Exactly one actual output AD call')
    AD_calls+=1;q=torch.autograd.grad(scalar,leaf,create_graph=False,retain_graph=False,allow_unused=False)[0].detach().numpy().copy()
    aq=independent['composite_cotangent'];errors=np.abs(q-aq);limits=rules['normal_coordinate_abs']+rules['normal_coordinate_rel']*np.abs(aq)
    c.require(q.shape==(1,60,192) and np.isfinite(q).all() and np.all(errors<=limits),'All11520 output-gradient coordinates match independent physical transpose')
    pairs=[];eps=np.finfo(np.float64).eps;gamma=(11520*eps)/(1-11520*eps)
    for j,(v,slopes) in enumerate(zip(captures,expected_slopes)):
        exact=sum((F(w)*F(s) for w,s in zip(weights,slopes)),F(0));want=float(exact)
        got=float(q.reshape(-1)@v.reshape(-1));other=float(aq.reshape(-1)@v.reshape(-1))
        inherited=sum(abs(w)*(rules['primitive_slope_abs']+rules['primitive_slope_rel']*abs(s)) for w,s in zip(weights,slopes))
        rounding=gamma*max(float(np.abs(q*v).sum()),float(np.abs(aq*v).sum()));limit=inherited+rounding
        c.require(max(abs(got-want),abs(other-want))<=limit,'Both actual current composite pairings with serialized, non-zero-filled expectations')
        c.require(str(exact)==design['current_two_JVP_expectations_exact'][j],'Frozen Float64 multiplier moments')
        pairs.append(dict(direction_index=j,serialized_weight_expected_exact=str(exact),expected_float=want,output_AD=got,independent=other,
            maximum_error=max(abs(got-want),abs(other-want)),inherited_native_slope_budget=inherited,binary64_accumulation_allowance=rounding,numeric_limit=limit))
    scalar_value=float(scalar.detach());linear_dot=float(q.reshape(-1)@y.reshape(-1));norm=float(np.square(q).sum())
    c.require(norm>0 and math.isfinite(norm) and abs(scalar_value-expected_scalar)<=scalar_limit,'Finite nonzero output cotangent and correct native scalar')
    budget()
    path=OUT/'current_native3_output_cotangent_arrays_v1.npz'
    with path.open('xb') as f:np.savez(f,cotangent=q,independent_cotangent=aq,independent_native_cotangents=independent['primitive_cotangents'],
        original_anchor_committed=y,native_values=values.detach().numpy().copy());f.flush();os.fsync(f.fileno())
    array_binding=bind(NS+'/current_native3_output_cotangent_arrays_v1.npz')
    seed=save('admitted_current_native3_output_seed_v1.json',dict(status='ADMITTED_CPU_ONLY_FIXED_CURRENT_OUTPUT_SEED',array_binding=array_binding,
        case_id=design['case_id'],fixed_point_state_hash=design['fixed_point_state_hash'],scalar_packet_binding=plan['scalar_packet_binding'],
        native3_violation_scalar=scalar_value,linear_seed_dot_current_output=linear_dot,
        future_GPU_linear_objective='Detached saved cotangent dot actual Y; compare scalar to linear_seed_dot_current_output, not native3_violation_scalar.',
        shape=[1,60,192],dtype='Float64',CPU_output_AD_calls=1,full_parameter_gradient_unknown=True,new_parameter_direction_created=False,
        cotangent_squared_norm=norm,not_a_training_loss_or_parameter_step=True))
    review=save('actual_native3_output_coordinate_and_current_JVP_review_v1.json',dict(status='PASS_CURRENT_NATIVE3_OUTPUT_AD_AND_INDEPENDENT_GEOMETRY',
        value_checks=value_checks,independent_native_JVP_pairs=term_pairs,composite_current_JVP_pairs=pairs,
        coordinate_count=11520,maximum_coordinate_error=float(errors.max()),maximum_coordinate_error_over_limit=float((errors/limits).max()),
        scalar_value=scalar_value,expected_scalar=expected_scalar,independent_scalar=independent['scalar'],scalar_numeric_limit=scalar_limit,
        linear_seed_dot_current_output=linear_dot,minimum_independent_principal_log_pi_gap=independent['minimum_principal_log_pi_gap'],
        original26_primal_arrays_byte_exact=True,actual24_face_channels=True,original_numeric_limits_unchanged=True,
        output_gradient_is_not_parameter_gradient=True,new_parameter_AD_calls=0,new_GPU_calls=0))
    for b in plan['input_bindings']:check(b)
    budget();save('CPU_worker_result_v1.json',dict(status='COMPLETE_CURRENT_NATIVE3_OUTPUT_COTANGENT',seed_binding=seed,array_binding=array_binding,
        review_binding=review,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CPU_output_AD_calls=AD_calls,
        new_parameter_VJPs=0,new_GPU_calls=0,new_parameter_points=0,new_directions=0,optimizer_updates=0))


def owned(plan_binding,environment):
    qpc,unused,closer,support=c.helpers();jobs=qpc.load_bound_module(environment['phase_job_factory_source']['binding'])
    job=proc=construction=cleanup=None;errors=[];began=time.monotonic();nonce=uuid.uuid4().hex;start=time.monotonic_ns()
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=plan_binding,owner_start_ns=start,owner_deadline_ns=start+120*10**9))
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Original CPU owner110s/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One original CPU worker/2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,**environment['expected_CPU'],E543_NONCE=nonce,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Actual output-only CPU calculation returned0')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    value=dict(errors=errors,resources_closed=bool(cleanup and p.closed(cleanup)),owned_cleanup=cleanup,parent_seconds=time.monotonic()-began)
    save('CPU_owned_outcome_v1.json',value);c.require(not errors and value['resources_closed'],'Original CPU computation and all native resource closure')


def main():
    c.framework_free();c.require(not OUT.exists(),'One named CPU output AD preparation, no automatic retry')
    scope=read(PREV+'/next_CPU_current_Wayne_native3_cotangent_preparation_scope_v2.json')
    for b in scope['input_bindings']+scope['future_array_bindings']:check(b)
    c.require((ROOT/GEOMETRY).read_text('utf8')==build(),'Exactly derived native amplitude/face velocity calculus')
    original=read('logs/e538_strict_common_anchor_direction01_20261020/execution_plan_v1.json')
    OUT.mkdir();design=read(scope['input_bindings'][0]['path'])
    terms=[]
    for term in design['terms']:
        terms.append(dict(key=term['metric'],family='amplitude_energy' if term['current_metric_context']['kind']=='native_absolute_amplitude_error' else 'MSE',
            physical_primitive_lineage=dict(native=term['metric']),actual_signed_Float64_scalar_coefficient=term['serialized_Float64_weight'],
            exact_certificate_multiplier=term['certificate_weight_exact'],native_cap=term['own_Wayne_cap'],actual_native_value=term['actual_value']))
    packet=save('frozen_current_native3_scalar_packet_v1.json',dict(status='FIXED_CURRENT_WAYNE_TRUE_NATIVE3_NOT_ENERGY_SURROGATE',primitive_terms=terms,
        design_binding=scope['input_bindings'][0],case_id=design['case_id'],fixed_point_state_hash=design['fixed_point_state_hash']))
    numeric_binding=bind('logs/e412_certificate22_output_cotangent_20261018/CPU_plan_v1.json');numeric=read(numeric_binding['path']);check(numeric_binding)
    numeric_rules={k:numeric[k] for k in ('value_abs','value_rel','primitive_slope_abs','primitive_slope_rel','normal_coordinate_abs','normal_coordinate_rel')}
    paths=[SOURCE,'assets/build_e543_native3_output_geometry_v1.py',GEOMETRY,'assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/worker_platform_cache_e390_v1.py']
    inputs=list({b['path']:b for b in scope['input_bindings']+scope['future_array_bindings']+[packet,numeric_binding,original['platform_binding'],original['original_runtime_protocol_binding']]+[bind(x) for x in paths]}.values())
    responses=[bind('logs/'+name+'/Wayne_CPU/case173_and5985_directional_response_v1.json') for name in ('e534_strict_common_anchor_direction00_20261020','e538_strict_common_anchor_direction01_20261020')]
    plan=save('CPU_plan_v1.json',dict(status='FROZEN_ONE_CPU_NATIVE3_OUTPUT_AD',input_bindings=inputs,array_bindings=scope['future_array_bindings'],
        design_binding=scope['input_bindings'][0],scalar_packet_binding=packet,current_response_bindings=responses,platform_binding=original['platform_binding'],
        original_runtime_protocol_binding=original['original_runtime_protocol_binding'],blocked_parameter_paths=original['blocked_parameter_paths'],numeric_rules=numeric_rules,
        numerical_rules_origin_binding=numeric_binding,maximum_CPU_output_AD_calls=1,worker_seconds=90,owner_seconds=120,host_RSS_bytes=2<<30,new_GPU_calls=0,new_parameter_VJPs=0))
    environment=read('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    owned(plan,environment)
    result=read(NS+'/CPU_worker_result_v1.json')
    c.require(result['CPU_output_AD_calls']==1 and result['new_parameter_VJPs']==result['new_GPU_calls']==0,'Exactly one output-only AD, no parameter work')
    for b in inputs:check(b)
    print(json.dumps(dict(status='PASS_E543_ACTUAL_CPU_NATIVE3_COTANGENT',CPU_output_AD_calls=1,new_GPU_calls=0,resources_closed=True)))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('Explicit current native3 CPU entry only')
