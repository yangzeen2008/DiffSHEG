# -*- coding: utf-8 -*-
"""One owned CPU physical-output gradient, independently checked, no network."""
from pathlib import Path
from decimal import Decimal,localcontext
from fractions import Fraction as F
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/build_e400_composite_output_v1.py';GEOMETRY='assets/composite_output_geometry_e400_v1.py'
NS='logs/e400_composite_output_cotangent_20261018';OUT=ROOT/NS;PRE='logs/e399_certificate_information_20261018/'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def unpack(v):return F(int(v['numerator']),int(v['denominator']))
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh one-output-gradient CPU review')
    prior=read(PRE+'execution_summary_20261018_v1.json');rb=prior['next_CPU_output_scope_binding'];c.require(c.snapshot(rb['path'])['binding']==rb,'Accepted CPU physical-output scope')
    req=read(rb['path']);old=read(PRE+'CPU_plan_v1.json');paths=dict(prior=PRE+'execution_summary_20261018_v1.json',scope=rb['path'])
    for role,key in [('packet','composite_packet_binding'),('bank','bank_binding'),('contract','original_contract_binding'),('original_protocol','original_reference_scope_binding'),('information','independent_information_review_binding')]:
        b=req[key];c.require(c.snapshot(b['path'])['binding']==b,'Original accepted physical inputs');paths[role]=b['path']
    for item in req['original20_capture_bindings']:
        b=item['binding'];c.require(c.snapshot(b['path'])['binding']==b,'Saved actual capture SHA');paths['capture%02d'%item['index']]=b['path']
    b=read(paths['packet'])['original_model_binding'];c.require(c.snapshot(b['path'])['binding']==b,'Original primitive model values');paths['model']=b['path']
    protocol=read(paths['original_protocol']);physical=('utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py')
    sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE,GEOMETRY,'assets/worker_platform_cache_e390_v1.py','assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/probe_e376_saved_anchor_fixed_point_v1.py']+list(c.HELPERS))]
    for path in physical:
        row=next(r for r in protocol['sources'] if r['binding']['path']==path);c.verify(row);sources.append(row)
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,GEOMETRY):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_E400_SINGLE_CPU_OUTPUT_GRADIENT_AND_INDEPENDENT_ADJOINT',
        inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=old['protected'],worker_seconds=90,parent_seconds=110,
        CPU_RSS_bytes=2<<30,output_bytes=32<<20,maximum_CPU_autograd_calls=1,independent_analytic_primitive_formulas=21,
        actual_LP_calls=0,new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,
        value_abs=1e-10,value_rel=1e-9,normal_coordinate_abs=1e-10,normal_coordinate_rel=1e-8,
        primitive_slope_abs=1e-8,primitive_slope_rel=1e-7,
        numeric_limits_from='Original physical CPU normal E370 abs1e-10/rel1e-8; E383 scalar abs1e-10/rel1e-9 and slope abs1e-8/rel1e-7. Composite pairing budget is the positive weighted sum of inherited per-primitive slope budgets plus fixed binary64 accumulation allowance, never scientific slack.',
        composite_pairing_formula='sum_i abs(actual_Float64_weight_i)*(1e-8+1e-7*abs(original_primitive_slope_i)) + gamma_n*sum(abs(q_coordinate*tangent_coordinate)), gamma_n=(11520*eps)/(1-11520*eps)',
        scientific_tolerance=0,automatic_retries=0,direct_human_reply='按方案继续推进主线',training_authorized=False,sealed_holdout_authorized=False,
        scope=req['scope']))
    print(json.dumps(dict(status='PASS_E400_OUTPUT_SPACE_SCOPE_AND_NUMERIC_LIMITS_FROZEN',binding=binding)),flush=True)
def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E400_NONCE')==token['nonce'],'Original owned CPU output worker')
    from assets.worker_platform_cache_e390_v1 import install
    install(load('platform_metadata_v1.json')['actual_metadata'],c.require)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules) and 'datasets.beat' not in sys.modules,'No network/data loader or CUDA initialization')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    from assets.composite_output_geometry_e400_v1 import torch_scalar,analytic_adjoint
    packet=get('packet');contract=get('contract');native={r['metric']:r for r in contract['native_guard_rows']}
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    captures=[];primal_arrays=None;primal_count=0
    for j in range(20):
        budget()
        with np.load(ROOT/plan['inputs']['capture%02d'%j]['binding']['path'],allow_pickle=False) as z:
            primal={k:z[k].copy() for k in z.files if k.startswith('primal_')};v=z['tangent_committed'].copy()
        if primal_arrays is None:primal_arrays=primal;anchor=primal['primal_committed']
        c.require(set(primal)==set(primal_arrays) and len(primal)==13 and v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all(),'All saved original primal and committed JVP arrays')
        for k,p0 in primal_arrays.items():c.require(primal[k].shape==p0.shape and primal[k].dtype==p0.dtype and primal[k].tobytes()==p0.tobytes(),'Original13 primal arrays bit-identical across20 captures');primal_count+=1
        captures.append(v)
    truth=bank['gt_normalized'][0,:60][None].astype(np.float64);leaf=torch.from_numpy(anchor.copy()).requires_grad_(True)
    c.require(leaf.is_leaf and leaf.device.type=='cpu' and leaf.numel()==11520,'Only output coordinates are differentiable leaves')
    budget();scalar,primitives=torch_scalar(torch,leaf,torch.from_numpy(truth),bank,packet,native,budget)
    primitive_values=primitives.detach().numpy().copy();scalar_value=float(scalar.detach())
    q=torch.autograd.grad(scalar,leaf,create_graph=False,retain_graph=False,allow_unused=False)[0].detach().numpy().copy()
    budget();c.require(q.shape==(1,60,192) and q.dtype==np.float64 and np.isfinite(q).all() and np.any(q),'Complete finite nonzero CPU output cotangent')
    independent=analytic_adjoint(np,Rotation,anchor,truth,bank,packet,native,budget,c.require);aq=independent['composite_cotangent'];pq=independent['primitive_cotangents']
    coordinate_error=np.abs(q-aq);coordinate_limits=plan['normal_coordinate_abs']+plan['normal_coordinate_rel']*np.abs(aq)
    c.require(np.all(coordinate_error<=coordinate_limits),'All11520 composite output coordinates agree with independent SO3 transpose formulas')
    expected_values=[];value_checks=[];coeff=np.asarray([t['actual_signed_Float64_scalar_coefficient'] for t in packet['primitive_terms']])
    model_path=get('scope')['original_contract_binding']['path'];c.require(model_path==plan['inputs']['contract']['binding']['path'],'Original physical contract identity')
    # Current scalar values are the already fixed primitive values, not native
    # amplitude absolute errors or maxima substituted into the energy objective.
    original_model=get('model')
    for i,term in enumerate(packet['primitive_terms']):
        old=original_model['primitive_rows'][term['primitive_index']];c.require(old['key']==term['key'] and old['family']==term['family'],'Original indexed scalar identity');expected=old['base']
        limit=plan['value_abs']+plan['value_rel']*abs(expected)
        errors=[abs(float(primitive_values[i])-expected),abs(float(independent['primitive_values'][i])-expected)]
        c.require(max(errors)<=limit,'Each of21 true physical scalar values reproduces original primitive')
        expected_values.append(expected);value_checks.append(dict(original_side_index=term['original_side_index'],key=term['key'],original=expected,
            CPU_autograd_value=float(primitive_values[i]),independent_value=float(independent['primitive_values'][i]),absolute_errors=errors,numeric_limit=limit))
    expected_scalar=math.fsum(float(a)*float(b) for a,b in zip(coeff,expected_values));scalar_limit=plan['value_abs']+plan['value_rel']*abs(expected_scalar)
    c.require(abs(scalar_value-expected_scalar)<=scalar_limit and abs(independent['scalar']-expected_scalar)<=scalar_limit,'Frozen actual-machine composite scalar reproduces original data')
    pairs=[];primitive_pairs=[];all_v=np.stack(captures);gamma=11520*np.finfo(np.float64).eps/(1-11520*np.finfo(np.float64).eps)
    for j,v in enumerate(captures):
        budget();observed=float(q.reshape(-1)@v.reshape(-1));analytic=float(aq.reshape(-1)@v.reshape(-1));primitive_observed=pq.reshape(21,-1)@v.reshape(-1)
        expected=unpack(packet['actual_rounded_coefficient_projected_expectation_exact'][j]);accumulation=gamma*float(np.sum(np.abs(q*v)))
        inherited=math.fsum(abs(float(coeff[i]))*(plan['primitive_slope_abs']+plan['primitive_slope_rel']*abs(t['original20_primitive_response'][j])) for i,t in enumerate(packet['primitive_terms']))
        limit=inherited+accumulation
        for i,t in enumerate(packet['primitive_terms']):
            want=t['original20_primitive_response'][j];tol=plan['primitive_slope_abs']+plan['primitive_slope_rel']*abs(want);error=abs(float(primitive_observed[i])-want)
            c.require(error<=tol,'All420 independent primitive direction checks at inherited original limits')
            primitive_pairs.append(dict(direction_index=j,original_side_index=t['original_side_index'],expected=want,observed=float(primitive_observed[i]),absolute_error=error,numeric_limit=tol))
        with localcontext() as ctx:
            ctx.prec=60;decimal_dot=sum((Decimal.from_float(float(a))*Decimal.from_float(float(b)) for a,b in zip(q.reshape(-1),v.reshape(-1))),Decimal(0))
        c.require(abs(observed-float(decimal_dot))<=accumulation+1e-18 and max(abs(observed-float(expected)),abs(analytic-float(expected)),abs(float(decimal_dot)-float(expected)))<=limit,'All20 original real-JVP composite pairings and Decimal60 accumulation')
        pairs.append(dict(direction_index=j,expected_exact=packet['actual_rounded_coefficient_projected_expectation_exact'][j],expected_float=float(expected),observed_CPU_autograd_dot=observed,
            observed_independent_analytic_dot=analytic,observed_Decimal60_dot=str(decimal_dot),inherited_primitive_budget=inherited,Float64_accumulation_budget=accumulation,numeric_limit=limit,
            maximum_abs_error=max(abs(observed-float(expected)),abs(analytic-float(expected))),passed=True))
    with (OUT/'one_composite_output_cotangent_v1.npz').open('xb') as f:
        np.savez(f,cotangent=q,independent_cotangent=aq,independent_primitive_cotangents=pq,primitive_values=primitive_values,independent_primitive_values=independent['primitive_values'],
            original_anchor_committed=anchor,actual_scalar_coefficients=coeff)
        f.flush();os.fsync(f.fileno())
    binding=c.snapshot(NS+'/one_composite_output_cotangent_v1.npz')['binding']
    checked=save('all_coordinates_primitives_and20_real_JVP_review_v1.json',dict(status='PASS_E400_FULL_OUTPUT_COTANGENT_AND_ORIGINAL_REAL_JVPS',
        cotangent_binding=binding,original_primal_arrays_verified=primal_count,CPU_autograd_calls=1,only_output_leaf_shape=[1,60,192],
        composite_scalar=scalar_value,original_composite_scalar=expected_scalar,independent_composite_scalar=independent['scalar'],scalar_numeric_limit=scalar_limit,
        original21_primitive_value_checks=value_checks,independent420_primitive_direction_checks=primitive_pairs,original20_real_JVP_pairings=pairs,
        all11520_coordinate_checks_passed=True,maximum_coordinate_abs_error=float(coordinate_error.max()),maximum_coordinate_error_fraction=float((coordinate_error/coordinate_limits).max()),
        output_cotangent_squared_norm=float(np.square(q).sum()),output_cotangent_max_abs=float(np.abs(q).max()),
        minimum_independent_principal_log_pi_gap=independent['minimum_principal_log_pi_gap'],
        CPU_output_gradient_is_not_a_full_parameter_gradient=True,nonzero_output_gradient_does_not_prove_nonzero_parameter_aggregate=True,
        numeric_tolerances_not_scientific_caps=True,new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0))
    del leaf,scalar,primitives
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_E400_CPU_OUTPUT_COTANGENT_CONSTRUCTED_AND_ADMITTED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,
        output_cotangent_binding=binding,complete_review_binding=checked,CPU_autograd_calls=1,full_output_coordinates=11520,original_primitive_value_checks=21,
        independent_primitive_direction_checks=420,actual_existing_JVP_pairs_checked=20,original_primal_arrays_verified=primal_count,
        maximum_coordinate_abs_error=float(coordinate_error.max()),maximum_coordinate_error_fraction=float((coordinate_error/coordinate_limits).max()),
        maximum_composite_pair_abs_error=max(r['maximum_abs_error'] for r in pairs),
        output_cotangent_squared_norm=float(np.square(q).sum()),actual_LP_calls=0,new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,
        original_quality='147/173',training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_review_v1.json',report))),flush=True)
def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One output-gradient CPU execution, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Original parent110sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Single owned CPU worker/RSS')
    try:
        from assets.worker_platform_cache_e390_v1 import collect
        save('platform_metadata_v1.json',dict(actual_metadata=collect()));budget()
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E400_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E400_CPU_OUTPUT_COTANGENT_CONSTRUCTED_AND_ADMITTED','Actual CPU cotangent review complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    outcome=dict(status='PASS_E400_CPU_OUTPUT_AND_RESOURCES_CLOSED' if not errors else 'E400_CPU_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,
        parent_seconds=time.monotonic()-began,new_network_VJPs=0,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('CPU_outcome_v1.json',outcome),errors=errors)),flush=True)
    return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('Use --prepare, --run or --worker')
