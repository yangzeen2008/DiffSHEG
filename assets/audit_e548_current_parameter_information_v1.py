"""Bounded CPU Gram/information audit of existing maps; no solve/vector export."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
from assets.audit_e273_single_real_field_precision_v1 import not_live
NS='logs/e548_current_parameter_span_information_20261020';OUT=ROOT/NS
PREV='logs/e547_current_native3_parameter_vjp_20261020'
SOURCE='assets/audit_e548_current_parameter_information_v1.py'
read=lambda path:json.loads((ROOT/path).read_bytes())
bind=lambda path:c.snapshot(path)['binding']


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def check(b):c.require(bind(b['path'])==b,'Frozen existing input '+b['path'])


def clock_check(token):
    c.require(token['deadline_ns']-token['start_ns']==300*10**9 and token['start_ns']<=time.monotonic_ns()<token['deadline_ns'],'E548_SHARED_CPU300_DEADLINE')
    c.require(not (OUT/'STOP.json').exists(),'E548_STOP')


def worker():
    c.framework_free();token=read(NS+'/run_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E548_NONCE')==token['nonce'],'Original owned CPU child')
    clock_check(token);check(token['plan_binding']);plan=read(token['plan_binding']['path'])
    for b in plan['small_inputs']+plan['source_bindings']:check(b)
    from assets.native3_binary_boundary_e546_r2_v1 import install as boundary
    boundary(root=ROOT,inputs=[r['binding']['path'] for r in plan['rows']],outputs=[],denied=plan['forbidden_binary_paths'],require=c.require)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from assets.stable_parameter_dot_e406_r2_v1 import create_expanded_dot
    process=psutil.Process();began=time.monotonic();peak=0
    def budget():
        nonlocal peak
        clock_check(token);peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<240 and peak<1<<30 and 'torch' not in sys.modules,'CPU240s/1GiB/no Torch')
    samples=[];dot=create_expanded_dot(np,samples);files=[];coords=0;chunks=0
    hashes=[hashlib.sha256(),hashlib.sha256()];named=[hashlib.sha256(),hashlib.sha256()];unit=[hashlib.sha256(),hashlib.sha256()]
    terms=[[],[],[]];bounds=[[],[],[]]
    try:
        for row in plan['rows']:
            c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original map path identity')
            f=(ROOT/row['binding']['path']).open('rb',buffering=0);files.append(f)
            c.require(c.identity(os.fstat(f.fileno()))==row['identity'],'Original opened map handle identity')
        for item in plan['layout']:
            c.require(item['offset']==coords and math.prod(item['shape'])==item['count'],'Original552 tensor layout')
            header=item['name'].encode()+str(tuple(item['shape'])).encode()
            for h in named+unit:h.update(header)
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);vectors=[]
                for j,(f,d) in enumerate(zip(files,plan['directions'])):
                    raw=np.fromfile(f,dtype='<f8',count=n)
                    c.require(raw.size==n and np.isfinite(raw).all() and np.max(np.abs(raw),initial=0.)<1e100,'Finite original raw slice')
                    data=memoryview(raw).cast('B');hashes[j].update(data);named[j].update(data)
                    c.require(d['direction_sign']==1 and d['raw_normalizer']>0,'Original positive0/1 normalization')
                    v=raw/d['raw_normalizer'];c.require(np.isfinite(v).all() and np.max(np.abs(v),initial=0.)<1e100,'Safe actual rounded direction')
                    unit[j].update(memoryview(v).cast('B'));vectors.append(v)
                for j,(a,b) in enumerate(((vectors[0],vectors[0]),(vectors[0],vectors[1]),(vectors[1],vectors[1]))):
                    e,allow,unused=dot(a,b,validate=chunks==0);terms[j].extend(e);bounds[j].append(allow)
                coords+=n;chunks+=1
        c.require(coords==156042224 and len(plan['layout'])==552 and all(not f.read(1) for f in files),'Full two-map original coordinates/EOF')
        for j,(row,d,f) in enumerate(zip(plan['rows'],plan['directions'],files)):
            budget();c.require(hashes[j].hexdigest()==row['binding']['sha256'] and named[j].hexdigest()==d['direction_raw_named_digest']
                and unit[j].hexdigest()==d['direction_normalized_named_digest'],'Full raw/named/actual rounded normalized SHA')
            c.require(c.identity(os.fstat(f.fileno()))==row['identity'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original map identities stable')
    finally:
        for f in files:f.close()
    products=[math.fsum(v) for v in terms]
    allowances=[math.nextafter(math.fsum(b)+2*math.ulp(v),math.inf) for b,v in zip(bounds,products)]
    budget();save('actual_two_map_stable_Gram_v1.json',dict(status='PASS_FULL_CURRENT_DIRECTION01_STABLE_GRAM',
        product_order=['d0_dot_d0','d0_dot_d1','d1_dot_d1'],products=products,arithmetic_allowances=allowances,
        coordinates=coords,parameter_tensors=552,actual_bytes_read=coords*16,full_raw_named_and_normalized_SHAs_verified=True,
        original_handles_closed=all(f.closed for f in files),exact_coordinate_checks=samples,CPU_seconds=time.monotonic()-began,
        CPU_peak_RSS_bytes=peak,new_direction_or_parameter_map_exported=False,new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0))


def owned(plan_binding):
    qpc,unused,closer,support=c.helpers();env=read('logs/e546_current_native3_parameter_pipeline_20261020_r4/worker_environment_contract_v1.json')
    c.verify(env['phase_job_factory_source']);jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding'])
    start=time.monotonic_ns();nonce=uuid.uuid4().hex
    token=dict(start_ns=start,deadline_ns=start+300*10**9,parent_pid=os.getpid(),nonce=nonce,plan_binding=plan_binding)
    save('run_consumed_v1.json',token);job=proc=construction=cleanup=None;errors=[];peak=0
    def budget():
        nonlocal peak
        clock_check(token)
        if job is not None:
            members=job.members();rss=sum(r['rss_bytes'] for r in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One owned CPU child/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],E548_NONCE=nonce,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Actual two-map CPU audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    save('owned_CPU_outcome_v1.json',dict(errors=errors,resources_closed=resources,owned_cleanup=cleanup,
        owner_seconds=(time.monotonic_ns()-start)/1e9,peak_RSS_bytes=peak))
    c.require(not errors and resources,'Actual CPU Gram check and original resource closure')


def analyze(gram,prior):
    c.require(gram['full_raw_named_and_normalized_SHAs_verified'] and gram['original_handles_closed']
        and prior['full_SHAs_verified'] and not prior['prefix_only'],'Full admitted arrays and unchanged stable arithmetic')
    a,b,d=[F(v) for v in gram['products']];ea,eb,ed=[F(v) for v in gram['arithmetic_allowances']]
    eigen_lower=min(a-ea,d-ed)-abs(b)-eb
    c.require(eigen_lower>0,'Positive Gershgorin minimum eigenvalue lower bound, no inverse/eigensolver')
    norm_lower=F(prior['products'][2])-F(prior['arithmetic_allowances'][2]);c.require(norm_lower>0,'Positive saved gradient norm lower bound')
    b2_upper=sum(((abs(F(prior['products'][j]))+F(prior['arithmetic_allowances'][j]))**2 for j in (0,1)),F())
    explained_upper=b2_upper/eigen_lower;outside_lower=norm_lower-explained_upper
    c.require(outside_lower>0,'Saved numerical gradient is outside the exact two-column span under declared arithmetic enclosures')
    sensitivity_b2=sum(((abs(F(prior['products'][j]))+F(prior['adjoint_pairs'][j]['numeric_limit']))**2 for j in (0,1)),F())
    sensitivity_upper=sensitivity_b2/eigen_lower
    return dict(status='SAVED_BINARY_PARAMETER_COVECTOR_HAS_COMPONENT_OUTSIDE_CURRENT_TWO_DIRECTION_SPAN',
        Gram_matrix=[[float(a),float(b)],[float(b),float(d)]],Gram_arithmetic_allowances=[float(ea),float(eb),float(ed)],
        Gershgorin_minimum_eigenvalue_lower_exact=str(eigen_lower),Gershgorin_minimum_eigenvalue_lower=float(eigen_lower),
        saved_gradient_squared_norm_lower_exact=str(norm_lower),saved_gradient_squared_norm_lower=float(norm_lower),
        saved_span_projection_squared_norm_upper_exact=str(explained_upper),saved_span_projection_squared_norm_upper=float(explained_upper),
        saved_outside_span_squared_norm_lower_exact=str(outside_lower),saved_outside_span_squared_norm_lower=float(outside_lower),
        saved_outside_span_squared_norm_fraction_lower_exact=str(1-explained_upper/norm_lower),
        saved_inside_span_squared_norm_fraction_upper=float(explained_upper/norm_lower),
        sensitivity_if_only_pairings_widened_by_inherited_adjoint_numeric_limits=dict(inside_squared_norm_upper=float(sensitivity_upper),
            inside_fraction_upper=float(sensitivity_upper/norm_lower),not_a_true_network_derivative_error_enclosure=True),
        scope='Only the exact stored Float64 vectors with the existing stable-kernel arithmetic allowances; not unbounded true network derivative errors.',
        method='Gershgorin lower bound and ||projection g||^2 <= ||D^T g||^2 / lambda_min(D^T D). No projection coefficients or new vector.',
        new_solver_calls=0,new_parameter_coefficients=0,new_parameter_directions=0,new_parameter_points=0,
        individual_native_improvements_unknown=True,Scott_protection_response_unknown=True,finite_step_feasibility_unknown=True,training_admitted=False)


def main():
    c.framework_free();c.require(not OUT.exists(),'One fresh existing-map CPU information audit')
    scope=read(PREV+'/next_CPU_current_native3_parameter_information_scope_v1.json')
    for b in scope['input_bindings']:check(b)
    original=read(PREV+'/execution_plan_v1.json');gpu=read(PREV+'/Wayne_GPU/GPU_worker_result_v1.json')
    c.require(read(PREV+'/actual_outcome_v1.json')['status']=='PASS_ONE_CURRENT_NATIVE3_PARAMETER_VJP' and gpu['source_probe_restored'],'Admitted actual fixed-point covector')
    OUT.mkdir()
    paths=[SOURCE,'assets/stable_parameter_dot_e406_r2_v1.py','assets/native3_binary_boundary_e546_r2_v1.py','assets/development_sampling_owned_job_construction_v1.py']
    # Resolve every helper global before acquiring process or map resources.
    import builtins,symtable
    module=sys.modules[__name__];table=symtable.symtable((ROOT/SOURCE).read_text('utf8'),SOURCE,'exec');missing=[]
    def visit(t):
        for s in t.get_symbols():
            if s.is_global() and s.is_referenced() and s.get_name() not in module.__dict__ and not hasattr(builtins,s.get_name()):missing.append(s.get_name())
        for child in t.get_children():visit(child)
    visit(table);c.require(not missing,'All helper globals resolved '+str(missing))
    source_bindings=[bind(p) for p in paths]
    small=[b for b in scope['input_bindings'] if b['bytes']<64<<20]
    plan=dict(status='BOUNDED_CPU_ONLY_EXISTING_TWO_DIRECTION_GRAM_INFORMATION_CHECK',input_scope_binding=bind(PREV+'/next_CPU_current_native3_parameter_information_scope_v1.json'),
        small_inputs=small,source_bindings=source_bindings,platform_binding=original['platform_binding'],
        rows=[d['raw_gradient'] for d in original['review_directions']],directions=original['review_directions'],layout=original['named_layout'],
        forbidden_binary_paths=sorted(set(original['blocked_parameter_paths'])-{d['raw_gradient']['binding']['path'] for d in original['review_directions']}),
        owner_seconds=300,worker_seconds=240,host_RSS_bytes=1<<30,expected_full_read_bytes=2496675584,
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0,automatic_retries=0)
    pb=save('CPU_plan_v1.json',plan);owned(pb)
    outcome=read(NS+'/owned_CPU_outcome_v1.json');proc=outcome['owned_cleanup']['popen_close']['original_process']
    exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    gram=read(NS+'/actual_two_map_stable_Gram_v1.json');prior=read(PREV+'/Wayne_CPU/stable_three_map_review_v1.json')
    c.require(gram['coordinates']==156042224 and gram['actual_bytes_read']==plan['expected_full_read_bytes'],'Full same original two parameter maps')
    review=analyze(gram,prior)
    obstruction=read('logs/e541_two_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json')
    c.require(obstruction['column_residuals_exact']==['0','0'] and F(obstruction['weighted_constant_exact'])<0,'Original saved two-column obstruction retained')
    branches=prior['branch_squared_norms'];norm=prior['gradient_squared_norm']
    review['branch_squared_norm_fractions']={k:v/norm for k,v in branches.items()}
    review['original_two_column_obstruction_binding']=bind('logs/e541_two_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json')
    review['original_three_native_terms']=[r['metric'] for r in obstruction['support_rows']]
    review['original_obstruction_unchanged']=True;review['original_process_exit_fact']=exit_fact
    result=save('independent_saved_parameter_span_information_v1.json',review)
    for b in scope['input_bindings']+source_bindings:check(b)
    for row in plan['rows']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original raw map identities retained')
    next_scope=save('next_CPU_information_to_single_response_design_scope_v1.json',dict(status='CPU_ONLY_NEXT_INFORMATION_DESIGN_NO_DIRECTION_OR_GPU',
        input_bindings=[result,bind(NS+'/actual_two_map_stable_Gram_v1.json'),bind(NS+'/CPU_plan_v1.json'),
            bind(PREV+'/current_parameter_information_summary_v1.json'),bind(PREV+'/execution_plan_v1.json')],
        scope='CPU-only design the smallest next response measurement that can test whether the admitted current native3 gradient information helps the original Wayne conditions while preserving the passed Scott case. Preserve exact E521, both case feature/GT boundaries, all173/native/physical/floor/local/OR obligations, full generated history and original numerical gates. No current new direction tensor/file, parameter point, step/coefficient fitting, solve, GPU/AD, training, other case, or automatic batch. Specify independent fixed-q self-adjoint and existing composite/native checks before any later actual JVP preparation.',
        new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    save('completion_v1.json',dict(status='PASS_E548_CPU_PARAMETER_INFORMATION',independent_review_binding=result,next_scope_binding=next_scope,
        original_process_exit_fact=exit_fact,all_original_resources_closed=True,new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,
        new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_E548_CPU_PARAMETER_INFORMATION',minimum_Gram_eigenvalue_lower=review['Gershgorin_minimum_eigenvalue_lower'],
        saved_inside_span_fraction_upper=review['saved_inside_span_squared_norm_fraction_upper'],new_GPU_calls=0,new_AD_calls=0,resources_closed=True)))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('One CPU existing-map audit only')
