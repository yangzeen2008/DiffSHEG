# -*- coding: utf-8 -*-
"""New stable-reference version, preserving the original stopped case.

--prepare only binds inputs and copies the already validated expansion kernel.
--run is a future separately accepted bounded CPU task; no model or GPU path.
"""
from pathlib import Path
from fractions import Fraction as F
import ast,hashlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/prepare_e407_stable_native_reference_v1.py';KERNEL='assets/stable_parameter_dot_e406_v1.py'
NS='logs/e407_stable_native_reference_20261018';OUT=ROOT/NS;PRE='logs/e406_two_jerk_precision_20261018/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists() and not (ROOT/KERNEL).exists(),'Fresh stable-reference version')
    accepted=read(PRE+'execution_summary_20261018_v1.json');sb=accepted['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'])['binding']==sb,'Accepted next CPU stable-reference scope');scope=read(sb['path'])
    tree=ast.parse((ROOT/'assets/audit_e406_two_jerk_precision_v1.py').read_bytes());worker=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    functions=[n for n in worker.body if isinstance(n,ast.FunctionDef) and n.name in ('sum_expansion','dot_expansion')]
    c.require(len(functions)==2,'Previously executed validated product/sum expansion functions')
    factory=ast.FunctionDef(name='create_expanded_dot',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='np'),ast.arg(arg='sample_checks')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=functions+[ast.Return(value=ast.Name(id='dot_expansion',ctx=ast.Load()))],decorator_list=[])
    source='"""Exact source copy of the E406 real-data validated kernel; no work on import."""\nimport math,itertools,sys\nfrom fractions import Fraction as F\nfrom assets import probe_e250_cold_sampling_cost_v2 as c\n'+ast.unparse(ast.fix_missing_locations(factory))+'\n'
    parsed=ast.parse(source);copied=next(n for n in parsed.body if isinstance(n,ast.FunctionDef));c.require([ast.dump(n,include_attributes=False) for n in copied.body[:2]]==[ast.dump(n,include_attributes=False) for n in functions],'Stable kernel AST identical to actual E406 validated implementation')
    with (ROOT/KERNEL).open('x',encoding='utf8',newline='\n') as f:f.write(source)
    previous=read(PRE+'CPU_plan_v1.json');old=read('logs/e404_certificate_direction_preparation_20261018/protocol_v1.json');authority=read('logs/e401_composite_vjp_preparation_20261018/CPU_review_plan_v1.json')['existing20_files'];maps=[scope['gradient_input']]+authority
    for row in maps:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original large map identity only during preparation')
    inputs={k:previous['inputs'][k] for k in ('manifest','spec','signed','capture','normals')};inputs['scope']=c.snapshot(sb['path']);inputs['diagnosis']=c.snapshot(PRE+'CPU_review_v1.json');inputs['independent']=c.snapshot(accepted['independent_review_binding']['path'])
    for row in inputs.values():c.verify(row)
    sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE,KERNEL,'assets/audit_e406_two_jerk_precision_v1.py','assets/finalize_e400_composite_output_v1.py','assets/build_e400_composite_output_v1.py']+list(c.HELPERS))]
    for row in old['protected']:c.verify(row)
    OUT.mkdir();b=save('CPU_plan_v1.json',dict(status='PREPARED_E407_UNIFORM_STABLE_NATIVE28_REFERENCE_CPU_ONLY_NOT_RUN',inputs=inputs,parameter_maps=maps,sources=sources,protected=old['protected'],worker_seconds=1200,parent_seconds=1220,CPU_RSS_bytes=2<<30,chunk_coordinates=262144,
        full_parameter_files=21,full_parameter_input_bytes=26215093632,output_bytes=32<<20,original_adjoint_abs=1e-10,original_adjoint_rel=1e-7,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,new_column_admitted=False,automatic_retries=0,training_authorized=False,
        method='Uniformly calculate h_i dot actual rounded(-g/norm) for all20 original raw covectors with the identical validated E406 kernel. Derive all28 native targets with fixed recovery/chain rules. Publish/hash the complete reference v2 before reading actual JVP arrays for comparison. Original version and STOP never rewritten; no selecting only failed target values.',
        historical_E406_four_product_seconds=read(PRE+'CPU_review_v1.json')['CPU_seconds'],arithmetic_twenty_product_reference_seconds=5*read(PRE+'CPU_review_v1.json')['CPU_seconds'],budget_is_limit_not_completion_guarantee=True))
    print(json.dumps(dict(status='PASS_E407_CPU_EXECUTABLE_PREPARED_NOT_RUN',binding=b)),flush=True)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E407_NONCE')==token['nonce'],'Owned stable-reference CPU worker')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.stable_parameter_dot_e406_v1 import create_expanded_dot
    samples=[];expanded=create_expanded_dot(np,samples);np.seterr(over='raise',invalid='raise',divide='raise',under='ignore');process=psutil.Process();peak=0;last_progress=0.
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<1200 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU1200sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets','scipy') for n in sys.modules),'No network, GPU, AD or solver import')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda k:read(plan['inputs'][k]['binding']['path']);info=get('manifest');spec=get('spec');signed=get('signed');norm=signed['positive_raw_normalizer'];rows=plan['parameter_maps'];files=[];sha=[hashlib.sha256() for _ in rows];named=[hashlib.sha256() for _ in rows];parts=[[] for _ in range(20)];bounds=[[] for _ in range(20)];coords=0
    c.require(len(rows)==21 and len(info['current20_maps'])==20 and norm>0,'All original20 covectors, independent of which old tests failed')
    with (OUT/'progress_v1.jsonl').open('xb') as trace:
        try:
            for row in rows:
                path=ROOT/row['binding']['path'];c.require(c.identity(c.plain(path))==row['identity'],'Original map identity');f=path.open('rb',buffering=0);files.append(f);c.require(c.identity(os.fstat(f.fileno()))==row['identity'],'Original input handle')
            for item in info['named_layout']:
                c.require(item['offset']==coords,'Complete named original layout')
                for h in named:h.update(item['name'].encode()+str(tuple(item['shape'])).encode())
                for start in range(0,item['count'],262144):
                    budget();n=min(262144,item['count']-start);values=[]
                    for f,h,nh in zip(files,sha,named):
                        v=np.fromfile(f,dtype='<f8',count=n);c.require(v.size==n and np.isfinite(v).all() and float(np.max(np.abs(v),initial=0.))<1e100,'Complete safe finite binary64 original map');raw=memoryview(v).cast('B');h.update(raw);nh.update(raw);values.append(v)
                    same_d=-values[0]/norm;c.require(float(np.max(np.abs(same_d),initial=0.))<1e100,'Same previously executed rounding rule')
                    for j,h in enumerate(values[1:]):
                        expansion,bound,unused=expanded(same_d,h,validate=coords==0);parts[j].extend(expansion);bounds[j].append(bound)
                    coords+=n;now=time.monotonic()
                    if now-last_progress>=10:
                        trace.write((json.dumps(dict(status='PARTIAL_UNADMITTED_NO_FULL_SHA',coordinates=coords,total_coordinates=156042224,bytes_read=coords*21*8,seconds=now-began))+'\n').encode());trace.flush();os.fsync(trace.fileno());last_progress=now
            c.require(coords==156042224 and all(not f.read(1) for f in files),'All21 exact EOFs')
            expected=[signed['source_gradient_full_SHA_and_named_digest']['named_digest']]+[r['named_digest'] for r in info['current20_maps']]
            for row,f,h,nh,want in zip(rows,files,sha,named,expected):budget();c.require(h.hexdigest()==row['binding']['sha256'] and nh.hexdigest()==want and c.identity(os.fstat(f.fileno()))==row['identity'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All21 full SHA/named digests and unchanged identities')
        finally:
            for f in files:f.close()
    raw=[math.fsum(v) for v in parts];allowances=[math.nextafter(math.fsum(v)+2*math.ulp(x),math.inf) for x,v in zip(raw,bounds)];native=[]
    for i,metric in enumerate(spec['metric_order']):
        coefficients=[F(spec['native_chain_factors'][i])*F(w) for w in spec['recovery28_from_current20'][i]];exact=sum((a*F(b) for a,b in zip(coefficients,raw)),F(0));value=float(exact);allowance=math.fsum(float(abs(a))*b for a,b in zip(coefficients,allowances))+2*math.ulp(value)
        native.append(dict(metric=metric,stable_expected_native_adjoint=value,arithmetic_allowance=allowance,old_expected_native_adjoint=spec['expected_native_adjoint_response'][i][20],small_value_not_filled=True))
    # Deliberate ordering boundary: no actual capture or output normal bank was
    # opened above. Targets are parameter-data-derived, not fitted to JVP values.
    reference=save('uniform_stable_native28_reference_v2.json',dict(status='UNIFORM_PARAMETER_ONLY_STABLE_REFERENCE_V2_FROZEN_BEFORE_OUTPUT_COMPARISON',raw20_expected_adjoint=raw,raw20_arithmetic_allowances=allowances,native28=native,actual_direction_rule='same rounded binary64 -g/positive_norm',positive_normalizer=norm,parameter_coordinates=coords,full_map_bytes_read=coords*21*8,all21_full_SHA_and_named_digests_verified=True,
        old_stopped_case_not_reclassified=True,no_quality_or_numerical_threshold_changed=True,no_new_column_admitted=True))
    from assets.finalize_e400_composite_output_v1 import arrays
    capture=arrays(plan['inputs']['capture']['binding']['path']);bank=arrays(plan['inputs']['normals']['binding']['path']);v=capture['tangent_committed'][1];stored=bank['normals'][1];n=len(v);output_raw=[]
    for j in range(20):
        budget();index=spec['permutation_archive_rows_to_current20'][j];q=stored[index*n:(index+1)*n];output_raw.append(sum((F(a)*F(b) for a,b in zip(q,v)),F(0)))
    comparisons=[]
    for i,row in enumerate(native):
        exact_output=F(spec['native_chain_factors'][i])*sum((F(w)*b for w,b in zip(spec['recovery28_from_current20'][i],output_raw)),F(0));observed=float(exact_output);want=row['stable_expected_native_adjoint'];limit=1e-10+1e-7*abs(want)
        comparisons.append(dict(metric=row['metric'],stable_expected=want,exact_recovered_output_pairing=observed,absolute_error=abs(observed-want),original_numeric_limit=limit,passed=abs(observed-want)<=limit,reference_error_allowance=row['arithmetic_allowance']))
    budget();b=save('CPU_review_v1.json',dict(status='COMPLETE_E407_UNIFORM_REFERENCE_AND_OFFLINE_COMPARISON_NO_CASE_ADMISSION',stable_reference_binding=reference,comparison_rows=comparisons,native28_passed=sum(r['passed'] for r in comparisons),all_original28_passed=all(r['passed'] for r in comparisons),CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,all_input_handles_closed=all(f.closed for f in files),full_parameter_map_files=21,full_parameter_input_bytes=coords*21*8,
        original_stopped_case_preserved=True,full173_atomic_review_not_run=True,new_column_admitted=False,new_GPU_calls=0,new_AD_calls=0,new_network_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False,original_quality='147/173'))
    print(json.dumps(dict(status='COMPLETE_E407_UNIFORM_REFERENCE_AND_OFFLINE_COMPARISON_NO_CASE_ADMISSION',binding=b)),flush=True)

def run():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One CPU stable-reference run, no retry');nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<1220 and not (OUT/'STOP.json').exists(),'CPU parent1220/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One CPU process2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E407_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='COMPLETE_E407_UNIFORM_REFERENCE_AND_OFFLINE_COMPARISON_NO_CASE_ADMISSION','Original uniform CPU reference completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    b=save('CPU_outcome_v1.json',dict(status='PASS_E407_CPU_REFERENCE_AND_RESOURCES_CLOSED' if not errors else 'STOP_E407_CPU_REFERENCE_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_column_admitted=False,new_GPU_calls=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
