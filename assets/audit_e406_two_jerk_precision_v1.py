# -*- coding: utf-8 -*-
"""One owned300sec saved-data precision audit; no model or case admission."""
from pathlib import Path
from fractions import Fraction as F
import ast,hashlib,itertools,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/audit_e406_two_jerk_precision_v1.py';NS='logs/e406_two_jerk_precision_20261018';OUT=ROOT/NS;PRE='logs/e404_certificate_direction_preparation_20261018/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU-only precision audit')
    prior=read(PRE+'stopped_execution_summary_20261018_v1.json');sb=prior['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'])['binding']==sb,'Accepted300sec CPU diagnosis scope');scope=read(sb['path'])
    keys=dict(prior=PRE+'stopped_execution_summary_20261018_v1.json',scope=sb['path'])
    for role,key in [('stop','stopped_case_review_binding'),('failure','failure_binding'),('capture','actual_capture_binding'),('signed','signed_construction_binding'),('manifest','old_current20_manifest_binding'),('spec','old_expected_normal_spec_binding'),('normals','old_output_normals_binding')]:
        b=scope[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual immutable small input binding');keys[role]=b['path']
    rows=[scope['gradient_input']]+scope['affected_prior_parameter_maps'];c.require(sum(r['binding']['bytes'] for r in rows)==3745013376,'Exactly three full parameter maps')
    for r in rows:c.require(c.identity(c.plain(ROOT/r['binding']['path']))==r['identity'],'Original large map identities only before run')
    original=read(PRE+'protocol_v1.json')
    for r in original['sources']+original['protected']:c.verify(r)
    ast.parse((ROOT/SOURCE).read_bytes());OUT.mkdir();b=save('CPU_plan_v1.json',dict(status='FROZEN_E406_THREE_MAP_PRODUCT_EXPANSION_AND_EXACT_OUTPUT_DOTS',inputs={k:c.snapshot(v) for k,v in keys.items()},parameter_maps=rows,sources=[c.snapshot(x) for x in dict.fromkeys([SOURCE,'assets/finalize_e400_composite_output_v1.py','assets/build_e400_composite_output_v1.py']+list(c.HELPERS))],protected=original['protected'],worker_seconds=300,parent_seconds=320,CPU_RSS_bytes=2<<30,chunk_coordinates=262144,output_bytes=32<<20,progress_period_seconds=5,
        method='Dekker high/low product expansions. Every chunk sum also records fsum(values minus rounded_sum) residual, keeping chunk-rounding residuals rather than discarding them. Convert binary64 ndarray values to Python floats by tolist without changing their bits. Validate fixed first-chunk real coordinates against exact Fraction products. Track positive ulp/subnormal arithmetic allowances; never turn them into new admission tolerances.',
        direct_human_reply='按方案继续推进主线',automatic_retries=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,new_column_admitted=False,training_authorized=False,scope=scope['scope']))
    print(json.dumps(dict(status='PASS_E406_CPU_PRECISION_SCOPE_FROZEN',binding=b)),flush=True)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E406_NONCE')==token['nonce'],'Original owned CPU precision worker')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    process=psutil.Process();peak=0;last_progress=0.;progress=[]
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<300 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU300sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers','scipy') for n in sys.modules),'No model, network, AD or solver import')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    c.require(sys.float_info.rounds==1 and np.finfo(np.float64).eps==sys.float_info.epsilon,'IEEE binary64 round-to-nearest process')
    np.seterr(over='raise',invalid='raise',divide='raise',under='ignore')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    scope=get('scope');info=get('manifest');spec=get('spec');failure=get('failure');signed=get('signed');norm=signed['positive_raw_normalizer'];indices=[9,11]
    c.require(norm>0 and norm==spec['new_direction_positive_raw_norm'] and failure['failed_count']==2 and all(r['raw20_support_indices']==[j] for r,j in zip(failure['failed_rows'],indices)),'Actual affected basis indices and fixed executed normalization')
    rows=plan['parameter_maps'];files=[];sha=[hashlib.sha256() for _ in rows];named=[hashlib.sha256() for _ in rows];parts={j:{key:[] for key in ('g','d','g_bound','d_bound','absolute_g','absolute_d')} for j in indices};coords=0;sample_checks=[];layout=info['named_layout']
    def sum_expansion(values):
        # tolist preserves exact binary64 values, while avoiding per-item NumPy
        # scalar conversion in fsum. The second sum recovers chunk rounding.
        ordinary=values.tolist();high=math.fsum(ordinary);residual=math.fsum(itertools.chain(ordinary,(-high,)))
        return high,residual,2*math.ulp(residual)
    def dot_expansion(a,b,validate=False):
        p=a*b;ca=134217729.*a;ah=ca-(ca-a);al=a-ah;cb=134217729.*b;bh=cb-(cb-b);bl=b-bh
        e1=p-ah*bh;e2=e1-al*bh;e3=e2-ah*bl;lo=al*bl-e3
        bound=len(a)*64*sys.float_info.min*max(1.,float(np.max(np.abs(a),initial=0.)),float(np.max(np.abs(b),initial=0.)))
        if validate:
            # Deterministic real input coordinates, never simulated gradients.
            for k in range(0,len(a),max(1,len(a)//256)):
                exact=F(float(a[k]))*F(float(b[k]));expanded=F(float(p[k]))+F(float(lo[k]));error=abs(exact-expanded)
                c.require(error<=F(bound),'Actual sampled Dekker high+low matches exact binary64 product with stated underflow allowance')
                sample_checks.append(dict(coordinate=int(k),exact_product=pack(exact),expanded_product=pack(expanded),difference=pack(error)))
            c.require(all(F(float(x))==F(y) for x,y in zip(a[:256],a[:256].tolist())),'tolist preserves all sampled original binary64 bits')
        h,hr,hb=sum_expansion(p);l,lr,lb=sum_expansion(lo)
        return (h,hr,l,lr),math.nextafter(math.fsum((bound,hb,lb)),math.inf),float(np.abs(p).sum())
    def record_progress(f,final=False):
        nonlocal last_progress
        now=time.monotonic()
        if final or now-last_progress>=5:
            row=dict(status='PARTIAL_UNADMITTED_NOT_FULL_FILE_SHA' if not final else 'FULL_STREAM_COMPLETE_PENDING_RECEIPT',coordinates=coords,total_coordinates=156042224,bytes_read=coords*24,seconds=now-began,peak_RSS_bytes=peak)
            raw=(json.dumps(row,separators=(',',':'))+'\n').encode();f.write(raw);f.flush();os.fsync(f.fileno());progress.append(row);last_progress=now
    with (OUT/'progress_v1.jsonl').open('xb') as trace:
        try:
            for row in rows:
                path=ROOT/row['binding']['path'];c.require(c.identity(c.plain(path))==row['identity'],'Original map identity before read');f=path.open('rb',buffering=0);files.append(f);c.require(c.identity(os.fstat(f.fileno()))==row['identity'],'Original parameter-map handle')
            for item in layout:
                c.require(item['offset']==coords and item['count']==math.prod(item['shape']),'Complete named tensor shape/offset')
                for h in named:h.update(item['name'].encode()+str(tuple(item['shape'])).encode())
                for start in range(0,item['count'],262144):
                    budget();n=min(262144,item['count']-start);values=[]
                    for f,h,nh in zip(files,sha,named):
                        a=np.fromfile(f,dtype='<f8',count=n);c.require(a.size==n and np.isfinite(a).all() and float(np.max(np.abs(a),initial=0.))<1e100,'Complete finite original map coordinates in safe splitting range')
                        raw=memoryview(a).cast('B');h.update(raw);nh.update(raw);values.append(a)
                    g=values[0];same_d=-g/norm;c.require(float(np.max(np.abs(same_d),initial=0.))<1e100,'Same executed rounded direction in safe range')
                    for j,h in zip(indices,values[1:]):
                        for key,a in (('g',g),('d',same_d)):
                            expansion,bound,absolute=dot_expansion(a,h,validate=coords==0);parts[j][key].extend(expansion);parts[j][key+'_bound'].append(bound);parts[j]['absolute_'+key].append(absolute)
                    coords+=n;record_progress(trace)
            c.require(coords==156042224 and len(layout)==552 and all(not f.read(1) for f in files),'Full three-file EOF and every156M coordinate')
            for row,f,h,nh in zip(rows,files,sha,named):
                budget();c.require(h.hexdigest()==row['binding']['sha256'] and c.identity(os.fstat(f.fileno()))==row['identity'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All three full SHA and stable input identities')
                expected=info['current20_maps'][indices[rows.index(row)-1]]['named_digest'] if rows.index(row)>0 else signed['source_gradient_full_SHA_and_named_digest']['named_digest']
                c.require(nh.hexdigest()==expected,'All original named-coordinate digests')
            record_progress(trace,True)
        finally:
            for f in files:f.close()
    from assets.finalize_e400_composite_output_v1 import arrays
    captured=arrays(plan['inputs']['capture']['binding']['path']);bank=arrays(plan['inputs']['normals']['binding']['path']);v=captured['tangent_committed'][1];raw_normals=bank['normals'][1];results=[]
    for failed,j in zip(failure['failed_rows'],indices):
        budget();terms=parts[j];gdot=math.fsum(terms['g']);ddot=math.fsum(terms['d']);gb=math.nextafter(math.fsum(terms['g_bound'])+2*math.ulp(gdot),math.inf);db=math.nextafter(math.fsum(terms['d_bound'])+2*math.ulp(ddot),math.inf)
        normalized=-gdot/norm;nb=math.nextafter(gb/norm+2*math.ulp(normalized),math.inf);index=spec['permutation_archive_rows_to_current20'][j];q=raw_normals[index*len(v):(index+1)*len(v)]
        metric_index=spec['metric_order'].index(failed['metric']);c.require(spec['native_chain_factors'][metric_index]==1. and spec['recovery28_from_current20'][metric_index][j]==1. and sum(abs(a) for a in spec['recovery28_from_current20'][metric_index])==1.,'Failed native normal is exactly its original raw basis normal')
        exact_output=sum((F(a)*F(b) for a,b in zip(q,v)),F(0));observed=float(exact_output);tol=failed['original_numeric_limit'];comparison=abs(observed-ddot)
        results.append(dict(metric=failed['metric'],raw_basis_index=j,original_predicted_adjoint=failed['expected_existing_parameter_map_adjoint'],stable_full_g_dot_raw_basis=gdot,stable_g_dot_error_allowance=gb,stable_dot_then_normalize=normalized,normalized_error_allowance=nb,
            stable_actual_rounded_d_dot_raw_basis=ddot,actual_d_dot_error_allowance=db,exact_saved_output_normal_dot_real_JVP=pack(exact_output),exact_saved_output_dot_float=observed,
            old_prediction_minus_stable_dot_normalize=failed['expected_existing_parameter_map_adjoint']-normalized,per_coordinate_normalization_rounding_effect=ddot-normalized,
            output_vs_actual_d_parameter_dot_error=comparison,original_numeric_limit=tol,within_original_limit_using_actual_d=comparison<=tol,
            original_decision_robust_to_product_allowance=abs(comparison-tol)>db+2*math.ulp(observed),absolute_parameter_product_sum=math.fsum(terms['absolute_d']),
            decomposition='observed-output minus original-prediction = (observed-output minus actual-rounded-d-dot-h) + (actual-rounded-d-dot-h minus stable-normalized-g-dot-h) + (stable-normalized-g-dot-h minus original-prediction)'))
    budget();sample_binding=save('real_coordinate_product_expansion_checks_v1.json',dict(status='PASS_FIXED_REAL_FIRST_CHUNK_PRODUCT_EXPANSION_CHECKS',sample_count=len(sample_checks),checks=sample_checks,no_synthetic_gradient_inputs=True))
    report=dict(status='COMPLETE_E406_CPU_PRECISION_LOCALIZATION_NO_CASE_ADMISSION',sample_validation_binding=sample_binding,results=results,full_parameter_input_bytes=coords*24,fully_verified_parameter_map_bindings=[row['binding'] for row in rows],named_digests=[h.hexdigest() for h in named],parameter_coordinates=coords,parameter_tensors=len(layout),progress_records=len(progress),all_input_handles_closed=all(f.closed for f in files),
        original_failed_case_and_thresholds_unchanged=True,no_new_column_admitted=True,arithmetic_allowances_are_not_new_AD_or_quality_tolerances=True,actual_same_executed_direction_reconstructed_only_in_temporary_chunks=True,
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,original_quality='147/173',training_authorized=False)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_review_v1.json',report),CPU_seconds=report['CPU_seconds'],results=results)),flush=True)

def run():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One CPU precision task, no retry');nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0,new_GPU_calls=0));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<320 and not (OUT/'STOP.json').exists(),'CPU parent320sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'Owned one-process CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E406_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='COMPLETE_E406_CPU_PRECISION_LOCALIZATION_NO_CASE_ADMISSION','Complete original CPU precision results')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    report=dict(status='PASS_E406_CPU_DIAGNOSIS_AND_RESOURCES_CLOSED' if not errors else 'STOP_E406_CPU_DIAGNOSIS_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_network_calls=0,new_column_admitted=False,automatic_retries=0)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_outcome_v1.json',report),errors=errors)),flush=True);return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
