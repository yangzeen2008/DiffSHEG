"""CPU-only full42 geometry from immutable native files. No model import or step."""
from pathlib import Path
import hashlib,json,math,os,sys,time,subprocess,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/analyze_e324_full_parameter_geometry_r2_v1.py'
NS='logs/e324_full_parameter_geometry_20261018_r2';OUT=ROOT/NS;COUNT=156042224

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<4<<20 and sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())+len(raw)<32<<20,'Small CPU metadata only')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh one-case CPU namespace')
    paths=dict(summary='logs/e323_sixth_basis_batch_20261018/execution_summary_20261018_v1.json',manifest='logs/e323_sixth_basis_batch_20261018/complete42_parameter_basis_manifest_v1.json',
        design='logs/e313_region_information_20261015/acquisition_design_v2.json',numeric='logs/e313_region_information_20261015/all42_saved_output_directional_derivatives_v1.json',
        intervals='logs/e310_individual_intervals_20261015_r2/review_v1.json',bounds='logs/e303_activity_restoration_20261014/native_interval_bank_v1.json',
        old_Gram='logs/e305_restoration_proposal_20261015/proposal_review_v1.json',old_projection='logs/e316_parameter_information_gap_20261016/author_review_v1.json')
    s=read(paths['summary']);m=read(paths['manifest']);numeric=read(paths['numeric'])
    c.require(s['complete42_ready'] and s['individual_regions_available']==42 and c.snapshot(paths['manifest'])['binding']==s['complete42_manifest_binding'],'Earned complete42 catalog')
    previous=read('logs/e313_region_information_20261015/CPU_plan_v1.json');review=read('logs/e313_region_information_20261015/author_review_v1.json')
    c.require(c.snapshot(paths['numeric'])['binding']==review['all42_numerical_binding'],'Original numerical42 file')
    for name in ('intervals','bounds'):
        expected=next(b for b in previous['bindings'] if b['path']==paths[name]);c.require(c.snapshot(paths[name])['binding']==expected,'Original interval and bound bytes')
    sources=[c.snapshot(x) for x in (SOURCE,'assets/parameter_region_geometry_e324_v1.py','assets/individual_region_basis_e313_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')]
    protected=[c.snapshot(x) for x in ('models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py')]
    for b in s['unchanged_paper_bindings']:
        item=c.snapshot(b['path']);c.require(item['binding']==b,'User manuscript stop retained');protected.append(item)
    maps=[dict(role=k,**m['basis_maps'][k]) for k in m['basis_order']]+[dict(role='extra_direct_other_face_full',**m['extra_direct_maps'][0]['gradient_map']),dict(role='existing_joint_Adam_direction',binding=numeric['direction_binding'])]
    for x in maps:
        st=c.plain(ROOT/x['binding']['path']);c.require(st.st_size==x['binding']['bytes']==8*COUNT,'Every full native input file');x['identity']=c.identity(st)
    c.require(m['anchor_hash']==numeric['anchor_hash'] and len(maps)==44 and len({x['binding']['path'] for x in maps})==44,'Same anchor,44 distinct original full files')
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_CPU_FULL42_GRAM_AND_LOCAL_ACTIVITY_GEOMETRY',inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=protected,big_files=maps,
        CPU_seconds=180,CPU_RSS_bytes=2<<30,parent_timeout_seconds=210,whole_case_seconds=240,chunk_coordinates=262144,BLAS_threads=4,
        predecessor_failed_case='logs/e324_full_parameter_geometry_20261018',original_total_compute_budget_seconds=600,predecessor_wall_seconds=133.531,
        rank_rel=1e-10,rank_sensitivity=[1e-8,1e-10,1e-12],cosine_zero_tolerance=1e-8,
        scalar_abs=1e-10,scalar_rel=1e-8,recovery_coordinate_abs=1e-10,recovery_coordinate_rel=1e-7,recovery_relative_L2=1e-7,
        parameter_coordinates=COUNT,parameter_tensors=552,complete_file_SHA_and_named_hash_in_single_pass=True,
        scope='Full parameter Gram and existing six-merit projection; existing Adam-ray and unrestricted activity-only tangent analysis; no parameter proposal or finite model evaluation',
        human_reply='好按方案进行',CPU_only_authorized=True,GPU_authorized=False,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_PREPARED_CPU_ONLY_FULL42_GEOMETRY',binding=binding,input_bytes=44*8*COUNT)))

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E324_RUN_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU run only')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]=str(plan['BLAS_threads'])
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from assets.individual_region_basis_e313_v1 import recover_chunk,coefficient_matrices
    from assets.parameter_region_geometry_e324_v1 import analyze
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU180sec/2GiB/owned STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'No model framework or CUDA imported')
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    manifest=get('manifest');spec=get('design')['spec'];numeric=get('numeric');rows=get('intervals')['interval_rows'];bounds=get('bounds')['intervals'];proposal=get('old_Gram');control=get('old_projection')
    keys=spec['region_order'];layout=manifest['named_layout'];labels=manifest['basis_order'];indices={k:i for i,k in enumerate(labels)}
    c.require(keys==[r['key'] for r in rows] and len(layout)==552 and sum(x['count'] for x in layout)==COUNT,'Complete42 rows and original552 tensor layout')
    for r in rows:
        b=bounds[r['key']];c.require(abs(r['energy']-numeric['energies']['anchor'][r['key']])<1e-12 and abs(b['lower_energy']-r['energy']-r['lower_rhs'])<1e-14 and abs(b['upper_energy']-r['energy']-r['upper_rhs'])<1e-14,'Original physical activity RHS retained')
    files=[];flat=[hashlib.sha256() for _ in range(44)];named=[hashlib.sha256() for _ in range(43)];canonical=[hashlib.sha256() for _ in range(42)]
    G=np.zeros((42,42));Gc=np.zeros_like(G);M=np.zeros((6,6));Mc=np.zeros_like(M);H=np.zeros((6,42));Hc=np.zeros_like(H);dots=np.zeros(42);dc=np.zeros_like(dots)
    coordinates=0;last_progress=0.;diff2=[];direct2=[];max_error=0.;max_scaled=0.;bad=0;direction2=[]
    def add(total,comp,value):
        y=value-comp;t=total+y;comp[:]=(t-total)-y;total[:]=t
    try:
        for x in plan['big_files']:
            c.require(c.identity(c.plain(ROOT/x['binding']['path']))==x['identity'],'Original native input identity before read');f=(ROOT/x['binding']['path']).open('rb',buffering=0)
            c.require(c.identity(os.fstat(f.fileno()))==x['identity'],'Original full input handle');files.append(f)
        for item in layout:
            header=item['name'].encode()+str(tuple(item['shape'])).encode()
            for h in named+canonical:h.update(header)
            for offset in range(0,item['count'],plan['chunk_coordinates']):
                budget();n=min(plan['chunk_coordinates'],item['count']-offset);values=np.empty((44,n),dtype=np.float64)
                for i,f in enumerate(files):
                    data=memoryview(values[i]).cast('B');c.require(f.readinto(data)==len(data),'Every full original coordinate chunk');flat[i].update(data)
                    if i<43:named[i].update(data)
                c.require(np.isfinite(values).all(),'All native coordinates finite')
                allrows=np.empty((42,n),dtype=np.float64);available={label:values[i] for i,label in enumerate(labels)}
                for i,key in enumerate(keys):
                    terms=spec['row_coefficients'][key]
                    if len(terms)==1 and next(iter(terms.values()))==1.:allrows[i]=values[indices[next(iter(terms))]]
                    else:allrows[i]=recover_chunk(key,spec,available,np)
                    canonical[i].update(memoryview(allrows[i]).cast('B'))
                c.require(np.isfinite(allrows).all(),'All42 actual reconstructed rows finite')
                add(G,Gc,allrows@allrows.T);add(M,Mc,values[:6]@values[:6].T);add(H,Hc,values[:6]@allrows.T);add(dots,dc,allrows@values[43])
                delta=allrows[keys.index('other_face/0:60')]-values[42];tolerance=plan['recovery_coordinate_abs']+plan['recovery_coordinate_rel']*np.maximum(np.abs(allrows[keys.index('other_face/0:60')]),np.abs(values[42]))
                diff2.append(float(delta@delta));direct2.append(float(values[42]@values[42]));max_error=max(max_error,float(np.abs(delta).max()));max_scaled=max(max_scaled,float((np.abs(delta)/tolerance).max()));bad+=int(np.count_nonzero(np.abs(delta)>tolerance));direction2.append(float(values[43]@values[43]));coordinates+=n
                budget()
                if time.monotonic()-last_progress>5:
                    text=dict(stage='FULL_NATIVE_COORDINATE_STREAM',coordinates=coordinates,total_coordinates=COUNT,percent=100*coordinates/COUNT,seconds=time.monotonic()-start,peak_RSS_bytes=peak)
                    tmp=OUT/'progress_v1.tmp';tmp.write_text(json.dumps(text),encoding='utf8');os.replace(tmp,OUT/'progress_v1.json');last_progress=time.monotonic()
        c.require(coordinates==COUNT and all(f.read(1)==b'' for f in files),'All44 native files exact EOF')
        for x,f in zip(plan['big_files'],files):c.require(c.identity(os.fstat(f.fileno()))==x['identity'],'Original native handles stable through EOF')
    finally:
        for f in files:f.close()
    for i,x in enumerate(plan['big_files']):
        c.require(c.identity(c.plain(ROOT/x['binding']['path']))==x['identity'] and flat[i].hexdigest()==x['binding']['sha256'],'Full44 byte SHA and final file identity')
        if i<43:c.require(named[i].hexdigest()==x['named_digest'],'All43 original named/shape/coordinate hashes')
    archived={r['region']:r for r in manifest['regions']};expected_dots={r['region']:r['parameter_dot'] for r in manifest['unique_numerical_checks'] if r['kind']=='h_vs_parameter'}
    for i,key in enumerate(keys):
        r=archived[key];c.require(canonical[i].hexdigest()==r['named_digest'],'All42 canonical full-coordinate hashes including six virtual rows')
        expected=r.get('squared_norm',math.fsum(manifest['basis_maps']['individual:left_fingers/0:60']['branch_squared_norm'].values()))
        c.require(math.isclose(G[i,i],expected,abs_tol=plan['scalar_abs'],rel_tol=plan['scalar_rel']) and math.isclose(dots[i],expected_dots[key],abs_tol=plan['scalar_abs'],rel_tol=plan['scalar_rel']),'All42 archived independent norms and directional products reproduced')
    c.require(proposal['groups']==spec['groups'] and np.allclose(M,np.asarray(proposal['full_Gram_matrix'])[:6,:6],atol=1e-10,rtol=1e-8),'Independent archived native six-merit Gram')
    save('verified_stream_checkpoint_v1.json',dict(parameter_Gram=G.tolist(),six_merit_Gram=M.tolist(),six_merit_cross=H.tolist(),existing_direction_products=dots.tolist(),parameter_coordinates=coordinates,all44_file_SHA_verified=True,all43_native_named_hashes_verified=True,all42_canonical_named_hashes_verified=True,all42_archived_norms_and_dots_verified=True,archived_six_merit_Gram_verified=True))
    B,C=coefficient_matrices(spec,np);B6=B[:len(spec['groups'])]
    c.require(B6.shape==(6,42) and H.shape==(6,42) and M.shape==(6,6),'Grouped comparison dimensions derive from six groups and42 regions')
    c.require(np.allclose(B6@G,H,atol=1e-10,rtol=1e-7) and np.allclose(B6@G@B6.T,M,atol=1e-10,rtol=1e-7),'Grouped/individual native operator cross products agree')
    relative=math.sqrt(math.fsum(diff2)/math.fsum(direct2));c.require(bad==0 and max_scaled<=1 and relative<=plan['recovery_relative_L2'],'Independent full-coordinate direct/recovered check retained')
    budget();geometry=analyze(np,G,M,H,dots,spec,rows,plan,control)
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_FULL42_NATIVE_PARAMETER_GEOMETRY_CPU_ONLY',CPU_plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],source_binding=c.snapshot(SOURCE)['binding'],
        parameter_coordinates=coordinates,native_files_fully_read=44,native_gradient_coordinates=43*COUNT,all42_canonical_named_hashes_verified=True,all44_full_file_SHAs_verified=True,
        direct_recovery_relative_L2=relative,direct_recovery_max_abs=max_error,existing_direction_squared_norm=math.fsum(direction2),
        geometry=geometry,region_order=keys,anchor_hash=manifest['anchor_hash'],B1_hash=manifest['B1_hash'],CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,
        new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,quality='NOT_EVALUATED',training_admitted=False)
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),seconds=report['CPU_seconds'],rank=geometry['numerical_row_rank'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One authorized CPU run, no automatic retry')
    for row in plan['sources']+plan['protected']:c.verify(row)
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',CPU_only=True,automatic_retries=0,new_GPU_calls=0))
    proc=None;errors=[];start=time.monotonic();closed=False
    try:
        env=dict(os.environ,E324_RUN_NONCE=nonce,CUDA_VISIBLE_DEVICES='')
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            save('owned_process_v1.json',dict(pid=proc.pid,parent_pid=os.getpid(),original_Popen_owned=True));print(json.dumps(dict(stage='CPU_WORKER_STARTED',pid=proc.pid)),flush=True)
            proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_FULL42_NATIVE_PARAMETER_GEOMETRY_CPU_ONLY','Actual CPU worker success')
    except BaseException as error:errors.append(dict(type=type(error).__name__,message=str(error)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL
            original=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(original,ctypes.byref(flags)),'Original CPU process handle before close');proc._handle.Close();ctypes.set_last_error(0)
            closed=not k.GetHandleInformation(original,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original owned CPU handle physically closed')
    result=dict(status='PASS_CPU_GEOMETRY_AND_ORIGINAL_PROCESS_CLOSED' if not errors else 'CPU_GEOMETRY_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_handle_closed=closed,automatic_retries=0,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True)
    return 0 if not errors else 1

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
