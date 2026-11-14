# -*- coding: utf-8 -*-
"""CPU-only export of one already solved fixed displacement; no optimization."""
from pathlib import Path
import hashlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/materialize_e346_joint55_fixed_point_v1.py';NS='logs/e346_joint55_fixed_point_20261018';OUT=ROOT/NS;N=156042224
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small records')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh signed fixed-point export')
    prior=read('logs/e342_joint55_fixed_point_20261018/materialization_plan_v1.json');s=read('logs/e345_signed_response_20261018/execution_summary_20261018_v1.json');outcome=read('logs/e345_signed_response_20261018/actual_outcome_v1.json')
    c.require(s['within_original_radius'] and outcome['original_process_closed'] and not outcome['errors'],'Exact completed fixed CPU scenario')
    for row in prior['big_files']+prior['backward_files']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All full input identities stable before export')
    for row in prior['protected']:c.verify(row)
    paths={k:r['binding']['path'] for k,r in prior['inputs'].items() if k in ('manifest','design','old_bounds')}
    paths.update(solution=s['solution_binding']['path'],system='logs/e341_joint52_three_floors_20261018/joint52_three_floors_minimum_norm_solution_v1.json',certificate=s['certificate_binding']['path'],requirements=s['next_real_data_requirements_binding']['path'])
    sources=[c.snapshot(x) for x in (SOURCE,'assets/individual_region_basis_e313_v1.py','assets/individual_activity_intervals_e310_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')]
    import shutil
    c.require(shutil.disk_usage(ROOT).free>=8<<30,'Preparation free disk8GiB')
    OUT.mkdir();b=save('materialization_plan_v1.json',dict(status='FROZEN_ONE_SIGNED_SCENARIO_CPU_EXPORT',inputs={k:c.snapshot(v) for k,v in paths.items()},big_files=prior['big_files'],backward_files=prior['backward_files'],protected=prior['protected'],sources=sources,CPU_seconds=180,parent_timeout_seconds=200,CPU_RSS_bytes=2<<30,output_bytes=2<<30,chunk_coordinates=262144,BLAS_threads=4,maximum_exports=1,new_QP_solves=0,new_GPU_calls=0,new_model_points=0,new_updates=0,semantics='theta1=theta0+v; saved total=v+delta with the exact E34548-coefficient witness. Streamed linear responses are checked against its shifted signed-scenario padded bands, not falsely described as the old original linear55 bands. Original actual-output173/floors/upper remain mandatory.'))
    print(json.dumps(dict(status='PASS_SIGNED_CPU_EXPORT_PREPARED',binding=b)),flush=True)

def worker():
    started=time.monotonic();plan=load('materialization_plan_v1.json');c.require(os.environ.get('E346_NONCE')==load('materialization_consumed_v1.json')['nonce'],'Original owned CPU export')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]=str(plan['BLAS_threads'])
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.individual_region_basis_e313_v1 import coefficient_matrices
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-started<180 and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU180sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') for n in sys.modules),'No model or CUDA import');c.require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<plan['output_bytes'],'Output2GiB cap')
    get=lambda key:read(plan['inputs'][key]['binding']['path']);witness=get('solution');system=get('system');solution=dict(system,small_matrix_coefficients=witness['small_matrix_witness_coefficients'],correction_norm=witness['witness_norm'],within_original_radius=witness['within_original_radius'],lower_changes=[x['padded_lower'] for x in witness['rows']],upper_changes=[x['padded_upper'] for x in witness['rows']]);manifest=get('manifest');spec=get('design')['spec'];alpha=np.asarray(solution['small_matrix_coefficients']);G=np.asarray(solution['parameter_Gram48']);F=np.asarray(solution['constraint_mapping'])
    c.require(solution['within_original_radius'] and solution['basis_labels']==manifest['basis_labels'] and np.array_equal(G,np.asarray(manifest['parameter_Gram48'])) and alpha.shape==(48,),'Exact fixed48 coefficients and measured Gram')
    B,C=coefficient_matrices(spec,np);c.require([x['role'] for x in plan['big_files'][:42]]==spec['basis_order'] and spec['region_order']==manifest['basis_labels'][:42],'Exact canonical/raw42 ordering')
    weights=np.r_[C.T@alpha[:42],alpha[42:]];files=[];digests=[hashlib.sha256() for _ in range(49)];written=hashlib.sha256();cross=np.zeros(48);comp=np.zeros(48);norm_terms=[];count=0;path=OUT/'joint55_signed_total_displacement.bin'
    try:
        for row in plan['big_files']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original full input identity');files.append((ROOT/row['binding']['path']).open('rb',buffering=0))
        with path.open('xb') as output:
            for offset in range(0,N,plan['chunk_coordinates']):
                budget();n=min(plan['chunk_coordinates'],N-offset);x=np.empty((49,n),dtype=np.float64)
                for i,f in enumerate(files):data=memoryview(x[i]).cast('B');c.require(f.readinto(data)==len(data),'Full49 original coordinates');digests[i].update(data)
                c.require(np.isfinite(x).all(),'All native inputs finite');delta=weights@x[:48];total=x[48]+delta;data=memoryview(total).cast('B');c.require(output.write(data)==len(data),'Complete fixed total write');written.update(data)
                add=x[:48]@delta-comp;t=cross+add;comp=(t-cross)-add;cross=t;norm_terms.append(float(delta@delta));count+=n
            output.flush();os.fsync(output.fileno())
        c.require(count==N and all(f.read(1)==b'' for f in files),'Every full49-file EOF')
        for row,f,h in zip(plan['big_files'],files,digests):c.require(c.identity(os.fstat(f.fileno()))==row['identity'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'] and h.hexdigest()==row['binding']['sha256'],'All49 original full SHAs and stable paths/handles')
    finally:
        for f in files:f.close()
    canonical=np.r_[C@cross[:42],cross[42:]];expected=G@alpha;norm2=math.fsum(norm_terms)
    c.require(np.allclose(canonical,expected,atol=1e-10,rtol=1e-7) and math.isclose(norm2,solution['correction_norm']**2,abs_tol=1e-12,rel_tol=1e-7),'Actual full-coordinate48 products and correction norm reproduce certified small solution')
    # Independent saved-byte readback: distinguish the total theta0 displacement
    # from the correction at theta1, and remeasure original backward products.
    candidate=dict(binding=dict(path=NS+'/'+path.name,bytes=N*8,sha256=written.hexdigest()),identity=c.identity(c.plain(path)))
    selected=[candidate,plan['big_files'][-1]]+plan['backward_files'];files=[];hashes=[hashlib.sha256() for _ in selected];terms=[]
    try:
        for row in selected:files.append((ROOT/row['binding']['path']).open('rb',buffering=0))
        for offset in range(0,N,plan['chunk_coordinates']):
            budget();n=min(plan['chunk_coordinates'],N-offset);x=np.empty((4,n),dtype=np.float64)
            for i,f in enumerate(files):data=memoryview(x[i]).cast('B');c.require(f.readinto(data)==len(data),'Full saved candidate and original backward readback');hashes[i].update(data)
            c.require(np.isfinite(x).all(),'Finite actual saved bytes');delta=x[0]-x[1];terms.append([float(delta@delta),float(x[0]@x[0]),float(x[0]@x[2]),float(x[0]@x[3]),float(x[1]@x[2]),float(x[1]@x[3]),float(x[1]@x[1])])
        c.require(all(f.read(1)==b'' for f in files),'Saved-byte readback exact EOF')
        for row,f,h in zip(selected,files,hashes):c.require(c.identity(os.fstat(f.fileno()))==row['identity'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'] and h.hexdigest()==row['binding']['sha256'],'Saved vector and backward full SHAs verified')
    finally:
        for f in files:f.close()
    measured=[math.fsum(t[i] for t in terms) for i in range(7)];bounds=get('old_bounds');cfm=measured[2];joint=cfm+.125*measured[3]
    c.require(math.isclose(measured[0],norm2,abs_tol=1e-12,rel_tol=1e-7) and math.sqrt(measured[0])<=solution['original_radius'],'Independent saved correction norm within unchanged radius')
    c.require(math.isclose(measured[4],bounds['original_CFM_product'],abs_tol=1e-9,rel_tol=1e-8) and math.isclose(measured[4]+.125*measured[5],bounds['original_joint_product'],abs_tol=1e-9,rel_tol=1e-8),'Original backward products independently reproduced')
    c.require(cfm<=.5*bounds['original_CFM_product'] and joint<=.5*bounds['original_joint_product'],'Actual saved total preserves half of original theta0 backward products')
    response=F@canonical;lo=np.array([-np.inf if x is None else x for x in solution['lower_changes']]);hi=np.array([np.inf if x is None else x for x in solution['upper_changes']]);violation=max(0.,float(np.max(lo-response)),float(np.max(response-hi)));c.require(violation<=1e-10,'Actual streamed55 responses satisfy fixed shifted signed-scenario bands')
    projection=float(np.asarray(system['small_matrix_coefficients'])@canonical)/(system['correction_norm']**2);c.require(abs(projection-1)<1e-8,'Actual streamed old-direction projection remains1')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_ONE_FIXED55_CANDIDATE_MATERIALIZED_AND_READBACK_VERIFIED',candidate=candidate,solution_binding=plan['inputs']['solution']['binding'],measured48_manifest_binding=plan['inputs']['manifest']['binding'],anchor_hash=manifest['anchor_hash'],B1_hash=manifest['B1_hash'],named_layout=manifest['named_layout'],basis_labels=manifest['basis_labels'],raw48_coefficients=weights.tolist(),full_coordinates=N,all49_original_full_SHAs_verified=True,saved_vector_full_readback_SHA_verified=True,all48_actual_products=canonical.tolist(),all55_actual_linear_responses=response.tolist(),max_physical_linear_violation=violation,linear_bounds_are_E345_shifted_padded_scenario=True,old_direction_projection=projection,all55_signed_model_responses=(response+np.asarray(witness['signed_residuals'])*projection**2).tolist(),correction_norm=math.sqrt(measured[0]),original_radius=solution['original_radius'],saved_total_squared_norm=measured[1],actual_CFM_backward_product_at_theta0=cfm,actual_joint_backward_product_at_theta0=joint,backward_products_not_new_theta1_gradients=True,one_fixed_export=True,new_QP_solves=0,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_updates=0,finite_quality_certified=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False,CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],binding=save('materialization_review_v1.json',report),seconds=report['CPU_seconds'])),flush=True)
def run():
    c.framework_free();plan=load('materialization_plan_v1.json');c.require(not (OUT/'materialization_consumed_v1.json').exists(),'Single fixed CPU export; no retry');nonce=uuid.uuid4().hex;save('materialization_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',GPU_authorized=False));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'materialization_stdout.txt').open('xb') as out,(OUT/'materialization_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E346_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('materialization_review_v1.json')['status']=='PASS_ONE_FIXED55_CANDIDATE_MATERIALIZED_AND_READBACK_VERIFIED','Actual saved candidate CPU checks')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original CPU export handle physically closed');result=dict(status='PASS_CPU_FIXED_EXPORT_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_FIXED_EXPORT_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('materialization_outcome_v1.json',result))),flush=True);return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
