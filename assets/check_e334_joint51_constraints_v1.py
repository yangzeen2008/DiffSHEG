# -*- coding: utf-8 -*-
"""CPU only: extend the existing minimum-norm certificate to51 original conditions."""
from pathlib import Path
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/check_e334_joint51_constraints_v1.py';NS='logs/e334_joint51_constraints_20261018';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU records only')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh bounded joint51 CPU case');prior=read('logs/e331_jerk_constraint_extension_20261018/CPU_plan_v1.json');new=read('logs/e333_body_energy_parameter_20261018/execution_summary_20261018_v1.json')
    c.require(new['status']=='PASS_ONE_REAL_BODY10_20_ENERGY_PARAMETER_VJP_AND_CPU_REVIEW' and new['original_GPU_job_closed'] and new['original_process_handles_closed'],'Real body gradient completed and GPU resources closed')
    paths={k:prior['inputs'][k]['binding']['path'] for k in ('quality','old_system','old_witness','old_proposal','anchor_metrics')}
    paths.update(prior_certificate='logs/e331_jerk_constraint_extension_20261018/extended50_minimum_norm_certificate_v1.json',prior_summary='logs/e331_jerk_constraint_extension_20261018/execution_summary_20261018_v1.json',new_review=new['review_binding']['path'],new_manifest=new['parameter_information_manifest_binding']['path'],new_summary='logs/e333_body_energy_parameter_20261018/execution_summary_20261018_v1.json',new_proposal='logs/e332_remaining_constraint_priority_20261018/recommended_next_single_case_v1.json',jerk_review='logs/e330_seam_jerk_parameter_20261018/author_review_v1.json',old_Gram='logs/e324_full_parameter_geometry_20261018_r2/verified_stream_checkpoint_v1.json')
    for key,b in (('new_review',new['review_binding']),('new_manifest',new['parameter_information_manifest_binding'])):c.require(c.snapshot(paths[key])['binding']==b,'Exact delivered real parameter information')
    for row in prior['protected']:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_JOINT51_CERTIFICATE_EXTENSION_NO_NEW_SOLVE',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=prior['protected'],sources=[c.snapshot(x) for x in (SOURCE,'assets/review_e334_joint51_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')],CPU_seconds=60,parent_timeout_seconds=75,CPU_RSS_bytes=1<<30,KKT_tolerance=1e-8,physical_tolerance=1e-10,rank_sensitivity=[1e-8,1e-10,1e-12],scientific_tolerance=0,new_GPU_calls=0,new_QP_solves=0,new_parameter_points=0,new_full_parameter_files=0,new_updates=0,
        scope='Check all51 available original conditions jointly using the same minimum-norm witness, original radius and dual certificate; independently reconstruct raw44 Gram, original amplitude band and physical KKT. No optimizer, model evaluation, GPU or manuscript edits.'))
    print(json.dumps(dict(status='PASS_PREPARED_JOINT51_CPU',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E334_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU case')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.review_e334_joint51_v1 import review
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU60sec/1GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers','scipy') for n in sys.modules),'No model, GPU or optimizer framework')
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    prior=get('prior_certificate');manifest=get('new_manifest');a=get('new_review');proposal=get('new_proposal');old=get('old_witness');system=get('old_system');quality=get('quality');G=np.asarray(manifest['parameter_Gram44'])
    c.require(manifest['anchor_hash']==a['anchor_hash']==get('jerk_review')['anchor_hash'] and manifest['B1_hash']==a['B1_hash']==proposal['B1_hash'] and manifest['basis_labels']==prior['basis_labels']+[proposal['metric']],'Exact shared anchor/B1 and earned44 basis order')
    c.require(np.array_equal(G[:43,:43],np.asarray(prior['parameter_Gram43'])) and np.array_equal(G[:43,43],np.asarray(a['old43_parameter_cross_products'])) and G[43,43]==a['parameter_squared_norm'],'Actual44 Gram matches full-coordinate reviewed inputs')
    norms=np.sqrt(np.diag(G));R=G/np.outer(norms,norms);eig=np.linalg.eigvalsh(R);ranks={str(t):int(np.count_nonzero(eig>t*eig[-1])) for t in plan['rank_sensitivity']};c.require(all(x==44 for x in ranks.values()),'Rank44 stable at three fixed tolerances')
    F=np.zeros((51,44));F[:50,:43]=prior['constraint_mapping'];F[-1,-1]=1.;alpha=np.r_[prior['small_matrix_coefficients'],0.];expression=proposal['constraint_expression'];lo=np.array([float('-inf') if x is None else x for x in prior['lower_changes']]+[expression['lower_change']]);hi=np.r_[prior['upper_changes'],expression['upper_change']]
    metric_order=prior['metric_order']+[proposal['metric']];caps={r['metric']:r for r in quality['requirements']}
    for metric in metric_order:
        cap=caps[metric];c.require(cap['scientific_tolerance']==0 and cap['required_maximum']==min(cap['original_B1_value'],cap['original_CFM_value']),'All51 unchanged original dual-reference thresholds')
    response=F@G@alpha;rownorm=np.sqrt(np.diag(F@G@F.T));scale=prior['response_scale'];A=F*norms[None,:]/rownorm[:,None];z=G@alpha/norms/scale;t=alpha*norms/scale;S=np.pad(np.asarray(prior['old_active_signed_normals_padded']),((0,0),(0,1)));b=np.asarray(prior['active_signed_bounds']);mu=np.asarray(prior['dual_multipliers'])
    primal=max(0.,float(np.max(lo/rownorm/scale-A@z)),float(np.max(A@z-hi/rownorm/scale)));station=float(np.abs(t+S.T@mu).max());comp=float(np.abs(mu*(S@z-b)).max());objective=.5*float(t@R@t);dual=float(-b@mu-.5*mu@(S@R@S.T)@mu);gap=objective-dual
    certificate=dict(primal=primal,stationarity=station,complementarity=comp,objective_gap=gap,dual_nonnegativity=max(0.,float(-mu.min())),primal_objective=objective,dual_objective=dual,added_body_lower_multiplier=0.,added_body_upper_multiplier=0.,jerk_multiplier=0.)
    c.require(max(abs(certificate[k]) for k in ('primal','stationarity','complementarity','objective_gap','dual_nonnegativity'))<=plan['KKT_tolerance'],'All51 normalized KKT and matching primal/dual objectives')
    violation=max(0.,float((lo-response).max()),float((response-hi).max()));norm=math.sqrt(float(alpha@G@alpha));c.require(violation<=plan['physical_tolerance'] and math.isclose(norm,old['correction_norm'],abs_tol=1e-12) and norm<=prior['original_radius'],'All51 physical inequalities, unchanged minimum norm and original radius')
    energy=expression['anchor_value']+float(response[-1]);target=get('anchor_metrics')['metrics']['six_full_group_proposed_point']['amplitude']['target'][1]['gesture_pairwise_rms_radians']['all'];amp_error=abs(math.sqrt(energy)-target);cap=caps[proposal['metric']]['required_maximum'];c.require(lo[-1]<response[-1]<hi[-1] and amp_error<cap,'Added energy band strictly inactive and original amplitude-error gate satisfied in the linear-energy model')
    independent=review(np,get,G,F,alpha,lo,hi,energy);independent_binding=save('independent_joint51_review_v1.json',independent);known=set(metric_order);pending=[r['metric'] for r in system['quality_records'] if r['metric'] not in known];c.require(len(known)==51 and len(pending)==122,'Every original173 condition retained exactly once')
    bounds=get('old_witness');feasible=save('joint51_minimum_norm_certificate_v1.json',dict(status='EXISTING_MINIMUM_NORM_WITNESS_CERTIFIES51_LINEAR_CONDITIONS',basis_labels=manifest['basis_labels'],parameter_Gram44=G.tolist(),metric_order=metric_order,constraint_mapping=F.tolist(),lower_changes=[None if not np.isfinite(x) else float(x) for x in lo],upper_changes=hi.tolist(),small_matrix_coefficients=alpha.tolist(),physical_responses=response.tolist(),response_scale=scale,active_signed_normals=S.tolist(),active_signed_bounds=b.tolist(),dual_multipliers=mu.tolist(),normalized_certificate=certificate,correction_norm=norm,original_radius=prior['original_radius'],pending_original_metrics=pending,known_original_conditions=51,remaining_original_conditions=122,new_QP_solves=0,new_full_parameter_files=0,finite_quality_certified=False))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_JOINT51_MINIMUM_NORM_CERTIFICATE',certificate_binding=feasible,independent_review_binding=independent_binding,known_original_conditions=51,pending_original_conditions=122,parameter_rank_sensitivity=ranks,minimum_correction_norm=norm,original_radius=prior['original_radius'],same_existing_witness=True,new_body_basis_coefficient=float(alpha[-1]),new_jerk_basis_coefficient=float(alpha[-2]),body_linear_energy=energy,body_linear_amplitude_error=amp_error,original_body_error_cap=cap,body_amplitude_error_slack=cap-amp_error,body_energy_lower_slack=float(response[-1]-lo[-1]),body_energy_upper_slack=float(hi[-1]-response[-1]),max_physical_linear_violation=violation,normalized_certificate=certificate,
        conservative_CFM_product_upper=bounds['conservative_CFM_total_product_upper'],conservative_joint_product_upper=bounds['conservative_joint_total_product_upper'],new_QP_solves=0,new_parameter_points=0,new_full_parameter_files=0,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False,full173_parameter_coverage=False,finite_quality_certified=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,
        interpretation='Exactly these51 original conditions are jointly feasible in the fixed local linear model at the same globally minimum parameter norm. Neither extra learned direction is needed by this optimum. The122 missing conditions and the real output of this unmaterialized witness remain unverified.')
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),norm=norm,amplitude_error=amp_error,cap=cap,seconds=report['CPU_seconds'])),flush=True)

def publish():
    plan=load('CPU_plan_v1.json');a=load('author_review_v1.json');o=load('actual_outcome_v1.json');c.require(o['status']=='PASS_CPU_JOINT51_AND_ORIGINAL_HANDLE_CLOSED' and o['original_process_closed'] and not o['errors'],'Actual CPU review and original handle closure')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for k in ('certificate_binding','independent_review_binding'):c.require(c.snapshot(a[k]['path'])['binding']==a[k],'Completed joint51 certificate unchanged')
    summary=dict(a,status='PASS_51_ORIGINAL_LINEAR_CONDITIONS_JOINTLY_CERTIFIED',review_binding=c.snapshot(NS+'/author_review_v1.json')['binding'],outcome_binding=c.snapshot(NS+'/actual_outcome_v1.json')['binding'],original_CPU_handle_closed=True,parent_seconds=o['whole_seconds'],next_step='CPU-only prepare one representative next high-priority covector, left-arm seam pose error, with its real metric expression and cached-parameter numeric preflight. Do not automatically launch further GPU cases, materialize a point, or train.')
    binding=save('execution_summary_20261018_v1.json',summary);target=binding['path'];notice=f'> **2026-10-18 E334原51条件CPU联合证书通过**：原49幅度条件+口颌接缝jerk+全身10:20幅度，在真实44行参数Gram中由同一最小范数见证共同满足；无需重新求解，新增两方向系数均0。归一化与独立原物理单位KKT通过，修正范数{a["minimum_correction_norm"]:.8f}<原上限{a["original_radius"]:.8f}。新增幅度条件的线性能量换算误差{a["body_linear_amplitude_error"]:.8f}<原门{a["original_body_error_cap"]:.8f}，余量{a["body_amplitude_error_slack"]:.8f}。CPU{a["CPU_seconds"]:.3f}秒、原句柄关闭；余122条件及该见证真实输出未核验，无GPU/新点/求解/完整参数导出/训练/论文修改，质量STOP保持。见[51项共同最优性证书]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text('utf8');c.require('E334原51条件CPU联合证书通过' not in text,'Unique operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 联合核验51原条件的同一最小范数证书，独立重算44行Gram/物理KKT/原幅度区间和修正半径；无GPU、新点、重新求解、训练或论文修改。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text('utf8').splitlines();c.require(not any(x.startswith('| E-334 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'));lines.insert(i+1,f'| E-334 | 51原条件联合局部可行性与最小范数证书 | CPU复用真实44参数Gram及原见证/对偶 | 全51线性条件兼容，同一范数{a["minimum_correction_norm"]:.8f}；幅度误差{a["body_linear_amplitude_error"]:.8f}低于原门 | [共同证书](../{target}) | 原单位KKT、原修正半径及幅度区间独立复核通过，原CPU句柄关闭 | 余122条件与见证真实输出未验收；无GPU、新点、训练或论文修改 |');f.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:c.verify(row)
    final=save('final_delivery_verification_v1.json',dict(status='PASS_CPU_JOINT51_WITH_QUALITY_AND_EXECUTION_GATES_HELD',summary_binding=binding,operational_bindings=[c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],original_CPU_handle_closed=True,new_GPU_calls=0,new_QP_solves=0,new_parameter_points=0,new_updates=0,paper_files_edited=False,full173_admitted=False,finite_quality_certified=False));print(json.dumps(dict(status=summary['status'],binding=final)),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU feasibility run')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E334_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_JOINT51_MINIMUM_NORM_CERTIFICATE','Actual51-condition CPU joint review')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original owned CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original CPU process handle physically closed');result=dict(status='PASS_CPU_JOINT51_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_JOINT51_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--publish']:publish()
