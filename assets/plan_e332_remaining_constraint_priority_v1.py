# -*- coding: utf-8 -*-
"""Bounded CPU priority and output-span analysis of the remaining123 conditions."""
from pathlib import Path
import collections,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/plan_e332_remaining_constraint_priority_v1.py'
NS='logs/e332_remaining_constraint_priority_20261018';OUT=ROOT/NS
METRIC='component_mse/face_jerk/seam/mouth_jaw'
TIERS=('candidate_failure','anchor_only_failure','passing_both')

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU prioritization namespace')
    e329='logs/e329_real_output_cotangents_20261018/';e331='logs/e331_jerk_constraint_extension_20261018/'
    prior=read(e331+'CPU_plan_v1.json');manifest=read(e329+'full173_output_constraint_manifest_v1.json');summary=read(e331+'execution_summary_20261018_v1.json')
    c.require(summary['known_original_conditions']==50 and summary['unverified_original_conditions']==123 and summary['original_CPU_handle_closed'],'Completed50-condition extension')
    paths={k:prior['inputs'][k]['binding']['path'] for k in ('quality','anchor_metrics','candidate_metrics','old_system','new_review','new_manifest')}
    paths.update(prior_summary=e331+'execution_summary_20261018_v1.json',prior_certificate=e331+'extended50_minimum_norm_certificate_v1.json',prior_final=e331+'final_delivery_verification_v1.json',output_manifest=e329+'full173_output_constraint_manifest_v1.json',reuse=e329+'prospective_parameter_pullback_reuse_v1.json',output_review=e329+'author_review_v1.json',output_summary=e329+'execution_summary_20261018_v1.json',coefficient_bank=manifest['coefficient_binding']['path'],cotangent_bank=manifest['cotangent_bank_binding']['path'])
    for key,b in (('coefficient_bank',manifest['coefficient_binding']),('cotangent_bank',manifest['cotangent_bank_binding'])):c.require(c.snapshot(paths[key])['binding']==b,'Frozen verified output-expression arrays')
    for row in prior['protected']:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_CPU_PENDING123_PRIORITY_AND_STAGED_OUTPUT_SPANS',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=prior['protected'],sources=[c.snapshot(x) for x in (SOURCE,'assets/review_e332_priority_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')],CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=1<<30,
        tier_order=list(TIERS),rank_relative=1e-10,rank_sensitivity=[1e-8,1e-10,1e-12],reconstruction_relative=1e-8,exact_scientific_tolerance=0,
        selection='Project actual criterion output covectors away from the already verified43 output directions; normalize each original row, use deterministic pivoted QR within candidate-failure then anchor-only-failure then passing-both tiers. SVD certifies every incremental rank; original metrics and caps stay intact.',
        scope='Only existing endpoint comparisons and frozen output gradients. Rank is in output space, not the unknown parameter Jacobian. No GPU, new VJP, model call, solver, parameter point, training or manuscript edits.',new_GPU_calls=0,new_parameter_VJPs=0,new_QP_solves=0,new_updates=0))
    print(json.dumps(dict(status='PASS_PREPARED_CPU_PENDING123_PRIORITY',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E332_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU priority case')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from scipy.linalg import qr
    from assets.experimental_rollout_pair_quality_v1 import profile
    from assets.review_e332_priority_v1 import independently_review
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/1GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') for n in sys.modules),'CPU only; no model/CUDA imports')
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    manifest=get('output_manifest');reuse=get('reuse');old=get('old_system');prior=get('prior_certificate');quality=get('quality');new=get('new_review')
    c.require(manifest['anchor_hash']==reuse['anchor_hash']==new['anchor_hash'] and manifest['B1_hash']==reuse['B1_hash']==new['B1_hash'],'Frozen cotangents and real parameter gradients share anchor/B1')
    with np.load(ROOT/manifest['coefficient_binding']['path'],allow_pickle=False) as z:C=z['coefficients'].copy()
    with np.load(ROOT/manifest['cotangent_bank_binding']['path'],allow_pickle=False) as z:B=np.vstack([z['known42'],z['primitive79'][reuse['selected_new_primitive_indices']]])
    c.require(C.shape==(173,117) and B.shape==(117,11520),'Original full173 output expressions')
    M=C@B;metrics=[x['metric'] for x in manifest['constraints']];idx={k:i for i,k in enumerate(metrics)};known=set(prior['metric_order']);pending=[x for x in metrics if x not in known];c.require(len(known)==50 and len(pending)==123 and set(prior['pending_original_metrics'])==set(pending),'Exact50/123 partition')
    labels=manifest['output_basis_labels'];jerk_index=labels.index('new_primitive:'+METRIC);K=B[list(range(42))+[jerk_index]].copy();initial_labels=['existing_energy:'+k for k in old['region_order']]+[METRIC]
    caps={x['metric']:x for x in quality['requirements']};anchor=profile(get('anchor_metrics')['metrics']['six_full_group_proposed_point']);candidate=profile(get('candidate_metrics')['metrics']['restored_proposed_point']);groups={k:[] for k in TIERS};records=[]
    for key in metrics:
        cap=caps[key];bound=cap['required_maximum'];c.require(bound==min(cap['original_B1_value'],cap['original_CFM_value']) and cap['scientific_tolerance']==0 and bound>0,'Original zero-slack dual-reference cap, positive ranking denominator')
        av=anchor[key];cv=candidate[key];af=av>bound;cf=cv>bound
        c.require(cv==cap['current_value'] and cf==cap['current_failure'],'Independent current endpoint matches original requirements')
        if key not in known:
            tier=TIERS[0] if cf else TIERS[1] if af else TIERS[2];groups[tier].append(key)
            records.append(dict(metric=key,tier=tier,anchor_value=av,candidate_value=cv,required_maximum=bound,anchor_failure=af,candidate_failure=cf,anchor_relative_excess=av/bound-1.,candidate_relative_excess=cv/bound-1.,known_parameter_expression=False,representation=manifest['constraints'][idx[key]]['representation']))
    norms=np.linalg.norm(M,axis=1);c.require(np.isfinite(M).all() and np.all(norms>0),'Every actual output constraint covector finite and nonzero');unit=M/norms[:,None]
    k_norm=np.linalg.norm(K,axis=1);U,S,V=np.linalg.svd(K/k_norm[:,None],full_matrices=False);c.require(np.sum(S>plan['rank_relative']*S[0])==43,'Known43 output rows independent');Q=V.copy();selected=[];stages=[];recovery={};already=[]
    # Every pending row needs some new output information at this anchor.
    initial_residual=unit[[idx[k] for k in pending]];initial_residual=initial_residual-(initial_residual@Q.T)@Q
    initial_missing=np.linalg.norm(initial_residual,axis=1);c.require(float(initial_missing.min())>plan['reconstruction_relative'],'No pending criterion is silently counted as already earned')
    arrays={};known_basis_labels=initial_labels.copy();basis=K.copy()
    for tier in TIERS:
        budget();keys=groups[tier];X=unit[[idx[k] for k in keys]];res=X-(X@Q.T)@Q;sv=np.linalg.svd(res,compute_uv=False);threshold_scale=max(1.,float(sv[0]) if len(sv) else 1.);ranks={str(t):int(np.count_nonzero(sv>t*threshold_scale)) for t in plan['rank_sensitivity']};rank=ranks[str(plan['rank_relative'])]
        c.require(len(set(ranks.values()))==1,'Tier rank stable across three fixed tolerances')
        _,_,pivot=qr(res.T,mode='economic',pivoting=True);chosen=[keys[int(i)] for i in pivot[:rank]];selected.extend(chosen);already.extend(keys)
        if chosen:basis=np.vstack([basis,M[[idx[k] for k in chosen]]]);known_basis_labels.extend(chosen)
        bn=np.linalg.norm(basis,axis=1);uu,ss,vv=np.linalg.svd(basis/bn[:,None],full_matrices=False);c.require(np.sum(ss>plan['rank_relative']*ss[0])==43+len(selected),'Selected actual criterion covectors form the earned plus prospective output basis');Q=vv.copy()
        targets=M[[idx[k] for k in already]];coeff=((targets@vv.T)/ss[None,:])@uu.T/bn[None,:];error=np.linalg.norm(targets-coeff@basis,axis=1)/np.linalg.norm(targets,axis=1);c.require(float(error.max())<plan['reconstruction_relative'],'Every priority-prefix output covector recovered in all11520 coordinates')
        arrays[tier+'_recovery_coefficients']=coeff;arrays[tier+'_residual_singular_values']=sv
        stages.append(dict(tier=tier,original_constraint_count=len(keys),metrics=keys,additional_output_rank=rank,rank_sensitivity=ranks,selected_actual_criterion_covectors=chosen,cumulative_selected_output_directions=len(selected),cumulative_output_basis_rank=43+len(selected),all_prefix_metric_order=already.copy(),recovery_basis_labels=known_basis_labels.copy(),max_full_coordinate_relative_reconstruction_error=float(error.max()),actual_new_parameter_VJPs=0,parameter_rank_not_measured=True))
    c.require(len(selected)==74 and len(set(selected))==74 and len(known_basis_labels)==117 and set(already)==set(pending),'All pending criteria covered by staged74 extra output directions only')
    with (OUT/'staged_output_recovery_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    array_binding=c.snapshot(NS+'/staged_output_recovery_v1.npz')['binding']
    audit=independently_review(np,plan,get,M,K,records,stages,arrays,idx);budget();independent=save('independent_priority_review_v1.json',audit)
    # Relative excess is used for display order only; no new threshold or loss weight.
    priority_records=sorted(records,key=lambda r:(TIERS.index(r['tier']),-max(r['candidate_relative_excess'],r['anchor_relative_excess']),r['metric']))
    counts={tier:sum(r['tier']==tier for r in records) for tier in TIERS};categories={tier:dict(collections.Counter(r['metric'].split('/')[0] for r in records if r['tier']==tier)) for tier in TIERS}
    inventory=save('remaining123_priority_inventory_v1.json',dict(status='PRIORITIZED_ORIGINAL123_CRITERIA_WITHOUT_RELAXING_CAPS',records=priority_records,tier_counts=counts,tier_categories=categories,stages=stages,staged_recovery_binding=array_binding,initial_known43_residual_min_relative_norm=float(initial_missing.min()),all123_still_required=True,tiers_refer_to_saved_old_candidate_and_anchor_not_the_unexecuted_E331_witness=True))
    proposal=save('prospective_first_priority_output_basis_v1.json',dict(status='CPU_DESIGN_ONLY_NO_GPU_EXECUTION_AUTHORIZATION',priority_tier=TIERS[0],criteria=groups[TIERS[0]],selected_metric_order=stages[0]['selected_actual_criterion_covectors'],additional_output_basis_count=stages[0]['additional_output_rank'],recovery_binding=array_binding,recovery_array_key=TIERS[0]+'_recovery_coefficients',known_basis_labels=initial_labels,output_expression_source=manifest['coefficient_binding'],cotangent_bank_binding=manifest['cotangent_bank_binding'],anchor_hash=manifest['anchor_hash'],B1_hash=manifest['B1_hash'],selected_metrics_are_constraint_covectors_not_necessarily_error_value_gradients=True,energy_band_representations_preserved=True,new_GPU_authorized=False,requires_per_case_freeze_and_real_parameter_numerical_review=True,parameter_rank_and_batch_cost_unmeasured=True,not_a_required_minimum_parameter_VJP_count=True,full173_admission=False))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_PENDING123_PRIORITY_AND_STAGED_OUTPUT_RECOVERY',inventory_binding=inventory,prospective_basis_binding=proposal,recovery_binding=array_binding,independent_review_binding=independent,known_original_conditions=50,pending_original_conditions=123,tier_counts=counts,tier_categories=categories,stage_additional_output_ranks=[s['additional_output_rank'] for s in stages],total_extra_output_directions=74,first_tier_output_directions=stages[0]['additional_output_rank'],first_tier_failed_criteria=len(groups[TIERS[0]]),max_reconstruction_relative_error=max(s['max_full_coordinate_relative_reconstruction_error'] for s in stages),
        extra_ranks_are_not_parameter_VJP_minima_or_measured_costs=True,prior_witness_quality_not_evaluated=True,full173_parameter_coverage=False,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_QP_solves=0,new_full_parameter_files=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP',CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),counts=counts,stage_ranks=report['stage_additional_output_ranks'],seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU feasibility run')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E332_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_PENDING123_PRIORITY_AND_STAGED_OUTPUT_RECOVERY','Actual123-criterion CPU priority and output recovery')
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
    c.require(closed,'Original CPU process handle physically closed');result=dict(status='PASS_CPU_PRIORITY_ANALYSIS_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_PRIORITY_ANALYSIS_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
