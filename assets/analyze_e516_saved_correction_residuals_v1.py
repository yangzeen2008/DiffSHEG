"""Owned CPU exact residual audit and four saved-feature square decompositions.

Only E470/E515 saved outputs are transformed. No new output or parameter point,
no parameter/output AD, solver, interpolation, step choice, or network calls.
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import hashlib,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e516_saved_fixed_correction_residuals_20261020';OUT=ROOT/NS
SOURCE='assets/analyze_e516_saved_correction_residuals_v1.py'
PREVIOUS='logs/e515_fixed_correction_20261020'
SCOPE=PREVIOUS+'/next_CPU_saved_fixed_correction_analysis_scope_v1.json'
NUMERIC='logs/e383_saved_direction_protection_20261018_v2/CPU_plan_v1.json'


def read(path):return json.loads((ROOT/path).read_bytes())


def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Frozen saved-residual input '+b['path'])


def save(name,obj):
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<1<<20,'Compact exact residual metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E516_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original saved-residual CPU worker')
    original=read(plan['original_execution_plan_binding']['path'])
    protocol=read(original['original_runtime_protocol_binding']['path']);catalog=read(original['direction_catalog_binding']['path'])
    forbidden={str((ROOT/r['binding']['path']).resolve()).casefold() for r in protocol['materials'] if r['role']=='checkpoint'}
    forbidden.update(str((ROOT/r['raw_gradient']['binding']['path']).resolve()).casefold() for r in catalog['directions'])
    forbidden.add(str((ROOT/catalog['common_materials']['anchor_delta']['binding']['path']).resolve()).casefold())
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'No saved-residual worker children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in forbidden,'No checkpoint or parameter maps in saved analysis')
    sys.addaudithook(audit)
    def budget():
        c.require(time.monotonic()-began<90 and not (OUT/'STOP.json').exists(),'Saved residual90/STOP')
        c.require(not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'No model or AD framework in saved analysis')
    for b in plan['input_bindings']:verify(b)
    model=read(plan['model_binding']['path']);base=read(original['E470_details_binding']['path'])
    actual=read(plan['actual_details_binding']['path']);registry=read(original['current_registry_binding']['path'])
    contract=read(original['correction_coefficient_binding']['path']);a=[F(x) for x in contract['exact_serialized_coefficients']]
    digest=hashlib.sha256();failures=[];passed_exposure=[];family_counts={};predicted_values=[]
    for i,definition in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        b=base['all5985_actual_values'][i];r=actual['all5985_actual_values'][i]
        c.require(b['index']==r['index']==i and b['key']==r['key']==definition['key'],'All original primitive identities')
        delta=sum(F(g)*v for g,v in zip(registry['primitive_plus_response_rows'][i],a))
        pred=F(b['value'])+delta;predicted_values.append(pred)
        for offset,sign,name in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=2*i+offset;bound=F(Decimal(definition[name]));s0=sign*(bound-F(b['value']))
            sp=sign*(bound-pred);s1=sign*(bound-F(r['value']));adverse=sp-s1
            c.require(sp>0,'Serialized fixed witness predicted every original side strictly satisfied')
            ratio=adverse/sp
            digest.update(('{}|{}|{}|{}|{}\n'.format(side,s0,sp,s1,adverse)).encode('ascii'))
            row=dict(original_side_index=side,key=definition['key'],family=definition['family'],side='lower' if side%2 else 'upper',
                exact_E470_slack=str(s0),exact_predicted_slack=str(sp),exact_actual_slack=str(s1),
                exact_adverse_slack_error=str(adverse),adverse_error_float=float(adverse),
                exact_error_over_predicted_margin=str(ratio),error_over_predicted_margin=float(ratio),
                predicted_slack_float=float(sp),actual_slack_float=float(s1),E470_value=b['value'],
                E515_value=r['value'],predicted_value_float=float(pred),exact_predicted_primitive_change=str(delta),
                original_native_metric=definition['lineage'].get('native'))
            if s1<0:
                row['exact_realized_improvement_fraction']=str((s1-s0)/(sp-s0))
                row['realized_improvement_fraction']=float((s1-s0)/(sp-s0))
                failures.append(row)
            else:passed_exposure.append(row)
            name_count=definition['family'];counts=family_counts.setdefault(name_count,dict(sides=0,actual_failed=0))
            counts['sides']+=1;counts['actual_failed']+=s1<0
    c.require([r['original_side_index'] for r in failures]==[19,25,228,262],'Exactly four retained original failures')
    ranking=sorted(failures,key=lambda r:F(r['exact_error_over_predicted_margin']),reverse=True)
    groups=[];alternatives=0
    for group in model['existential_obligations']:
        bound=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le';pred_count=actual_count=0
        for i in group['candidate_primitive_indices']:
            pv=predicted_values[i];av=F(actual['all5985_actual_values'][i]['value'])
            pred_count+=(pv<=bound if le else pv>=bound);actual_count+=(av<=bound if le else av>=bound);alternatives+=1
        groups.append(dict(metric=group['metric'],predicted_satisfying_count=pred_count,actual_satisfying_count=actual_count,
                           candidates=len(group['candidate_primitive_indices']),predicted_passed=pred_count>0,actual_passed=actual_count>0))
    residual_binding=save('all_original_exact_residual_diagnosis_v1.json',dict(
        status='FOUR_REAL_FAILURES_VERSUS_STRICTLY_POSITIVE_SERIALIZED_PREDICTIONS',
        original_sides_checked=11970,actual_passed_sides=11966,failed_original_sides=[19,25,228,262],
        failures=failures,ranked_by_adverse_error_over_predicted_margin=ranking,
        most_exposed_still_passed_sides=sorted(passed_exposure,key=lambda r:F(r['exact_error_over_predicted_margin']),reverse=True)[:8],
        family_counts=family_counts,OR_groups=groups,OR_alternatives_checked=alternatives,
        exact_check_sha256=digest.hexdigest(),hash_schema='ASCII side|E470slack|predictedslack|actualslack|adverse_error newline in original order',
        units_not_pooled=True,parameter_rounding_vs_network_error_separated=False,new_points=0,new_solver_calls=0))
    # Saved physical feature extraction, without derivatives or another output.
    from assets.worker_platform_cache_e390_v1 import install
    install(read(original['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    from scipy.spatial.transform import Rotation
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    bank=archive(plan['bank_binding']['path']);y0=archive(original['E470_output_binding']['path'])['fixed_candidate_committed']
    y1=archive(plan['actual_output_binding']['path'])['fixed_candidate_committed'];truth=bank['gt_normalized'][0,:60][None].astype(np.float64)
    std=np.maximum(bank['aa_std'].astype(np.float64),.01);mean=bank['aa_mean']
    def rotations(y):return Rotation.from_rotvec((y[...,:141]*std+mean).reshape(-1,3)).as_matrix().reshape(60,47,3,3)
    R0,R1,Rt=rotations(y0),rotations(y1),rotations(truth);margins=[]
    def log(matrix):
        v=Rotation.from_matrix(matrix.reshape(-1,3,3)).as_rotvec().reshape(matrix.shape[:-2]+(3,))
        margins.append(float((np.pi-np.linalg.norm(v,axis=-1)).min()));return v
    def adjacent(R):return log(np.swapaxes(R[:-1],-1,-2)@R[1:])/(1/15)
    adj0,adj1,adjt=adjacent(R0),adjacent(R1),adjacent(Rt)
    features={};decompositions=[];rules=read(plan['numeric_binding']['path'])
    for row in failures:
        budget();side=row['original_side_index'];key=row['key']
        if side==19:
            guard=next(g for g in model['native173_original_direct_guards'] if g['metric']=='component_mse/face_reconstruction/full/mouth_jaw')
            ids=guard['group_indices'];f0=(y0[0,:,141:]*bank['face_std']+bank['face_mean'])[10:20,ids]
            f1=(y1[0,:,141:]*bank['face_std']+bank['face_mean'])[10:20,ids]
            e0=f0-f0.mean(axis=0,keepdims=True);e1=f1-f1.mean(axis=0,keepdims=True);den=e0.size
        elif side==25:
            guard=next(g for g in model['native173_original_direct_guards'] if g['metric']=='component_mse/gesture_pose/full/left_arm')
            ids=guard['group_indices']
            e0=log(np.swapaxes(R0[10:20,None],-1,-2)@R0[None,10:20])[...,ids,:]
            e1=log(np.swapaxes(R1[10:20,None],-1,-2)@R1[None,10:20])[...,ids,:];den=e0.size//3
        else:
            guard=next(g for g in model['native173_original_direct_guards'] if g['metric']==key)
            ids=guard['group_indices'];order=3 if side==228 else 0;endpoints=np.asarray(guard['committed_endpoints'])-order
            if side==228:
                def jerk(v):return np.diff(np.diff(v,axis=0)/(1/15),axis=0)/(1/15)
                e0=(jerk(adj0)-jerk(adjt))[endpoints][:,ids];e1=(jerk(adj1)-jerk(adjt))[endpoints][:,ids]
            else:
                e0=log(np.swapaxes(R0,-1,-2)@Rt)[endpoints][:,ids];e1=log(np.swapaxes(R1,-1,-2)@Rt)[endpoints][:,ids]
            den=e0.size//3
        features['E470_side_'+str(side)]=np.ascontiguousarray(e0,dtype=np.float64).reshape(-1)
        features['E515_side_'+str(side)]=np.ascontiguousarray(e1,dtype=np.float64).reshape(-1)
        x=[F(float(v)) for v in e0.reshape(-1)];z=[F(float(v)) for v in e1.reshape(-1)]
        dx=[b-a for a,b in zip(x,z)];v0=sum(v*v for v in x)/den;v1=sum(v*v for v in z)/den
        linear=2*sum(v*d for v,d in zip(x,dx))/den;quadratic=sum(d*d for d in dx)/den
        c.require(v1-v0==linear+quadratic and quadratic>=0,'Exact measured feature-square identity')
        for computed,saved in ((v0,row['E470_value']),(v1,row['E515_value'])):
            c.require(abs(float(computed)-saved)<=rules['value_abs']+rules['value_rel']*abs(saved),
                      'Independent SciPy saved-feature value matches original native/physical measurement within existing numerical identity rule')
        projected=F(row['exact_predicted_primitive_change']);defect=linear-projected
        numeric=(F(row['E515_value'])-v1)-(F(row['E470_value'])-v0)
        residual=F(row['E515_value'])-F(row['E470_value'])-projected
        c.require(residual==quadratic+defect+numeric,'Exact total saved residual decomposes, no attribution shortcut')
        sign=1 if side%2 else -1
        decompositions.append(dict(original_side_index=side,key=key,feature_coordinates=len(x),mean_denominator=den,
            exact_feature_E470_value=str(v0),exact_feature_E515_value=str(v1),
            exact_actual_feature_linear_change=str(linear),actual_feature_linear_change_float=float(linear),
            exact_nonnegative_feature_square_term=str(quadratic),nonnegative_feature_square_term_float=float(quadratic),
            exact_stored_parameter_linear_prediction=str(projected),stored_parameter_linear_prediction_float=float(projected),
            exact_feature_linear_response_defect=str(defect),feature_linear_response_defect_float=float(defect),
            exact_numerical_feature_reconstruction_term=str(numeric),numerical_feature_reconstruction_term_float=float(numeric),
            exact_total_primitive_prediction_residual=str(residual),total_primitive_prediction_residual_float=float(residual),
            adverse_square_term_float=float(-sign*quadratic),adverse_feature_linear_defect_float=float(-sign*defect),
            adverse_numerical_term_float=float(-sign*numeric),
            feature_square_term_is_measured_between_saved_points_not_network_Hessian=True,
            feature_linear_defect_includes_finite_network_SO3_response_and_parameter_rounding=True))
    c.require(min(margins)>rules['principal_log_pi_min_distance'],'Saved rotation features away from original principal-log cut distance')
    with (OUT/'features_of_two_existing_outputs_v1.npz').open('xb') as f:np.savez_compressed(f,**features);f.flush();os.fsync(f.fileno())
    features_binding=c.snapshot(NS+'/features_of_two_existing_outputs_v1.npz')['binding']
    db=save('four_saved_feature_square_decompositions_v1.json',dict(
        status='SAVED_FEATURE_ALGEBRA_NOT_NEW_POINT_OR_AD',feature_binding=features_binding,
        rows=decompositions,minimum_principal_log_pi_distance=min(margins),numeric_identity_binding=plan['numeric_binding'],
        frozen_numeric_limits_not_scientific_guard_relaxation=True,network_Hessian_estimated=False,
        parameter_rounding_and_network_response_disentangled=False))
    for b in plan['input_bindings']:verify(b)
    budget();save('CPU_result_v1.json',dict(status='COMPLETE_SAVED_EXACT_RESIDUALS_AND_FOUR_FEATURE_DECOMPOSITIONS',
        residual_binding=residual_binding,decomposition_binding=db,feature_binding=features_binding,
        current_actual_point_quality='169/173_40/42_1440/1440_7/7_OR_NOT_FULLY_ACCEPTED',
        all_original_sides=11970,actual_failed_sides=4,all173_gains_and_regressions_preserved=True,
        CPU_seconds=time.monotonic()-began,new_GPU_calls=0,new_model_calls=0,new_AD_calls=0,
        new_parameter_points=0,new_output_points=0,new_solver_calls=0,optimizer_updates=0))


def main():
    c.framework_free();c.require(not OUT.exists(),'One fresh saved-output analysis, no retry')
    scope=read(SCOPE);original=read(PREVIOUS+'/execution_plan_v1.json');physical=read(original['physical_plan_binding']['path'])
    actual=read(PREVIOUS+'/CPU_review_v1.json');gpu=read(PREVIOUS+'/GPU_worker_result_v1.json')
    inputs=scope['input_bindings']+[c.snapshot(SCOPE)['binding'],physical['inputs']['model']['binding'],physical['inputs']['bank']['binding'],
        original['platform_binding'],c.snapshot(NUMERIC)['binding'],c.snapshot(SOURCE)['binding']]
    for b in inputs:verify(b)
    for phase in ('GPU','CPU'):
        out=read(PREVIOUS+'/'+phase+'_owned_phase_outcome_v1.json');c.require(not out['errors'] and closed(out['owned_cleanup']),'Prior actual resources closed')
    OUT.mkdir();pb=save('CPU_plan_v1.json',dict(input_bindings=inputs,scope_binding=c.snapshot(SCOPE)['binding'],
        original_execution_plan_binding=c.snapshot(PREVIOUS+'/execution_plan_v1.json')['binding'],
        actual_details_binding=actual['details_binding'],actual_output_binding=gpu['raw_binding'],
        model_binding=physical['inputs']['model']['binding'],bank_binding=physical['inputs']['bank']['binding'],numeric_binding=c.snapshot(NUMERIC)['binding'],
        protocol='All original exact affine/actual slacks; dimensionless adverse-error/predicted-margin ranking. Four feature-square identities on saved E470/E515 only, with original numeric value identities, standard-library Fractions and SciPy rotations. No future output, interpolation, point, AD, step, solve or causal Hessian claim.',
        CPU_worker_seconds=90,CPU_owner_seconds=110,CPU_RSS_cap_bytes=1<<30,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Saved analysis parent110/STOP')
        if job is not None:
            members=job.members();rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One saved analysis worker/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,E516_NONCE=nonce,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Full exact saved-output analysis completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Saved analysis native resources not closed'))
    save('CPU_owned_outcome_v1.json',dict(status='COMPLETE_SAVED_OUTPUT_ANALYSIS' if not errors else 'STOP_SAVED_ANALYSIS_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,owner_seconds=time.monotonic()-began))
    c.require(not errors,'Saved analysis and original resource closure completed')
    print(json.dumps(read(NS+'/CPU_result_v1.json')))


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('One CPU saved-output residual analysis only')
