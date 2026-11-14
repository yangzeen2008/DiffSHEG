"""Full-coordinate nearest point in one B1 physical activity strip, no step.

The frozen E296 full-CFM/centered-B1 source-Adam displacement is reused, not
recomputed or rescaled. Source-history Adam remains unchanged. Only a final
single physical energy strip is projected, with actual CFM/joint descent checked.
"""
from pathlib import Path
import gc,json,math,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets.audit_e297_activity_interval_v1 import binding,load
NS='logs/e298_single_activity_strip_20261014';OUT=ROOT/NS
SOURCE='assets/propose_e298_single_activity_strip_v1.py'
def require(fact,message):
    if not fact:raise ValueError(message)
def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return binding(NS+'/'+name)
def main():
    started=time.monotonic();require(not OUT.exists(),'Fresh bounded CPU proposal');OUT.mkdir()
    original=load('logs/e296_original_cfm_B1_20261014/worker_result_v1.json')
    old=load('logs/e296_joint_B1_proposal_20261014/proposal_review_v1.json')
    activity=load('logs/e296_original_cfm_B1_20261014/author_review_v1.json')
    previous=load('logs/e297_activity_interval_20261014/activity_interval_review_v1.json')
    paths={r['label']:r['binding'] for r in original['gradient_maps']}
    proposal=next(b for b in old['proposal_bindings'] if b['path'].endswith('/joint_B1_displacement.bin'))
    require(old['original_CFM_included'] and old['original_B1_state_used'] and not old['final_projection_active'],
        'Reviewed full-CFM source-Adam proposal at actual B1')
    P0=activity['B1_prediction_energy'];G=activity['B1_target_energy']
    require(0<P0<G,'Preselected actual low-activity right fingers')
    # Exact low-activity algebra removes an irrelevant rounded subtraction at L.
    lower=P0;upper=(2*math.sqrt(G)-math.sqrt(P0))**2
    upper_change=upper-P0
    protected=[b for b in load('logs/e297_activity_interval_20261014/delivery_receipt_v1.json')['bindings']
        if b['path'].startswith(('article/','models/','trainers/'))]
    sources=[binding(SOURCE)]
    inputs=list(paths.values())+[proposal]+[binding(p) for p in (
        'logs/e296_original_cfm_B1_20261014/worker_result_v1.json',
        'logs/e296_original_cfm_B1_20261014/author_review_v1.json',
        'logs/e296_joint_B1_proposal_20261014/proposal_review_v1.json',
        'logs/e297_activity_interval_20261014/activity_interval_review_v1.json',
        'paper-workbench/records/2026-10-14-finite-activity-admission-design.md')]
    for b in sources+inputs+protected:require(binding(b['path'])==b,'Source/archive preserved')
    plan=dict(status='FROZEN_SINGLE_RIGHT_FINGERS_B1_ACTIVITY_STRIP_PROPOSAL',source_bindings=sources,
        material_bindings=inputs,protected_bindings=protected,parameter_tensors=552,parameter_coordinates=156042224,
        source_displacement=proposal,B1_energy_gradient=paths['B1_right_fingers_energy'],
        CFM_gradient=paths['original_CFM'],B1_centered_gradient=paths['B1_centered_auxiliary'],
        fixed_joint_coefficient=.125,source_Adam_state_REUSED_NOT_recomputed=True,
        source_Adam_hash=old['source_Adam_hash_before'],source_steps_still1510=True,
        prediction_energy=P0,target_energy=G,energy_lower=lower,energy_upper=upper,
        linear_change_lower=0.,linear_change_upper=upper_change,
        rule='min 0.5*||v-u||^2 subject to 0<=a.dot(v)<=U-P0; '
            'v=u-((a.dot(u)-clip(a.dot(u),0,U-P0))/a.dot(a))*a',
        progress_rule='nonzero squared norm AND full originalCFM.dot(v)<0 AND joint.dot(v)<0; otherwise NO_PROGRESS',
        single_constraint_NOT_multigroup=True,quality_rule='Actual finite point must satisfy original '
            '173-metric quality and finite amplitude error gate against unchanged B1, plus archived CFM reference. '
            'No first-order quality admission.',
        prospective_inference_scale=1.0,scale_fitted=False,weight_fitted=False,
        CPU_cooperative_seconds=180,CPU_cooperative_RSS_bytes=2<<30,export_cap_bytes=2<<30,
        coordinate_parity_abs=1e-12,coordinate_parity_rel=1e-10,scalar_parity_abs=1e-10,scalar_parity_rel=1e-8,
        GPU=False,optimizer_updates=0,model_calls=0,training_admitted=False)
    plan_binding=save('offline_plan_v1.json',plan)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch;import psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        require(time.monotonic()-started<180 and peak<=2<<30,'CPU cooperative budget')
        require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<=2<<30,'Single-map output cap')
    N=156042224;chunk=65536
    def streams():return [(ROOT/b['path']).open('rb') for b in (paths['B1_right_fingers_energy'],paths['original_CFM'],paths['B1_centered_auxiliary'],proposal)]
    def read(files,count):
        xs=[np.fromfile(f,dtype=np.float64,count=count) for f in files]
        require(all(x.size==count and np.isfinite(x).all() for x in xs),'Every original coordinate finite')
        return xs
    terms={k:[] for k in ('aa','au','af','ah','uu')};files=streams()
    try:
        for start in range(0,N,chunk):
            budget();a,f,g,u=read(files,min(chunk,N-start));h=f+.125*g
            for key,x,y in [('aa',a,a),('au',a,u),('af',a,f),('ah',a,h),('uu',u,u)]:terms[key].append(float(np.sum(x*y)))
        require(all(f.read(1)==b'' for f in files),'Complete source EOF')
    finally:
        for f in files:f.close()
    scalar={k:math.fsum(v) for k,v in terms.items()}
    require(math.isclose(scalar['au'],old['proposal_products']['joint']['activity'],abs_tol=1e-10,rel_tol=1e-8),'Actual archived displacement pairing')
    target=min(max(scalar['au'],0.),upper_change);multiplier=(scalar['au']-target)/scalar['aa']
    require(scalar['aa']>0 and multiplier>0,'Preselected active upper strip projection')
    after={k:[] for k in ('activity','CFM_loss','joint_loss','squared_norm','correction_squared_norm','correction_dot_original')}
    maxerror=0.;over=0;checked=0;files=streams()
    try:
        with (OUT/'single_strip_displacement.bin').open('xb') as output:
            for start in range(0,N,chunk):
                budget();a,f,g,u=read(files,min(chunk,N-start));h=f+.125*g
                # Native CPU vector update and algebraic independent coordinate form.
                v=torch.from_numpy(u.copy()).add_(torch.from_numpy(a),alpha=-multiplier).numpy().copy()
                expected=u-multiplier*a;d=np.abs(v-expected)
                maxerror=max(maxerror,float(d.max()));over+=int(np.count_nonzero(d>1e-12+1e-10*np.abs(expected)))
                require(np.isfinite(v).all(),'Full proposed projected coordinates finite')
                output.write(memoryview(v).cast('B'));checked+=v.size;correction=v-u
                for key,x,y in [('activity',a,v),('CFM_loss',f,v),('joint_loss',h,v),('squared_norm',v,v),
                    ('correction_squared_norm',correction,correction),('correction_dot_original',correction,u)]:after[key].append(float(np.sum(x*y)))
        require(all(f.read(1)==b'' for f in files),'All input EOF preserved')
    finally:
        for f in files:f.close()
    products={k:math.fsum(v) for k,v in after.items()}
    require(checked==N and over==0 and abs(products['activity']-target)<=1e-10,'Full coordinate parity and final strip pairing')
    require(math.isclose(products['correction_squared_norm'],multiplier**2*scalar['aa'],abs_tol=1e-12,rel_tol=1e-8),'Projection KKT correction norm')
    progress=products['squared_norm']>0 and products['CFM_loss']<0 and products['joint_loss']<0
    for b in sources+inputs+protected:require(binding(b['path'])==b,'Final frozen input content check')
    budget();require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No GPU/model execution')
    result=dict(status='SINGLE_B1_STRIP_AND_BOTH_DESCENT_DIRECTIONS_PASS' if progress else 'NO_PROGRESS',
        plan_binding=plan_binding,source_binding=binding(SOURCE),proposal_binding=binding(NS+'/single_strip_displacement.bin'),
        original_pairings=scalar,final_products=products,target_activity_change=target,
        upper_projection_multiplier=multiplier,projection_active=True,KKT_single_strip_verified=True,
        nearest_to_Adam_under_CFM_and_joint_nonincrease=True if progress else False,
        explanation='The strip-only nearest point also satisfies both full descent halfspaces, '
            'so it is the nearest point in their intersection. This does not supply missing multigroup gradients.',
        full_coordinate_checks=checked,coordinate_max_error=maxerror,coordinate_over_tolerance=over,
        nonzero_and_both_strict_descent=progress,source_Adam_REUSED_NOT_committed=True,
        source_Adam_hash_unchanged=old['source_Adam_hash_before']==old['source_Adam_hash_after'],source_steps_still1510=True,
        inference_scale_fixed=1.0,finite_quality_NOT_evaluated=True,single_constraint_NOT_multigroup=True,
        optimizer_updates=0,model_calls=0,GPU=False,training_admitted=False,quality='NOT_EVALUATED',
        cumulative_prior_actual_updates=6,independent_researcher=False,wall_seconds=time.monotonic()-started,
        peak_RSS_bytes=peak)
    print(json.dumps(dict(status=result['status'],products=products,multiplier=multiplier,
        binding=save('proposal_review_v1.json',result))))
if __name__=='__main__':main()
