# -*- coding: utf-8 -*-
"""Frozen CPU audit: real saved-output normals, independent SciPy derivatives."""
from pathlib import Path
import importlib.abc,importlib.machinery,importlib.util,json,math,os,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
OUT=ROOT/'logs/e310_individual_intervals_20261015_r2'
SOURCE='assets/audit_e310_individual_intervals_r2.py'
OPERATOR='assets/individual_activity_intervals_e310_v1.py'
PATHS={'native_protocol':'logs/e305_restoration_physical_20261015/protocol_v1.json',
 'native_worker':'logs/e305_restoration_physical_20261015/worker_result_v1.json',
 'native_review':'logs/e305_restoration_physical_20261015/author_review_v1.json',
 'native_raw':'logs/e305_restoration_physical_20261015/raw_forward_and_physical_cotangents_v1.npz',
 'finite_protocol':'logs/e302_six_full_finite_20261014/protocol_v1.json',
 'finite_review':'logs/e302_six_full_finite_20261014/author_review_v1.json',
 'finite_raw':'logs/e302_six_full_finite_20261014/finite_point_outputs_v1.npz',
 'intervals':'logs/e303_activity_restoration_20261014/native_interval_bank_v1.json',
 'design':'logs/e309_region_restoration_20261015/individual_region_design_v1.json'}
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,allow_nan=False)
    return c.snapshot(OUT/name)['binding']
def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU42 interval-normal audit')
    protocol=read(PATHS['native_protocol']);bank=next(x for x in protocol['materials'] if x['role']=='bank')
    inputs={role:c.snapshot(path) for role,path in PATHS.items()};inputs['bank']=c.snapshot(bank['binding']['path'])
    c.require(inputs['bank']=={k:bank[k] for k in ('binding','identity')},'Same actual bank')
    sources=[c.snapshot(SOURCE),c.snapshot(OPERATOR)]+[r for r in protocol['sources'] if r['binding']['path'].split('/')[0] in ('utils','datasets')]
    for row in sources:c.verify(row)
    protected=[c.snapshot(path) for path in ('models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py','article/thesis_draft.md','article/thesis_draft_2026-10-15_region_restoration.md')]
    OUT.mkdir();print(json.dumps(dict(status='PREPARED_REAL_OUTPUT42_INTERVAL_NORMALS',binding=save('CPU_plan_v1.json',dict(inputs=inputs,sources=sources,protected=protected,
        CPU_seconds=180,CPU_RSS_bytes=2<<30,fixed_h=[1e-4,5e-5],derivative_abs=1e-7,derivative_rel=1e-4,
        expected_output_VJPs=42,expected_derivative_checks=168,expected_analytic_face_coordinate_checks=14*60*192,
        numerical_directions=['unit_saved_anchor_minus_B1_output','unit_own_output_gradient_for_calibration_only'],
        rule='Export42 independent energy-output gradients; preserve direct lower/upper RHS, including19 currently admissible supports. No output or parameter correction is solved.',
        new_GPU_calls=0,parameter_VJPs=0,new_solutions=0,optimizer_updates=0,training_admitted=False)))))
def main():
    c.framework_free();plan=read(OUT/'CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'Single CPU audit')
    start=time.monotonic();save('run_consumed_v1.json',dict(new_GPU_calls=0,optimizer_updates=0))
    for row in list(plan['inputs'].values())+plan['sources']+plan['protected']:c.verify(row)
    paths={k:v['binding']['path'] for k,v in plan['inputs'].items()};protocol=read(paths['native_protocol']);worker=read(paths['native_worker'])
    c.require(worker['status']=='COMPLETE_ALL42_SIX_RESTORATION_PHYSICAL_VJPS_ZERO_UPDATE' and worker['raw_binding']==plan['inputs']['native_raw']['binding'],'Real completed native output-cotangent producer')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not torch.cuda.is_initialized(),'CPU bound, no CUDA or model')
    bound={r['binding']['path']:r for r in plan['sources']};leaves={}
    for package in ('utils','datasets'):
        c.require(package not in sys.modules,'Fresh actual conversion leaves');m=types.ModuleType(package);m.__path__=[];m.__package__=package;m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];c.verify(bound[path]);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            c.require(name in leaves and target is None,'Bound conversion leaves only');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from assets.individual_activity_intervals_e310_v1 import individual_activity_energies,individual_interval_rows,KEYS,GROUPS
    from utils.rollout_objectives import _groups,CANONICAL_SPINE_NECK_141_JOINTS
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    with np.load(ROOT/paths['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/paths['finite_raw'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy();baseline=z['baseline_B1'].copy()
    with np.load(ROOT/paths['native_raw'],allow_pickle=False) as z:
        c.require(np.array_equal(anchor,z['complete_condition_ordinary_committed']) and np.array_equal(anchor,z['complete_condition_checkpoint_committed']),'Exactly the real GPU parameter-map anchor')
        archived={g:z[g+'_output_cotangent'].copy() for g in GROUPS}
    native_bounds=read(paths['intervals'])['intervals'];intervals={k:(b['lower_energy'],b['upper_energy']) for k,b in native_bounds.items()}
    prior=read(paths['finite_review']);prior_energy={r['key']:r['native']**2 for r in prior['independent_amplitude_rows'] if r['point']=='six_full_group_proposed_point'}
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    def independent_energy(key,value):
        group,support=key.split('/');s,e=map(int,support.split(':'));part=value[:,s:e]
        if group in gestures:
            aa=(part[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(1,e-s,47,3)[:,:,gestures[group]]
            rr=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(1,e-s,len(gestures[group]),3,3)
            logs=Rotation.from_matrix((rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:]).reshape(-1,3,3)).as_rotvec()
            return float(np.square(logs).sum(-1).mean())
        ff=part[...,141:]*bank['face_std']+bank['face_mean'];ff=ff[:,:,faces[group]]
        return float(np.square(ff-ff.mean(axis=1,keepdims=True)).mean())
    x=torch.from_numpy(anchor.copy()).requires_grad_(True);energy=individual_activity_energies(x,stats);rows=individual_interval_rows(energy,intervals)
    saved_direction=anchor-baseline;saved_direction/=np.linalg.norm(saved_direction)
    gradient_arrays={};diagnostics=[];checks=[];analytic_checks=0;analytic_max=0.;outside_max=0.
    for i,row in enumerate(rows):
        budget();key=row['key'];group,support=key.split('/');s,e=map(int,support.split(':'));q=torch.autograd.grad(row['energy'],x,retain_graph=i<len(rows)-1)[0].detach().numpy().copy()
        norm=float(np.linalg.norm(q));c.require(np.isfinite(q).all() and norm>0,'Every individual region has a nonzero finite real output normal')
        c.require(math.isclose(float(row['energy']),prior_energy[key],rel_tol=1e-10,abs_tol=1e-12) and math.isclose(independent_energy(key,anchor),prior_energy[key],rel_tol=1e-10,abs_tol=1e-12),'Torch/SciPy native energy agreement')
        selected=np.zeros_like(q,dtype=bool)
        ids=[3*j+k for j in gestures[group] for k in range(3)] if group in gestures else [141+j for j in faces[group]]
        selected[:,s:e,ids]=True;outside_max=max(outside_max,float(np.abs(q[~selected]).max()));c.require(not np.any(q[~selected]),'No gradient outside original group/time support')
        if group in faces:
            expected=np.zeros_like(q);face=anchor[:,s:e,141:]*bank['face_std']+bank['face_mean'];part=face[:,:,faces[group]]
            expected[:,s:e,[141+j for j in faces[group]]]=2*(part-part.mean(axis=1,keepdims=True))*bank['face_std'][list(faces[group])]/((e-s)*len(faces[group]))
            error=float(np.abs(q-expected).max());analytic_max=max(analytic_max,error);analytic_checks+=q.size;c.require(error<=1e-12,'All analytic face-normal coordinates agree')
        directions=[('saved_output_direction',saved_direction),('own_output_normal',q/norm)]
        for direction_name,direction in directions:
            exact=float(np.sum(q*direction))
            for h in plan['fixed_h']:
                budget();numeric=(independent_energy(key,anchor+h*direction)-independent_energy(key,anchor-h*direction))/(2*h);error=abs(numeric-exact);tolerance=plan['derivative_abs']+plan['derivative_rel']*abs(exact)
                checks.append(dict(key=key,direction=direction_name,h=h,autograd=exact,independent_numeric=numeric,error=error,tolerance=tolerance,passed=error<=tolerance))
        P=float(row['energy']);L,U=intervals[key];inside=L<=P<=U
        diagnostics.append(dict(key=key,energy=P,lower_rhs=float(row['lower_rhs']),upper_rhs=float(row['upper_rhs']),q_norm=norm,currently_admissible=inside,
            aggregate_merit_weight=2*max(0.,P-U)-2*max(0.,L-P),output_gradient_valid=True,parameter_gradient_available=False))
        gradient_arrays[key]=q
    chain=[]
    for group in GROUPS:
        qsum=np.zeros_like(anchor)
        for row in diagnostics:
            if row['key'].startswith(group+'/'):qsum+=row['aggregate_merit_weight']*gradient_arrays[row['key']]
        error=float(np.abs(qsum-archived[group]).max());c.require(error<=1e-10,'42 normals reconstruct original GPU-produced grouped output cotangent')
        chain.append(dict(group=group,max_coordinate_error=error,archived_real_GPU_output_cotangent=True))
    design=read(paths['design']);design_rows={r['key']:r for r in design['constraints']}
    for row in diagnostics:
        c.require(math.isclose(row['lower_rhs'],design_rows[row['key']]['lower_rhs'],abs_tol=1e-12) and math.isclose(row['upper_rhs'],design_rows[row['key']]['upper_rhs'],abs_tol=1e-12),'All84 direct linear interval RHS match prior design')
    budget();c.require(len(checks)==168 and analytic_checks==plan['expected_analytic_face_coordinate_checks'],'Complete predeclared numerical coverage')
    with (OUT/'output_energy_gradients_v1.npz').open('xb') as f:np.savez_compressed(f,**gradient_arrays)
    for row in plan['protected']:c.verify(row,budget)
    passed=sum(r['passed'] for r in checks)
    report=dict(status='PASS_ALL42_INDIVIDUAL_OUTPUT_NORMALS_ONLY' if passed==168 else 'INDIVIDUAL_OUTPUT_NORMAL_DERIVATIVES_UNRESOLVED',
        source_binding=c.snapshot(SOURCE)['binding'],operator_binding=c.snapshot(OPERATOR)['binding'],plan_binding=c.snapshot(OUT/'CPU_plan_v1.json')['binding'],
        gradient_binding=c.snapshot(OUT/'output_energy_gradients_v1.npz')['binding'],output_VJPs=42,output_coordinates_per_map=11520,total_output_gradient_coordinates=42*11520,
        derivative_checks=checks,passed_derivative_checks=passed,expected_derivative_checks=168,analytic_face_coordinate_checks=analytic_checks,analytic_face_max_error=analytic_max,
        gradient_outside_region_max_error=outside_max,grouped_native_cotangent_checks=chain,interval_rows=diagnostics,currently_admissible_regions_with_nonzero_normal=sum(r['currently_admissible'] and r['q_norm']>0 for r in diagnostics),
        original_bounds_and_gate_unchanged=True,all84_interval_RHS_checked=True,actual_model_calls=0,new_GPU_calls=0,parameter_VJPs=0,new_solutions=0,optimizer_updates=0,CUDA_initialized=torch.cuda.is_initialized(),
        full_model_parameter_equivalence_verified=False,finite_quality_accepted=False,training_admitted=False,CPU_seconds=time.monotonic()-start,CPU_RSS_peak_bytes=peak)
    print(json.dumps(dict(status=report['status'],passed=passed,total=168,legal_nonzero=report['currently_admissible_regions_with_nonzero_normal'],CPU_seconds=report['CPU_seconds'],binding=save('review_v1.json',report))))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:main()
    else:print('DESCRIBE_ONLY_REAL_CPU_OUTPUT_NORMALS')
