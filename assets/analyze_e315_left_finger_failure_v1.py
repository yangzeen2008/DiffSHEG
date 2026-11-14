# -*- coding: utf-8 -*-
"""CPU attribution of the existing failed restoration, using real full gradients."""
from pathlib import Path
import hashlib,importlib.abc,importlib.machinery,importlib.util,json,math,os,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e315_left_finger_failure_20261016';OUT=ROOT/NS
SOURCE='assets/analyze_e315_left_finger_failure_v1.py';REGION='left_fingers/0:60'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,allow_nan=False)
    return c.snapshot(NS+'/'+name)['binding']
def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU existing-correction attribution');start=time.monotonic()
    proposal=read('logs/e305_restoration_proposal_20261015/proposal_review_v1.json')
    w305=read('logs/e305_restoration_physical_20261015/worker_result_v1.json')
    w311=read('logs/e311_single_region_cost_20261015/worker_result_v1.json')
    r311=read('logs/e311_single_region_cost_20261015/author_review_v1.json')
    r308=read('logs/e308_saved_restoration_output_20261015/author_review_v1.json')
    r309=read('logs/e309_region_restoration_20261015/analysis_v1.json')
    c.require(r311['selected_region']==REGION and r311['over_tolerance_coordinates']==0 and r308['status']=='SAVED_OUTPUT_LOCAL_REGRESSION_STOP','Existing real regional gradients and actual failed restoration')
    c.require(w305['named_layout']==w311['named_layout'] and w305['phase_receipts'][-1]['temporary_anchor_hash']==w311['phase_receipts'][-1]['temporary_anchor_hash'],'Both physical gradient sources at exactly same anchor')
    grouped={x['label']:x for x in w305['gradient_maps']};maps=w311['gradient_maps']+[grouped[g] for g in proposal['groups']]
    anchor=next(x for x in proposal['input_bindings'] if x['path'].endswith('/six_full_group_displacement.bin'))
    paths={'anchor_displacement':anchor['path'],'restored_displacement':proposal['proposal_binding']['path'],
        'anchor_raw':w311['raw_binding']['path'],'restored_raw':r308['raw_binding']['path'],
        'interval_rows':'logs/e310_individual_intervals_20261015_r2/review_v1.json',
        'proposal_review':'logs/e305_restoration_proposal_20261015/proposal_review_v1.json',
        'saved_output_review':'logs/e308_saved_restoration_output_20261015/author_review_v1.json',
        'prior_attribution':'logs/e309_region_restoration_20261015/analysis_v1.json',
        'GPU_no_launch_decision':'logs/e314_first_basis_batch_20261015/execution_decision_v1.json'}
    protocol=read('logs/e314_first_basis_batch_20261015/protocol_v1.json')
    paths['bank']=next(x['binding']['path'] for x in protocol['materials'] if x['role']=='bank')
    sources=[r for r in protocol['sources'] if r['binding']['path'].split('/')[0] in ('utils','datasets')]
    sources += [c.snapshot(SOURCE),c.snapshot('assets/individual_activity_intervals_e310_v1.py')]
    protected=[c.snapshot(x) for x in ('models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py','article/thesis_draft.md','article/thesis_draft_2026-10-15_region_gradient_information.md')]
    bindings=[c.snapshot(path)['binding'] for path in paths.values()]+[m['binding'] for m in maps]
    c.require(c.snapshot(paths['anchor_displacement'])['binding']==anchor and c.snapshot(paths['restored_displacement'])['binding']==proposal['proposal_binding'],'Exactly original v and saved total v+delta, not delta alone')
    for b in bindings:c.require(c.snapshot(b['path'])['binding']==b,'Frozen existing input bytes')
    for row in sources+protected:c.verify(row)
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_EXISTING_RESTORATION_LEFT_FINGER_ATTRIBUTION',inputs=bindings,sources=sources,protected=protected,
        region=REGION,CPU_seconds=180,CPU_RSS_bytes=2<<30,parameter_coordinates=156042224,
        parameter_abs=1e-10,parameter_rel=1e-8,scalar_abs=1e-12,scalar_rel=1e-9,
        correction_definition='delta=saved_restored_total_v_plus_delta - saved_original_v',
        decomposition='actual_delta_P = grad_parameter_P_dot_delta + (output_normal_dot_actual_delta_y - grad_parameter_P_dot_delta) + (actual_delta_P - output_normal_dot_actual_delta_y)',
        scope='Real endpoint/first-order attribution only; no numerical derivative points along delta and no nonlinear error bound',
        new_GPU_calls=0,new_parameter_points=0,new_parameter_VJPs=0,new_solutions=0,new_updates=0))
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil,torch
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-start<180 and peak<2<<30 and not torch.cuda.is_initialized(),'CPU180sec/2GiB, no CUDA')
    handles=[(ROOT/paths['anchor_displacement']).open('rb'),(ROOT/paths['restored_displacement']).open('rb')]+[(ROOT/m['binding']['path']).open('rb') for m in maps]
    dots=[[] for _ in maps];cross=[[] for _ in proposal['groups']];hashes=[hashlib.sha256() for _ in maps];delta_norm=[];formula_max=0.;coordinates=0;branches={}
    try:
        for item in w311['named_layout']:
            for h in hashes:h.update(item['name'].encode());h.update(str(tuple(item['shape'])).encode())
            for offset in range(0,item['count'],65536):
                budget();n=min(65536,item['count']-offset);data=[np.fromfile(f,dtype=np.float64,count=n) for f in handles]
                c.require(all(x.size==n and np.isfinite(x).all() for x in data),'Every actual saved full parameter coordinate finite')
                delta=data[1]-data[0];gradients=data[2:];recipe=np.zeros(n,dtype=np.float64)
                for coefficient,g in zip(proposal['raw_merit_coefficients'],gradients[2:]):recipe+=coefficient*g
                formula_max=max(formula_max,float(np.abs(delta-recipe).max()));delta_norm.append(float(delta@delta))
                for i,g in enumerate(gradients):dots[i].append(float(g@delta));hashes[i].update(memoryview(g).cast('B'))
                for terms,g in zip(cross,gradients[2:]):terms.append(float(gradients[0]@g))
                branches.setdefault(item['name'].split('.')[0],[]).append(float(gradients[0]@delta));coordinates+=n
        c.require(all(f.read(1)==b'' for f in handles),'All original full files exact EOF')
    finally:
        for f in handles:f.close()
    c.require(coordinates==156042224 and all(h.hexdigest()==m['named_digest'] for h,m in zip(hashes,maps)),'All eight original complete named gradient digests')
    products=[math.fsum(x) for x in dots];cross=[math.fsum(x) for x in cross];norm2=math.fsum(delta_norm)
    c.require(formula_max<=1e-10 and math.isclose(norm2,proposal['KKT_solution']['correction_squared_norm'],abs_tol=1e-10,rel_tol=1e-8),'Same original correction formula and norm')
    c.require(math.isclose(products[0],products[1],abs_tol=1e-10,rel_tol=1e-8),'Both actual regional map paths agree along original saved correction')
    for i,g in enumerate(proposal['groups']):c.require(math.isclose(products[i+2],proposal['saved_correction_merit_products'][g],abs_tol=1e-10,rel_tol=1e-8),'All six old correction merit products reproduced')
    c.require(math.isclose(products[0],math.fsum(x*y for x,y in zip(proposal['raw_merit_coefficients'],cross)),abs_tol=1e-10,rel_tol=1e-8),'Actual regional first-order change equals original six-merit correction composition')
    with np.load(ROOT/paths['anchor_raw'],allow_pickle=False) as f:y1=f['complete_condition_ordinary_committed'].copy();q_bank=f['bank_output_cotangent'].copy();q_direct=f['direct_output_cotangent'].copy()
    with np.load(ROOT/paths['restored_raw'],allow_pickle=False) as f:y2=f['restored_proposed_point'].copy()
    with np.load(ROOT/paths['bank'],allow_pickle=False) as f:bank={k:f[k].copy() for k in f.files}
    bound={r['binding']['path']:r for r in sources};leaves={}
    for package in ('utils','datasets'):
        c.require(package not in sys.modules,'Fresh full native physical module package')
        m=types.ModuleType(package);m.__path__=[];m.__package__=package;m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];c.verify(bound[path],budget);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            c.require(name in leaves and target is None,'Whole bound original physical module');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from assets.individual_activity_intervals_e310_v1 import individual_activity_energies
    from utils.rollout_objectives import _groups,CANONICAL_SPINE_NECK_141_JOINTS
    gestures,_=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    native=[];independent=[]
    for y in (y1,y2):
        budget();c.require(y.shape==(1,60,192) and y.dtype==np.float64 and np.isfinite(y).all(),'Actual original full60 trajectory')
        with torch.no_grad():native.append(float(individual_activity_energies(torch.from_numpy(y),stats)[REGION]))
        aa=(y[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(1,60,47,3)[:,:,gestures['left_fingers']]
        rot=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(1,60,len(gestures['left_fingers']),3,3)
        logs=Rotation.from_matrix((rot[:,:,None].swapaxes(-1,-2)@rot[:,None,:]).reshape(-1,3,3)).as_rotvec();independent.append(float(np.square(logs).sum(-1).mean()))
    prior=next(x for x in r309['region_rows'] if x['key']==REGION)
    c.require(all(math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-9) for x,y in zip(native,independent))
        and math.isclose(native[0],prior['before_energy'],abs_tol=1e-12,rel_tol=1e-9)
        and math.isclose(native[1],prior['after_energy'],abs_tol=1e-12,rel_tol=1e-9),'Both original native energies match independent rotation and previous actual quality report')
    delta_P=native[1]-native[0];parameter=products[0];output=float(np.sum(q_bank*(y2-y1)));output_direct=float(np.sum(q_direct*(y2-y1)))
    c.require(math.isclose(output,output_direct,abs_tol=1e-12,rel_tol=1e-9),'Both original physical output normals agree along actual saved output difference')
    response=output-parameter;physical=delta_P-output
    c.require(math.isclose(math.fsum([parameter,response,physical]),delta_P,abs_tol=1e-12,rel_tol=1e-9),'Exact endpoint and differential decomposition')
    rows=read(paths['interval_rows'])['interval_rows'];row=next(x for x in rows if x['key']==REGION);weight=row['aggregate_merit_weight']
    full_merit_linear=weight*parameter;group_product=products[2+proposal['groups'].index('left_fingers')]
    other_merit_linear=group_product-full_merit_linear
    lower=prior['lower_energy'];upper=prior['upper_energy'];predicted=native[0]+parameter
    classification='FULL_REGION_ALREADY_INCREASES_TO_FIRST_ORDER' if parameter>1e-10 else 'FINITE_SIGN_REVERSAL_FROM_FIRST_ORDER_DESCENT' if parameter < -1e-10 and delta_P>0 else 'FIRST_ORDER_NEAR_ZERO_OR_OTHER_ENDPOINT_CASE'
    old_stop=read(paths['GPU_no_launch_decision']);c.require(old_stop['GPU_execution_authorized'] is False and not (ROOT/'logs/e314_first_basis_batch_20261015/run_consumed_v1.json').exists(),'Direct user CPU-only decision respected')
    for item in bindings:c.require(c.snapshot(item['path'])['binding']==item,'Original failed and successful evidence bytes unchanged')
    for item in protected:c.verify(item,budget)
    budget();report=dict(status='PASS_EXISTING_CORRECTION_FULL_REGION_ATTRIBUTION_ONLY',classification=classification,region=REGION,
        source_binding=c.snapshot(SOURCE)['binding'],CPU_plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],full_parameter_coordinates=coordinates,
        original_correction_squared_norm=norm2,correction_recipe_max_coordinate_difference=formula_max,
        regional_parameter_dot_bank=products[0],regional_parameter_dot_direct=products[1],regional_parameter_dot_composition=math.fsum(x*y for x,y in zip(proposal['raw_merit_coefficients'],cross)),
        per_group_composition=[dict(group=g,regional_merit_gradient_inner_product=x,original_coefficient=y,contribution=x*y) for g,x,y in zip(proposal['groups'],cross,proposal['raw_merit_coefficients'])],
        parameter_branch_contributions={k:math.fsum(v) for k,v in branches.items()},original_six_merit_parameter_products={g:products[i+2] for i,g in enumerate(proposal['groups'])},
        P_before=native[0],P_after=native[1],independent_P_before=independent[0],independent_P_after=independent[1],lower_energy=lower,upper_energy=upper,
        actual_energy_change=delta_P,first_order_parameter_energy_change=parameter,first_order_predicted_energy=predicted,
        first_order_prediction_within_interval=lower<=predicted<=upper,actual_endpoint_within_interval=lower<=native[1]<=upper,
        output_normal_dot_actual_output_change=output,model_finite_response_projected_remainder=response,physical_output_energy_remainder=physical,
        grouped_left_finger_merit_linear_change=group_product,full_region_merit_linear_contribution=full_merit_linear,
        other_six_supports_weighted_merit_linear_contribution=other_merit_linear,
        before_grouped_merit=proposal['actual_merits']['left_fingers'],before_full_region_merit=prior['before_merit'],after_full_region_merit=prior['after_merit'],
        derivative_along_saved_correction_numerically_checked=False,all42_individual_parameter_maps_available=False,
        no_blockwise_parameter_attribution_claim=True,no_strict_nonlinear_remainder_bound=True,
        original_GPU_producer_completed=r308['original_producer_completed'],original_end_to_end_execution_admitted=r308['end_to_end_execution_admitted'],
        new_GPU_calls=0,new_parameter_points=0,new_parameter_VJPs=0,new_solutions=0,new_updates=0,old_quality_STOP=True,
        quality='NOT_EVALUATED',training_admitted=False,independent_review=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],classification=classification,parameter_change=parameter,actual_change=delta_P,group_merit_change=group_product,binding=save('author_review_v1.json',report))))
if __name__=='__main__':main()
