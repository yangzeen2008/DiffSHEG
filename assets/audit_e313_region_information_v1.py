# -*- coding: utf-8 -*-
"""CPU real-data information reduction and reuse of complete four-point outputs."""
from pathlib import Path
import hashlib,importlib.abc,importlib.machinery,importlib.util,json,math,os,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.individual_region_basis_e313_v1 import define_basis,coefficient_matrices,recover_chunk,KEYS,GROUPS,KNOWN
NS='logs/e313_region_information_20261015';OUT=ROOT/NS
SOURCE='assets/audit_e313_region_information_v1.py'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,allow_nan=False)
    return c.snapshot(NS+'/'+name)['binding']
def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh real-data information audit');start=time.monotonic()
    E310=read('logs/e310_individual_intervals_20261015_r2/review_v1.json')
    E305=read('logs/e305_restoration_physical_20261015/worker_result_v1.json')
    E311=read('logs/e311_single_region_cost_20261015/worker_result_v1.json')
    E312=read('logs/e312_parameter_direction_20261015/author_review_v1.json')
    basis=read('logs/e312_parameter_direction_basis_20261015/pairing_review_v1.json')
    c.require(E310['passed_derivative_checks']==168 and E312['passed_checks']==3 and E305['named_layout']==E311['named_layout'],'Earned prior physical data and full parameter coordinate contract')
    spec=define_basis(E310['interval_rows']);group_maps={m['label']:m for m in E305['gradient_maps']}
    known=E311['gradient_maps'][0];maps=[group_maps[g] for g in GROUPS]+[known]
    paths={'normal_bank':E310['gradient_binding']['path'],'merit_raw':E305['raw_binding']['path'],
        'anchor_raw':E311['raw_binding']['path'],'point_raw':E312['raw_binding']['path'],
        'intervals':'logs/e303_activity_restoration_20261014/native_interval_bank_v1.json',
        'normal_review':'logs/e310_individual_intervals_20261015_r2/review_v1.json',
        'merit_worker':'logs/e305_restoration_physical_20261015/worker_result_v1.json',
        'merit_review':'logs/e305_restoration_physical_20261015/author_review_v1.json',
        'known_worker':'logs/e311_single_region_cost_20261015/worker_result_v1.json',
        'known_review':'logs/e311_single_region_cost_20261015/author_review_v1.json',
        'point_review':'logs/e312_parameter_direction_20261015/author_review_v1.json',
        'direction':basis['direction_binding']['path']}
    P=read('logs/e312_parameter_direction_20261015/protocol_v1.json');paths['bank']=next(x['binding']['path'] for x in P['materials'] if x['role']=='bank')
    physical_sources=[r for r in P['sources'] if r['binding']['path'].split('/')[0] in ('utils','datasets')]
    bindings=[c.snapshot(x)['binding'] for x in list(paths.values())+[SOURCE,'assets/individual_region_basis_e313_v1.py','article/thesis_draft_2026-10-15_single_region_parameter_numerical.md','article/thesis_draft.md']]
    bindings += [r['binding'] for r in physical_sources]+[c.snapshot('assets/individual_activity_intervals_e310_v1.py')['binding']]
    bindings += [m['binding'] for m in maps]
    for b in bindings:c.require(c.snapshot(b['path'])['binding']==b,'Original complete input file binding')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_REAL_OUTPUT_BASIS_AND_SEVEN_PARAMETER_MAP_INFORMATION_AUDIT',bindings=bindings,
        paths=paths,spec=spec,physical_sources=physical_sources,CPU_seconds=180,CPU_RSS_bytes=2<<30,fixed_h=[1e-4,5e-5],derivative_abs=1e-7,derivative_rel=1e-4,
        pivot_rule=spec['pivot_rule'],new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_solutions=0,new_updates=0))
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from scipy.spatial.transform import Rotation
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-start<180 and peak<2<<30,'Bounded CPU only real-data information audit')
    with np.load(ROOT/paths['normal_bank'],allow_pickle=False) as f:q={k:f[k].copy() for k in f.files}
    with np.load(ROOT/paths['merit_raw'],allow_pickle=False) as f:merit_q={g:f[g+'_output_cotangent'].copy() for g in GROUPS}
    with np.load(ROOT/paths['anchor_raw'],allow_pickle=False) as f:anchor=f['complete_condition_ordinary_committed'].copy()
    with np.load(ROOT/paths['point_raw'],allow_pickle=False) as f:point_raw={k:f[k].copy() for k in f.files}
    with np.load(ROOT/paths['bank'],allow_pickle=False) as f:bank={k:f[k].copy() for k in f.files}
    Q=np.stack([q[k].reshape(-1) for k in KEYS]);B,C=coefficient_matrices(spec,np)
    rank_scale=Q/np.linalg.norm(Q,axis=1,keepdims=True);singular=np.linalg.svd(rank_scale,compute_uv=False)
    threshold=np.finfo(np.float64).eps*max(rank_scale.shape)*singular[0];rank=int(np.count_nonzero(singular>threshold))
    c.require(rank==42 and np.max(np.abs(C@B-np.eye(42)))<=1e-12,'All42 actual output normals independent and exact basis inversion')
    values={'merit:'+g:merit_q[g] for g in GROUPS};values.update({'individual:'+k:q[k] for k in [KNOWN]+spec['direct_regions']})
    recovery=[]
    for g,k in spec['pivots'].items():
        recovered=recover_chunk(k,spec,values,np);error=float(np.abs(recovered-q[k]).max());c.require(error<=1e-10,'Actual native output-gradient recovery identity')
        recovery.append(dict(group=g,key=k,pivot_coefficient=spec['weights'][k],coefficient_absolute_sum=math.fsum(map(abs,spec['row_coefficients'][k].values())),max_output_coordinate_error=error,coordinates=q[k].size))
    available=np.stack([values['merit:'+g].reshape(-1) for g in GROUPS]+[q[KNOWN].reshape(-1)])
    avs=np.linalg.svd(available/np.linalg.norm(available,axis=1,keepdims=True),compute_uv=False)
    available_rank=int(np.count_nonzero(avs>np.finfo(np.float64).eps*max(available.shape)*avs[0]))
    c.require(available_rank==7 and 42-available_rank==len(spec['direct_regions']),'Available7 independent output combinations leave35 unknown combinations')
    bound={r['binding']['path']:r for r in physical_sources};leaves={}
    for package in ('utils','datasets'):
        c.require(package not in sys.modules,'Fresh original physical package')
        m=types.ModuleType(package);m.__path__=[];m.__package__=package;m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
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
    import torch
    torch.set_num_threads(1);c.require(not torch.cuda.is_initialized(),'CPU real physics only')
    from utils.rollout_objectives import _groups,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.individual_activity_intervals_e310_v1 import individual_activity_energies
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    points={'anchor':anchor};points.update({name:point_raw[name+'_committed'] for name in ('joint_Adam_h_plus','joint_Adam_h_minus','joint_Adam_half_h_plus','joint_Adam_half_h_minus')})
    bounds=read(paths['intervals'])['intervals'];energies={};merits={};native_parity=[]
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    for point,y in points.items():
        budget();energy={}
        with torch.no_grad():native=individual_activity_energies(torch.from_numpy(y),stats)
        for key in KEYS:
            group,support=key.split('/');s,e=map(int,support.split(':'));part=y[:,s:e]
            if group in gestures:
                aa=(part[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(1,e-s,47,3)[:,:,gestures[group]]
                rr=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(1,e-s,len(gestures[group]),3,3)
                logs=Rotation.from_matrix((rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:]).reshape(-1,3,3)).as_rotvec();value=float(np.square(logs).sum(-1).mean())
            else:
                ff=part[...,141:]*bank['face_std']+bank['face_mean'];ff=ff[:,:,faces[group]];value=float(np.square(ff-ff.mean(axis=1,keepdims=True)).mean())
            energy[key]=value
            error=abs(value-float(native[key]));c.require(math.isclose(value,float(native[key]),abs_tol=1e-12,rel_tol=1e-9),'All210 actual saved-output energies match whole original native physics')
            native_parity.append(dict(point=point,key=key,error=error))
        energies[point]=energy;merits[point]={g:math.fsum(max(0.,energy[k]-bounds[k]['upper_energy'])**2+max(0.,bounds[k]['lower_energy']-energy[k])**2 for k in KEYS if k.startswith(g+'/')) for g in GROUPS}
    for row in E310['interval_rows']:c.require(math.isclose(energies['anchor'][row['key']],row['energy'],abs_tol=1e-12,rel_tol=1e-9),'All42 native anchor energies from independent saved-output conversion')
    # Full native parameter maps, no new VJP or network. Stream names and coordinates.
    files=[(ROOT/paths['direction']).open('rb')]+[(ROOT/m['binding']['path']).open('rb') for m in maps]
    dots=[[] for _ in maps];hashes=[hashlib.sha256() for _ in maps];coordinates=0
    try:
        for item in E305['named_layout']:
            for h in hashes:h.update(item['name'].encode());h.update(str(tuple(item['shape'])).encode())
            for offset in range(0,item['count'],65536):
                budget();n=min(65536,item['count']-offset);values_chunk=[np.fromfile(f,dtype=np.float64,count=n) for f in files];d=values_chunk[0]
                c.require(all(x.size==n and np.isfinite(x).all() for x in values_chunk),'All original8 file chunks complete and finite')
                for i,v in enumerate(values_chunk[1:]):dots[i].append(float(d@v));hashes[i].update(memoryview(v).cast('B'))
                coordinates+=n
        c.require(all(f.read(1)==b'' for f in files),'Every original full parameter file EOF')
    finally:
        for f in files:f.close()
    c.require(coordinates==156042224 and all(h.hexdigest()==m['named_digest'] for h,m in zip(hashes,maps)),'All seven original full native map identities')
    products=[math.fsum(x) for x in dots];c.require(math.isclose(products[-1],basis['bank_parameter_directional_product'],abs_tol=1e-12,rel_tol=1e-10),'Original known direction pairing remains exact')
    numeric={k:{tag:(energies['joint_Adam_'+tag+'_plus'][k]-energies['joint_Adam_'+tag+'_minus'][k])/(2*h) for tag,h in [('h',1e-4),('half_h',5e-5)]} for k in KEYS}
    checks=[]
    for i,label in enumerate(['merit:'+g for g in GROUPS]+['individual:'+KNOWN]):
        numerical={tag:(merits['joint_Adam_'+tag+'_plus'][label.split(':',1)[1]]-merits['joint_Adam_'+tag+'_minus'][label.split(':',1)[1]])/(2*h) for tag,h in [('h',1e-4),('half_h',5e-5)]} if label.startswith('merit:') else numeric[KNOWN]
        exact=products[i];tol=1e-7+1e-4*abs(exact)
        for tag,value in numerical.items():checks.append(dict(label=label,kind=tag+'_vs_parameter',numeric=value,parameter_dot=exact,error=abs(value-exact),tolerance=tol,passed=abs(value-exact)<=tol))
        error=abs(numerical['h']-numerical['half_h']);tol=1e-7+1e-4*max(map(abs,numerical.values()));checks.append(dict(label=label,kind='two_resolution_agreement',error=error,tolerance=tol,passed=error<=tol))
    numeric_binding=save('all42_saved_output_directional_derivatives_v1.json',dict(energies=energies,merits=merits,central_derivatives=numeric,direction_binding=basis['direction_binding'],anchor_hash=basis['anchor_hash'],fixed_h=[1e-4,5e-5],all42_parameter_pairings_available=False))
    # Source-order batches are prospective count/storage caps, not timing estimates.
    pivot_check=spec['pivots']['left_arm'];collection_order=spec['direct_regions']+[pivot_check]
    chunks=[collection_order[i:i+6] for i in range(0,len(collection_order),6)]
    acquisition=dict(status='FROZEN_INFORMATION_COMPLETE_COLLECTION_DESIGN_NOT_GPU_AUTHORIZED',spec=spec,anchor_hash=basis['anchor_hash'],
        known_individual_map=known['binding'],available_merit_maps=[m['binding'] for m in maps[:6]],direct_parameter_VJPs_required=35,
        additional_direct_derived_map_check=pivot_check,total_prospective_new_parameter_VJPs=36,
        batches=[dict(index=i+1,regions=regions,parameter_VJPs=len(regions),field_cap=800*(2+len(regions)),
            map_bytes=len(regions)*1248337792,proposed_whole_case_seconds=1800,each_case_requires_new_authorization=True) for i,regions in enumerate(chunks)],
        all42_output_rank=rank,available_output_combination_rank=available_rank,output_space_rank_NOT_parameter_rank=True,
        new_direct35_bytes=35*1248337792,extra_direct_check_bytes=1248337792,flat41_new_bytes=41*1248337792,
        all42_basis_file_bytes_including_existing7=42*1248337792,six_derived_rows_materialized_by_default=False,
        derived_full_coordinate_digest_and_norm_review_required=True,derived_vs_direct_complete_coordinate_check_required=True,
        all42_existing_point_numerical_checks_required=True,original42_and173_finite_quality_gate_required=True,
        finite_error_bound_available=False,estimated_GPU_seconds=None,GPU_execution_authorized=False,execution_protocol_ready=False,
        full_parameter_recovery_runtime_tested=False,new_parameter_solutions=0,new_updates=0,training_admitted=False)
    acquisition_binding=save('acquisition_design_v1.json',acquisition)
    for b in bindings:c.require(c.snapshot(b['path'])['binding']==b,'All scientific original inputs retained')
    budget();passed=sum(x['passed'] for x in checks)
    report=dict(status='PASS_REAL_OUTPUT_BASIS_AND_EXISTING_SEVEN_PARAMETER_MAP_REUSE_ONLY' if passed==21 else 'EXISTING_MERIT_PARAMETER_NUMERICAL_REUSE_UNRESOLVED',
        CPU_plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],source_binding=c.snapshot(SOURCE)['binding'],
        output_basis_rank=rank,available_output_combination_rank=available_rank,basis_inverse_max_error=float(np.max(np.abs(C@B-np.eye(42)))),
        normalized_output_singular_values=singular.tolist(),rank_threshold=threshold,unscaled_coefficient_condition_number=float(np.linalg.cond(B)),
        recovered_real_output_normals=recovery,full_recovered_output_coordinates=6*11520,
        existing_complete_parameter_maps_reviewed=7,existing_parameter_coordinates=7*coordinates,
        existing_parameter_directional_products={label:product for label,product in zip(['merit:'+g for g in GROUPS]+['individual:'+KNOWN],products)},
        existing_seven_parameter_numerical_checks=checks,passed_existing_checks=passed,total_existing_checks=21,
        new_all42_saved_output_energy_values=42*5,new_all42_saved_output_central_derivatives=42*2,
        independent_native_energy_parity=native_parity,CUDA_initialized=torch.cuda.is_initialized(),
        all42_numerical_binding=numeric_binding,acquisition_design_binding=acquisition_binding,
        new_individual_parameter_maps=0,full_parameter_recovery_executed=False,new_GPU_calls=0,new_VJPs=0,new_parameter_points=0,new_solutions=0,new_updates=0,
        no_gradient_norm_fitted_weight_or_pivot=True,old_quality_STOP=True,quality='NOT_EVALUATED',training_admitted=False,independent_review=False,
        CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],passed=passed,rank=rank,pivots=spec['pivots'],binding=save('author_review_v1.json',report))))
if __name__=='__main__':main()
