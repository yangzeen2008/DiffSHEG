"""CPU complete group maps and fixed old real-parameter perturbation calibration."""
from pathlib import Path
import hashlib,importlib.abc,importlib.machinery,importlib.util,json,math,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e301_multigroup_physical_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live

def main():
    started=time.monotonic();plan=p.load('CPU_review_plan_r2.json')
    p.require(p.snapshot('assets/audit_e301_multigroup_physical_r2.py')['binding']==plan['source_binding'],'Frozen six-group CPU calibration')
    p.require(p.snapshot(plan['original_source_binding']['path'])['binding']==plan['original_source_binding'],'Original CPU source preserved')
    protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json')
    p.require(o['status']==r['status']=='COMPLETE_FIVE_ADDITIONAL_PHYSICAL_VJPS_ZERO_UPDATE' and not o['errors'],'Complete new five group VJPs')
    c=o['owned_cleanup'];p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Native resources closed')
    exit_fact=not_live(r)
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')})
    p.require(r['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),5600) and len(r['records'])==7 and r['parameter_VJPs']==5 and r['optimizer_updates']==r['model_parameter_updates']==0 and not r['optimizer_created'],'Exact actual calls, five VJPs, zero updates')
    restored=[x for x in r['phase_receipts'] if 'source_restored' in x];energies=[x for x in r['phase_receipts'] if 'prediction_energy' in x]
    p.require(len(restored)==1 and restored[0]['source_restored'] and restored[0]['source_state_before']==restored[0]['source_state_after']==protocol['derived_encoder_hash'] and restored[0]['execution_before']==restored[0]['execution_after'],'Whole source/execution state restored')
    p.require([x['group'] for x in energies]==protocol['VJP_order'] and all(x['internal_prefix_grad_flags']==[False,True,True,True] and x['complete_output_parity'] for x in energies),'Every generated-prefix physical path')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch;import psutil
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU only');peak=0;proc=psutil.Process()
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);p.require(time.monotonic()-started<240 and peak<2<<30,'Bounded CPU all-coordinate review')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    p.require(p.snapshot(r['raw_binding']['path'])['binding']==r['raw_binding'],'All new forward/q arrays bound')
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['raw_reference'],allow_pickle=False) as z:archived={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    suffixes=['committed']+[kind+'_'+str(i) for i in range(4) for kind in ('window','prefix','mask')]
    expected={prefix+'_'+s for prefix in ('original_ordinary','complete_condition_ordinary','complete_condition_checkpoint') for s in suffixes}|{g+'_output_cotangent' for g in protocol['VJP_order']}
    p.require(set(raw)==expected and len(raw)==44,'Every full forward and five actual cotangents')
    for s in suffixes:
        original=archived['original_ordinary_'+s]
        for prefix in ('original_ordinary','complete_condition_ordinary','complete_condition_checkpoint'):
            v=raw[prefix+'_'+s];dtype=np.bool_ if s.startswith('mask') else np.float32 if s=='prefix_0' else np.float64
            p.require(v.shape==((1,60,192) if s=='committed' else (1,34,192)) and v.dtype==dtype and np.isfinite(v).all() and np.array_equal(v,original),'All original complete windows/prefix/masks exact')
            if s in ('prefix_0','mask_0'):p.require(np.count_nonzero(v)==0,'Actual empty cold initial prefix')
    # Import frozen actual physical conversion source leaves, never a model.
    bound={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh actual conversion leaves');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(bound[path]);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Bound source physical conversion');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import _physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    groups,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);names=protocol['anatomical_groups'];x=torch.from_numpy(raw['complete_condition_ordinary_committed']).requires_grad_(True)
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std']);qchecks={};baseline={}
    for group in names:
        rotations,face=_physical(x,**stats)
        if group in groups:
            part=rotations[:,:,groups[group]];P=_rotation_log(part[:,:,None].transpose(-1,-2)@part[:,None,:]).square().sum(-1).mean()
        else:part=face[:,:,faces[group]];P=(part-part.mean(dim=1,keepdim=True)).square().mean()
        q=torch.autograd.grad(P,x)[0].numpy();v=archived['complete_condition_output_cotangent'] if group=='right_fingers' else raw[group+'_output_cotangent'];err=float(np.max(np.abs(q-v)))
        p.require(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all() and err<=1e-10+1e-8*float(np.max(np.abs(v))),'All CPU/GPU physical output derivatives')
        baseline[group]=float(P);qchecks[group]=dict(max_error=err,CPU_q_norm=float(np.linalg.norm(q)))
        if group!='right_fingers':p.require(math.isclose(float(P),next(z['prediction_energy'] for z in energies if z['group']==group),abs_tol=1e-12,rel_tol=1e-10),'New physical energy match')
    # Independent SciPy/NumPy energy on all archived real parameter perturbations.
    from scipy.spatial.transform import Rotation
    native=json.loads((ROOT/mats['numeric_metrics']).read_bytes())['metrics']
    with np.load(ROOT/mats['numeric_outputs'],allow_pickle=False) as z:points={k:z[k].copy() for k in z.files}
    p.require(len(points)==13 and np.array_equal(points['baseline_B1'],x.detach().numpy()),'Same actual real perturbation baseline')
    numerical={};energy_parity=[]
    for point,value in points.items():
        p.require(value.shape==(1,60,192) and value.dtype==np.float64 and np.isfinite(value).all(),'Actual finite point arrays')
        rotations=Rotation.from_rotvec((value[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3)
        face=value[...,141:]*bank['face_std']+bank['face_mean'];item={}
        for group in names:
            if group in groups:
                rr=rotations[:,:,groups[group]];w=Rotation.from_matrix((rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:]).reshape(-1,3,3)).as_rotvec();e=float(np.square(w).sum(-1).mean());kind='gesture_pairwise_rms_radians'
            else:
                part=face[:,:,faces[group]];e=float(np.square(part-part.mean(axis=1,keepdims=True)).mean());kind='face_temporal_std_coefficients'
            old=native[point]['full_unit_amplitude']['prediction'][kind][group]**2
            p.require(math.isclose(e,old,abs_tol=1e-12,rel_tol=1e-9),'Independent group physical energy matches native')
            item[group]=e;energy_parity.append(dict(point=point,group=group,native=old,independent=e,error=abs(e-old)))
        numerical[point]=item
    for group in names:p.require(math.isclose(numerical['baseline_B1'][group],baseline[group],abs_tol=1e-12,rel_tol=1e-9),'Independent baseline physical energy')
    basis=json.loads((ROOT/mats['basis']).read_bytes());direction_names=[d['name'] for d in basis['directions']];directions=[]
    for d in basis['directions']:
        p.require(p.snapshot(d['binding']['path'])['binding']==d['binding'],'Every complete frozen unit direction byte');directions.append(ROOT/d['binding']['path'])
    oldworker=json.loads((ROOT/'logs/e300_physical_reference_20261014/worker_result_v1.json').read_bytes());layout=r['named_layout'];p.require(layout==oldworker['named_layout'] and len(layout)==552 and sum(z['count'] for z in layout)==156042224,'Every original parameter coordinate')
    right=dict(next(z for z in oldworker['gradient_maps'] if z['label']=='complete_condition'));right['label']='right_fingers'
    maps=list(r['gradient_maps'])+[right];p.require(set(z['label'] for z in maps)==set(names),'Six complete maps including frozen right-fingers reuse')
    mapreviews=[];rows=[];coords=0
    for item in maps:
        budget();b=item['binding'];p.require(p.snapshot(b['path'])['binding']==b and b['bytes']==156042224*8,'Full gradient map content')
        digest=hashlib.sha256();squares={};dots=[[] for d in directions]
        with (ROOT/b['path']).open('rb') as f, directions[0].open('rb') as d0, directions[1].open('rb') as d1, directions[2].open('rb') as d2:
            for j,row in enumerate(layout):
                budget();v=np.fromfile(f,dtype=np.float64,count=row['count']);p.require(v.size==row['count'] and np.isfinite(v).all(),'Every full physical parameter coordinate finite')
                if not item['connected'][j]:p.require(np.count_nonzero(v)==0,'All unconnected coordinates explicitly zero')
                digest.update(row['name'].encode());digest.update(str(tuple(row['shape'])).encode());digest.update(memoryview(v).cast('B'));squares.setdefault(row['name'].split('.')[0],[]).append(float(np.sum(v*v)));coords+=v.size
                for k,fd in enumerate((d0,d1,d2)):
                    direction=np.fromfile(fd,dtype=np.float64,count=row['count']);p.require(direction.size==row['count'] and np.isfinite(direction).all(),'Every streamed direction coordinate');dots[k].append(float(np.sum(v*direction)))
            p.require(f.read(1)==b'' and all(fd.read(1)==b'' for fd in (d0,d1,d2)),'Exact named map and all direction EOF')
        ss={k:math.fsum(v) for k,v in squares.items()};products=[math.fsum(v) for v in dots]
        p.require(digest.hexdigest()==item['named_digest'] and all(math.isclose(v,item['branch_squared_norm'][k],abs_tol=1e-12,rel_tol=1e-10) for k,v in ss.items()),'Complete named digest and branch norms')
        mapreviews.append(dict(group=item['label'],binding=b,named_digest=item['named_digest'],squared_norm=math.fsum(ss.values()),branch_squared_norm=ss,direction_order=direction_names,directional_products=products,reused=item['label']=='right_fingers'))
        for j,direction in enumerate(direction_names):
            for tag,h in [('h',1e-4),('half_h',5e-5)]:
                e=(numerical[f'{direction}_{tag}_plus'][item['label']]-numerical[f'{direction}_{tag}_minus'][item['label']])/(2*h);pred=products[j];tol=protocol['energy_derivative_abs']+protocol['energy_derivative_rel']*abs(pred)
                rows.append(dict(group=item['label'],direction=direction,resolution=tag,physical_parameter_dot=pred,numerical=e,error=abs(pred-e),tolerance=tol,pass_check=bool(abs(pred-e)<=tol)))
    p.require(coords==936253344 and len(rows)==36,'Every coordinate of all six complete group maps and36 fixed checks')
    passed={g:sum(z['pass_check'] for z in rows if z['group']==g) for g in names};allpass=all(v==6 for v in passed.values())
    budget();p.require(not torch.cuda.is_initialized(),'No CPU CUDA initialization')
    report=dict(status='PASS_SIX_FULL_GROUP_PHYSICAL_DERIVATIVE_CONTRACT' if allpass else 'MULTIGROUP_PHYSICAL_DERIVATIVE_CONTRACT_UNRESOLVED',source_binding=plan['source_binding'],worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],native_worker_exit=exit_fact,full_forward_array_count=44,all_archived_original_and_checkpoint_full_forward_parity=True,all_source_states_restored=True,CPU_GPU_cotangents=qchecks,independent_energy_parity=energy_parity,baseline_group_energies=baseline,full_map_coordinates_reviewed=coords,full_maps=mapreviews,physical_directional_derivative_checks=rows,passed_group_checks=passed,checks_per_group=6,new_parameter_VJPs=5,reused_parameter_maps=1,new_actual_model_calls=5600,new_parameter_perturbations=0,optimizer_updates=0,committed_model_updates=0,cumulative_prior_actual_updates=6,original_CPU_failure_preserved=True,bounded_streaming_CPU_repair=True,block_gradients_collected=False,candidate_created=False,default_source_changed=False,training_admitted=False,quality='NOT_EVALUATED',independent_researcher=False,CPU_seconds=time.monotonic()-started,peak_CPU_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],passed=passed,failed=[z for z in rows if not z['pass_check']],binding=p.save('author_review_r2.json',report))))

if __name__=='__main__':main()
