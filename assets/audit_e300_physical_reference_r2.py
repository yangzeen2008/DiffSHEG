"""CPU full-file parity, physical cotangent and parameter derivative review.

Derivative gates are the pre-run E300 protocol gates. No candidate is made.
"""
from pathlib import Path
import hashlib,importlib.abc,importlib.machinery,importlib.util,json,math,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e300_physical_reference_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live

def main():
    started=time.monotonic();plan=p.load('CPU_review_plan_r2.json')
    p.require(p.snapshot('assets/audit_e300_physical_reference_r2.py')['binding']==plan['source_binding'],'Frozen CPU full-file review')
    p.require(p.snapshot(plan['original_source_binding']['path'])['binding']==plan['original_source_binding'],'Original failed CPU review preserved')
    protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json')
    p.require(o['status']==r['status']=='COMPLETE_REAL_REFERENCE_PARITY_AND_PHYSICAL_VJPS_ZERO_UPDATE' and not o['errors'],'Complete actual reference experiment')
    c=o['owned_cleanup'];p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Physical owned resources closed')
    exit_fact=not_live(r)
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify({k:row[k] for k in ('binding','identity')})
    p.require(r['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),5600) and len(r['records'])==7 and r['parameter_VJPs']==2 and r['optimizer_updates']==r['model_parameter_updates']==0 and not r['optimizer_created'],'Exact actual calls and zero updates')
    restored=[x for x in r['phase_receipts'] if 'source_restored' in x]
    p.require([x['model'] for x in restored]==protocol['model_phase_order'] and all(x['source_restored'] and x['source_state_before']==x['source_state_after']==protocol['derived_encoder_hash'] and x['execution_before']==x['execution_after'] for x in restored),'All three sources, execution states restored')
    energy_receipts=[x for x in r['phase_receipts'] if 'prediction_energy' in x]
    p.require([x['model'] for x in energy_receipts]==protocol['VJP_order'] and all(x['internal_prefix_grad_flags']==[False,True,True,True] for x in energy_receipts),'Actual generated histories live')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU full-file review')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    p.require(p.snapshot(r['raw_binding']['path'])['binding']==r['raw_binding'],'All raw forward/cotangent bytes')
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['raw_B1'],allow_pickle=False) as z:archived=z['ordinary_B1'].copy();oldq=z['B1_energy_cotangent'].copy()
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    suffixes=['committed']+[kind+'_'+str(i) for i in range(4) for kind in ('window','prefix','mask')]
    expected={label+'_ordinary_'+s for label in protocol['model_phase_order'] for s in suffixes}|{label+'_checkpoint_'+s for label in protocol['VJP_order'] for s in suffixes}|{label+'_output_cotangent' for label in protocol['VJP_order']}
    p.require(set(raw)==expected and len(raw)==67,'All67 complete output, prefix, mask and cotangent arrays')
    parity=[]
    for label in protocol['model_phase_order']:
        for s in suffixes:
            v=raw[label+'_ordinary_'+s];base=raw['original_ordinary_'+s]
            p.require(v.shape==((1,60,192) if s=='committed' else (1,34,192)) and v.dtype==(np.bool_ if s.startswith('mask') else (np.float32 if s=='prefix_0' else np.float64)) and np.isfinite(v).all() and np.array_equal(v,base),'Every original/reference full forward value')
            
            if s in ('prefix_0','mask_0'):p.require(np.count_nonzero(v)==0,'Actual first empty cold prefix and mask zero')
            parity.append(dict(model=label,kind='ordinary',array=s,exact=True))
            if label!='original':
                p.require(np.array_equal(v,raw[label+'_checkpoint_'+s]),'Every checkpoint/reference complete forward value')
                parity.append(dict(model=label,kind='checkpoint',array=s,exact=True))
    p.require(np.array_equal(archived,raw['original_ordinary_committed']),'Every archived E296 committed value')
    # Load only frozen actual conversion sources, no model and no CUDA.
    bound={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh conversion source leaves')
        m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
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
            p.require(name in leaves and target is None,'Bound actual conversion source');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import _physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    x=torch.from_numpy(archived).requires_grad_(True);stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    rotations,_=_physical(x,**stats);ids=_groups(CANONICAL_SPINE_NECK_141_JOINTS)[0]['right_fingers'];part=rotations[:,:,ids]
    energy=_rotation_log(part[:,:,None].transpose(-1,-2)@part[:,None,:]).square().sum(-1).mean();q=torch.autograd.grad(energy,x)[0].numpy()
    qchecks={}
    for label in protocol['VJP_order']:
        v=raw[label+'_output_cotangent'];err=float(np.max(np.abs(q-v)));archiveerr=float(np.max(np.abs(v-oldq)))
        p.require(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all() and err<=1e-10+1e-8*float(np.max(np.abs(v))) and archiveerr==0,'CPU physical cotangent and exact archived GPU cotangent')
        qchecks[label]=dict(CPU_GPU_max_error=err,archived_GPU_max_error=archiveerr)
    from scipy.spatial.transform import Rotation
    rr=Rotation.from_rotvec((archived[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3)[:,:,ids]
    w=Rotation.from_matrix((rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:]).reshape(-1,3,3)).as_rotvec();independent=float(np.square(w).sum(-1).mean())
    p.require(abs(independent-float(energy))<=1e-12 and all(math.isclose(x['prediction_energy'],float(energy),abs_tol=1e-12,rel_tol=1e-10) for x in energy_receipts),'Physical energy independently equal')
    basis=json.loads((ROOT/plan['basis_binding']['path']).read_bytes());old=json.loads((ROOT/plan['derivative_binding']['path']).read_bytes())
    p.require(p.snapshot(plan['basis_binding']['path'])['binding']==plan['basis_binding'] and p.snapshot(plan['derivative_binding']['path'])['binding']==plan['derivative_binding'],'Frozen old numerical derivative/basis')
    names=[d['name'] for d in basis['directions']];directions=[]
    for d in basis['directions']:
        p.require(p.snapshot(d['binding']['path'])['binding']==d['binding'],'Every frozen full numerical direction byte');directions.append(np.memmap(ROOT/d['binding']['path'],dtype=np.float64,mode='r'))
    layout=r['named_layout'];reference=json.loads((ROOT/'logs/e296_original_cfm_B1_20261014/worker_result_v1.json').read_bytes())['named_layout']
    p.require(layout==reference and len(layout)==552 and sum(x['count'] for x in layout)==156042224,'Every original named parameter coordinate')
    mapreviews=[];derivative_rows=[];coordinates=0
    for item in r['gradient_maps']:
        b=item['binding'];p.require(p.snapshot(b['path'])['binding']==b and b['bytes']==156042224*8,'Complete physical map bytes')
        digest=hashlib.sha256();branches={};dots=[[] for d in directions];nonzeros={}
        with (ROOT/b['path']).open('rb') as f:
            for j,row in enumerate(layout):
                a=np.fromfile(f,dtype=np.float64,count=row['count']);p.require(a.size==row['count'] and np.isfinite(a).all(),'All physical map coordinates finite')
                if not item['connected'][j]:p.require(np.count_nonzero(a)==0,'Unused physical map explicitly zero')
                digest.update(row['name'].encode());digest.update(str(tuple(row['shape'])).encode());digest.update(memoryview(a).cast('B'))
                branch=row['name'].split('.')[0];branches.setdefault(branch,[]).append(float(np.sum(a*a)));nonzeros[branch]=nonzeros.get(branch,0)+int(np.count_nonzero(a))
                start=row['offset'];end=start+row['count']
                for k,d in enumerate(directions):dots[k].append(float(np.sum(a*d[start:end])))
                coordinates+=a.size
            p.require(f.read(1)==b'','Full physical map EOF')
        p.require(digest.hexdigest()==item['named_digest'] and sum(item['connected'])==item['connected_parameter_count'],'Full named digest/connectivity')
        squares={k:math.fsum(v) for k,v in branches.items()}
        p.require(set(squares)==set(item['branch_squared_norm']) and all(math.isclose(v,item['branch_squared_norm'][k],abs_tol=1e-12,rel_tol=1e-10) for k,v in squares.items()),'Complete per-branch norms')
        products=[math.fsum(v) for v in dots]
        mapreviews.append(dict(model=item['label'],binding=b,named_digest=digest.hexdigest(),branch_squared_norm=squares,branch_nonzero_coordinates=nonzeros,full_parameter_norm=math.sqrt(math.fsum(squares.values())),direction_order=names,directional_products=products))
        for oldrow in old['exact_activity_parameter_gradient_checks']:
            predicted=products[names.index(oldrow['direction'])];numeric=oldrow['numerical'];tol=protocol['energy_derivative_abs']+protocol['energy_derivative_rel']*abs(predicted)
            derivative_rows.append(dict(model=item['label'],direction=oldrow['direction'],resolution=oldrow['resolution'],physical_parameter_dot=predicted,original_stop_gradient_dot=oldrow['actual_parameter_dot'],numerical=numeric,error=abs(predicted-numeric),tolerance=tol,pass_check=bool(abs(predicted-numeric)<=tol)))
    passed={label:sum(x['pass_check'] for x in derivative_rows if x['model']==label) for label in protocol['VJP_order']}
    p.require(len(mapreviews)==2 and len(derivative_rows)==12 and coordinates==312084448,'Both full maps and all12 fixed numerical checks')
    status='PASS_COMPLETE_FORWARD_PHYSICAL_DERIVATIVE_CONTRACT' if passed['complete_condition']==6 else 'PHYSICAL_DERIVATIVE_CONTRACT_UNRESOLVED'
    report=dict(status=status,source_binding=plan['source_binding'],plan_binding=p.snapshot(p.NS+'/CPU_review_plan_r2.json')['binding'],worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],native_worker_exit=exit_fact,forward_array_count=67,exact_forward_comparisons=parity,all_full_forward_parity=True,all_source_states_restored=True,CPU_GPU_cotangents=qchecks,prediction_energy=float(energy),independent_scipy_energy=independent,full_map_coordinates_reviewed=coordinates,full_maps=mapreviews,physical_directional_derivative_checks=derivative_rows,passed_directional_checks=passed,checks_per_reference=6,default_model_source_changed=False,parameter_VJPs=2,actual_model_calls=5600,optimizer_updates=0,committed_model_updates=0,cumulative_prior_actual_updates=6,candidate_created=False,quality='NOT_EVALUATED',training_admitted=False,independent_researcher=False,CPU_review_seconds=time.monotonic()-started)
    p.require(not torch.cuda.is_initialized(),'No CPU review CUDA initialization')
    print(json.dumps(dict(status=status,passed=passed,rows=derivative_rows,binding=p.save('author_review_r2.json',report))))

if __name__=='__main__':main()
