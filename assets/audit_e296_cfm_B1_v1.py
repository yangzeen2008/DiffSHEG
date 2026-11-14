"""CPU author review of full CFM map, exact B1 and fresh B1 output gradients."""
from pathlib import Path
import hashlib,importlib.abc,importlib.machinery,importlib.util,json,math,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e296_original_cfm_B1_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live


def main():
    started=time.monotonic();protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json')
    p.require(o['status']=='COMPLETE_REAL_CFM_B1_GRADIENT_ZERO_UPDATE' and not o['errors'],'Complete actual CFM/B1 diagnostic')
    cleanup=o['owned_cleanup'];p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts'],'Physical Job closed')
    exit_fact=not_live(r)
    for s in protocol['sources']+protocol['protected']+protocol['materials']:p.verify({k:s[k] for k in ('binding','identity')})
    p.require(r['state_hash_before']==r['state_hash_after']==protocol['derived_encoder_hash'] and
              r['execution_hash_before']==r['execution_hash_after'],'Full source/modes/options/RNG restore')
    p.require(r['original_CFM_terms']==protocol['historical_CFM_terms'] and
              r['B1_buffer_hash']==protocol['historical_B1_hash'] and
              r['original_CFM_named_digest']==protocol['historical_CFM_digest'],'Original actual CFM/B1 exact legacy reproduction')
    p.require(r['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),4001)
              and r['parameter_VJPs']==3 and r['optimizer_updates']==0,'All original finite calls accounted')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU only')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['raw_B0'],allow_pickle=False) as z:p.require(np.array_equal(raw['ordinary_B0'],z['ordinary']),'Entire archived B0')
    p.require(np.array_equal(raw['ordinary_B1'],raw['checkpoint_B1']),'All native B1 output coordinates exact')
    history=json.loads((ROOT/'logs/e284_original_two_fresh_branch_cold_reference_20261014/worker_cold_result.json').read_bytes())
    with np.load(ROOT/mats['historical_CFM_raw'],allow_pickle=False) as z:
        for row in history['buffer_layout']:
            for side,key in (('B0','buffer_B0_'),('B1','buffer_combined_B1_')):
                p.require(np.array_equal(raw['buffer_'+side+'_'+row['name']],z[key+row['name']]),'All16 B0/B1 buffer arrays exact')
    layout=r['named_layout'];reference=json.loads((ROOT/'logs/e294_real_activity_pullback_20261014_r2/worker_result_v1.json').read_bytes())['named_layout']
    p.require(layout==reference,'Every original552 name/shape/offset preserved')
    norms={};coordinates=0
    for item in r['gradient_maps']:
        b=item['binding'];p.require(p.snapshot(b['path'])['binding']==b and b['bytes']==156042224*8,'Complete raw map content')
        digest=hashlib.sha256();squares=[]
        with (ROOT/b['path']).open('rb') as f:
            for j,row in enumerate(layout):
                a=np.fromfile(f,dtype=np.float64,count=row['count'])
                p.require(a.size==row['count'] and np.isfinite(a).all(),'All complete gradient coordinates finite')
                if not item['connected'][j]:p.require(np.count_nonzero(a)==0,'Explicit unused map coordinates zero')
                digest.update(row['name'].encode());digest.update(str(tuple(row['shape'])).encode());digest.update(memoryview(a).cast('B'))
                squares.append(float(np.sum(a*a)));coordinates+=a.size
            p.require(f.read(1)==b'','Exact complete named map EOF')
        p.require(digest.hexdigest()==item['named_digest'],'Full named map digest from file')
        if item['label']=='original_CFM':p.require(digest.hexdigest()==protocol['historical_CFM_digest'],'Complete CFM gradient bytes match historical digest')
        norms[item['label']]=math.sqrt(math.fsum(squares))
    bound={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh actual conversion leaves')
        m=types.ModuleType(package);m.__package__=package;m.__path__=[]
        m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(bound[path]);m.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Bound actual leaf');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from assets.experimental_centered_motion_objective_e292_v1 import centered_motion_objective
    from utils.rollout_objectives import _physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    x=torch.from_numpy(raw['ordinary_B1']).requires_grad_(True)
    gt=torch.from_numpy(bank['gt_normalized'][0,0:60][None].astype(np.float64))
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    center=centered_motion_objective(x,gt,scope='full',**stats);g=torch.autograd.grad(center['loss'],x)[0].numpy()
    def activity(value):
        rotations,_=_physical(value,**stats);groups,_=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
        a=rotations[:,:,groups['right_fingers']]
        return _rotation_log(a[:,:,None].transpose(-1,-2)@a[:,None,:]).square().sum(-1).mean()
    P=activity(x);G=activity(gt);q=torch.autograd.grad(P,x)[0].numpy()
    errors={key:float(np.max(np.abs(value-raw[key]))) for key,value in
            (('B1_auxiliary_cotangent',g),('B1_energy_cotangent',q))}
    for key,err in errors.items():p.require(err<=1e-10+1e-8*float(np.max(np.abs(raw[key]))),'Full CPU/GPU B1 loss cotangents')
    p.require(math.isclose(float(P),r['B1_objective']['prediction_energy'],rel_tol=1e-10,abs_tol=1e-12)
              and math.isclose(float(G),r['B1_objective']['target_energy'],rel_tol=1e-10,abs_tol=1e-12)
              and math.isclose(float(center['loss']),r['B1_objective']['centered_loss'],rel_tol=1e-10,abs_tol=1e-12),'Fresh live B1 target/loss parity')
    from scipy.spatial.transform import Rotation
    from utils.rollout_objectives import _groups as groups_fn
    ids=groups_fn(CANONICAL_SPINE_NECK_141_JOINTS)[0]['right_fingers']
    mean=bank['aa_mean'].astype(np.float64);std=np.maximum(bank['aa_std'].astype(np.float64),.01)
    def scipy_energy(v):
        rr=Rotation.from_rotvec((v[...,:141]*std+mean).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3)[:,:,ids]
        pair=np.swapaxes(rr[:,:,None],-1,-2)@rr[:,None,:]
        w=Rotation.from_matrix(pair.reshape(-1,3,3)).as_rotvec()
        return float(np.square(w).sum(-1).mean())
    qnorm=float(np.linalg.norm(q));direction=q/qnorm;h=1e-4
    numeric=(scipy_energy(raw['ordinary_B1']+h*direction)-scipy_energy(raw['ordinary_B1']-h*direction))/(2*h)
    p.require(abs(numeric-qnorm)<1e-9+2e-6*qnorm,'Independent SciPy physical energy direction')
    result=dict(status='PASS_REAL_CFM_B1_FULL_MAPS_AND_FRESH_PHYSICAL_COTANGENTS',
        worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],
        source_binding=p.snapshot('assets/audit_e296_cfm_B1_v1.py')['binding'],native_worker_exit=exit_fact,
        all3_full_map_coordinates=coordinates,all3_named_digests_from_files=True,
        original_CFM_historical_gradient_digest_exact=True,all16_buffer_array_parity=True,
        all_B0_archived_and_B1_checkpoint_output_parity=True,CPU_GPU_full_cotangent_max_errors=errors,
        B1_prediction_energy=float(P),B1_target_energy=float(G),B1_centered_loss=float(center['loss']),
        B1_low_activity_constraint_active=bool(P.detach()<G),
        scipy_energy_derivative=dict(analytic=qnorm,numeric=numeric,absolute_error=abs(numeric-qnorm)),
        gradient_norms=norms,auxiliary_coefficient=.125,no_coefficient_fit=True,
        model_state_restored=True,parameter_updates=0,GPU=False,CUDA_initialized=False,
        original_CFM_included=True,Adam_proposal_evaluated=False,training_admitted=False,
        quality='NOT_EVALUATED',independent_reviewer=False,CPU_review_seconds=time.monotonic()-started)
    p.require(not torch.cuda.is_initialized(),'CPU review no CUDA')
    print(json.dumps(dict(status=result['status'],objective=r['B1_objective'],cotangent_errors=errors,
        binding=p.save('author_review_v1.json',result))))


if __name__=='__main__':main()
