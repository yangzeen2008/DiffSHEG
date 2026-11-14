"""Completed finite-capture readback and the same five CPU physical metrics."""
import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from utils.c010_es_owned_process import require,file_binding,bounded_json
from utils.c010_range_finite_response_v1 import OBS,decide

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def layout():
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text(encoding='utf-8'))
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    arms=[i for i,n in enumerate(names) if n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
    require(len(names)==47 and len(arms)==8,'Canonical eight-arm layout')
    return names,arms


def point_hash(blocks):
    table={}
    for name,a,shape in zip(('V_DC','V_AC'),blocks,((24,65),(24,64))):
        require(a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all(),'Exact FP32 point blocks')
        header=json.dumps(dict(shape=list(a.shape),dtype=a.dtype.str),sort_keys=True).encode('ascii')
        table[name]=hashlib.sha256(header+np.ascontiguousarray(a).tobytes()).hexdigest()
    require(len(blocks)==2,'Exactly two point blocks')
    return hashlib.sha256(json.dumps(table,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()


def values(candidate,target,mean,std):
    from scipy.spatial.transform import Rotation
    from utils.c010_forearm_cross_range_numpy_v1 import paired_training_discrepancy,features
    require(candidate.shape==target.shape==(1,60,192) and mean.shape==std.shape==(141,), 'Same full committed motions and original AA statistics')
    require(all(np.isfinite(a).all() for a in (candidate,target,mean,std)),'Finite physical metric inputs')
    names,ids=layout();canonical=[names[i] for i in ids]
    aa=[(x[0,:,:141].astype(np.float64)*np.maximum(std.astype(np.float64),.01)+mean.astype(np.float64)).reshape(60,47,3) for x in (candidate,target)]
    Rs=[Rotation.from_rotvec(a[:,ids].reshape(-1,3)).as_matrix().reshape(60,8,3,3) for a in aa]
    R=Rs[0];v=Rotation.from_matrix((R[:-1].swapaxes(-1,-2)@R[1:]).reshape(-1,3,3)).as_rotvec().reshape(59,8,3)*15
    J=np.diff(v,n=2,axis=0)*225;mask=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    require(int(mask.sum())==48,'Original interior48 jerk support')
    rms=lambda select:float(np.sqrt(np.mean(np.sum(J[mask][:,select]**2,axis=-1))))
    ff=[]
    for RR in Rs:
        rv=Rotation.from_matrix((RR[:,None].swapaxes(-1,-2)@RR[None,:]).reshape(-1,3,3)).as_rotvec().reshape(60,60,8,3)
        ff.append(features(np.sum(rv*rv,axis=-1),canonical))
    return dict(range=paired_training_discrepancy(*ff)['loss'],jerk_left=rms([i for i,n in enumerate(canonical) if n.startswith('L')]),
        jerk_right=rms([i for i,n in enumerate(canonical) if n.startswith('R')]),jerk_right_hand=rms([canonical.index('RHand')]),
        arm_pose=float(np.sqrt(np.mean(np.sum(Rotation.from_matrix((Rs[1].swapaxes(-1,-2)@Rs[0]).reshape(-1,3,3)).as_rotvec()**2,axis=-1)))))


def run(p,root):
    from utils.c010_arm_zero_update_pipeline import _verify_arrays
    root=Path(root);w=read(root/'worker_result_v1.json');token=read(root/'owner_token_v1.json')
    require(w['failure'] is None and w['protocol_sha256']==token['protocol_sha256'] and w['attempt_nonce']==token['nonce']
        and w['actual_fields']==4800 and w['AD']==w['optimizer_instances']==w['committed_updates']==w['target_archive_payload_reads']==0
        and w['all_original_states_unchanged'] and w['all_point_copies_unchanged'] and w['temporary_finite_parameter_points']==2
        and [r['point'] for r in w['points']]==p['points'],'All three complete immutable captures before any target read')
    b=p['baseline_generation_binding'];require(file_binding(b['path'])==b,'Target-free archived baseline intact')
    with np.load(b['path'],allow_pickle=False) as z:old={k:z[k].copy() for k in ('candidate','reference')}
    names,ids=layout();arm=[3*i+j for i in ids for j in range(3)];protected=[i for i in range(192) if i not in arm]
    captures={};baseline=None;conditions=None;noise=None;proof=[]
    for i,row in enumerate(w['points']):
        point=row['point'];b=row['manifest_binding']
        require(Path(b['path']).resolve()==(root/point/'capture_manifest_v1.json').resolve() and file_binding(b['path'])==b,'Owned bound point manifest')
        m=read(b['path']);a=m['arrays_binding']
        require(m['point']==point and m['identity']==p['identity'] and m['fields']==1600 and m['global_fields']==1600*(i+1)
            and m['counts']==dict(reference=800,candidate=800) and m['parameters_hash']==p['point_parameter_hashes'][point]
            and m['source_parameters_hash']==p['expected_original_parameter_hash'] and m['copy_unchanged'] and m['source_unchanged'] and m['own_history_verified']
            and m['AD']==m['optimizer_instances']==m['committed_updates']==m['target_archive_payload_reads']==0 and m['build_graph'] is False
            and m['temporary_finite_point']==(point!='baseline'),'Exact case identity, counts and parameter-copy provenance')
        require(Path(a['path']).resolve()==(root/point/'capture_arrays_v1.npz').resolve() and file_binding(a['path'])==a,'Owned bound full capture arrays')
        with np.load(a['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        require(_verify_arrays(arrays,np)==m['protection'],'Original saved own-history/commit protection verification')
        require(np.array_equal(arrays['reference_committed'],old['reference']),'Each complete independent reference exact old archive')
        for j in range(4):
            for kind in ('window','prefix'):
                require(np.array_equal(arrays[f'candidate_{kind}_{j}'][...,protected],arrays[f'reference_{kind}_{j}'][...,protected]),'All168 protected window/history coordinates exact')
        if point=='baseline':
            require(np.array_equal(arrays['candidate_committed'],old['candidate']),'Fresh baseline exact saved W544 output')
            baseline=arrays;conditions=m['conditions_sha256'];noise=m['noise_sha256']
        require(m['conditions_sha256']==conditions and m['noise_sha256']==noise and all(np.array_equal(arrays[k],baseline[k]) for k in arrays if k.startswith(('reference_','noise_'))),'Same independent references and raw noise across all points')
        captures[point]=arrays['candidate_committed'];proof.append(dict(point=point,manifest_binding=b,arrays_binding=a,complete_identity_and_protection=True))
    # This is the first target/statistics archive parse in the actual pipeline.
    b=p['target_archive_binding'];require(file_binding(b['path'])==b,'One archived TRAIN target bound to the completed derivative point')
    with np.load(b['path'],allow_pickle=False) as z:target=z['target'].copy();mean=z['mean'].copy();std=z['std'].copy();cached=z['candidate'].copy()
    require(np.array_equal(cached,old['candidate']),'Target archive belongs to the same completed training baseline')
    observed={name:values(a,target,mean,std) for name,a in captures.items()}
    previous=read(p['old_CPU_readback_binding']['path'])
    require(file_binding(p['old_CPU_readback_binding']['path'])==p['old_CPU_readback_binding'],'Original CPU baseline receipt intact')
    parity={k:abs(observed['baseline'][k]-previous['observable_parity'][k]['CPU']) for k in OBS}
    require(all(parity[k]<=1e-12+1e-12*abs(observed['baseline'][k]) for k in OBS),'Same CPU physical baseline definitions')
    preparation=read(p['preparation_binding']['path']);rule=read(p['rule_binding']['path'])
    decision=decide(observed,preparation['predicted_changes'],rule['numeric_gate'])
    import torch
    require(not torch.cuda.is_initialized(),'Scoring is CPU-only, with no sampler or AD')
    payload=dict(schema='c010_range_finite_actual_CPU_v1',status='THREE_FINITE_POINTS_CPU_READBACK_COMPLETE_NOT_DEVELOPMENT_QUALITY',
        point_metrics=observed,local_decision=decision,baseline_CPU_absolute_errors=parity,capture_proof=proof,
        target_archive_payload_reads=1,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        new_model_calls=0,AD=0,optimizer_instances=0,committed_updates=0,temporary_finite_parameter_points=2,
        source_bindings=[file_binding(__file__),b,p['rule_binding'],p['preparation_binding']])
    bounded_json(root/'CPU_readback_v1.json',payload);return decision
