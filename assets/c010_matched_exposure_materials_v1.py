"""Pure row/identity assembly for two restricted training banks, no model."""
import hashlib
import json


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def array_hash(value):
    return hashlib.sha256(digest(dict(shape=list(value.shape), dtype=value.dtype.str)).encode()+value.tobytes()).hexdigest()


def assemble(np, features, labels, indices):
    require(set(features)=={'indices','aud_feat','pretrain_aud_feat','id'}, 'Exact condition package')
    require(set(labels)=={'indices','target','sem','aa_mean','aa_std','face_mean','face_std'}, 'Exact label package')
    require(features['indices'].dtype==labels['indices'].dtype==np.int64
            and features['indices'].shape==labels['indices'].shape==(100,)
            and np.array_equal(features['indices'], labels['indices'])
            and len(set(features['indices'].tolist()))==100, 'Exact cross-package100 unique row identities')
    for name, shape in [('aud_feat',(100,34,128)),('pretrain_aud_feat',(100,34,1024))]:
        require(features[name].shape==shape and features[name].dtype==np.float32 and np.isfinite(features[name]).all(), 'Original FP32 '+name)
    require(features['id'].shape==(100,1) and features['id'].dtype==np.int32, 'Original id schema')
    for name, shape in [('target',(100,34,192)),('sem',(100,34)),('aa_mean',(141,)),('aa_std',(141,)),('face_mean',(51,)),('face_std',(51,))]:
        require(labels[name].shape==shape and labels[name].dtype==np.float32 and np.isfinite(labels[name]).all(), 'Original FP32 '+name)
    require((labels['aa_std']>=np.float32(.01)).all() and (labels['face_std']>0).all(), 'Original effective scales')
    require(indices in ([0,1,2,3],[1000,1001,1002,1003]), 'Exactly one fixed scientific exposure cohort')
    positions=[features['indices'].tolist().index(i) for i in indices]
    require((features['id'][positions]==0).all(), 'Original Wayne id0, no remapping')
    motion=labels['target'][positions].copy()
    require(all(np.array_equal(motion[i,10:34],motion[i+1,:24]) for i in range(3)), 'Exact24-frame target overlap')
    bank=dict(indices=np.asarray(indices,dtype=np.int64),motion=motion,sem=labels['sem'][positions].copy(),
              aud_feat=features['aud_feat'][positions].copy(),pretrain_aud_feat=features['pretrain_aud_feat'][positions].copy(),id=features['id'][positions].copy(),
              **{k:labels[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std')})
    return bank, dict(array_hashes={k:array_hash(v) for k,v in bank.items()},
                      shapes={k:list(v.shape) for k,v in bank.items()},dtypes={k:v.dtype.str for k,v in bank.items()},
                      conditions_sha256=digest({k:array_hash(bank[k]) for k in sorted(('indices','id','aud_feat','pretrain_aud_feat'))}),
                      target_training_rows=4,window_frames=34,unique_union_frames=64,original_scoring_committed_frames=60,
                      per_role_bank_only=True,physical_stats_recomputed=False)
