"""Read-only original training-window/sem join to existing endpoint exports.

Only16 selected rows are materialized. Import is framework-free; no weights,
inference, gradients or optimizer. Original labels never enter ES feature args.
"""
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import zipfile

from utils.c010_es_bound_inputs import checked_bytes
from utils.c010_es_control_driver import require

STATS=('aa_mean','aa_std','face_mean','face_std')
TAILS={'motion':(34,192),'aud_feat':(34,128),'pretrain_aud_feat':(34,1024),'id':(1,),'sem':(34,)}


def _header(stream):
    import numpy as np
    version=np.lib.format.read_magic(stream)
    require(version in ((1,0),(2,0)),'Simple original NPY required')
    reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
    shape,order,dtype=reader(stream)
    require(not order and not dtype.hasobject,'No Fortran/object original bank arrays')
    return shape,dtype,stream.tell()


def _rows(z,name,shape,dtype,positions=None):
    import numpy as np
    info=z.getinfo(name+'.npy')
    with z.open(info) as stream:
        actual,dt,start=_header(stream)
        require(actual==shape and dt==np.dtype(dtype),'Original bank array schema changed: '+name)
        require(info.file_size==start+math.prod(shape)*dt.itemsize,'Original bank NPY payload length')
        if positions is None:
            raw=stream.read();return np.frombuffer(raw,dtype=dt).reshape(shape).copy()
        size=math.prod(shape[1:])*dt.itemsize;found={}
        for pos in sorted(set(positions)):
            require(type(pos) is int and 0<=pos<shape[0],'Bound original row position')
            stream.seek(start+pos*size);raw=stream.read(size)
            require(len(raw)==size,'Truncated selected original row')
            found[pos]=np.frombuffer(raw,dtype=dt).reshape(shape[1:]).copy()
        return np.stack([found[p] for p in positions])


@dataclass
class JoinedSource:
    row: dict
    motion: object
    semantic: object
    conditions: dict
    statistics: dict
    endpoint_target: object
    receipt: dict

    def original_arguments(self,window,*,device):
        """Explicit original-training role; may access GT/sem before its bridge."""
        import torch
        require(type(window) is int and 0<=window<4,'One of four original windows')
        as_tensor=lambda a:torch.from_numpy(a.copy()).to(device)
        f=self.conditions
        features=dict(audio_emb=as_tensor(f['audio_emb'][window]),person_id=as_tensor(f['person_id'][window]),
            length=as_tensor(f['length'][window]),add_cond={'pretrain_aud_feat':as_tensor(f['pretrain_aud_feat'][window])},
            pe_type='pe_sinu')
        stats={k:as_tensor(v) for k,v in self.statistics.items()}
        return features,as_tensor(self.motion[window:window+1]),as_tensor(self.semantic[window:window+1]),stats


def join_arrays(row,selected,statistics,features,label):
    """New cross-objective equality checks; no reconstruction of missing sem."""
    import numpy as np
    for k,tail in TAILS.items():
        value=selected[k]
        require(value.shape==(4,*tail) and value.dtype==np.dtype('int32' if k=='id' else 'float32')
                and np.isfinite(value).all(),'Selected original shape/dtype/value: '+k)
    require((selected['sem']>=0).all(),'Original semantic weights must be nonnegative')
    require(np.all(selected['id']==row['speaker_bank_value']),'Original speaker mapping mismatch')
    require(set(statistics)==set(STATS),'All original statistics required')
    for key,size in (('aa_mean',141),('aa_std',141),('face_mean',51),('face_std',51)):
        v=statistics[key]
        require(v.shape==(size,) and v.dtype==np.float32 and np.isfinite(v).all()
                and (not key.endswith('std') or (v>0).all()),'Original normalization '+key)
    require(set(features)=={'indices','audio_emb','pretrain_aud_feat','person_id','length'},'Only original condition export fields')
    expected=dict(indices=np.asarray(row['window_indices'],dtype=np.int64),audio_emb=selected['aud_feat'][:,None],
        pretrain_aud_feat=selected['pretrain_aud_feat'][:,None],
        person_id=np.eye(30,dtype=np.float32)[selected['id'][:,0]][:,None],length=np.full((4,1),34,dtype=np.int64))
    for key,value in expected.items():
        require(features[key].dtype==value.dtype and np.array_equal(features[key],value),'Original/exported condition mismatch: '+key)
    identity={k:row[k] for k in ('clip','source_speaker_id','window_indices')};identity['seed']=row['noise_seed']
    require(label['schema']=='c010_arm_zero_update_labels_v1' and label['origin']=='prospective_capture'
            and label['identity']==identity,'Exact own endpoint label identity')
    motion=selected['motion']
    require(all(np.array_equal(motion[i,10:],motion[i+1,:24]) for i in range(3)),'Original consecutive GT window overlap')
    target=np.concatenate([motion[0,:30]]+[m[20:30] for m in motion[1:]])
    require(np.array_equal(target,np.asarray(label['target'],dtype=np.float32)),'Original commits differ from endpoint60 target')
    for key in STATS:
        require(np.array_equal(statistics[key],np.asarray(label['statistics'][key],dtype=np.float32)),
                'Original/exported normalization mismatch: '+key)
    effective={k:v.copy() for k,v in statistics.items()}
    effective['aa_std']=np.maximum(effective['aa_std'],np.float32(.01))
    data=[motion.copy(),selected['sem'].copy(),target.copy()]
    conditions={k:v.copy() for k,v in features.items() if k!='indices'}
    for a in data+list(conditions.values())+list(effective.values()):a.flags.writeable=False
    receipt=dict(clip=row['clip'],window_indices=row['window_indices'],matched_original_windows=4,
        semantic_shape=list(selected['sem'].shape),semantic_min=float(selected['sem'].min()),semantic_max=float(selected['sem'].max()),
        conditions_exact_equal=True,endpoint_commits_exact_equal=True,raw_statistics_exact_equal=True,
        effective_AA_floor=.01,no_semantic_zero_fill=True,model_calls=0,optimizer_updates=0)
    return JoinedSource(dict(row),data[0],data[1],conditions,effective,data[2],receipt)


def load_joined_training(candidate,*,check_budget):
    """Hash-bound opened bank, exact indices; no unselected window tensors."""
    import numpy as np
    from utils.c010_arm_screen_gate import _parse_json
    b=candidate['original_training_bank_binding_copied_without_payload_read']
    raw=checked_bytes(b,cap=128<<20,check_budget=check_budget)
    rows=candidate['training_source_metadata'];wanted=[i for row in rows for i in row['window_indices']]
    require(len(rows)==4 and len(wanted)==len(set(wanted))==16,'Fixed four original sources / sixteen windows')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names={'indices',*TAILS,*STATS}
        require(len(z.namelist())==len(names) and set(z.namelist())=={n+'.npy' for n in names},'Exact original bank members')
        with z.open('indices.npy') as f:shape,dtype,_=_header(f)
        require(len(shape)==1 and 16<=shape[0]<=1024 and dtype==np.int64,'Bound original bank index vector')
        n=shape[0];indices=_rows(z,'indices',(n,),'int64')
        require(len(np.unique(indices))==n,'No duplicate original cache indices')
        mapping={int(value):i for i,value in enumerate(indices)}
        require(all(i in mapping for i in wanted),'Selected original cache index missing')
        positions=[mapping[i] for i in wanted]
        selected={k:_rows(z,k,(n,*tail),'int32' if k=='id' else 'float32',positions) for k,tail in TAILS.items()}
        statistics={k:_rows(z,k,(141 if k.startswith('aa_') else 51,),'float32') for k in STATS}
    del raw
    joined=[]
    for i,row in enumerate(rows):
        check_budget();part={k:v[i*4:i*4+4] for k,v in selected.items()}
        fb=row['generation_binding_copied_from_manifest']
        feature_raw=checked_bytes(fb,cap=1<<20,check_budget=check_budget)
        with np.load(io.BytesIO(feature_raw),allow_pickle=False) as f:features={k:f[k] for k in f.files}
        matches=[b for b in row['label_bindings_copied_from_manifest'] if b['identity']['seed']==row['noise_seed']]
        require(len(matches)==1,'One bound original training endpoint label')
        label=_parse_json(checked_bytes(matches[0],cap=1<<20,check_budget=check_budget))
        joined.append(join_arrays(row,part,statistics,features,label))
        check_budget()
    return tuple(joined),dict(status='ORIGINAL_TRAINING_ENDPOINT_JOIN_PASS_NOT_MODEL_VALIDATION',
        bank_rows=n,materialized_selected_original_rows=16,unselected_motion_sem_HuBERT_tensors_materialized=False,
        selected_cache_indices=wanted,bank_binding=b,source_receipts=[j.receipt for j in joined],
        label_payloads_read=4,generation_payloads_read=4,model_calls=0,optimizer_updates=0,
        ES_generation_was_not_run=True,training_execution_enabled=False)
