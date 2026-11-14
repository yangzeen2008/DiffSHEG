"""Separate first-attention value transport by the last three history frames."""
import json
import math
import os
import sys
import time

from assets import c010_e9_first_attention_prefix_transport as attention

pair, med, joint, token = attention.pair, attention.med, attention.joint, attention.token
ROOT, D, INPUT_DIM, HEADS = attention.ROOT, attention.D, attention.INPUT_DIM, attention.HEADS
BLOCK, SA = attention.BLOCK, attention.SA
OUT = ROOT/'logs/c010_fm_e9_history_value_support_LOCAL_20261112_v1'
SOURCE_SHA = '5afe03b4b02afaf57c11236b7ab2c6ce06c41a4c1ba06c523863c0518b5db197'
ATTENTION_SHA = 'b006a74a2d24e2b9472749c52b30244dcffb972899fdc75e63c8f2b9291e24d8'

def analyze_background(states,weights,phase,scale,torch,reference):
    F = torch.nn.functional
    def linear(x,name):
        return F.linear(x,weights[name+'.weight'],weights[name+'.bias'])

    def layernorm(x,name):
        return F.layer_norm(x,(x.shape[-1],),weights[name+'.weight'],weights[name+'.bias'],1e-5)

    t = torch.arange(34,dtype=torch.float64)[:,None]
    axes = torch.arange(141,dtype=torch.float64)[None,:]
    cond_axes = torch.arange(INPUT_DIM-D,dtype=torch.float64)[None,:]
    common_state = scale*(torch.sin(.23*t+.11*axes+phase)+.3*torch.cos(.17*t-.07*axes))
    common_cond = scale*(torch.cos(.19*t+.13*cond_axes+phase)+.2*torch.sin(.41*t+.05*cond_axes))
    mask = torch.ones((34,1),dtype=torch.float64)
    blocked = mask.clone()
    blocked[:20] = 0
    known = mask-blocked

    def projections(history,valid):
        clean = torch.zeros((34,141),dtype=torch.float64)
        clean[:20] = torch.from_numpy(history.copy()).double()
        prefix = F.silu(linear(torch.cat((clean,known),dim=-1),'prefix_context_embed.0'))
        prefix = linear(prefix,'prefix_context_embed.2')
        h = linear(common_state,'joint_embed')+prefix+weights['PE.pe'][0,:34]
        x = layernorm(torch.cat((h,common_cond),dim=-1),BLOCK+'feat_proj.0')
        x = linear(F.silu(linear(x,BLOCK+'feat_proj.1')),BLOCK+'feat_proj.3')+h
        norm = layernorm(x,SA+'norm')
        q = F.softmax(linear(norm,SA+'query').reshape(34,HEADS,-1),dim=-1)
        logits = (linear(norm,SA+'key')+(1-valid)*-1000000).reshape(34,HEADS,-1)
        k = F.softmax(logits,dim=0)
        v = (linear(norm,SA+'value')*valid).reshape(34,HEADS,-1)
        return q,k,v,logits

    q,k,v,_ = projections(states['c00'],mask)
    free = q[20:]
    coefficient = torch.einsum('qhd,shd->qsh',free,k)
    pair.require(torch.allclose(coefficient.sum(dim=1),torch.ones_like(coefficient[:,0]),atol=1e-12,rtol=1e-10),
                 'Exact normalized temporal attention mass')
    commit_attention = coefficient[:10].mean((0,2))
    energy = lambda x:float(x.square().sum((1,2)).mean())
    rows = {}
    for cell in ('c10','c01','c11'):
        qc,_,vc,_ = projections(states[cell],mask)
        pair.require(torch.equal(qc[20:],free) and torch.equal(vc[20:],v[20:]),'Exact held unknown inputs')
        delta = vc-v
        contributions = coefficient[...,None]*delta[None]
        earlier = contributions[:,:17].sum(dim=1)
        late = contributions[:,17:20].sum(dim=1)
        full = torch.einsum('qsh,shl->qhl',coefficient,delta)
        pair.require(torch.allclose(earlier+late,full,atol=1e-12,rtol=1e-10),'Exact early and late value support closure')
        joint.support.require_close(energy(full),reference[cell]['value_energy'],'Reproduce v849 value-only readout')
        a,b,y = (value[:10] for value in (earlier,late,full))
        u,w = energy(a),energy(b)
        cross = float(2*(a*b).sum((1,2)).mean())
        joint.support.require_close(u+w+cross,energy(y),'Committed token cross-term closure')
        input_energy = float(delta[:20].square().sum())
        rows[cell] = dict(earlier_energy=u,last_three_energy=w,cross=cross,full_commit_energy=energy(y),
             full_free_energy=energy(full),last_three_separate_share=w/(u+w),
             last_three_energy_relative_to_full=w/energy(y),earlier_energy_relative_to_full=u/energy(y),
             last_three_input_value_energy_share=float(delta[17:20].square().sum())/input_energy,
             per_history_frame_commit_energy=[energy(contributions[:10,i]) for i in range(20)],
             per_frame_attention_mass=commit_attention.tolist(),
             last_three_attention_mass=float(commit_attention[17:20].sum()),
             earlier_attention_mass=float(commit_attention[:17].sum()),
             hypothesis_supported=w/(u+w)>=.75)
    return rows


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    source = attention.OUT/'final_state.json'
    pair.require(pair.file_hash(source)==SOURCE_SHA and pair.file_hash(attention.__file__)==ATTENTION_SHA,'Bound v849 and attention implementation')
    previous = joint.read(source)
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md')==previous['current_sha256'],'Live v849 entry')
    pair.read_bound(previous['prior_stop'])
    reference = med.bound_json(previous['result'])
    v848 = med.bound_json(previous['source_state']); v847 = med.bound_json(v848['source_state'])
    v846 = med.bound_json(v847['source_state']); v845 = med.bound_json(v846['source_state'])
    info = pair.admission()
    pair.source_check(info)
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
              hypothesis='The last three known frames account for >=75% of the sum of separate band energies in each of three backgrounds for c10.',
              known_bands=[[0,17],[17,20]],commit=[20,30],fixed_keys_and_free_queries=True,backgrounds=attention.BACKGROUNDS,
              project_model_calls=0,label_reads=0,retry=False))
    import numpy as np
    import torch

    torch.set_num_threads(1)
    initial_rng = torch.get_rng_state()
    states = token.histories(info,v845,np)
    path = pair.read_bound(info['source_inputs']['parent'])
    state = torch.load(str(path),map_location='cpu',mmap=True,weights_only=False)
    pair.require((state['ep'],state['total_it'])==(9,3010),'Exact E9 checkpoint')
    weights = {}
    for name,shape in attention.SPECS.items():
        value = state['encoder']['encoder_ges.'+name]
        pair.require(tuple(value.shape)==shape and value.dtype==torch.float32
                     and pair.array_hash(value)==reference['selected_tensor_sha256'][name],'Same selected tensor SHA')
        weights[name] = value.detach().to(dtype=torch.float64,copy=True)
    del value,state
    result = {str(i):analyze_background(states,weights,*background,torch,reference['backgrounds'][str(i)])
              for i,background in enumerate(attention.BACKGROUNDS)}
    pair.require(not torch.cuda.is_initialized() and torch.equal(initial_rng,torch.get_rng_state()) and not any(
        n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU-only direct attention arithmetic')
    pair.save(OUT/'result.json',dict(status='COMPLETE_HISTORY_VALUE_SUPPORT_SCREEN',backgrounds=result,
              primary_supported=all(row['c10']['hypothesis_supported'] for row in result.values()),
              reproduced_value_energies=9,project_model_calls=0,training_steps=0,label_reads=0,historical_capture_reads=0,
              selected_tensor_bytes=reference['selected_tensor_bytes'],seconds=time.monotonic()-started,
              naturalness='UNKNOWN',coordination='UNKNOWN'))


if __name__=='__main__':
    main()


