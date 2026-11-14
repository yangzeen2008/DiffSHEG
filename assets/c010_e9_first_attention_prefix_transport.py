"""Trace real history deltas through the first learned E9 attention kernel."""
import json
import math
import os
import sys
import time

from assets import c010_e9_rhand_history_complement_resume as pending
from assets import c010_e9_history_two_path_token as token


pair,med,joint = token.pair,token.med,token.joint
ROOT = token.ROOT
OUT = ROOT/'logs/c010_fm_e9_first_attention_prefix_transport_LOCAL_20261112_v1'
SOURCE_SHA = '4a1b6c1994ff9e8b818bf0da19662035d286cc8a581afc63738dae9de3725226'
BLOCK = 'temporal_decoder_blocks.0.'
SA = BLOCK+'sa_block.'
D = 512
INPUT_DIM = 947
HEADS = 8
BACKGROUNDS = ((0.,.35),(.9,.65),(2.1,1.0))
SPECS = {**token.SPECS,'PE.pe':(1,1200,D),
         BLOCK+'feat_proj.0.weight':(INPUT_DIM,),BLOCK+'feat_proj.0.bias':(INPUT_DIM,),
         BLOCK+'feat_proj.1.weight':(2*D,INPUT_DIM),BLOCK+'feat_proj.1.bias':(2*D,),
         BLOCK+'feat_proj.3.weight':(D,2*D),BLOCK+'feat_proj.3.bias':(D,),
         SA+'norm.weight':(D,),SA+'norm.bias':(D,),
         **{SA+f'{name}.{field}':shape for name in ('query','key','value')
            for field,shape in (('weight',(D,D)),('bias',(D,)))}}


def run_control(states,weights,phase,scale,torch):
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

    def readout(q,k,v):
        kv = torch.einsum('thd,thl->hdl',k,v)
        return torch.einsum('thd,hdl->thl',q,kv)

    q0,k0,v0,logits0 = projections(states['c00'],mask)
    freeq = q0[20:]
    baseline = readout(freeq,k0,v0)
    direct = torch.einsum('qhd,khd->qkh',freeq,k0)
    pair.require(torch.allclose(torch.einsum('qkh,khl->qhl',direct,v0),baseline,rtol=1e-11,atol=1e-12),'Exact factored vs explicit attention')
    bq,bk,bv,_ = projections(states['c00'],blocked)
    blocked_base = readout(bq[20:],bk,bv)
    energy = lambda x:float(x.square().sum((1,2)).mean())
    rows = {}
    for cell in ('c10','c01','c11'):
        q,k,v,logits = projections(states[cell],mask)
        pair.require(torch.equal(q[20:],freeq) and torch.equal(logits[20:],logits0[20:]) and torch.equal(v[20:],v0[20:]),
                     'Unknown Q, raw K logits and V fixed before temporal normalization')
        key = readout(freeq,k,v0)-baseline
        value = readout(freeq,k0,v)-baseline
        interaction = readout(freeq,k-k0,v-v0)
        total = readout(freeq,k,v)-baseline
        pair.require(torch.allclose(total,key+value+interaction,rtol=1e-10,atol=1e-12),'Exact key/value factorial closure')
        qz,kz,vz,_ = projections(states[cell],blocked)
        blocked_delta = readout(qz[20:],kz,vz)-blocked_base
        pair.require(torch.count_nonzero(blocked_delta).item()==0,'Excluding all known positions removes this transport')
        energy_by_head = total.square().sum(-1).mean(0).tolist()
        rows[cell] = dict(key_energy=energy(key),value_energy=energy(value),interaction_energy=energy(interaction),
                          total_energy=energy(total),key_value_cross=float(2*(key*value).sum((1,2)).mean()),
                          commit_energy=energy(total[:10]),lookahead_energy=energy(total[10:]),energy_by_head=energy_by_head,
                          normalized_free_key_difference_energy=energy(k[20:]-k0[20:]),
                          max_free_token_difference=float(total.abs().max()),blocked_energy=0.)
    return rows


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    pair.require(pair.file_hash(pending.READY)==SOURCE_SHA,'Bound v848 state')
    previous = joint.read(pending.READY)
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md')==previous['current_sha256'],'Current v848 entry')
    v847 = med.bound_json(previous['source_state']); v846 = med.bound_json(v847['source_state']); v845 = med.bound_json(v846['source_state'])
    pair.read_bound(previous['prior_stop'])
    info = pair.admission()
    pair.source_check(info)
    cfg = json.loads(pair.read_bound(info['source_inputs']['original_config']).read_text('utf8'))
    pair.require(cfg['latent_dim']==512 and cfg['split_pos']==141 and cfg['PE']=='pe_sinu' and cfg['model_base']=='transformer_encoder'
                 and cfg['cond_projection']=='mlp_includeX' and cfg['cond_residual'] and not cfg['classifier_free'],
                 'Exact selected conditioned projection branch')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
              hypothesis='Real clean-history variation reaches free tokens through both learned keys and values at the first attention contraction.',
              common_synthetic_backgrounds=BACKGROUNDS,known_frames=20,free_frames=14,heads=HEADS,
              weight_arrays=len(SPECS),project_model_calls=0,label_reads=0,retry=False))
    import numpy as np
    import torch

    torch.set_num_threads(1)
    before = torch.get_rng_state()
    states = token.histories(info,v845,np)
    path = pair.read_bound(info['source_inputs']['parent'])
    state = torch.load(str(path),map_location='cpu',mmap=True,weights_only=False)
    pair.require((state['ep'],state['total_it'])==(9,3010),'Exact E9 parent')
    weights,hashes = {},{}
    for name,shape in SPECS.items():
        value = state['encoder']['encoder_ges.'+name]
        pair.require(tuple(value.shape)==shape and value.dtype==torch.float32 and torch.isfinite(value).all().item(),'Bound E9 tensor shape '+name)
        hashes[name] = pair.array_hash(value)
        weights[name] = value.detach().to(dtype=torch.float64,copy=True)
    del value,state
    rows = {str(i):run_control(states,weights,*background,torch) for i,background in enumerate(BACKGROUNDS)}
    pair.require(not torch.cuda.is_initialized() and torch.equal(before,torch.get_rng_state()) and not any(
        n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU-only operator arithmetic without model or RNG')
    pair.save(OUT/'result.json',dict(status='COMPLETE_E9_FIRST_ATTENTION_PREFIX_TRANSPORT',backgrounds=rows,selected_tensor_sha256=hashes,
              selected_tensor_bytes=sum(math.prod(x)*4 for x in SPECS.values()),project_model_calls=0,training_steps=0,
              label_reads=0,historical_capture_reads=0,seconds=time.monotonic()-started,naturalness='UNKNOWN',coordination='UNKNOWN'))


if __name__=='__main__':
    main()
