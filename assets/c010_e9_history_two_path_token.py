"""Attribute the two direct E9 gesture-token paths on real 04000 histories."""
import json
import math
import os
import sys
import time

from assets import c010_e9_rhand_history_meta_reentry as reentry


pair,med,joint = reentry.pair,reentry.mediation,reentry.joint
ROOT = reentry.ROOT
OUT = ROOT/'logs/c010_fm_e9_history_two_path_token_LOCAL_20261112_v1'
SOURCE_SHA = 'c5dc37eefc39b971fa7615a7ecded1c1dcfd9a91c5f228187b88d9462fcd7e90'
TIMES = (1,.75,.5,.25,0)
SPECS = {'joint_embed.weight':(512,141),'joint_embed.bias':(512,),
         'prefix_context_embed.0.weight':(512,142),'prefix_context_embed.0.bias':(512,),
         'prefix_context_embed.2.weight':(512,512),'prefix_context_embed.2.bias':(512,)}


def histories(info,source,np):
    v844 = med.bound_json(source['source_state']); v843 = med.bound_json(v844['source_state'])
    v842 = med.bound_json(v843['source_state']); v841 = med.bound_json(v842['source_state']); v840 = med.bound_json(v841['source_state'])
    v839 = med.bound_json(v840['source_state']); v838 = med.bound_json(v839['source_state']); v837 = med.bound_json(v838['source_state'])
    v836 = med.bound_json(v837['source_state']); v835 = med.bound_json(v836['source_state']); v834 = med.bound_json(v835['source_state']); v833 = med.bound_json(v834['source_state'])
    base = next(row for row in med.bound_json(v833['new_capture_barrier'])['receipts'] if row['arm']=='baseline')
    arm = next(row for row in med.bound_json(v837['generation'])['receipts'] if row['arm']==med.ARM)
    sha = info['proposed_contract']['conditions']['conditions_sha256']
    baseline = med.capture(joint.support.SOURCE,base,pair.CASE,sha,np)
    candidate = med.capture(med.current_run.factorial.OUT,arm,pair.CASE,sha,np)
    pair.require(np.array_equal(baseline[:,141:],candidate[:,141:]) and base['draws'][1:]==arm['draws'][1:], 'Held expression and suffix draws')
    right,other = (reentry.mixed_history({'baseline':baseline},candidate,arm) for arm in reentry.ARMS)
    claim = med.bound_json(source['claim'])
    pair.require({arm:pair.array_hash(hist) for arm,hist in zip(reentry.ARMS,(right,other))}==claim['history_sha256'],
                 'Exact frozen mixed histories')
    return dict(c00=baseline[10:30,:141],c10=right[:,:141],c01=other[:,:141],c11=candidate[10:30,:141])


def summarize(a,b):
    def energy(x):return float(x.square().sum(-1).mean())
    u,v = energy(a),energy(b)
    cross = float(2*(a*b).sum(-1).mean())
    total = energy(a+b)
    joint.support.require_close(u+v+cross,total,'Exact token path quadratic identity')
    return dict(explicit_energy=u,hard_state_energy=v,cross=cross,total_energy=total,
                cosine=cross/(2*math.sqrt(u*v)) if u>0 and v>0 else None)


def analyze(states,weights,torch):
    F = torch.nn.functional
    def project(x):
        return F.linear(x,weights['joint_embed.weight'],weights['joint_embed.bias'])

    def prefix(x):
        x = torch.cat((x,torch.ones_like(x[:,:1])),dim=-1)
        x = F.silu(F.linear(x,weights['prefix_context_embed.0.weight'],weights['prefix_context_embed.0.bias']))
        return F.linear(x,weights['prefix_context_embed.2.weight'],weights['prefix_context_embed.2.bias'])

    h = {cell:torch.from_numpy(v.copy()).double() for cell,v in states.items()}
    base = h['c00']
    p = {key:prefix(value)-prefix(base) for key,value in h.items()}
    j = {key:F.linear(value-base,weights['joint_embed.weight']) for key,value in h.items()}
    # Common synthetic noise verifies cancellation without reproducing a historical CUDA draw.
    common = torch.linspace(-.5,.5,base.numel(),dtype=torch.float64).reshape_as(base)
    rows = {}
    for cell in ('c10','c01','c11'):
        profile = {}
        for t in TIMES:
            observed = (project((1-t)*h[cell]+t*common)+prefix(h[cell])) - (project((1-t)*base+t*common)+prefix(base))
            predicted = p[cell]+(1-t)*j[cell]
            pair.require(torch.allclose(observed,predicted,rtol=1e-9,atol=1e-11),'Direct two-path finite-difference closure')
            profile[str(t)] = summarize(p[cell],(1-t)*j[cell])
        prefix_norm = math.sqrt(profile['1']['explicit_energy'])
        joint_norm = math.sqrt(profile['0']['hard_state_energy'])
        crossover = 1-prefix_norm/joint_norm if joint_norm else None
        rows[cell] = dict(times=profile,amplitude_crossover_t=crossover if crossover is not None and 0<=crossover<=1 else None,
                          explicit_last_three_share=float(p[cell][-3:].square().sum()/p[cell].square().sum()))
    pair.require(torch.count_nonzero(j['c11']-j['c10']-j['c01']).item()==0
                 or torch.allclose(j['c11'],j['c10']+j['c01'],rtol=1e-9,atol=1e-11),'Joint embed is additive')
    mixed = p['c11']-p['c10']-p['c01']
    overlap = {}
    for t in TIMES:
        summary = summarize(p['c10']+(1-t)*j['c10'],p['c01']+(1-t)*j['c01'])
        overlap[str(t)] = dict(right_energy=summary['explicit_energy'],complement_energy=summary['hard_state_energy'],
                               cross=summary['cross'],cosine=summary['cosine'])
    # Unknown frames have zero clean context, a common zero known bit and no history-clamp path.
    return dict(paths=rows,prefix_factorial_interaction_energy=float(mixed.square().sum(-1).mean()),
                simultaneous_input_path_overlap=overlap,first_direct_state_energy=rows['c10']['times']['1']['hard_state_energy'],
                first_direct_prefix_energy=rows['c10']['times']['1']['explicit_energy'],
                direct_unknown_frame_delta=0,checks=15)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    path = reentry.OUT/'final_state.json'
    pair.require(pair.file_hash(path)==SOURCE_SHA,'Bound partial-run state')
    previous = joint.read(path)
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md')==previous['current_sha256'],'Current v845 entry')
    pair.read_bound(previous['stop'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
              hypothesis='The explicit prefix path alone carries nonzero right-history variation on known tokens at t=1.',
              t_values=TIMES,case=pair.CASE,weights=SPECS,analytical_only=True,weight_arrays=6,full_model_calls=0,
              score_label_reads=0,retry=False))
    import numpy as np
    import torch

    torch.set_num_threads(1)
    before = torch.get_rng_state()
    x = histories(info,previous,np)
    pair.source_check(info)
    config = json.loads(pair.read_bound(info['source_inputs']['original_config']).read_text('utf8'))
    pair.require(config['fm_prefix_condition'] and config['split_pos']==141 and config['latent_dim']==512,'Frozen original prefix architecture')
    ckpt = pair.read_bound(info['source_inputs']['parent'])
    state = torch.load(str(ckpt),map_location='cpu',mmap=True,weights_only=False)
    pair.require((state['ep'],state['total_it'])==(9,3010),'Exact E9 parent')
    weights = {}
    digests = {}
    for name,shape in SPECS.items():
        value = state['encoder']['encoder_ges.'+name]
        pair.require(tuple(value.shape)==shape and value.dtype==torch.float32 and torch.isfinite(value).all().item(),'Exact selected E9 tensor')
        digests[name] = pair.array_hash(value)
        weights[name] = value.detach().to(dtype=torch.float64,copy=True)
    del value,state
    result = analyze(x,weights,torch)
    pair.require(not torch.cuda.is_initialized() and torch.equal(before,torch.get_rng_state()) and not any(
        n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU direct module arithmetic without RNG or model')
    pair.save(OUT/'result.json',dict(status='COMPLETE_E9_TWO_PATH_TOKEN_ATTRIBUTION',result=result,selected_tensor_sha256=digests,
              selected_tensor_bytes=sum(math.prod(s)*4 for s in SPECS.values()),model_calls=0,training_steps=0,label_reads=0,
              history_source_payloads=2,historical_capture_reads=0,seconds=time.monotonic()-started,
              naturalness='UNKNOWN',coordination='UNKNOWN'))


if __name__=='__main__':
    main()
