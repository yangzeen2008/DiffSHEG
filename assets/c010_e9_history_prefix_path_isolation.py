"""Call the original inpaint solver with independently chosen clean pose history."""
import json
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

from assets import c010_e9_history_two_path_token as token


pair = token.pair
ROOT = token.ROOT
OUT = ROOT/'logs/c010_fm_e9_history_prefix_path_isolation_LOCAL_20261112_v1'
SOURCE_SHA = '705d60dab963eb0de5b93efa87861cfbf116274c800a2f155aedc944f7ff2d63'
SHAPE = (1,34,192)
KNOWN = 20
POSE = 141
COMMIT = slice(20,30)


def sample_paths(sampler,model,*,hard_condition,explicit_pose,model_kwargs,device):
    """Override only the model's clean known pose; the solver still owns hard history."""
    import torch

    gt = hard_condition['gt']
    mask = hard_condition['outpainting_mask']
    pair.require(sampler.prefix_condition and gt.shape==mask.shape==SHAPE and mask.dtype==torch.bool,
                 'Original fully known-prefix inpaint layout')
    pair.require(mask.device==gt.device==torch.device(device) and mask[:,:KNOWN].all().item()
                 and not mask[:,KNOWN:].any().item(), 'Known prefix exactly 20 frames')
    pair.require(explicit_pose.shape==(1,KNOWN,POSE) and explicit_pose.dtype==gt.dtype
                 and explicit_pose.device==gt.device and torch.isfinite(explicit_pose).all().item(),
                 'Explicit known pose matches original shape and tensor domain')
    override = gt.clone()
    override[:,:KNOWN,:POSE] = explicit_pose
    explicit = dict(gt=override,outpainting_mask=mask)

    def field(x,**kwargs):
        return model(x,**{**kwargs,'y':explicit})

    return sampler.sample_with_inpaint(field,SHAPE,model_kwargs,hard_condition,False,device)


def scheduled_times(steps,torch):
    grid = torch.linspace(1.,0.,steps+1).tolist()
    return [t for a,b in zip(grid,grid[1:]) for t in (a,a+(b-a)/2,a+(b-a)/2,b)]


def exercise(sampler,torch):
    hard_base = torch.linspace(-.3,.4,SHAPE[1]*SHAPE[2]).reshape(SHAPE)
    hard_changed = hard_base.clone()
    hard_changed[:,15:20,9:21] += .25
    mask = torch.zeros(SHAPE,dtype=torch.bool)
    mask[:,:KNOWN] = True
    initial = torch.linspace(-.6,.4,hard_base.numel()).reshape_as(hard_base)
    known_noise = torch.linspace(.55,-.45,hard_base.numel()).reshape_as(hard_base)
    times = scheduled_times(sampler.sample_steps,torch)
    custom = {'gt':torch.zeros_like(hard_base),'outpainting_mask':torch.zeros_like(mask)}
    model_kwargs = dict(y=custom,unrelated_marker='held')

    def run(hard,explicit,wrapped):
        condition = dict(gt=hard,outpainting_mask=mask)
        expected_clean = hard.clone()
        expected_clean[:,:KNOWN,:POSE] = explicit[:,:KNOWN,:POSE]
        trace, draws = [], []

        def a(*shape,device):
            pair.require(shape==SHAPE and torch.device(device).type=='cpu','Exact initial draw API')
            draws.append('A')
            return initial.clone()

        def b(template):
            pair.require(template is hard,'The fixed-noise template is the hard condition')
            draws.append('B')
            return known_noise.clone()

        def field(x,timesteps,y,unrelated_marker):
            t = times[len(trace)]
            pair.require(torch.equal(timesteps,torch.full((1,),t)*1000.) and unrelated_marker=='held','Original RK4 time and unrelated model arguments')
            pair.require(torch.equal(x[mask],((1-t)*hard+t*known_noise)[mask]),'Exact original stage hard history')
            pair.require(torch.equal(y['gt'],expected_clean) and torch.equal(y['outpainting_mask'],mask),'Exact independent explicit prefix and mask')
            trace.append((x.clone(),y['gt'].clone()))
            # A deterministic fixture drives both paths into the free region without modeling E9.
            return .07*x+.05*y['gt'][:,:KNOWN].mean(1,keepdim=True)+.03*x[:,:KNOWN].mean(1,keepdim=True)

        with patch.object(torch,'randn',a),patch.object(torch,'randn_like',b):
            if wrapped:
                output = sample_paths(sampler,field,hard_condition=condition,explicit_pose=explicit[:,:KNOWN,:POSE],
                                      model_kwargs=model_kwargs,device='cpu')
            else:
                output = sampler.sample_with_inpaint(field,SHAPE,model_kwargs,condition,False,'cpu')
        pair.require(draws==['A','B'] and len(trace)==len(times),'Exact original draw count and RK4 field count')
        pair.require(torch.equal(output[mask],hard[mask]) and model_kwargs['y'] is custom,'Exact hard endpoint and no caller mutation')
        return output,trace

    baseline,native_baseline = run(hard_base,hard_base,False)
    changed,native_changed = run(hard_changed,hard_changed,False)
    c00,tr00 = run(hard_base,hard_base,True)
    c01,tr01 = run(hard_base,hard_changed,True)
    c10,tr10 = run(hard_changed,hard_base,True)
    c11,tr11 = run(hard_changed,hard_changed,True)
    for measured,control,ref_trace,wrapped_trace in ((baseline,c00,native_baseline,tr00),(changed,c11,native_changed,tr11)):
        pair.require(torch.equal(measured,control) and all(torch.equal(a,b) for x,y in zip(ref_trace,wrapped_trace) for a,b in zip(x,y)),
                     'Two native diagonal trajectories match bitwise')
    pair.require(torch.equal(tr00[0][0],tr01[0][0]) and not torch.equal(tr00[0][1],tr01[0][1]),'Explicit-only changes the first stage y')
    pair.require(torch.equal(tr00[0][0],tr10[0][0]) and torch.equal(tr00[0][1],tr10[0][1])
                 and not torch.equal(tr00[1][0][mask],tr10[1][0][mask]),'Hard-only enters after t=1')
    pair.require(all(torch.equal(z[:,COMMIT,POSE:],c00[:,COMMIT,POSE:]) for z in (c01,c10,c11)),
                 'Synthetic expression remains unchanged across paths')
    mse = lambda x:float((x[:,COMMIT,:POSE]-c00[:,COMMIT,:POSE]).square().mean())
    deltas = dict(hard_only=mse(c10),explicit_only=mse(c01),both=mse(c11))
    pair.require(all(v>0 for v in deltas.values()),'Both paths reach synthetic free commit')
    return dict(cells=['native_00','native_11','wrapped_00','wrapped_01','wrapped_10','wrapped_11'],stub_field_calls=6*len(times),
                rk4_steps_each=sampler.sample_steps,trace_stage_matches=2*len(times),stage_hard_and_explicit_checks=6*len(times),
                exact_native_diagonals=2,draws_each=['A','B'],synthetic_pose_commit_mse=deltas,
                first_call_hard_only_difference_zero=True,second_call_hard_only_difference_nonzero=True,
                first_call_explicit_only_y_difference_nonzero=True,commit_frames=[COMMIT.start,COMMIT.stop])


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    path = token.OUT/'final_state.json'
    pair.require(pair.file_hash(path)==SOURCE_SHA,'Bound v846 token attribution')
    prior = token.joint.read(path)
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md')==prior['current_sha256'],'Current v846 entry')
    pair.read_bound(prior['prior_stop'])
    info = pair.admission()
    pair.source_check(info)
    cfg = json.loads(pair.read_bound(info['source_inputs']['original_config']).read_text('utf8'))
    pair.require(cfg['fm_solver']=='rk4' and cfg['fm_sample_steps']==50 and cfg['fm_prefix_condition'] and cfg['split_pos']==POSE
                 and cfg['fm_transition_blend']==cfg['fm_rotation_speed_limit_deg']==cfg['fm_rotation_smoothing_strength']==0,
                 'Original RK4, prefix and no post-repair contract')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
              hypothesis='Replacing model y alone isolates the clean history without changing any hard solver stage.',
              cells=6,rk4_steps=50,fixture_only=True,project_model_calls=0,label_reads=0,retry=False))
    import torch
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves

    route_dataset_leaves()
    from models.flow_matching import FlowMatching

    torch.set_num_threads(1)
    before = torch.get_rng_state()
    sampler = FlowMatching(SimpleNamespace(**dict(cfg,device='cpu',mean_pose_path=None)))
    result = exercise(sampler,torch)
    pair.require(torch.equal(before,torch.get_rng_state()) and not torch.cuda.is_initialized(),'No fixture RNG drift or CUDA')
    pair.save(OUT/'result.json',dict(status='COMPLETE_PREFIX_PATH_INTERFACE_FIXTURE',result=result,project_model_calls=0,
              training_steps=0,label_reads=0,weights_loaded=0,historical_capture_reads=0,seconds=time.monotonic()-started,
              naturalness='UNKNOWN',coordination='UNKNOWN'))


if __name__=='__main__':
    main()
