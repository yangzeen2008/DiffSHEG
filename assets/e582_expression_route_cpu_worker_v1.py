"""Real full-size network/real training-record CPU check, with zero optimizer updates."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NS = 'logs/e582_expression_route_CPU_20261021'


def main():
    from assets import run_e580_matched_recipe_pilot_v3 as old
    p = old.p
    plan = p.read(NS+'/CPU_plan_v1.json')
    token = p.read(NS+'/CPU_owner_v1.json')
    p.require(os.getppid() == token['parent_pid'] and os.environ.get('E582_CPU_NONCE') == token['nonce'], 'Owned CPU worker')
    p.require(sys.flags.isolated == sys.flags.no_site == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Isolated CPU-only process')
    for item in plan['source_bindings']+[plan['configuration_binding'],plan['training_bank_binding']]:
        p.check(item)
    environment = p.read(plan['environment_binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(plan['platform_binding']['path'])['actual_metadata'],p.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    # Only this preselected exposed training bank can be deserialized, no checkpoints or scoring bank.
    allowed = str((ROOT/plan['training_bank_binding']['path']).resolve()).casefold()
    def audit(event, args):
        p.require(event not in ('subprocess.Popen','socket.__new__'), 'No network or child processes')
        if event == 'open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.suffix.lower() in ('.pt','.pth','.npy','.bin','.tar'):
                raise RuntimeError('No weights or raw data deserialization')
            if path.suffix.lower() == '.npz':
                p.require(str(path).casefold()==allowed,'Only selected training bank')
    sys.addaudithook(audit)
    import numpy as np
    import torch
    import psutil
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from models.transformer import UniDiffuser
    from assets.e582_expression_input_ablation_v1 import load_experimental_class
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    process = psutil.Process()
    calls = 0
    peak = 0
    def budget():
        nonlocal peak
        peak = max(peak,process.memory_info().rss)
        p.require(time.monotonic_ns()<token['work_deadline_ns'] and not (ROOT/NS/'STOP.json').exists(),'CPU deadline/STOP')
        p.require(peak<4<<30 and calls<=15,'CPU4GiB/15 full-network call limits')
        p.require(not torch.cuda.is_initialized(),'CUDA never initialized')
    budget()
    cfg = dict(p.read(plan['configuration_binding']['path'])['configuration'])
    cfg.update(device=torch.device('cpu'),is_train=False,mode='eval',resume=False,visualize_unify_x0_step=0)
    opt = types.SimpleNamespace(**cfg)
    torch.manual_seed(2468)
    Experimental = load_experimental_class()
    model = Experimental(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
        num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE).cpu().eval()
    p.require(Experimental.__init__ is UniDiffuser.__init__ and Experimental.forward is UniDiffuser.forward,'Original initializer and mode-restoring forward')
    def tensor_hash(items):
        h = hashlib.sha256()
        for name,tensor in items:
            array=tensor.detach().cpu().contiguous().numpy()
            h.update(name.encode());h.update(str(array.dtype).encode());h.update(str(array.shape).encode());h.update(array.tobytes())
            budget()
        return h.hexdigest()
    before=tensor_hash(model.state_dict().items())
    parameter_count=sum(t.numel() for t in model.parameters())
    p.require(parameter_count>100000000,'Full production architecture, not a reduced fixture')
    with np.load(ROOT/plan['training_bank_binding']['path'],allow_pickle=False) as bank:
        motion=torch.from_numpy(bank['motion'][0:1].copy()).float()
        audio=torch.from_numpy(bank['aud_feat'][0:1].copy()).float()
        hubert=torch.from_numpy(bank['pretrain_aud_feat'][0:1].copy()).float()
        person=torch.nn.functional.one_hot(torch.from_numpy(bank['id'][0:1].copy()).long().reshape(-1),num_classes=30).float()
        source_index=int(bank['indices'][0])
    p.require(motion.shape==(1,34,192) and audio.shape==(1,34,128) and hubert.shape==(1,34,1024),'Real full-size training record')
    noise=torch.randn(motion.shape)
    x=.65*motion+.35*noise
    times=torch.tensor([350.])
    mask=torch.zeros_like(motion,dtype=torch.bool);mask[:,:20]=True
    captures=[]
    def observe(module,args):
        # Read-only observer; it does not supply or replace any model computation.
        captures.append(args[2][...,-51:].detach().clone())
    hook=model.encoder_ges.register_forward_pre_hook(observe)
    def run(recipe,route,known,*,reference=False,expression_shift=False,audio_shift=False):
        nonlocal calls
        budget();p.require(calls<15,'Before CPU call cap');calls+=1
        opt.fm_expression_condition=recipe;model.experimental_expression_route=route
        xx=x.clone();gt=motion.clone()
        if expression_shift:
            xx[...,141:]+=.25;gt[...,141:]+=.25
        condition={'gt':gt,'outpainting_mask':mask.clone()} if known else None
        aa=audio+.1 if audio_shift else audio
        hh=hubert+.01 if audio_shift else hubert
        kwargs=dict(timesteps=times,audio_emb=aa,length=torch.tensor([34]),person_id=person,
                    add_cond={'pretrain_aud_feat':hh},pe_type=opt.PE,y=condition)
        prior=(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only)
        with torch.no_grad():
            if reference:
                try:output=UniDiffuser._forward_impl(model,xx,**kwargs)
                finally:(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only)=prior
            else:output=model(xx,**kwargs)
        p.require(prior==(opt.expression_only,opt.expCondition_gesture_only,opt.gesture_only),'Original mode flags restored')
        p.require(torch.isfinite(output).all().item() and output.shape==motion.shape,'Real finite full output')
        p.require(len(captures)==calls,'Exactly one observed real gesture module per full call')
        budget()
        return output.detach().clone(),captures[-1]
    checks=[];saved={}
    for recipe in ('velocity','x0'):
        for known in (False,True):
            original,original_cond=run(recipe,'enabled',known,reference=True)
            enabled,enabled_cond=run(recipe,'enabled',known)
            zero,zero_cond=run(recipe,'zero',known)
            p.require(torch.equal(original,enabled) and torch.equal(original_cond,enabled_cond),'Enabled adapter exactly production')
            p.require(torch.count_nonzero(zero_cond).item()==0,'All51 expression input lanes are zero, including prefix')
            p.require(torch.equal(original[...,141:],zero[...,141:]),'Face output preserved by route ablation')
            p.require(torch.count_nonzero(original_cond).item()>0,'Original condition has real information')
            saved[(recipe,known)]=(original,zero)
            checks.append(dict(recipe=recipe,known_prefix=known,enabled_exact=True,zero_condition_exact=True,
                               face_unchanged_exact=True,gesture_change_max=float((original[...,:141]-zero[...,:141]).abs().max())))
    base,zero=saved[('velocity',True)]
    changed_zero,_=run('velocity','zero',True,expression_shift=True)
    changed_enabled,_=run('velocity','enabled',True,expression_shift=True)
    changed_audio,_=run('velocity','zero',True,audio_shift=True)
    p.require(torch.equal(zero[...,:141],changed_zero[...,:141]),'Expression intervention cannot reach gesture through zero route')
    p.require(not torch.equal(zero[...,141:],changed_zero[...,141:]),'Face branch still responds to expression input')
    p.require(not torch.equal(base[...,:141],changed_enabled[...,:141]),'Enabled real expression route responds')
    p.require(not torch.equal(zero[...,:141],changed_audio[...,:141]),'Gesture still responds to real audio inputs')
    p.require(all(torch.equal(saved[('velocity',k)][1],saved[('x0',k)][1]) for k in (False,True)),'Zero route independent of expression recipe')
    hook.remove()
    after=tensor_hash(model.state_dict().items())
    p.require(before==after and all(t.grad is None for t in model.parameters()),'No changed state or parameter gradients')
    result=dict(status='PASS_REAL_FULL_NETWORK_CPU_EXPRESSION_INPUT_ABLATION',checks=checks,real_network_forwards=calls,
        parameters=parameter_count,full_state_hash_before=before,full_state_hash_after=after,
        real_training_record_index=source_index,known_prefix_frames=20,frame_count=34,all_51_crossmodal_input_lanes_zero=True,
        zero_route_gesture_invariant_to_expression_intervention=True,enabled_route_sensitive_to_expression=True,
        zero_route_gesture_sensitive_to_audio=True,face_branch_still_active=True,zero_route_recipe_independent=True,
        source_plan_binding=p.bind(NS+'/CPU_plan_v1.json'),peak_RSS_bytes=peak,optimizer_updates=0,parameter_backward_calls=0,
        GPU_calls=0,CUDA_initialized=torch.cuda.is_initialized(),quality_evaluated=False,matched_training_ready=False,
        scope='Fresh full production architecture and one exposed training record; deterministic wiring verification only, not a trained-model or generation-quality experiment')
    budget();p.save(ROOT/NS,'CPU_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],forwards=calls,parameters=parameter_count,peak_RSS_GiB=peak/(1<<30))))


if __name__=='__main__':main()
