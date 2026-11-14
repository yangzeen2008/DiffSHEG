"""E144: two frozen models, four fresh diagnostic train sources; zero updates."""
from pathlib import Path
import argparse
import gc
import json
import os
import time
import numpy as np
import torch
import run_v5_hand_field_preservation_remote_v1 as r
from utils.window_stitching import audio_windows_are_consecutive

ROOT = r.ROOT
SOURCE = r.OUT
PRIOR = SOURCE.parent/'hand_history_groups_v1'
OUT = SOURCE.parent/'hand_history_distribution_v1'
MODELS = ('e9','gesture_only')
SEED = 144123
CAP_SECONDS = 480


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(name,value):
    path=OUT/name; temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8'); os.replace(temp,path)


def prepare():
    assert not (OUT/'protocol.json').exists()
    selection=read(OUT/'selection.json')
    assert selection['stage']=='METADATA_ONLY_SELECTION_FROZEN'
    for item in selection['provenance']['protocols_with_train_clips']:
        assert r.digest(ROOT/item['path'])==item['sha256']
    for rel,digest in selection['provenance']['metadata_hashes'].items():
        assert r.digest(ROOT/rel)==digest
    assert read(PRIOR/'verification.json')['status']=='PASS'
    prior=read(PRIOR/'protocol.json'); original=read(SOURCE/'protocol.json')
    assert r.sources()==original['source_hashes'] and r.cache_bindings()==original['cache_bindings']
    for label,path in prior['checkpoint_paths'].items():
        assert r.digest(path)==prior['checkpoint_sha256'][label]
    cfg=read(SOURCE/'config.json')
    assert cfg['fm_prefix_context_noise_std']==.02 and cfg['fm_prefix_unconditional_prob']==.2
    inputs=[OUT/'selection.json',SOURCE/'config.json',SOURCE/'e9_rolling.npy',SOURCE/'evaluation_data.npz',PRIOR/'report.json',PRIOR/'verification.json',PRIOR/'e9__00.npy',PRIOR/'gesture_only__00.npy']
    prior_report=read(PRIOR/'report.json')
    for label in MODELS:
        assert r.digest(PRIOR/(label+'__00.npy'))==prior_report['output_hashes'][label+'__00']
    write('protocol.json',{'experiment':'E-144','status':'FROZEN_BEFORE_NEW_LABELS_OR_MODEL_CALLS',
        'selected_clips':selection['selected_clips'],'selection_sha256':r.digest(OUT/'selection.json'),
        'question':'On fresh diagnostic train sources, how much generated finger-history error is persistent within the 20-frame prefix versus varying over time, how does it compare to iid training noise, and what happens when such history is joined directly to the unchanged GT future?',
        'models':MODELS,'checkpoint_paths':prior['checkpoint_paths'],'checkpoint_sha256':prior['checkpoint_sha256'],'model_sha256':prior['model_sha256'],
        'production_source_hashes':r.sources(),'cache_bindings':r.cache_bindings(),
        'input_hashes':{p.relative_to(ROOT).as_posix():r.digest(p) for p in inputs},
        'probe_sha256':r.digest(Path(__file__)),
        'analysis_helpers':{p.relative_to(ROOT).as_posix():r.digest(p) for p in (ROOT/'assets/analyze_v5_hand_history_groups.py',ROOT/'assets/run_v5_memorization_benchmark.py')},
        'sampling':{'seed_base':SEED,'windows_per_clip':16,'batch_size':4,'first_window':'all-unknown prefix, no GT anchor','later':'own preceding output[10:30], 20 known +10 commit +4 lookahead','solver':'RK4/50 FP32 deterministic TF32 off, no postprocessing'},
        'resources':{'max_seconds':CAP_SECONDS,'external_watchdog_seconds':510,'max_allocated_mib':4096,'min_free_gib':6,'allocator_fraction':.35,'new_rollout_windows':128,'known_replay_windows':10,'optimizer_updates':0},
        'controls':'Before each new rollout, replay the five E143 old/old history offset1 local outputs exactly, seed1235, batch5; model states unchanged before/after; face outputs exact between models.',
        'predeclared_metrics':[
            'SO(3) prefix residual log(R_gt^-1 R_pred): per-window temporal mean and centered residual energies, pooled/by clip/by hand; never call mean-energy share a causal share.',
            'Normalized axis-angle prefix error mean/centered RMS against iid sigma .02 expectations .02/sqrt(20) and .02*sqrt(19/20); report principal-chart excursions and physical SO(3) alongside.',
            'First-window and subsequent committed finger/arm pose, speed, jerk, excursion and face; preserve all clip regressions.',
            'Offline hard-GT-future join: retain generated first20 and set free14 to current GT. Report first-step angle, seam jerk and matched seam error against original rollout and GT. This is target-compatibility diagnosis, not deployment or a trained target.',
            'No independent-window statistics, candidate selection or after-the-fact thresholds; reserved_check clips remain unread.'
        ],
        'decision_boundary':'Large mean and centered gaps would motivate structured-condition candidate design, not a particular noise scale or a training GO. A hard-join seam cost only diagnoses that target; it does not prove every future target incompatible. No training candidate is tested or selected here.',
        'stop':'Any nonfinite, state/cache/source/replay/prefix/face failure, resource cap or timeout stops with partial evidence preserved; no retry or retuning.',
        'limits':'Four characterization sources and one stochastic stream; original FM trained on these sources. Four reserved train sources and all sealed validation outputs unread. No server operation, optimizer, coefficient tuning, checkpoint promotion or default change.'})
    write('status.json',{'stage':'PREPARED','active_model_work':False})
    print('E144_PREPARED',flush=True)


def run():
    protocol=read(OUT/'protocol.json'); started=time.perf_counter()
    with (OUT/'run_started.json').open('x') as f:
        json.dump({'pid':os.getpid(),'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},f)
    def status(stage,**extra):
        row={'stage':stage,'elapsed_seconds':time.perf_counter()-started,'active_model_work':stage not in ('STOPPED','COMPLETE_PENDING_CPU_ANALYSIS'),**extra}
        write('status.json',row); print(json.dumps(row),flush=True)
    def check():
        assert time.perf_counter()-started<CAP_SECONDS,'Time cap'
        assert torch.cuda.max_memory_allocated()/2**20<=4096,'Memory cap'
    try:
        assert torch.__version__=='2.1.0+cu121'
        assert r.digest(Path(__file__))==protocol['probe_sha256']
        assert r.sources()==protocol['production_source_hashes'] and r.cache_bindings()==protocol['cache_bindings']
        for rel,digest in {**protocol['input_hashes'],**protocol['analysis_helpers']}.items():
            assert r.digest(ROOT/rel)==digest,rel
        torch.set_num_threads(4)
        assert torch.cuda.mem_get_info()[0]>=6*2**30
        torch.cuda.set_per_process_memory_fraction(.35)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        cfg=read(SOURCE/'config.json'); opt=r.make_options(cfg,'distribution_probe',cfg['lr']); opt.mode='test'
        train=r.p.BeatDataset(opt,'train',build_cache=False)
        clips=[x for x in protocol['selected_clips'] if x['split']=='characterize']
        reserved=[x for x in protocol['selected_clips'] if x['split']=='reserved_check']
        assert len(clips)==len(reserved)==4
        batches=[torch.utils.data.default_collate([train[x['window_indices'][i]] for x in clips]) for i in range(16)]
        target=np.stack([torch.cat((b['pose_axis_angle'],b['facial']),-1).numpy() for b in batches],axis=1)
        np.testing.assert_array_equal(target[:,1:,:24],target[:,:-1,10:34])
        for wi in range(1,16):
            for ci in range(4):
                assert audio_windows_are_consecutive(batches[wi-1]['audio'][ci],batches[wi]['audio'][ci],pose_stride=10,pose_fps=15,audio_fps=16000)
        for ci,clip in enumerate(clips):
            assert int(batches[0]['id'][ci].reshape(-1)[0])==clip['speaker']
        np.savez_compressed(OUT/'data.npz',target=target,
            audio=np.stack([b['audio'].numpy() for b in batches],axis=1),
            mel=np.stack([b['aud_feat'].numpy() for b in batches],axis=1),
            hubert=np.stack([b['pretrain_aud_feat'].numpy() for b in batches],axis=1),
            speaker=np.stack([b['id'].numpy() for b in batches],axis=1),
            aa_mean=train.mean_pose_axis_angle,aa_std=np.maximum(train.std_pose_axis_angle,.01),
            face_mean=np.load(r.CACHE/'train/facial52/json_mean.npy'),face_std=np.load(r.CACHE/'train/facial52/json_std.npy'))
        del train
        validation=r.p.BeatDataset(opt,'val',build_cache=False)
        control_batch=torch.utils.data.default_collate([validation[s+1] for s in r.STARTS]); del validation
        control_context=np.load(SOURCE/'e9_rolling.npy',allow_pickle=False)[:,0,10:30]
        control_target=torch.cat((control_batch['pose_axis_angle'],control_batch['facial']),-1).numpy()
        with np.load(SOURCE/'evaluation_data.npz',allow_pickle=False) as bank:
            np.testing.assert_array_equal(control_target,bank['target'][:,1])
            np.testing.assert_array_equal(control_batch['audio'].numpy(),bank['audio'][:,1])
        outputs={}; controls=[]
        for model in MODELS:
            check(); path=Path(protocol['checkpoint_paths'][model])
            assert r.digest(path)==protocol['checkpoint_sha256'][model]
            trainer=r.p.construct(opt)
            state=torch.load(str(path),map_location='cpu',mmap=True)
            trainer.encoder.load_state_dict(state['encoder'],strict=True); del state
            expected=protocol['model_sha256'][model]
            assert r.nested_hash(trainer.encoder.state_dict())==expected
            trainer.eval_mode()
            def sample(batch,prefix,seed):
                check(); r.seed(seed)
                count=len(batch['id']); context=torch.zeros(count,34,192,device=opt.device)
                mask=torch.zeros_like(context,dtype=torch.bool)
                if prefix is not None:
                    context[:,:20]=torch.from_numpy(prefix).to(opt.device); mask[:,:20]=True
                condition={'gt':context,'outpainting_mask':mask}
                with torch.no_grad():
                    pred=trainer.diffusion.sample_with_inpaint(trainer.encoder,(count,34,192),
                        model_kwargs={'audio_emb':batch['aud_feat'].to(opt.device),
                            'length':torch.full((count,),34,dtype=torch.long,device=opt.device),
                            'person_id':trainer.one_hot(batch['id'],opt.speaker_dim).to(opt.device),
                            'add_cond':{'pretrain_aud_feat':batch['pretrain_aud_feat'].to(opt.device)},
                            'y':condition,'pe_type':opt.PE},inpaint_dict=condition,progress=False,device=opt.device)
                assert torch.isfinite(pred).all()
                if prefix is not None:
                    assert torch.equal(pred[:,:20],context[:,:20])
                return pred.cpu().numpy()
            replay=sample(control_batch,control_context,1235)
            np.testing.assert_array_equal(replay,np.load(PRIOR/(model+'__00.npy'),allow_pickle=False)[:,0])
            controls.append({'model':model,'windows':5,'max_abs':0})
            status('REPLAY_PASSED',model=model)
            rows=[]; previous=None
            for wi,batch in enumerate(batches):
                observed=sample(batch,None if previous is None else previous[:,10:30],SEED+wi)
                rows.append(observed); previous=observed
                status('ROLLING',model=model,offset=wi)
            outputs[model]=np.stack(rows,axis=1); np.save(OUT/(model+'.npy'),outputs[model])
            assert r.nested_hash(trainer.encoder.state_dict())==expected
            assert all(p.grad is None for p in trainer.encoder.parameters())
            del trainer,previous; gc.collect(); torch.cuda.empty_cache()
        np.testing.assert_array_equal(outputs['e9'][...,141:],outputs['gesture_only'][...,141:])
        assert r.sources()==protocol['production_source_hashes'] and r.cache_bindings()==protocol['cache_bindings']
        check()
        write('report.json',{'status':'COMPLETE_PENDING_CPU_ANALYSIS','data_sha256':r.digest(OUT/'data.npz'),
            'output_hashes':{m:r.digest(OUT/(m+'.npy')) for m in MODELS},'control_replays':controls,
            'sampled_clips':clips,'reserved_clips_read':False,'new_rollout_windows':128,'known_replay_windows':10,
            'optimizer_updates':0,'same_face_all_models':True,'model_state_unchanged':True,
            'elapsed_seconds':time.perf_counter()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'sealed_outputs_read':False,'gpu':torch.cuda.get_device_name()})
        status('COMPLETE_PENDING_CPU_ANALYSIS')
    except Exception as error:
        status('STOPPED',error=repr(error)); raise


if __name__=='__main__':
    os.chdir(ROOT)
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=('prepare','run'))
    action=ap.parse_args().action
    (prepare if action=='prepare' else run)()
