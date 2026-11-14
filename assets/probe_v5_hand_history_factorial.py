"""E142: bounded fixed-history 2x2 model/history probe, zero optimizer updates."""
from pathlib import Path
import argparse
import json
import gc
import os
import time
import numpy as np
import torch
import run_v5_hand_field_preservation_remote_v1 as r

ROOT=r.ROOT
SOURCE=r.OUT
OUT=SOURCE.parent/'hand_history_factorial_v1'
OFFSETS=(1,5,10,15,19)
LABELS=('e9','gesture_only')
CAP_SECONDS=300


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def write(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2),encoding='utf-8')


def prepare():
    assert read(SOURCE/'verification.json')['status']=='PASS'
    protocol=read(SOURCE/'protocol.json');report=read(SOURCE/'report.json')
    assert r.sources()==protocol['source_hashes']
    assert r.cache_bindings()==protocol['cache_bindings']
    checkpoints={'e9':str(r.PARENT),'gesture_only':report['endpoints']['gesture_only']['path']}
    expected={'e9':r.PARENT_SHA,'gesture_only':report['endpoints']['gesture_only']['sha256']}
    for key,path in checkpoints.items():assert r.digest(path)==expected[key]
    inputs={str((SOURCE/name).relative_to(ROOT)):r.digest(SOURCE/name) for name in
        ('evaluation_data.npz','report.json','protocol.json','summary.json','e9_rolling.npy','gesture_only_rolling.npy')}
    assert inputs[str((SOURCE/'evaluation_data.npz').relative_to(ROOT))]==report['evaluation_data_sha256']
    OUT.mkdir(exist_ok=False)
    write('protocol.json',{'experiment':'E-142','status':'FROZEN_BEFORE_PROBE',
        'scope':'User asked to continue residual hand diagnosis. Known saved histories only; no new training or candidate, no sealed data, no promotion.',
        'question':'At fixed known windows, does the E140 versus E9 error difference depend on model weights, supplied saved histories, or their interaction?',
        'design':'2 models x2 saved history sources x5 fixed offsets x5 known clips. Only history[10:30] from the archived preceding window is substituted; same audio, frame mask, seed and pure RK4/50 sampler. Independent frozen-history interventions, not cross-history closed-loop rollouts.',
        'offsets':OFFSETS,'starts':r.STARTS,
        'selection':'Fixed early transition and spaced interior/last offsets 1/5/10/15/19 for ALL five existing clips, chosen after E141 diagnosis; descriptive post-hoc probe, not confirmation or selection.',
        'new_windows':100,'diagonal_replay_windows':50,'cross_history_windows':50,
        'optimizer_updates':0,'checkpoint_sha256':expected,'checkpoint_paths':checkpoints,
        'parent_model_sha256':protocol['parent_model_sha256'],
        'candidate_model_sha256':report['endpoints']['gesture_only']['model_sha256'],
        'input_hashes':inputs,'production_source_hashes':r.sources(),
        'probe_sha256':r.digest(Path(__file__)),'cache_bindings':r.cache_bindings(),
        'runtime':'Same server Torch2.1.0+cu121, deterministic FP32 and TF32 off. Both archived diagonal cells must replay exactly. Any mismatch stops; do not relax after observing it.',
        'resources':{'max_total_seconds':CAP_SECONDS,'max_allocated_mib':8192,'min_free_gib':12,'allocator_fraction':0.30},
        'stop':'Any nonfinite, source/state/cache/replay mismatch or timeout stops; no retry, training, or quality retuning.',
        'limitations':'Teacher GT history is not a deployable input. Histories are outcomes of different preceding trajectories; this measures conditional sensitivity on stored states, not total causal propagation or root cause. All clips are known; no confidence or population claim.'})
    write('status.json',{'stage':'PREPARED'})
    print('E142_PREPARED',flush=True)


def run():
    protocol=read(OUT/'protocol.json');started=time.perf_counter()
    assert torch.__version__=='2.1.0+cu121'
    assert r.digest(Path(__file__))==protocol['probe_sha256']
    assert r.sources()==protocol['production_source_hashes']
    assert r.cache_bindings()==protocol['cache_bindings']
    for name,digest in protocol['input_hashes'].items():assert r.digest(ROOT/name)==digest
    with (OUT/'run_started.json').open('x') as f:json.dump({'pid':os.getpid(),'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},f)
    def check():
        assert time.perf_counter()-started<CAP_SECONDS,'Time cap'
        assert torch.cuda.max_memory_allocated()/2**20<=8192,'Memory cap'
    def status(stage,**kwargs):
        value={'stage':stage,'elapsed_seconds':time.perf_counter()-started,**kwargs}
        write('status.json',value);print(json.dumps(value),flush=True)
    torch.set_num_threads(4)
    assert torch.cuda.mem_get_info()[0]>=12*1024**3
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    try:
        cfg=read(SOURCE/'config.json');opt=r.make_options(cfg,'factorial_probe',cfg['lr']);opt.mode='test'
        validation=r.p.BeatDataset(opt,'val',build_cache=False)
        batches=[torch.utils.data.default_collate([validation[s+i] for s in r.STARTS]) for i in OFFSETS]
        bank=dict(np.load(SOURCE/'evaluation_data.npz',allow_pickle=False))
        archived={label:np.load(SOURCE/f'{label}_rolling.npy',allow_pickle=False) for label in LABELS}
        for i,batch in zip(OFFSETS,batches):
            np.testing.assert_array_equal(torch.cat((batch['pose_axis_angle'],batch['facial']),-1).numpy(),bank['target'][:,i])
            np.testing.assert_array_equal(batch['audio'].numpy(),bank['audio'][:,i])
        del validation
        outputs={};diagonal_checks=[]
        for model in LABELS:
            checkpoint=Path(protocol['checkpoint_paths'][model]);assert r.digest(checkpoint)==protocol['checkpoint_sha256'][model]
            trainer=r.p.construct(opt)
            state=torch.load(str(checkpoint),map_location='cpu',mmap=True)
            trainer.encoder.load_state_dict(state['encoder'],strict=True);del state
            expected=protocol['parent_model_sha256' if model=='e9' else 'candidate_model_sha256']
            assert r.nested_hash(trainer.encoder.state_dict())==expected
            trainer.eval_mode()
            for history in LABELS:
                values=[]
                for i,batch in zip(OFFSETS,batches):
                    check();r.seed(r.EVAL_SEED+i)
                    context=torch.zeros(5,34,192,device=opt.device)
                    context[:,:20]=torch.from_numpy(archived[history][:,i-1,10:30]).to(opt.device)
                    mask=torch.zeros_like(context,dtype=torch.bool);mask[:,:20]=True
                    condition={'gt':context,'outpainting_mask':mask}
                    with torch.no_grad():
                        pred=trainer.diffusion.sample_with_inpaint(trainer.encoder,(5,34,192),
                            model_kwargs={'audio_emb':batch['aud_feat'].to(opt.device),
                                'length':torch.full((5,),34,dtype=torch.long,device=opt.device),
                                'person_id':trainer.one_hot(batch['id'],opt.speaker_dim).to(opt.device),
                                'add_cond':{'pretrain_aud_feat':batch['pretrain_aud_feat'].to(opt.device)},
                                'y':condition,'pe_type':opt.PE},inpaint_dict=condition,progress=False,device=opt.device)
                    assert torch.isfinite(pred).all() and torch.equal(pred[:,:20],context[:,:20])
                    observed=pred.cpu().numpy();values.append(observed)
                    if model==history:
                        np.testing.assert_array_equal(observed,archived[model][:,i])
                        diagonal_checks.append({'model':model,'offset':i,'windows':5,'max_abs_difference':0})
                    status('PROBING',model=model,history=history,offset=i)
                key=model+'__'+history;outputs[key]=np.stack(values,axis=1)
                np.save(OUT/(key+'.npy'),outputs[key])
            assert r.nested_hash(trainer.encoder.state_dict())==expected
            assert all(p.grad is None for p in trainer.encoder.parameters())
            del trainer,pred,context,mask;gc.collect();torch.cuda.empty_cache()
        for key,value in outputs.items():np.testing.assert_array_equal(value[...,141:],outputs['e9__e9'][...,141:])
        assert r.sources()==protocol['production_source_hashes'] and r.cache_bindings()==protocol['cache_bindings']
        check()
        write('report.json',{'status':'COMPLETE_PENDING_CPU_ANALYSIS','output_hashes':{k:r.digest(OUT/(k+'.npy')) for k in outputs},
            'diagonal_checks':diagonal_checks,'same_face_all_cells':True,'model_state_unchanged':True,
            'new_windows':100,'optimizer_updates':0,'elapsed_seconds':time.perf_counter()-started,
            'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'sealed_outputs_read':False})
        status('COMPLETE_PENDING_CPU_ANALYSIS')
    except Exception as error:
        status('STOPPED',error=repr(error));raise


if __name__=='__main__':
    os.chdir(ROOT)
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=('prepare','run'))
    args=ap.parse_args();(prepare if args.action=='prepare' else run)()
