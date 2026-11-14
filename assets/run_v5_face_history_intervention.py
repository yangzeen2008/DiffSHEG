# -*- coding: utf-8 -*-
"""E097: four fixed-history counterfactuals on the E095 low-LR endpoint."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
import zipfile

import run_v5_late_lr_pair as r
import numpy as np
import torch

ROOT = r.ROOT
BASE = r.OUT
FACE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_face_bias_v1'
OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/face_history_intervention_v1'
CONDITIONS = {'baseline': [], 'brow_gt': [0,1,2,3,4], 'blink_gt': [8,9], 'both_gt': [0,1,2,3,4,8,9]}
STAGE_SECONDS, TOTAL_SECONDS, MAX_MIB = 600, 1800, 8192


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(name, value):
    path = OUT/name
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def sources():
    result = r.sources()
    for name in ('assets/run_v5_face_history_intervention.py', 'assets/analyze_v5_face_history_intervention.py',
                 'assets/analyze_v5_late_lr_face_bias.py'):
        result[name] = r.digest(ROOT/name)
    return result


def context_for(gt, archived_history, label):
    assert gt.shape == (5,34,192) and archived_history.shape == (5,20,192)
    context = np.zeros_like(gt)
    context[:, :20] = archived_history
    for column in CONDITIONS[label]:
        context[:, :20, 141+column] = gt[:, :20, 141+column]
    return context


def context_checks():
    gt = np.arange(5*34*192, dtype=np.float32).reshape(5,34,192)/1000
    history = -np.arange(5*20*192, dtype=np.float32).reshape(5,20,192)-1
    original = history.copy()
    for label, columns in CONDITIONS.items():
        value = context_for(gt, history, label)
        np.testing.assert_array_equal(value[:,20:], 0)
        allowed = np.zeros_like(value, dtype=bool)
        for c in columns:
            allowed[:,:20,141+c] = True
            np.testing.assert_array_equal(value[:,:20,141+c], gt[:,:20,141+c])
        base = context_for(gt, history, 'baseline')
        np.testing.assert_array_equal(value[~allowed], base[~allowed])
    np.testing.assert_array_equal(history, original)
    return {'status':'PASS','conditions':4,'non_target_history_exact':True,'future_context_zero':True,'source_history_unmodified':True}


def prepare():
    assert not OUT.exists(), 'Use a new isolated directory; no automatic retries'
    assert read(BASE/'completion.json')['status'] == 'COMPLETE_VERIFIED_NOT_PRODUCTION'
    assert read(FACE/'completion.json')['status'] == 'COMPLETE_VERIFIED_NOT_PRODUCTION'
    previous, report = read(BASE/'protocol.json'), read(BASE/'report.json')
    assert r.sources() == previous['source_hashes']
    assert r.cache_bindings() == previous['cache_bindings']
    endpoint = report['endpoints']['low_lr']
    checkpoint = Path(endpoint['path'])
    assert r.digest(checkpoint) == endpoint['sha256']
    state = torch.load(str(checkpoint), map_location='cpu', mmap=True)
    assert r.nested_hash(state['encoder']) == endpoint['model_sha256']
    assert r.nested_hash(state['opt_encoder']) == endpoint['adam_sha256']
    assert state['ep'] == 14 and state['total_it'] == 4515
    assert {int(x['step']) for x in state['opt_encoder']['state'].values()} == {2265}
    del state
    names = read(FACE/'protocol.json')['names']
    assert names[:5] == ['browDownLeft','browDownRight','browInnerUp','browOuterUpLeft','browOuterUpRight']
    assert names[8:10] == ['eyeBlinkLeft','eyeBlinkRight']
    inputs = [BASE/'protocol.json',BASE/'report.json',BASE/'completion.json',BASE/'evaluation_data.npz',
              BASE/'config.json',BASE/'low_lr_rolling.npy',FACE/'protocol.json',FACE/'summary.json',FACE/'completion.json']
    assert r.digest(BASE/'evaluation_data.npz') == report['evaluation_data_sha256']
    assert r.digest(BASE/'low_lr_rolling.npy') == report['evaluation']['low_lr']['outputs']['rolling']
    checks = context_checks()
    OUT.mkdir(parents=True)
    protocol = {'experiment':'E097','checkpoint':endpoint,'conditions':CONDITIONS,
        'known_starts':list(r.STARTS),'offsets':list(range(1,20)),'windows_per_condition':95,
        'total_new_output_windows':380,'model_sampling_calls_batch5':76,
        'support':'Exclude unconditional first window. Five known chains x19 independently replayed conditioned windows; score ten new frames/window,950 frames/condition. Not a closed-loop rollout.',
        'intervention':'For every offset, all20 prefix frames come from the original E095 low_lr archived previous window[10:30]. Replace only specified facial columns with matching GT. All gesture and other facial history fixed. Do not feed intervention outputs forward.',
        'replay_gate':'All95 baseline windows must be bitwise equal to archived E095 low_lr outputs before any intervention is sampled.',
        'sampling':'Unchanged production RK4/50,20+10+4,batch5,seed1234+offset,FP32,deterministic,TF32 off; no smoothing,limits,blend or parameter update.',
        'measures':'Physical facial group/51-coefficient MSE,chain bias/amplitude decomposition,within-window derivatives,boundary derivatives,SO3 gesture fidelity and collateral output changes. 2x2 MSE interaction descriptive only. No stitched-rollout jerk claim.',
        'limitations':'Post-hoc diagnostic on known validation. GT substitution is an oracle intervention, not a deployable fix. No significance, generalization or full closed-loop stability conclusion.',
        'max_seconds_per_condition':STAGE_SECONDS,'max_total_seconds':TOTAL_SECONDS,'max_cuda_allocated_mib':MAX_MIB,
        'stop':'Replay mismatch,source/cache/state mismatch,nonfinite,OOM or budget stops; preserve artifacts,no automatic retry,batch/solver changes or relaxed tolerances.',
        'source_hashes':sources(),'cache_bindings':r.cache_bindings(),
        'input_hashes':{p.relative_to(ROOT).as_posix():r.digest(p) for p in inputs}}
    write('protocol.json', protocol)
    write('context_checks.json', checks)
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for relative in protocol['source_hashes']:
            z.write(ROOT/relative,relative)
    write('status.json',{'stage':'PREPARED','model_calls':0,'parameter_updates':0})
    print(json.dumps({'stage':'PREPARED','source_count':len(protocol['source_hashes']),'windows':380}))


def run():
    started = time.perf_counter()
    protocol = read(OUT/'protocol.json')
    assert sources() == protocol['source_hashes']
    for relative, expected in protocol['input_hashes'].items():
        assert r.digest(ROOT/relative) == expected, relative
    assert r.cache_bindings() == protocol['cache_bindings']
    with (OUT/'run_started.json').open('x',encoding='utf-8') as f:
        json.dump({'local_time':time.strftime('%Y-%m-%d %H:%M:%S')},f)
    def status(stage, **fields):
        row = {'stage':stage,'elapsed_seconds':time.perf_counter()-started,**fields}
        write('status.json',row);print(json.dumps(row),flush=True)
    def check(stage_started=None):
        if time.perf_counter()-started > TOTAL_SECONDS: raise TimeoutError('Total cap')
        if stage_started is not None and time.perf_counter()-stage_started > STAGE_SECONDS: raise TimeoutError('Condition cap')
        if torch.cuda.max_memory_allocated()/2**20 > MAX_MIB: raise RuntimeError('Allocated CUDA cap')
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available()
        free,total = torch.cuda.mem_get_info()
        if free < 8*2**30: raise RuntimeError('Need8GiB free; no competing GPU job')
        torch.cuda.reset_peak_memory_stats()
        status('LOADING_KNOWN_WINDOWS')
        cfg = read(BASE/'config.json')
        opt = r.make_options(cfg,'low_lr',r.BRANCHES['low_lr'])
        opt.mode='test'
        validation=r.p.BeatDataset(opt,'val',build_cache=False)
        assert len(validation)==4609
        bank=dict(np.load(BASE/'evaluation_data.npz',allow_pickle=False))
        archived=np.load(BASE/'low_lr_rolling.npy',allow_pickle=False)
        batches=[]
        for i in range(1,20):
            batch=torch.utils.data.default_collate([validation[s+i] for s in r.STARTS])
            gt=torch.cat((batch['pose_axis_angle'],batch['facial']),-1).numpy()
            np.testing.assert_array_equal(gt,bank['target'][:,i])
            np.testing.assert_array_equal(batch['audio'].numpy(),bank['audio'][:,i])
            assert batch['pretrain_aud_feat'].shape==(5,34,1024)
            batches.append(batch)
        del validation
        status('RESTORING_FIXED_MODEL')
        trainer=r.p.construct(opt)
        checkpoint=Path(protocol['checkpoint']['path'])
        assert r.digest(checkpoint)==protocol['checkpoint']['sha256']
        state=torch.load(str(checkpoint),map_location='cpu',mmap=True)
        trainer.encoder.load_state_dict(state['encoder'],strict=True)
        assert r.nested_hash(trainer.encoder.state_dict())==protocol['checkpoint']['model_sha256']
        del state
        trainer.eval_mode()
        outputs={};reports={};calls=0
        with torch.no_grad():
            for label in CONDITIONS:
                if label!='baseline': assert read(OUT/'baseline_replay.json')['status']=='PASS_EXACT'
                stage_started=time.perf_counter();rows=[]
                for i,batch in enumerate(batches,1):
                    check(stage_started)
                    r.seed(r.EVAL_SEED+i)
                    context_np=context_for(bank['target'][:,i],archived[:,i-1,10:30],label)
                    context=torch.from_numpy(context_np).to(opt.device)
                    mask=torch.zeros_like(context,dtype=torch.bool);mask[:,:20]=True
                    condition={'gt':context,'outpainting_mask':mask}
                    pred=trainer.diffusion.sample_with_inpaint(trainer.encoder,(5,34,192),
                        model_kwargs={'audio_emb':batch['aud_feat'].to(opt.device),
                            'length':torch.full((5,),34,dtype=torch.long,device=opt.device),
                            'person_id':trainer.one_hot(batch['id'],opt.speaker_dim).to(opt.device),
                            'add_cond':{'pretrain_aud_feat':batch['pretrain_aud_feat'].to(opt.device)},
                            'y':condition,'pe_type':opt.PE},
                        inpaint_dict=condition,progress=False,device=opt.device)
                    calls+=1
                    assert pred.shape==(5,34,192) and torch.isfinite(pred).all()
                    assert torch.equal(pred[:,:20],context[:,:20])
                    value=pred.cpu().numpy()
                    if label=='baseline': np.testing.assert_array_equal(value,archived[:,i])
                    rows.append(value)
                    status('REPLAYING' if label=='baseline' else 'INTERVENING',condition=label,
                           offset=i,completed_windows=i*5,condition_seconds=time.perf_counter()-stage_started,calls=calls)
                check(stage_started)
                outputs[label]=np.stack(rows,axis=1)
                np.save(OUT/(label+'.npy'),outputs[label])
                reports[label]={'seconds':time.perf_counter()-stage_started,'output_sha256':r.digest(OUT/(label+'.npy')),'windows':95}
                if label=='baseline':write('baseline_replay.json',{'status':'PASS_EXACT','windows':95,'complete_before_intervention':True,**reports[label]})
        assert calls==76
        assert r.nested_hash(trainer.encoder.state_dict())==protocol['checkpoint']['model_sha256']
        assert r.digest(checkpoint)==protocol['checkpoint']['sha256']
        assert sources()==protocol['source_hashes'] and r.cache_bindings()==protocol['cache_bindings']
        for relative,expected in protocol['input_hashes'].items():assert r.digest(ROOT/relative)==expected
        check()
        write('report.json',{'status':'COMPLETE_PENDING_OFFLINE_METRICS','conditions':reports,'model_calls':calls,
            'new_output_windows':380,'parameter_updates':0,'model_and_checkpoint_unchanged':True,
            'elapsed_seconds':time.perf_counter()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20})
        status('COMPLETE_PENDING_OFFLINE_METRICS')
        del trainer,pred
        gc.collect();torch.cuda.empty_cache()
    except Exception as error:
        status('STOPPED',error=repr(error))
        write('failure.json',{'error':repr(error),'elapsed_seconds':time.perf_counter()-started})
        raise


if __name__=='__main__':
    os.chdir(ROOT)
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'))
    (prepare if parser.parse_args().action=='prepare' else run)()
