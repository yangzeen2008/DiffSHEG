# -*- coding: utf-8 -*-
"""E098: preserve archived brow dynamics and replace only prefix means."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
import zipfile

import run_v5_face_history_intervention as h
import numpy as np
import torch

r = h.r
ROOT, BASE, PRIOR = h.ROOT, h.BASE, h.OUT
OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_intervention_v1'
TOTAL_SECONDS, MAX_MIB, TOL = 600, 8192, 2e-6
BROW = slice(141, 146)
read = h.read


def write(name, value):
    target = OUT/name
    temporary = target.with_suffix(target.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, target)


def sources():
    result = h.sources()
    for rel in ('assets/run_v5_brow_mean_intervention.py', 'assets/analyze_v5_brow_mean_intervention.py'):
        result[rel] = r.digest(ROOT/rel)
    return result


def context_for(gt, history):
    assert gt.shape == (5,34,192) and history.shape == (5,20,192)
    context = np.zeros_like(gt)
    context[:,:20] = history
    hb, gb = history[:,:,BROW].astype(np.float64), gt[:,:20,BROW].astype(np.float64)
    delta = gb.mean(axis=1, keepdims=True)-hb.mean(axis=1, keepdims=True)
    context[:,:20,BROW] = (hb+delta).astype(context.dtype)
    return context


def check_context(gt, history, context):
    ids = [i for i in range(192) if i not in range(141,146)]
    np.testing.assert_array_equal(context[:,:20,ids], history[:,:,ids])
    np.testing.assert_array_equal(context[:,20:], 0)
    hb, cb, gb = [x.astype(np.float64) for x in (history[:,:,BROW], context[:,:20,BROW], gt[:,:20,BROW])]
    mean_error = float(np.max(np.abs(cb.mean(1)-gb.mean(1))))
    delta_error = float(np.max(np.abs(np.diff(cb, axis=1)-np.diff(hb, axis=1))))
    assert mean_error <= TOL and delta_error <= TOL
    return {'max_normalized_mean_error':mean_error,'max_normalized_first_difference_change':delta_error}


def construction_checks():
    rng = np.random.RandomState(90825)
    gt = rng.normal(size=(5,34,192)).astype(np.float32)
    history = gt[:,:20].copy()
    shift = np.arange(25, dtype=np.float32).reshape(5,1,5)/10+.25
    history[:,:,BROW] += shift
    original = history.copy()
    value = context_for(gt, history)
    check_context(gt, history, value)
    np.testing.assert_allclose(value[:,:20,BROW], gt[:,:20,BROW], atol=TOL, rtol=0)
    np.testing.assert_array_equal(history, original)
    same = context_for(gt, gt[:,:20].copy())
    np.testing.assert_array_equal(same[:,:20], gt[:,:20])
    history[:,:,BROW] = 2*gt[:,:20,BROW][:,::-1]+1.25
    value = context_for(gt, history)
    check_context(gt, history, value)
    assert np.max(np.abs(value[:,:20,BROW]-gt[:,:20,BROW])) > 1
    return {'status':'PASS','cases':['constant bias removed','zero shift identity','wrong dynamics preserved rather than replaced'],
            'non_target_exact':True,'source_unmodified':True,'future_context_zero':True,'normalized_tolerance':TOL}


def validate_bindings(protocol):
    assert sources() == protocol['source_hashes']
    assert r.cache_bindings() == protocol['cache_bindings']
    for rel, expected in protocol['input_hashes'].items():
        assert r.digest(ROOT/rel) == expected, rel
    assert r.digest(protocol['checkpoint']['path']) == protocol['checkpoint']['sha256']


def prepare():
    assert not OUT.exists(), 'Use a new isolated directory; no automatic retries'
    prior = read(PRIOR/'protocol.json')
    assert h.sources() == prior['source_hashes']
    assert r.cache_bindings() == prior['cache_bindings']
    for rel, expected in prior['input_hashes'].items():
        assert r.digest(ROOT/rel) == expected, rel
    assert read(PRIOR/'completion.json')['status'] == 'COMPLETE_VERIFIED_NOT_PRODUCTION'
    assert read(PRIOR/'verification.json')['status'] == 'PASS'
    assert read(PRIOR/'baseline_replay.json')['status'] == 'PASS_EXACT'
    old_report = read(PRIOR/'report.json')
    for label in ('baseline','brow_gt'):
        assert r.digest(PRIOR/(label+'.npy')) == old_report['conditions'][label]['output_sha256']
    endpoint = prior['checkpoint']
    assert r.digest(endpoint['path']) == endpoint['sha256']
    state = torch.load(endpoint['path'], map_location='cpu', mmap=True)
    assert r.nested_hash(state['encoder']) == endpoint['model_sha256']
    assert r.nested_hash(state['opt_encoder']) == endpoint['adam_sha256']
    assert state['ep'] == 14 and state['total_it'] == 4515
    assert {int(v['step']) for v in state['opt_encoder']['state'].values()} == {2265}
    del state
    bank = dict(np.load(BASE/'evaluation_data.npz', allow_pickle=False))
    archived = np.load(BASE/'low_lr_rolling.npy', allow_pickle=False)
    np.testing.assert_array_equal(np.load(PRIOR/'baseline.npy', allow_pickle=False), archived[:,1:])
    checks = construction_checks()
    real_checks = []
    for i in range(1,20):
        history = archived[:,i-1,10:30]
        value = context_for(bank['target'][:,i], history)
        real_checks.append(check_context(bank['target'][:,i], history, value))
    inputs = {ROOT/rel: expected for rel, expected in prior['input_hashes'].items()}
    for name in ('protocol.json','report.json','summary.json','completion.json','verification.json','baseline_replay.json','baseline.npy','brow_gt.npy'):
        inputs[PRIOR/name] = r.digest(PRIOR/name)
    OUT.mkdir(parents=True)
    protocol = {'experiment':'E098','checkpoint':endpoint,'known_starts':list(r.STARTS),'offsets':list(range(1,20)),
        'new_output_windows':95,'reused_output_windows':190,'sampling_calls_batch5':19,
        'authorization':'User continued E097 proposal: zero-update brow-history mean-only intervention,95 windows,600 seconds,8192MiB.',
        'construction':'For each chain/window/coefficient, h_new(t)=h_archived(t)+mean(GT_prefix)-mean(h_archived). float64 calculation,cast to float32. Only facial0:5/state141:146 in20 history frames; no clipping.',
        'reuse':'E097 baseline95 and full-brow-GT95 reused by hashes,including prior95-window exact production replay receipt. No new baseline sampling.',
        'sampling':'Same E095 low_lr E14,RK4/50,20+10+4,batch5,seed1234+offset,FP32,deterministic,TF32 off. No smoothing,limits,blend or parameter updates.',
        'support':'Five known chains x19 independently conditioned windows;950 new committed frames/condition. Fixed original archived history every window; no intervention output feedback.',
        'measures':'Same physical facial/brow/blink/group RMSE,bias/amplitude decomposition,SO3 gesture fidelity,within-window derivatives and own-prefix boundary. Report MSE gain ratio(mean-only vs full-GT gain),not causal variance explained.',
        'gain_ratio':'(MSE_baseline-MSE_mean_only)/(MSE_baseline-MSE_full_brow_GT);null if absolute denominator<=1e-12. May be negative or exceed1. Descriptive only,no decision threshold or significance claim.',
        'limitations':'Post-hoc known-window oracle diagnosis using GT prefix means; not deployable,closed-loop,independent-generalization or naturalness evidence. Mean anchoring also changes prefix endpoint level; shape comparison conditional on the new mean.',
        'max_seconds':TOTAL_SECONDS,'max_cuda_allocated_mib':MAX_MIB,'normalized_construction_tolerance':TOL,
        'stop':'Nonfinite,state/source/input/reused-output mismatch,construction failure,OOM or budget stops. No automatic retry,tolerance,budget or sampling changes.',
        'source_hashes':sources(),'cache_bindings':r.cache_bindings(),
        'input_hashes':{p.relative_to(ROOT).as_posix():value for p,value in inputs.items()}}
    write('protocol.json', protocol)
    write('construction_checks.json', {'synthetic':checks,'real_offsets':real_checks,'real_windows':95,'status':'PASS'})
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for rel in protocol['source_hashes']: z.write(ROOT/rel,rel)
    write('status.json', {'stage':'PREPARED','model_calls':0,'parameter_updates':0})
    print(json.dumps({'stage':'PREPARED','source_count':len(protocol['source_hashes']),'new_windows':95,'checks':'PASS'}), flush=True)


def run():
    started = time.perf_counter()
    protocol = read(OUT/'protocol.json')
    validate_bindings(protocol)
    with (OUT/'run_started.json').open('x',encoding='utf-8') as f:
        json.dump({'local_time':time.strftime('%Y-%m-%d %H:%M:%S')},f)
    calls = 0
    def status(stage, **fields):
        row = {'stage':stage,'elapsed_seconds':time.perf_counter()-started,'calls':calls,**fields}
        write('status.json',row); print(json.dumps(row),flush=True)
    def check():
        if time.perf_counter()-started > TOTAL_SECONDS: raise TimeoutError('600-second total cap')
        if torch.cuda.max_memory_allocated()/2**20 > MAX_MIB: raise RuntimeError('CUDA allocated cap')
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available()
        if torch.cuda.mem_get_info()[0] < 8*2**30: raise RuntimeError('Need8GiB free; no competing GPU job')
        torch.cuda.reset_peak_memory_stats()
        status('LOADING_KNOWN_WINDOWS')
        opt = r.make_options(read(BASE/'config.json'),'low_lr',r.BRANCHES['low_lr']); opt.mode='test'
        dataset = r.p.BeatDataset(opt,'val',build_cache=False)
        assert len(dataset)==4609
        bank = dict(np.load(BASE/'evaluation_data.npz',allow_pickle=False))
        archived = np.load(BASE/'low_lr_rolling.npy',allow_pickle=False)
        batches=[]
        for i in range(1,20):
            batch=torch.utils.data.default_collate([dataset[start+i] for start in r.STARTS])
            gt=torch.cat((batch['pose_axis_angle'],batch['facial']),-1).numpy()
            np.testing.assert_array_equal(gt,bank['target'][:,i])
            np.testing.assert_array_equal(batch['audio'].numpy(),bank['audio'][:,i])
            assert batch['pretrain_aud_feat'].shape==(5,34,1024)
            batches.append(batch)
        del dataset
        status('RESTORING_FIXED_MODEL'); check()
        trainer=r.p.construct(opt)
        state=torch.load(protocol['checkpoint']['path'],map_location='cpu',mmap=True)
        trainer.encoder.load_state_dict(state['encoder'],strict=True)
        assert r.nested_hash(trainer.encoder.state_dict())==protocol['checkpoint']['model_sha256']
        del state
        trainer.eval_mode(); rows=[]
        with torch.no_grad():
            for i,batch in enumerate(batches,1):
                check(); r.seed(r.EVAL_SEED+i)
                context_np=context_for(bank['target'][:,i],archived[:,i-1,10:30])
                check_context(bank['target'][:,i],archived[:,i-1,10:30],context_np)
                context=torch.from_numpy(context_np).to(opt.device)
                mask=torch.zeros_like(context,dtype=torch.bool); mask[:,:20]=True
                condition={'gt':context,'outpainting_mask':mask}
                pred=trainer.diffusion.sample_with_inpaint(trainer.encoder,(5,34,192),
                    model_kwargs={'audio_emb':batch['aud_feat'].to(opt.device),
                        'length':torch.full((5,),34,dtype=torch.long,device=opt.device),
                        'person_id':trainer.one_hot(batch['id'],opt.speaker_dim).to(opt.device),
                        'add_cond':{'pretrain_aud_feat':batch['pretrain_aud_feat'].to(opt.device)},
                        'y':condition,'pe_type':opt.PE},inpaint_dict=condition,progress=False,device=opt.device)
                calls+=1
                assert pred.shape==(5,34,192) and torch.isfinite(pred).all()
                assert torch.equal(pred[:,:20],context[:,:20])
                rows.append(pred.cpu().numpy())
                status('INTERVENING',offset=i,completed_windows=5*i)
        check()
        np.save(OUT/'brow_mean_gt.npy',np.stack(rows,axis=1))
        assert calls==19
        assert r.nested_hash(trainer.encoder.state_dict())==protocol['checkpoint']['model_sha256']
        validate_bindings(protocol); check()
        write('report.json',{'status':'COMPLETE_PENDING_OFFLINE_METRICS','production_sampling_calls':calls,
            'new_output_windows':95,'reused_output_windows':190,'parameter_updates':0,
            'model_and_checkpoint_unchanged':True,'output_sha256':r.digest(OUT/'brow_mean_gt.npy'),
            'elapsed_seconds':time.perf_counter()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20})
        status('COMPLETE_PENDING_OFFLINE_METRICS')
        del trainer,pred
        gc.collect(); torch.cuda.empty_cache()
    except Exception as error:
        status('STOPPED',error=repr(error))
        write('failure.json',{'error':repr(error),'elapsed_seconds':time.perf_counter()-started,'calls':calls})
        raise


if __name__=='__main__':
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=('prepare','run'))
    (prepare if parser.parse_args().action=='prepare' else run)()
