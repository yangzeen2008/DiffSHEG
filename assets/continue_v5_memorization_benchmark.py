"""Bounded continuation of E-090 with unchanged numerical training/evaluation helpers."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil
import time
import types
import zipfile

import run_v5_memorization_benchmark as b

torch, np = b.torch, b.np
PARENT = b.OUT
OUT = b.BASE / 'memorization_continuation_v1'
START, END = 2048, 8192
MILESTONES = (4096, 6144, 8192)
MAX_SECONDS = 1800
HELPERS = {'batch', 'check_budget', 'losses', 'fixed_probe', 'evaluate', 'update'}


def save_json(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def nested_hash(value):
    """Device-independent exact hash of a model/Adam state including scalar steps."""
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            h.update(str((str(x.dtype), tuple(x.shape))).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            h.update(b'dict')
            for key in sorted(x, key=lambda k:(type(k).__name__, str(k))):
                visit(key); visit(x[key])
        elif isinstance(x, (list, tuple)):
            h.update(type(x).__name__.encode())
            for item in x: visit(item)
        else:
            h.update(repr((type(x).__name__, x)).encode())
    visit(value)
    return h.hexdigest()


def bound_helpers(bindings):
    """Load the previous benchmark's exact helper ASTs without changing their bodies."""
    source = Path(b.__file__)
    tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='main_run')
    nodes = [n for n in main.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    assert {n.name for n in nodes} == HELPERS
    namespace = dict(vars(b))
    namespace.update(bindings)
    namespace.update(OUT=OUT, MAX_SECONDS=MAX_SECONDS, save_json=save_json)
    unit = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(unit, str(source), 'exec'), namespace)
    return {name:namespace[name] for name in HELPERS}


def sources():
    return {**b.source_hashes(), Path(__file__).relative_to(b.ROOT).as_posix():b.digest(__file__)}


def prepare():
    parent_protocol = json.loads((PARENT/'protocol.json').read_text(encoding='utf-8'))
    parent_report = json.loads((PARENT/'report.json').read_text(encoding='utf-8'))
    assert parent_report['updates']==START and parent_report['source_unchanged']
    assert b.source_hashes()==parent_protocol['source_hashes']
    assert b.digest(PARENT/'final_benchmark.tar')==parent_report['checkpoint_sha256']
    assert b.digest(PARENT/'data.npz')==parent_protocol['data_sha256']
    protocol = copy.deepcopy(parent_protocol)
    protocol.update({
        'experiment':'E-091 bounded continuation of E-090',
        'user_authorized':True,
        'question':'Does unchanged optimization continue reducing seen-motion jitter or reach a plateau?',
        'initialization':'Exact E-090 step2048 model, buffers, Adam first/second moments and step counters',
        'parent_checkpoint_sha256':parent_report['checkpoint_sha256'],
        'parent_final_state_sha256':parent_report['final_state_sha256'],
        'parent_protocol_sha256':b.digest(PARENT/'protocol.json'),
        'start_update':START, 'max_updates':END, 'max_additional_updates':END-START,
        'max_total_seconds':MAX_SECONDS, 'final_assessment_reserve_seconds':450,
        'evaluation_milestones':MILESTONES, 'source_hashes':sources(),
        'resume_check':'Exact model and Adam hashes, fixed-bridge probe replay, single-window RK4 replay; one discarded step then exact reload',
        'training_rng':'Continue global update indices; same permutation and seed formula as E-090',
        'heldout':'Previously observed E-090 held-out train chains; final tracking only, not independent confirmation; never optimized',
        'plateau_rule':'Descriptive only: inspect last two intervals; no threshold, LR, loss or representation retuning during this run',
        'limitations':'Same single initialization and 16 overlapping windows from two seen clips. First window has GT20 anchor. Passing is only bounded memorization, not full-data quality, diversity or generalization.'})
    OUT.mkdir(exist_ok=False)
    for filename in ('data.npz','config.json'):
        shutil.copyfile(PARENT/filename,OUT/filename)
    save_json('protocol.json',protocol)
    with zipfile.ZipFile(OUT/'source_snapshot.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in protocol['source_hashes']:
            archive.write(b.ROOT/relative,relative)
    save_json('status.json',{'stage':'PREPARED','start':START,'maximum':END})
    print(json.dumps({'prepared':str(OUT),'source_count':len(protocol['source_hashes'])}),flush=True)


def main():
    started = time.perf_counter()
    protocol = json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    assert sources()==protocol['source_hashes']
    assert b.digest(OUT/'data.npz')==protocol['data_sha256']
    assert b.digest(PARENT/'final_benchmark.tar')==protocol['parent_checkpoint_sha256']
    with (OUT/'run_started.json').open('x',encoding='utf-8') as stream:
        json.dump({'started_local':time.strftime('%Y-%m-%d %H:%M:%S')},stream)
    def status(stage,**extra):
        row={'stage':stage,'elapsed_seconds':time.perf_counter()-started,**extra}
        save_json('status.json',row); print(json.dumps(row),flush=True)
    try:
        status('RESTORING')
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available()
        free,_=torch.cuda.mem_get_info()
        if free<8*2**30: raise RuntimeError('Need 8GiB free CUDA memory')
        checkpoint=torch.load(PARENT/'final_benchmark.tar',map_location='cpu')
        assert checkpoint['step']==START
        assert checkpoint['scope']=='MEMORIZATION_BENCHMARK_NOT_PRODUCTION'
        assert checkpoint['protocol_sha256']==protocol['parent_protocol_sha256']
        opt=b.types.SimpleNamespace(**checkpoint['config'])
        opt.device=torch.device(opt.device)
        assert (opt.lr,opt.batch_size,opt.grad_accum_steps)==(.0002,8,1)
        assert (opt.fm_prefix_unconditional_prob,opt.fm_prefix_context_noise_std)==(0.,0.)
        assert (opt.fm_solver,opt.fm_sample_steps)==('rk4',50)
        b.validate_auxiliary_options(opt)
        torch.manual_seed(602925)
        model=b.UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,
            no_eff=opt.no_eff,pe_type=opt.PE).to(opt.device)
        model.load_state_dict(checkpoint['encoder'],strict=True)
        optimizer=torch.optim.Adam(model.parameters(),lr=.0002)
        expected_adam=nested_hash(checkpoint['opt_encoder'])
        optimizer.load_state_dict(checkpoint['opt_encoder'])
        initial=b.state_hash(model)
        assert initial==protocol['parent_final_state_sha256']
        assert nested_hash(optimizer.state_dict())==expected_adam
        assert {int(state['step']) for state in optimizer.state.values()}=={START}
        bank=dict(np.load(OUT/'data.npz',allow_pickle=False))
        trainer=b.trainer_class()()
        trainer.opt,trainer.device,trainer.epoch=opt,opt.device,0
        trainer.encoder,trainer.diffusion=model,b.FlowMatching(opt)
        trainer.axis_angle_mean=torch.from_numpy(bank['aa_mean']).float()
        trainer.axis_angle_std=torch.from_numpy(bank['aa_std']).float().clamp_min(.01)
        trainer.face_std=bank['face_std']
        trainer.mse_criterion=torch.nn.MSELoss(reduction='none')
        torch.cuda.reset_peak_memory_stats()
        helpers=bound_helpers({'started':started,'status':status,'opt':opt,'model':model,
            'optimizer':optimizer,'bank':bank,'trainer':trainer})
        parent=json.loads((PARENT/'report.json').read_text())
        baseline=helpers['fixed_probe']()
        expected=parent['history'][-1]['fixed_bridge_losses']
        np.testing.assert_allclose(list(baseline.values()),[expected[k] for k in baseline],rtol=0,atol=0)
        data,cond,_=helpers['batch']('seen',[0,b.WINDOWS])
        prefix=b.condition(data[1])
        torch.manual_seed(b.SEEDS[0]);model.eval()
        kwargs={'audio_emb':data[0],'person_id':data[2],
            'length':torch.full((2,),34,device=opt.device,dtype=torch.long),
            'add_cond':cond,'pe_type':opt.PE,'y':prefix}
        replay=trainer.diffusion.sample_with_inpaint(model,data[1].shape,kwargs,prefix,
            progress=False,device=opt.device).detach().cpu().numpy()
        previous=np.load(PARENT/f'seen_step{START:04d}_outputs.npz',allow_pickle=False)
        np.testing.assert_array_equal(replay,previous[f'teacher_{b.SEEDS[0]}'][0])
        smoke=helpers['update'](START+1)
        assert b.state_hash(model)!=initial
        assert {int(state['step']) for state in optimizer.state.values()}=={START+1}
        model.load_state_dict(checkpoint['encoder'],strict=True)
        # Re-load an untouched CPU copy: load_state_dict can share CPU step tensors.
        checkpoint=torch.load(PARENT/'final_benchmark.tar',map_location='cpu')
        optimizer.load_state_dict(checkpoint['opt_encoder'])
        assert b.state_hash(model)==initial
        assert nested_hash(optimizer.state_dict())==expected_adam
        save_json('resume_check.json',{'passed':True,'model_sha256':initial,'adam_sha256':expected_adam,
            'adam_steps':START,'fixed_probe_exact':True,'paired_first_window_exact':True,
            'discarded_step':smoke,'restored_after_smoke':True})
        del checkpoint,previous,replay
        status('RESUME_CHECK_PASSED',step=START)
        history=[parent['history'][-1]]
        final_step=START
        stop_reason='UPDATE_LIMIT'
        for step in range(START+1,END+1):
            if time.perf_counter()-started>MAX_SECONDS-450:
                stop_reason='TIME_RESERVE';status('UPDATE_BUDGET_REACHED',step=final_step);break
            row=helpers['update'](step);final_step=step
            with (OUT/'training.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row)+'\n')
            if step%64==0 or step==START+1:
                status('TRAINING',step=step,total=END,loss=row['losses']['final_loss'])
            if step in MILESTONES:
                history.append(helpers['evaluate'](step))
                if history[-1]['all_pass'] and history[-2]['all_pass']:
                    stop_reason='TWO_CONSECUTIVE_SEEN_PASSES';break
        if history[-1]['step']!=final_step:
            history.append(helpers['evaluate'](final_step))
        model.eval()
        final_state=b.state_hash(model);final_adam=nested_hash(optimizer.state_dict())
        config={k:(str(v) if isinstance(v,torch.device) else v) for k,v in vars(opt).items()}
        torch.save({'encoder':model.state_dict(),'opt_encoder':optimizer.state_dict(),'config':config,
            'step':final_step,'scope':'MEMORIZATION_CONTINUATION_NOT_PRODUCTION',
            'protocol_sha256':b.digest(OUT/'protocol.json'),'source_hashes':protocol['source_hashes']},
            OUT/'final_benchmark.tar')
        heldout=helpers['evaluate'](final_step,'heldout_train')
        assert b.state_hash(model)==final_state
        assert nested_hash(optimizer.state_dict())==final_adam
        assert sources()==protocol['source_hashes']
        save_json('report.json',{'status':'BOUNDED_CONTINUATION_COMPLETE_NOT_PRODUCTION',
            'updates':final_step,'additional_updates':final_step-START,'stop_reason':stop_reason,
            'initial_state_sha256':initial,'final_state_sha256':final_state,'final_adam_sha256':final_adam,
            'checkpoint_sha256':b.digest(OUT/'final_benchmark.tar'),'history':history,'heldout':heldout,
            'seconds':time.perf_counter()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'source_unchanged':True,'limitations':protocol['limitations']})
        status('COMPLETE',step=final_step,reason=stop_reason,seen_all_pass=history[-1]['all_pass'],heldout_all_pass=heldout['all_pass'])
    except Exception as error:
        save_json('stop.json',{'error':repr(error),'seconds':time.perf_counter()-started})
        status('STOP',error=repr(error));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'))
    args=parser.parse_args()
    prepare() if args.stage=='prepare' else main()
