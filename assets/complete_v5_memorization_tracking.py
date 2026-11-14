"""One separately budgeted, zero-update tracking assessment after E-091's wall cap."""
import argparse
import json
from pathlib import Path
import time

import continue_v5_memorization_benchmark as c

b,torch,np=c.b,c.torch,c.np
OUT=c.OUT/'tracking_completion_v2'
MAX_SECONDS=480


def save_json(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')


def prepare():
    parent=json.loads((c.OUT/'protocol.json').read_text())
    assert c.sources()==parent['source_hashes']
    OUT.mkdir(exist_ok=False)
    save_json('protocol.json',{'status':'FROZEN_BEFORE_FINAL_CHECKPOINT_AND_TRACKING_OUTPUT',
        'question':'Complete only the old E-090 train-holdout tracking if the E-091 wall cap interrupts it',
        'training_updates':0,'maximum_seconds':MAX_SECONDS,'maximum_runs':1,
        'model':'Only the saved E-091 final checkpoint, no model selection or retuning',
        'parent_protocol_sha256':b.digest(c.OUT/'protocol.json'),
        'data_sha256':parent['data_sha256'],'selection':parent['selection']['heldout_train'],
        'sampler':parent['solver'],'seeds':parent['sampling_seeds'],'postprocessing':False,
        'source_hashes':{**c.sources(),Path(__file__).relative_to(b.ROOT).as_posix():b.digest(__file__)},
        'limitations':'Previously observed train clips, descriptive tracking only. Separate budget, not included in E-091 30-minute limit. No parameter updates, formal validation, or generalization claim.'})
    print(json.dumps({'prepared':str(OUT),'conditional_on_incomplete_tracking':True}))


def run():
    started=time.perf_counter()
    protocol=json.loads((OUT/'protocol.json').read_text())
    actual={**c.sources(),Path(__file__).relative_to(b.ROOT).as_posix():b.digest(__file__)}
    assert actual==protocol['source_hashes']
    parent=json.loads((c.OUT/'report.json').read_text())
    assert parent['status']=='BOUNDED_CONTINUATION_TIME_CAP_SEEN_SAVED' and parent['heldout'] is None
    assert b.digest(c.OUT/'data.npz')==protocol['data_sha256']
    assert b.digest(c.OUT/'final_benchmark.tar')==parent['checkpoint_sha256']
    with (OUT/'run_started.json').open('x',encoding='utf-8') as stream:
        json.dump({'local_time':time.strftime('%Y-%m-%d %H:%M:%S'),
            'checkpoint_sha256':parent['checkpoint_sha256'],'updates':parent['updates']},stream)
    def status(stage,**extra):
        row={'stage':stage,'elapsed_seconds':time.perf_counter()-started,**extra}
        save_json('status.json',row);print(json.dumps(row),flush=True)
    try:
        status('LOADING_FIXED_CHECKPOINT')
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        free,_=torch.cuda.mem_get_info()
        assert free>=8*2**30
        checkpoint=torch.load(str(c.OUT/'final_benchmark.tar'),map_location='cpu',mmap=True)
        opt=b.types.SimpleNamespace(**checkpoint['config']);opt.device=torch.device(opt.device)
        torch.manual_seed(602925)
        model=b.UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,
            no_eff=opt.no_eff,pe_type=opt.PE).to(opt.device)
        model.load_state_dict(checkpoint['encoder'],strict=True);model.eval()
        assert b.state_hash(model)==parent['final_state_sha256']
        del checkpoint
        bank=dict(np.load(c.OUT/'data.npz',allow_pickle=False))
        trainer=b.trainer_class()()
        trainer.opt,trainer.device,trainer.epoch=opt,opt.device,0
        trainer.encoder,trainer.diffusion=model,b.FlowMatching(opt)
        torch.cuda.reset_peak_memory_stats()
        helpers=c.bound_helpers({'started':started,'status':status,'opt':opt,'model':model,
            'bank':bank,'trainer':trainer})
        helpers['check_budget'].__globals__.update(OUT=OUT,MAX_SECONDS=MAX_SECONDS,save_json=save_json)
        evaluation=helpers['evaluate'](parent['updates'],'heldout_train')
        assert b.state_hash(model)==parent['final_state_sha256']
        assert {**c.sources(),Path(__file__).relative_to(b.ROOT).as_posix():b.digest(__file__)}==protocol['source_hashes']
        save_json('report.json',{'status':'FIXED_MODEL_TRACKING_COMPLETE_NO_UPDATES',
            'updates':parent['updates'],'training_updates':0,'checkpoint_sha256':parent['checkpoint_sha256'],
            'model_state_sha256':parent['final_state_sha256'],'model_unchanged':True,'source_unchanged':True,
            'evaluation':evaluation,'seconds':time.perf_counter()-started,
            'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'limitations':protocol['limitations']})
        status('COMPLETE',all_pass=evaluation['all_pass'])
    except Exception as error:
        save_json('stop.json',{'error':repr(error),'seconds':time.perf_counter()-started})
        status('STOP',error=repr(error));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'))
    args=parser.parse_args();prepare() if args.stage=='prepare' else run()
