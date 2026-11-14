# -*- coding: utf-8 -*-
"""E099: CPU-only brow-prefix noise coverage and actual target/loss audit."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# Load pure layout helpers without importing the dataset/audio/model stack.
light=ModuleType('datasets'); light.__path__=[str(ROOT/'datasets')]
sys.modules['datasets']=light
from utils.prefix_conditioning import (make_training_prefix_condition, normalize_prefix_condition,
    anchor_known_prefix, prediction_frame_mask, future_derivative_mask, known_frame_mask)
from utils.temporal_training import expression_temporal_errors

BASE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
PRIOR=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_intervention_v1'
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_training_coverage_v1'
SEEDS=(1099,2099,3099,4099)
SAMPLES=2048
MAX_SECONDS=120


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def write(name,value):
    path=OUT/name; temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def validate(p):
    for rel,expected in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==expected,rel
    assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']


def prepare():
    assert not OUT.exists(),'Preserve evidence; no automatic retry'
    prior=read(PRIOR/'protocol.json')
    validate(prior)
    assert read(PRIOR/'completion.json')['status']=='COMPLETE_VERIFIED_NOT_PRODUCTION'
    assert read(PRIOR/'verification.json')['status']=='PASS'
    cfg=read(BASE/'config.json')
    assert (cfg['fm_prefix_frames'],cfg['fm_prefix_context_noise_std'],cfg['fm_prefix_unconditional_prob'])==(20,.02,.2)
    assert cfg['fm_prefix_loss_free_only'] and cfg['fm_joint_expression_temporal']
    sources=dict(prior['source_hashes'])
    sources[Path(__file__).relative_to(ROOT).as_posix()]=digest(__file__)
    inputs=dict(prior['input_hashes'])
    for name in ('protocol.json','summary.json','completion.json','verification.json'):
        path=PRIOR/name; inputs[path.relative_to(ROOT).as_posix()]=digest(path)
    OUT.mkdir(parents=True)
    protocol={'experiment':'E099','status':'FROZEN_BEFORE_ANALYSIS','checkpoint':prior['checkpoint'],
        'scope':'CPU audit only. Existing E14 known validation prefixes, production training noise on synthetic zero tensors, and synthetic target/loss probes. No model weights loaded, no production inference/training, no reserved confirmation data.',
        'known_starts':prior['known_starts'],'known_offsets':prior['offsets'],'brow_indices':list(range(5)),
        'training_noise':{'std_normalized':.02,'prefix_frames':20,'unconditional_probability':.2,'seeds':SEEDS,'samples_per_seed':SAMPLES},
        'coverage':'Compare per-window means in the same normalized facial space; RMS residual=mean component+centered variance identity; conditional rows only. Gaussian has unbounded support, so report effective scale, not impossible events.',
        'shared_noise_control':'Same .02 per-frame standard deviation, one draw shared across20 frames,only5 brow channels. Synthetic shape reference,not a calibrated candidate or training run.',
        'target_probe':'Actual AST-extracted FlowMatching.training_losses,2 synthetic34x192 samples (conditional/unconditional),noise0,t=.5; constant physical face.3,history brow offset+.03. Fixed arbitrary unit-response dose,not validation-fit training strength.',
        'loss_probe':'Actual AST-extracted joint expression temporal loss and reduction. Compare hard-return augmented target vs linear14-frame return; physical first3 derivative impulses and gradients. No network parameter gradient/update.',
        'stop':'Hash mismatch,nonfinite,algebra/contract checks failure or120-second CPU analysis cap. No automatic retry or tolerance/budget changes.',
        'max_cpu_analysis_seconds':MAX_SECONDS,'source_hashes':sources,'input_hashes':inputs,
        'limitations':'Known overlapping validation prefixes are descriptive; cannot calibrate augmentation strength or claim independent generalization. Synthetic contract result does not prove trained dynamics or improvement.'}
    write('protocol.json',protocol)
    with zipfile.ZipFile(OUT/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for rel in sources:z.write(ROOT/rel,rel)
    write('status.json',{'stage':'PREPARED','production_model_calls':0,'parameter_updates':0})
    print(json.dumps({'stage':'PREPARED','sources':len(sources),'seeds':SEEDS,'samples_per_seed':SAMPLES}))


def residual_metrics(error):
    # Input [independent construction or overlapping known window,time,coefficient].
    e=np.asarray(error,dtype=np.float64)
    mean=e.mean(axis=1,keepdims=True)
    mse=float(np.mean(e*e)); mean_mse=float(np.mean(mean*mean))
    centered=float(np.mean((e-mean)**2))
    assert abs(mse-mean_mse-centered)<1e-10*max(1,mse)
    left,right=e[:,:-1],e[:,1:]
    denominator=np.sqrt(np.sum(left*left)*np.sum(right*right))
    return {'windows':len(e),'frame_rms':float(np.sqrt(mse)),'window_mean_rms':float(np.sqrt(mean_mse)),
        'centered_rms':float(np.sqrt(centered)),'mean_energy_fraction':mean_mse/mse if mse>0 else 0,
        'abs_window_mean_p95':float(np.quantile(np.abs(mean),.95)),
        'lag1_energy_correlation':float(np.sum(left*right)/denominator) if denominator>0 else None,
        'first_difference_rms':float(np.sqrt(np.mean(np.diff(e,axis=1)**2))),
        'fraction_abs_window_mean_above_3_iid_mean_std':float(np.mean(np.abs(mean)>3*.02/np.sqrt(20)))}


def production_methods():
    trainer_path=ROOT/'trainers/ddpm_beat_trainer.py'
    tree=ast.parse(trainer_path.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DDPMTrainer_beat')
    names={'_joint_expression_temporal_loss','_reduce_temporal_loss','_masked_batch_mean'}
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(methods)==3
    flow_path=ROOT/'models/flow_matching.py'
    tree=ast.parse(flow_path.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
    training=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='training_losses')
    module=ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='ExpressionProbe',bases=[],keywords=[],body=methods,decorator_list=[]),
        ast.ClassDef(name='FlowProbe',bases=[],keywords=[],body=[training],decorator_list=[])],type_ignores=[]))
    ns={'torch':torch,'F':F,'math':math,'expression_temporal_errors':expression_temporal_errors,
        'normalize_prefix_condition':normalize_prefix_condition,'future_derivative_mask':future_derivative_mask,
        'known_frame_mask':known_frame_mask}
    exec(compile(module,'production AST methods','exec'),ns)
    return ns['ExpressionProbe'],ns['FlowProbe']


def target_probe(bank,cfg):
    Expr,Flow=production_methods()
    std=torch.from_numpy(bank['face_std'].astype(np.float64))
    center=torch.from_numpy(bank['face_mean'].astype(np.float64))
    clean=torch.zeros((2,34,192),dtype=torch.float64)
    clean[:,:,141:]=(.3-center)/std
    condition_gt=clean.clone(); condition_gt[0,:20,141:146]+=.03/std[:5]
    mask=torch.zeros_like(clean,dtype=torch.bool);mask[0,:20]=True
    condition={'gt':condition_gt,'outpainting_mask':mask}
    endpoint=torch.where(mask,condition_gt,clean)
    captured={}
    def oracle(x,**kwargs):
        captured['x']=x.detach().clone()
        return -endpoint
    flow=Flow();flow.prefix_condition=True
    with patch('torch.randn_like',return_value=torch.zeros_like(clean)),patch('torch.rand',return_value=torch.full((2,),.5,dtype=torch.float64)):
        result=flow.training_losses(oracle,clean,None,{'y':condition})
    assert torch.equal(result['target_x0'],endpoint)
    assert torch.equal(result['target_x0'][:,20:],clean[:,20:])
    assert torch.equal(result['target_x0'][1],clean[1])
    assert torch.equal(captured['x'],endpoint*.5)
    assert torch.equal(result['target'],-endpoint) and torch.equal(result['pred_x0'],endpoint)
    assert result['loss'].sum().item()==0
    context={'gt':condition_gt[:1],'outpainting_mask':mask[:1]}
    probe=Expr();probe.opt=SimpleNamespace(**cfg);probe.face_std=std
    probe.real_x0=endpoint[:1];probe.src_mask=torch.ones(1,34,dtype=torch.float64);probe.fm_prefix_condition=context
    def loss(candidate):
        leaf=candidate.detach().clone().requires_grad_(True)
        anchored=anchor_known_prefix(leaf,probe.real_x0,context)
        probe.final_loss=leaf.new_zeros(());logs={}
        probe._joint_expression_temporal_loss(anchored,logs)
        grad=torch.autograd.grad(probe.final_loss,leaf)[0]
        assert torch.count_nonzero(grad[:,:20]).item()==0
        assert torch.isfinite(grad).all()
        return {'terms':logs,'sum':probe.final_loss.item(),
            'first_free_brow_physical_gradient':(grad[0,20,141:146]/std[:5]).tolist()},anchored.detach()
    hard,hx=loss(endpoint[:1])
    assert hard['sum']==0
    smooth=endpoint[:1].clone()
    decay=torch.arange(13,-1,-1,dtype=torch.float64)/14
    smooth[:,20:,141:146]+=(.03*decay).view(1,14,1)/std[:5]
    gradual,sx=loss(smooth)
    assert gradual['sum']>0 and min(gradual['first_free_brow_physical_gradient'])>0
    free=prediction_frame_mask(probe.src_mask,context,free_only=True)
    assert free.sum().item()==14 and free[:,:20].sum().item()==0
    derivatives={}; physical=(endpoint[:1,:,141:146]*std[:5]+center[:5]).numpy()
    delta=physical-.3
    for order,name in enumerate(('velocity','acceleration','jerk'),1):
        d=np.diff(delta,n=order,axis=1)[0]
        expected=np.array(([-.03],[-.03,.03],[-.03,.06,-.03])[order-1])
        impulse=d[20-order:20,0]
        np.testing.assert_allclose(impulse,expected,atol=1e-12,rtol=0)
        support=future_derivative_mask(probe.src_mask,context,order=order)
        assert support.sum().item()==14 and support[0,20-order]==1
        derivatives[name]={'per_frame_impulse':impulse.tolist(),'physical_time_impulse_at15fps':(impulse*15**order).tolist(),
            'nonzero_final_frame_indices':list(range(20,20+order)),'supervised_free_endpoints':14}
    return {'checks':'PASS','production_method_calls_without_network':1,'dose_physical':.03,
        'augmented_prefix_is_fm_endpoint':True,'future_original_gt_unchanged':True,'unconditional_sample_unchanged':True,
        'zero_oracle_flow_loss':True,'hard_return_expression_loss':hard,'linear_return_expression_loss':gradual,
        'target_derivative_impulses':derivatives,'prefix_gradient_blocked':True,
        'interpretation':'All inspected targets are algebraically consistent with the augmented endpoint. They accept its artificial boundary step as zero-error target. This is a target-design hazard,not mismatched loss inputs or proof of actual trained behavior.'}, {'hard':hx.numpy(),'smooth':sx.numpy(),'clean':clean[:1].numpy()}


def analyze():
    started=time.perf_counter();torch.set_num_threads(2)
    p=read(OUT/'protocol.json');validate(p)
    with (OUT/'analysis_started.json').open('x',encoding='utf-8') as f:json.dump({'time':time.strftime('%Y-%m-%d %H:%M:%S')},f)
    try:
        write('status.json',{'stage':'ANALYZING','production_model_calls':0,'parameter_updates':0})
        cfg=read(BASE/'config.json');bank=dict(np.load(BASE/'evaluation_data.npz',allow_pickle=False))
        history=np.load(BASE/'low_lr_rolling.npy',allow_pickle=False)[:,:-1,10:30,141:146].astype(np.float64)
        gt=bank['target'][:,1:,:20,141:146].astype(np.float64)
        error=history-gt
        observed={'global_normalized':residual_metrics(error.reshape(95,20,5)),
            'global_physical':residual_metrics((error*bank['face_std'][:5]).reshape(95,20,5)),
            'chains':[{'start':start,'normalized':residual_metrics(error[ci])} for ci,start in enumerate(p['known_starts'])],
            'coefficients':[{'index':i,'normalized':residual_metrics(error[:,:,:,i:i+1].reshape(95,20,1))} for i in range(5)]}
        # The 3-sigma event belongs to normalized units only.
        observed['global_physical'].pop('fraction_abs_window_mean_above_3_iid_mean_std')
        noise_runs=[];shared_runs=[]
        clean=torch.zeros(SAMPLES,34,192)
        for seed in SEEDS:
            torch.manual_seed(seed)
            condition=make_training_prefix_condition(clean,prefix_frames=20,unconditional_probability=.2,context_noise_std=.02)
            selected=condition['outpainting_mask'][:,0,0]
            assert torch.equal(condition['gt'][:,20:],clean[:,20:])
            assert torch.equal(condition['gt'][~selected],clean[~selected]) and torch.count_nonzero(clean).item()==0
            residual=(condition['gt']-clean)[selected,:20,141:146].numpy()
            metrics=residual_metrics(residual)
            assert abs(metrics['window_mean_rms']/(.02/np.sqrt(20))-1)<.04
            noise_runs.append({'seed':seed,'conditional_rows':int(selected.sum()),'unconditional_rows':int((~selected).sum()),**metrics})
            rng=np.random.RandomState(seed+70000)
            draws=rng.normal(0,.02,(int(selected.sum()),1,5))
            shared_runs.append({'seed':seed,**residual_metrics(np.repeat(draws,20,axis=1))})
        none=make_training_prefix_condition(torch.zeros(2,34,192),prefix_frames=20,unconditional_probability=1,context_noise_std=.02)
        assert not none['outpainting_mask'].any() and not none['gt'].any()
        probe,curves=target_probe(bank,cfg)
        theoretical={'per_frame_std':.02,'prefix_mean_std':.02/math.sqrt(20),'prefix_mean_three_sigma':3*.02/math.sqrt(20),
            'mean_energy_fraction':1/20,'first_difference_rms':math.sqrt(2)*.02,
            'observed_mean_rms_over_iid_mean_std':observed['global_normalized']['window_mean_rms']/(.02/math.sqrt(20)),
            'iid_std_required_to_match_observed_mean_rms_NOT_RECOMMENDATION':observed['global_normalized']['window_mean_rms']*math.sqrt(20)}
        summary={'scope':p['scope'],'limitations':p['limitations'],'observed_history_residual':observed,'theoretical_iid':theoretical,
            'actual_training_noise_samples':noise_runs,'same_marginal_std_shared_offset_reference':shared_runs,'target_loss_probe':probe}
        write('summary.json',summary)
        np.savez_compressed(OUT/'toy_target_curves.npz',**curves,face_std=bank['face_std'],face_mean=bank['face_mean'])
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
        fig,axes=plt.subplots(1,2,figsize=(12,4.8),facecolor='white')
        vals=[np.mean([x['window_mean_rms'] for x in noise_runs]),np.mean([x['window_mean_rms'] for x in shared_runs]),observed['global_normalized']['window_mean_rms']]
        ax=axes[0];ax.bar(range(3),vals,color=['#85919d','#c99a42','#478ab8']);ax.set_yscale('log')
        ax.set_xticks(range(3),['当前训练独立噪声','同单帧强度共享偏移\n（仅合成参照）','E14自身历史残差'])
        ax.set_title('20帧均值偏移 RMS（归一化单位，对数轴）')
        for i,value in enumerate(vals):ax.text(i,value,f'{value:.4g}',ha='center',va='bottom')
        ax.margins(y=.3);ax.grid(axis='y',alpha=.15)
        ax=axes[1]
        for name,label,color in [('clean','原始常值GT','#85919d'),('hard','扰动历史 + 原未来目标','#b95e81'),('smooth','线性渐回（合成比较）','#478ab8')]:
            values=curves[name][0,:,143]*bank['face_std'][2]+bank['face_mean'][2]
            ax.plot(range(16,34),values[16:],label=label,color=color,linewidth=2)
        ax.axvline(19.5,color='black',linestyle=':',alpha=.5);ax.set_xlabel('帧索引（20开始为未来）');ax.set_ylabel('物理眉毛系数')
        ax.set_title('目标本身的边界跳变，可获得零时序误差');ax.legend(fontsize=9);ax.grid(alpha=.15)
        fig.text(.5,.02,'只读CPU审计 · 已知重叠窗口描述 + 合成目标检查 · 不是新模型结果，也未确定训练扰动幅度',ha='center',fontsize=10)
        fig.tight_layout(rect=[0,.08,1,1]);fig.savefig(OUT/'coverage_and_boundary.png',dpi=160);plt.close(fig)
        validate(p)
        seconds=time.perf_counter()-started;assert seconds<=MAX_SECONDS
        verification={'status':'PASS','source_count':len(p['source_hashes']),'known_windows':95,'noise_draw_rows':SAMPLES*len(SEEDS),
            'algebraic_residual_decomposition':True,'production_noise_mean_scale_matches_theory':True,
            'unconditional_and_future_untouched':True,'actual_flow_endpoint_contract':True,'actual_expression_loss_contract':True,
            'synthetic_boundary_impulses':True,'gradient_only_on_synthetic_free_outputs':True,
            'weights_loaded':False,'production_model_calls':0,'optimizer_constructed':False,'parameter_updates':0,
            'input_source_checkpoint_hashes_unchanged':True,'cpu_analysis_seconds':seconds}
        write('verification.json',verification);write('status.json',{'stage':'COMPLETE_PENDING_REVIEW'})
        print(json.dumps({'verification':verification,'observed':observed['global_normalized'],'theory':theoretical,'target_probe':probe},ensure_ascii=False))
    except Exception as error:
        write('failure.json',{'error':repr(error),'seconds':time.perf_counter()-started});write('status.json',{'stage':'STOPPED','error':repr(error)})
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','analyze'))
    (prepare if parser.parse_args().action=='prepare' else analyze)()
