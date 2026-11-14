# -*- coding: utf-8 -*-
"""E100 offline target feasibility; no candidate model inference or training."""
import argparse
import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import matplotlib.pyplot as plt
import run_v5_brow_train_target_feasibility as r
import brow_continuous_target_candidate as c
from models.flow_matching import FlowMatching
from trainers.ddpm_beat_trainer import DDPMTrainer_beat

LABELS=('gt','hard_full','taper_full','taper_bounded')
NAMES=('原GT','原偏移硬回接','原偏移渐回','受约束渐回')


def rms(value):return float(np.sqrt(np.mean(np.asarray(value,dtype=np.float64)**2)))


def physical_brow(value,bank):return value[:,:,141:146].astype(np.float64)*bank['face_std'][:5]+bank['face_mean'][:5]


def measures(value,gt,bank):
    v,g=physical_brow(value,bank),physical_brow(gt,bank)
    delta=v-g
    jerk=np.diff(v,n=3,axis=1);gj=np.diff(g,n=3,axis=1)
    amplitude=rms(v[:,20:30]-v[:,20:30].mean(axis=1,keepdims=True))
    gt_amplitude=rms(g[:,20:30]-g[:,20:30].mean(axis=1,keepdims=True))
    return {'commit_brow_rmse':rms(delta[:,20:30]),
        'per_window_commit_brow_rmse_max':float(np.sqrt(np.mean(delta[:,20:30]**2,axis=(1,2))).max()),
        'commit_face_rmse':rms(delta[:,20:30])*np.sqrt(5/51),
        'boundary_jerk_rms':rms(jerk[:,17:20]),'gt_boundary_jerk_rms':rms(gj[:,17:20]),
        'future_jerk_rms':rms(jerk[:,17:31]),'gt_future_jerk_rms':rms(gj[:,17:31]),
        'future_jerk_ratio':rms(jerk[:,17:31])/rms(gj[:,17:31]) if rms(gj[:,17:31])>1e-12 else None,
        'commit_amplitude_rms':amplitude,'gt_commit_amplitude_rms':gt_amplitude,
        'commit_amplitude_ratio':amplitude/gt_amplitude if gt_amplitude>1e-12 else None,
        'extra_entry_derivative_max':{str(n):float(np.max(np.abs(np.diff(delta,n=n,axis=1)[:,20-n:20]))) for n in (1,2,3)},
        'coefficient_min':float(v.min()),'coefficient_max':float(v.max()),
        'fraction_outside_unit_range_with_tolerance':float(np.mean((v<-c.RANGE_TOL-1e-8)|(v>1+c.RANGE_TOL+1e-8))),
        'lookahead_max_error':float(np.max(np.abs(delta[:,30:])))}


def gates(metrics,meta):
    before=np.sum(meta['delta_physical']**2)
    retained=float(np.sum((meta['delta_physical']*meta['scale'][:,None])**2)/before) if before>1e-20 else None
    amp=metrics['commit_amplitude_ratio']
    return {'retained_mean_energy':retained,
        'checks':{'range':metrics['fraction_outside_unit_range_with_tolerance']==0,
            'fidelity':metrics['per_window_commit_brow_rmse_max']<=c.FIDELITY_CAP+1e-6,
            'entry_derivatives':max(metrics['extra_entry_derivative_max'].values())<=2e-6,
            'lookahead':metrics['lookahead_max_error']<=1e-7,
            'coverage':retained is not None and retained>=c.MIN_RETAINED_MEAN_ENERGY,
            'future_jerk':metrics['future_jerk_rms']<=c.MAX_JERK_RATIO*metrics['gt_future_jerk_rms']+c.JERK_FLOOR,
            'amplitude':amp is not None and c.AMPLITUDE_BOUNDS[0]<=amp<=c.AMPLITUDE_BOUNDS[1]}}


def training_contract(gt,candidate,bank):
    raw=torch.from_numpy(gt).double();target=torch.from_numpy(candidate).double()
    mask=torch.zeros_like(target,dtype=torch.bool);mask[:,:20]=True
    condition={'gt':target,'outpainting_mask':mask}
    flow=FlowMatching(SimpleNamespace(fm_prefix_condition=True,axis_angle=False,split_pos=141))
    def call(label):
        endpoint=torch.where(mask,target,label)
        with patch('torch.randn_like',return_value=torch.zeros_like(label)),patch('torch.rand',return_value=torch.full((len(label),),.5,dtype=torch.float64)):
            result=flow.training_losses(lambda x,**kw:-endpoint,label,None,{'y':condition})
        assert torch.equal(result['target_x0'],endpoint) and torch.equal(result['pred_x0'],endpoint)
        assert result['loss'].sum().item()==0
        return result
    new=call(target);old=call(raw)
    assert torch.equal(new['target_x0'][:,20:],target[:,20:])
    assert torch.equal(old['target_x0'][:,20:],raw[:,20:])
    trainer=DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt=SimpleNamespace(**r.read(r.r.OUT/'config.json'))
    trainer.face_std=bank['face_std'];trainer.real_x0=new['target_x0']
    trainer.src_mask=torch.ones(len(target),34,dtype=torch.float64);trainer.fm_prefix_condition=condition
    trainer.final_loss=torch.zeros((),dtype=torch.float64);logs={}
    trainer._joint_expression_temporal_loss(new['pred_x0'],logs)
    assert trainer.final_loss.item()==0
    return {'status':'PASS','actual_flow_method_calls_without_network':2,'future_label_must_be_replaced':True,
        'old_prefix_only_path_future_difference_max_normalized':float((new['target_x0'][:,20:]-old['target_x0'][:,20:]).abs().max()),
        'candidate_endpoint_temporal_losses':logs,'optimizer_constructed':False,
        'scope':'API target wiring check,not model capacity or trained quality.'}


def analyze():
    started=time.perf_counter();torch.set_num_threads(2)
    p,report=[r.read(r.OUT/n) for n in ('protocol.json','report.json')]
    r.validate(p)
    assert report['sampling_calls']==20 and report['new_output_windows']==80 and report['parameter_updates']==0
    assert report['elapsed_seconds']<=r.MAX_SECONDS and report['peak_allocated_mib']<=r.MAX_MIB
    assert r.r.digest(r.OUT/'train_rolling.npy')==report['output_sha256']
    bank=dict(np.load(r.OUT/'train_data.npz',allow_pickle=False))
    pred=np.load(r.OUT/'train_rolling.npy',allow_pickle=False)
    assert pred.shape==(4,20,34,192) and np.isfinite(pred).all()
    np.testing.assert_array_equal(pred[:,1:,:20],pred[:,:-1,10:30])
    gt=bank['target'][:,1:].reshape(76,34,192)
    history=pred[:,:-1,10:30].reshape(76,20,192)
    variants,meta=c.build(gt,history,bank['face_mean'],bank['face_std'])
    construction=c.checks()
    ids=[i for i in range(192) if i not in range(141,146)]
    for value in variants.values():
        assert np.isfinite(value).all()
        np.testing.assert_array_equal(value[:,:,ids],gt[:,:,ids])
        np.testing.assert_array_equal(value[:,30:],gt[:,30:])
    results={name:measures(value,gt,bank) for name,value in variants.items()}
    global_gate=gates(results['taper_bounded'],meta)
    chains=[]
    for ci,chain in enumerate(p['chains']):
        take=slice(ci*19,(ci+1)*19)
        values={name:measures(value[take],gt[take],bank) for name,value in variants.items()}
        local_meta={k:meta[k][take] for k in ('delta_physical','scale')}
        chains.append({'start':chain['start'],'clip':chain['clip'],'metrics':values,'gates':gates(values['taper_bounded'],local_meta),
            'delta_rms':rms(meta['delta_physical'][take]),'scale_median':float(np.median(meta['scale'][take]))})
    gate_pass=all(global_gate['checks'].values()) and all(all(x['gates']['checks'].values()) for x in chains)
    contract=training_contract(gt,variants['taper_bounded'],bank)
    r.write('training_contract.json',contract)
    summary={'status':'OFFLINE_CANDIDATE_PASS' if gate_pass else 'OFFLINE_CANDIDATE_REJECTED',
        'scope':p['limitations'],'metrics':results,'global_gates':global_gate,'chains':chains,
        'train_mean_residual_rms_physical':rms(meta['delta_physical']),
        'scale_quantiles':{str(q):float(np.quantile(meta['scale'],q)) for q in (0,.25,.5,.75,1)},
        'zero_or_tiny_scale_windows':int(np.sum(meta['scale']<1e-4)),
        'binding_range_windows':int(np.sum(meta['range_scale']<meta['fidelity_scale'])),
        'per_window':[{'chain_start':p['chains'][i//19]['start'],'offset':i%19+1,'delta':meta['delta_physical'][i].tolist(),
            'scale':float(meta['scale'][i]),'range_scale':float(meta['range_scale'][i]),'fidelity_scale':float(meta['fidelity_scale'][i])} for i in range(76)],
        'training_contract':contract,'default_changed':False,'training_started':False}
    r.write('summary.json',summary)
    np.savez_compressed(r.OUT/'offline_targets.npz',**variants,**meta)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(12,8),facecolor='white')
    for ax,(title,key) in zip(axes.flat[:3],[('提交区眉毛目标误差 RMSE','commit_brow_rmse'),('全部14个未来帧的 jerk / GT','future_jerk_ratio'),('提交区变化幅度 / GT','commit_amplitude_ratio')]):
        values=[results[label][key] for label in LABELS]
        ax.bar(range(4),values,color=['#85919d','#b95e81','#478ab8','#c99a42'])
        ax.set_xticks(range(4),NAMES,rotation=12);ax.set_title(title);ax.margins(y=.2);ax.grid(axis='y',alpha=.15)
        for i,y in enumerate(values):ax.text(i,y,f'{y:.3f}',ha='center',va='bottom')
    ax=axes.flat[3];ax.hist(meta['scale'],bins=np.linspace(0,1,11),color='#c99a42',edgecolor='white')
    ax.set_title('受约束目标保留的偏移比例（76窗）');ax.set_xlabel('每窗缩放系数');ax.set_ylabel('窗口数');ax.set_xlim(0,1)
    fig.text(.5,.02,'仅训练数据 · 图中为离线目标，不是候选模型生成 · 固定构造与门槛 · 未更新权重',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(r.OUT/'target_feasibility.png',dpi=160);plt.close(fig)
    r.validate(p)
    verification={'status':'PASS','source_count':len(p['source_hashes']),'sampled_windows':80,'conditioned_windows':76,
        'all_rolling_prefixes_exact':True,'all_nonbrow_targets_exact':True,'all_lookahead_targets_exact':True,
        'construction_checks':construction,'production_target_contract':'PASS','model_unchanged':report['model_unchanged'],
        'source_input_hashes_unchanged':True,'parameter_updates':0,'cpu_seconds':time.perf_counter()-started,
        'candidate_passed':gate_pass,'gate_failures_global':[k for k,v in global_gate['checks'].items() if not v]}
    r.write('verification.json',verification)
    print(json.dumps({'verification':verification,'metrics':results,'gates':global_gate,'scale_quantiles':summary['scale_quantiles']},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('analyze',));parser.parse_args();analyze()
