# -*- coding: utf-8 -*-
"""CPU verification and descriptive mean-versus-shape comparison for E098."""
import argparse
import time
import numpy as np
import torch
import matplotlib.pyplot as plt

import run_v5_brow_mean_intervention as r
import analyze_v5_face_history_intervention as a

LABELS = ('baseline','brow_mean_gt','brow_gt')
NAMES = ('原自身历史','仅眉毛均值GT','完整眉毛GT')


def comparison(base, mean, full):
    def score(get):
        b,m,f=[get(x) for x in (base,mean,full)]
        denominator=b-f
        return {'baseline_mse':b,'mean_only_mse':m,'full_gt_mse':f,
            'mean_only_minus_baseline':m-b,'full_gt_minus_baseline':f-b,
            'mean_only_gain_over_full_gt_gain':(b-m)/denominator if abs(denominator)>1e-12 else None}
    return {'face':score(lambda x:x['face']['mse']),
        'groups':{g:score(lambda x,g=g:x['groups'][g]['mse']) for g in base['groups']}}


def analyze():
    started=time.perf_counter(); torch.set_num_threads(2)
    protocol, report=[r.read(r.OUT/n) for n in ('protocol.json','report.json')]
    r.validate_bindings(protocol)
    assert report['status']=='COMPLETE_PENDING_OFFLINE_METRICS'
    assert report['production_sampling_calls']==19 and report['new_output_windows']==95
    assert report['parameter_updates']==0 and report['model_and_checkpoint_unchanged']
    assert report['elapsed_seconds']<=r.TOTAL_SECONDS and report['peak_allocated_mib']<=r.MAX_MIB
    assert r.r.digest(r.OUT/'brow_mean_gt.npy')==report['output_sha256']
    bank=dict(np.load(r.BASE/'evaluation_data.npz',allow_pickle=False))
    archive=np.load(r.BASE/'low_lr_rolling.npy',allow_pickle=False)
    gt=bank['target'][:,1:]
    predictions={label:np.load((r.OUT if label=='brow_mean_gt' else r.PRIOR)/(label+'.npy'),allow_pickle=False) for label in LABELS}
    np.testing.assert_array_equal(predictions['baseline'], archive[:,1:])
    mean=predictions['brow_mean_gt']
    hb=archive[:,:-1,10:30,141:146].astype(np.float64)
    gb=gt[:,:,:20,141:146].astype(np.float64)
    # Match the specified float64 addition order independently, without context_for.
    expected=(hb+(gb.mean(2,keepdims=True)-hb.mean(2,keepdims=True))).astype(np.float32)
    np.testing.assert_array_equal(mean[:,:,:20,141:146],expected)
    ids=[i for i in range(192) if i not in range(141,146)]
    np.testing.assert_array_equal(mean[:,:,:20,ids],predictions['baseline'][:,:,:20,ids])
    cb=mean[:,:,:20,141:146].astype(np.float64)
    mean_error=float(np.max(np.abs(cb.mean(2)-gb.mean(2))))
    shape_error=float(np.max(np.abs(np.diff(cb,axis=2)-np.diff(hb,axis=2))))
    assert mean_error<=r.TOL and shape_error<=r.TOL
    np.testing.assert_array_equal(predictions['brow_gt'][:,:,:20,141:146],gt[:,:,:20,141:146])
    np.testing.assert_array_equal(predictions['brow_gt'][:,:,:20,ids],predictions['baseline'][:,:,:20,ids])
    checks=a.metric_checks(bank,gt)
    old=r.read(r.PRIOR/'summary.json')
    result={'support':protocol['support'],'limitations':protocol['limitations'],
            'gain_ratio_definition':protocol['gain_ratio'],'conditions':{}}
    for label,pred in predictions.items():
        assert pred.shape==(5,19,34,192) and np.isfinite(pred).all()
        result['conditions'][label]={'global':a.metrics(pred,gt,bank),
            'chains':[{'start':start,'metrics':a.metrics(pred[ci:ci+1],gt[ci:ci+1],bank)} for ci,start in enumerate(r.r.STARTS)]}
        if label!='brow_mean_gt':
            assert result['conditions'][label]['global']==old['conditions'][label]['global']
    values=[result['conditions'][label] for label in LABELS]
    result['comparison']=comparison(*[v['global'] for v in values])
    result['chain_comparisons']=[{'start':start,**comparison(*[v['chains'][ci]['metrics'] for v in values])} for ci,start in enumerate(r.r.STARTS)]
    result['prefix_diagnostics']={'mean_max_abs_normalized_error':mean_error,
        'first_difference_max_abs_normalized_change':shape_error,
        'coefficient_ranges':{}}
    for label,pred in predictions.items():
        physical=pred[:,:,:20,141:146].astype(np.float64)*bank['face_std'][:5]+bank['face_mean'][:5]
        result['prefix_diagnostics']['coefficient_ranges'][label]={'min':float(physical.min()),'max':float(physical.max()),
            'fraction_below_zero':float(np.mean(physical<0)),'fraction_above_one':float(np.mean(physical>1))}
    r.write('summary.json',result)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(11,8),facecolor='white')
    selectors=[('眉毛 RMSE',lambda x:x['groups']['brow']['rmse']),
        ('全脸 RMSE',lambda x:x['face']['rmse']),
        ('眉毛均值偏差 MSE × 1000',lambda x:x['groups']['brow']['mean_bias_mse']*1000),
        ('手臂姿态 RMS（度）',lambda x:x['gesture']['arm_pose_rms_deg'])]
    for ax,(title,get) in zip(axes.flat,selectors):
        vals=[get(v['global']) for v in values]
        ax.bar(range(3),vals,color=['#85919d','#c99a42','#478ab8'])
        ax.set_xticks(range(3),NAMES); ax.set_title(title); ax.margins(y=.2)
        ax.grid(axis='y',alpha=.15); ax.spines[['top','right']].set_visible(False)
        for i,y in enumerate(vals): ax.text(i,y,f'{y:.4f}',ha='center',va='bottom')
    fig.suptitle('眉毛历史：只改平均值，能保留多少收益？',fontsize=16)
    fig.text(.5,.015,'五条已知链 · 95窗/条件 · 两组复用 + 一组新采样 · GT均值诊断，非可部署/闭环修复',ha='center')
    fig.tight_layout(rect=[0,.05,1,.95]); fig.savefig(r.OUT/'mean_vs_shape.png',dpi=160); plt.close(fig)
    r.validate_bindings(protocol)
    verification={'status':'PASS','new_windows':95,'reused_windows':190,'chain_condition_cases':15,
        'prior_baseline_array_exact':True,'prior_two_condition_global_metrics_exact':True,
        'target_means_verified':True,'within_prefix_differences_preserved':True,'non_target_prefix_exact':True,
        'metric_checks':checks,'model_source_input_hashes_unchanged':True,'within_budgets':True,
        'cpu_seconds':time.perf_counter()-started}
    r.write('verification.json',verification)
    print(__import__('json').dumps({'verification':verification,'comparison':result['comparison'],'prefix_diagnostics':result['prefix_diagnostics']},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=('analyze',)); parser.parse_args()
    analyze()
