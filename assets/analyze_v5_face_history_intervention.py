# -*- coding: utf-8 -*-
"""Independent CPU checks and metrics for E097 fixed-history interventions."""
import argparse
import json
import time

import run_v5_face_history_intervention as r
import analyze_v5_late_lr_pair as previous
import analyze_v5_late_lr_face_bias as face
import numpy as np
import torch
import matplotlib.pyplot as plt

OUT=r.OUT
NAMES={'baseline':'原自身历史','brow_gt':'仅眉毛GT','blink_gt':'仅眨眼GT','both_gt':'眉毛+眨眼GT'}


def metrics(pred, gt, bank):
    assert pred.shape==gt.shape and pred.shape[1:]==(19,34,192)
    flat_p,flat_g=pred.reshape(-1,34,192),gt.reshape(-1,34,192)
    physical=previous.b.score(flat_p,flat_g,bank)
    physical.pop('pass')
    physical['boundary_arm_jerk_ratio']=previous.ratio(physical['boundary_arm_jerk'],physical['gt_boundary_arm_jerk'])
    p,g=previous.b.rotations(pred,bank),previous.b.rotations(gt,bank)
    for group,ids in (('arm',previous.b.ARMS),('finger',previous.b.FINGERS)):
        pv,gv=previous.b.velocity(p[:,:,20:30]),previous.b.velocity(g[:,:,20:30])
        for name,n in (('speed',0),('jerk',2)):
            a,b=np.diff(pv,n=n,axis=2),np.diff(gv,n=n,axis=2)
            physical[group+'_'+name+'_ratio']=previous.ratio(previous.rms(a[...,ids,:]),previous.rms(b[...,ids,:]))
    fp=pred[:,:,20:30,141:].astype(np.float64)*bank['face_std']+bank['face_mean']
    fg=gt[:,:,20:30,141:].astype(np.float64)*bank['face_std']+bank['face_mean']
    d=face.decompose(fp.reshape(len(pred),190,51),fg.reshape(len(pred),190,51))
    overall=face.summarize(d,list(range(51)))
    assert abs(overall['rmse']-physical['face_rmse']) < 2e-8
    groups={name:face.summarize(d,ids) for name,ids in face.GROUPS.items()}
    other=[i for i in range(51) if i not in r.CONDITIONS['both_gt']]
    groups['other44']=face.summarize(d,other)
    return {'gesture':physical,'face':overall,'groups':groups,
        'coefficients':[{'index':i,**face.summarize(d,[i]),'chain_signed_mean_errors':d['signed_mean_error'][:,i].tolist()} for i in range(51)],
        'within_window_face_jerk_ratio':previous.ratio(previous.rms(np.diff(fp,n=3,axis=2)),previous.rms(np.diff(fg,n=3,axis=2)))}


def metric_checks(bank, gt):
    same=metrics(gt,gt,bank)
    assert same['face']['rmse']==0 and same['gesture']['arm_pose_rms_deg']<1e-9
    changed=gt.copy()
    for i in range(5):changed[:,:,20:30,141+i]+=.03/bank['face_std'][i]
    shift=metrics(changed,gt,bank)
    assert abs(shift['groups']['brow']['rmse']-.03)<1e-7
    assert abs(shift['face']['rmse']-.03*np.sqrt(5/51))<1e-7
    assert shift['gesture']['arm_pose_rms_deg']<1e-9
    return {'status':'PASS','cases':['identity physical motion/face','known .03 brow coefficient shift']}


def analyze():
    started=time.perf_counter();torch.set_num_threads(2)
    protocol,report=r.read(OUT/'protocol.json'),r.read(OUT/'report.json')
    assert report['status']=='COMPLETE_PENDING_OFFLINE_METRICS'
    assert r.sources()==protocol['source_hashes']
    assert r.r.cache_bindings()==protocol['cache_bindings']
    for rel,expected in protocol['input_hashes'].items():assert r.r.digest(r.ROOT/rel)==expected
    assert r.r.digest(protocol['checkpoint']['path'])==protocol['checkpoint']['sha256']
    assert report['model_calls']==76 and report['new_output_windows']==380 and report['parameter_updates']==0
    assert report['model_and_checkpoint_unchanged'] and report['elapsed_seconds']<=r.TOTAL_SECONDS
    assert report['peak_allocated_mib']<=r.MAX_MIB
    assert r.read(OUT/'baseline_replay.json')['status']=='PASS_EXACT'
    bank=dict(np.load(r.BASE/'evaluation_data.npz',allow_pickle=False))
    archived=np.load(r.BASE/'low_lr_rolling.npy',allow_pickle=False)
    gt=bank['target'][:,1:]
    checks=metric_checks(bank,gt);r.write('metric_checks.json',checks)
    baseline=np.load(OUT/'baseline.npy',allow_pickle=False)
    np.testing.assert_array_equal(baseline,archived[:,1:])
    result={'scope':protocol['limitations'],'support':protocol['support'],'conditions':{},'paired_changes':{}}
    for label,cols in r.CONDITIONS.items():
        assert report['conditions'][label]['seconds']<=r.STAGE_SECONDS
        path=OUT/(label+'.npy')
        assert r.r.digest(path)==report['conditions'][label]['output_sha256']
        pred=np.load(path,allow_pickle=False)
        assert pred.shape==(5,19,34,192) and np.isfinite(pred).all()
        for oi,i in enumerate(range(1,20)):
            context=r.context_for(bank['target'][:,i],archived[:,i-1,10:30],label)
            np.testing.assert_array_equal(pred[:,oi,:20],context[:,:20])
            unmodified=[c for c in range(192) if c not in [141+j for j in cols]]
            np.testing.assert_array_equal(pred[:,oi,:20,unmodified],baseline[:,oi,:20,unmodified])
        row={'global':metrics(pred,gt,bank),'chains':[{'start':start,'metrics':metrics(pred[ci:ci+1],gt[ci:ci+1],bank)} for ci,start in enumerate(r.r.STARTS)]}
        diff=(pred[:,:,20:30,141:].astype(np.float64)-baseline[:,:,20:30,141:].astype(np.float64))*bank['face_std']
        row['output_change_vs_baseline']={'physical_face_rmse':previous.rms(diff),
            'by_group':{g:previous.rms(diff[...,ids]) for g,ids in face.GROUPS.items()},
            'arm_pose_rms_deg':metrics(pred,baseline,bank)['gesture']['arm_pose_rms_deg']}
        result['conditions'][label]=row
    base=result['conditions']['baseline']['global']
    for label in r.CONDITIONS:
        value=result['conditions'][label]['global']
        result['paired_changes'][label]={'face_mse_delta':value['face']['mse']-base['face']['mse'],
            'face_rmse_percent':100*(value['face']['rmse']/base['face']['rmse']-1),
            'arm_pose_rms_percent':100*(value['gesture']['arm_pose_rms_deg']/base['gesture']['arm_pose_rms_deg']-1),
            'groups':{g:{'rmse_percent':100*(value['groups'][g]['rmse']/base['groups'][g]['rmse']-1),
                'mse_delta':value['groups'][g]['mse']-base['groups'][g]['mse'],
                'mean_bias_mse_delta':value['groups'][g]['mean_bias_mse']-base['groups'][g]['mean_bias_mse']} for g in base['groups']}}
    def interaction(get):
        c=result['conditions']
        return get(c['both_gt']['global'])-get(c['brow_gt']['global'])-get(c['blink_gt']['global'])+get(c['baseline']['global'])
    result['factorial_interaction']={'definition':'Y_both-Y_brow-Y_blink+Y_baseline, on MSE; conditional descriptive interaction, not significance.',
        'face_mse':interaction(lambda x:x['face']['mse']),
        'group_mse':{g:interaction(lambda x,g=g:x['groups'][g]['mse']) for g in base['groups']}}
    r.write('summary.json',result)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(12,8),facecolor='white')
    selectors=[(lambda x:x['groups']['brow']['rmse'],'眉毛系数 RMSE'),(lambda x:x['groups']['blink']['rmse'],'眨眼系数 RMSE'),
               (lambda x:x['groups']['other44']['rmse'],'其余44维系数 RMSE'),(lambda x:x['gesture']['arm_pose_rms_deg'],'手臂姿态 RMS（度）')]
    for ax,(get,title) in zip(axes.flat,selectors):
        values=[get(result['conditions'][k]['global']) for k in r.CONDITIONS]
        ax.bar(range(4),values,color=['#85919d','#478ab8','#c99a42','#b95e81'])
        ax.set_xticks(range(4),[NAMES[k] for k in r.CONDITIONS],rotation=15)
        ax.set_title(title);ax.margins(y=.2);ax.grid(axis='y',alpha=.15);ax.spines[['top','right']].set_visible(False)
        for i,y in enumerate(values):ax.text(i,y,f'{y:.3f}',ha='center',va='bottom',fontsize=10)
    fig.suptitle('固定模型与其他历史：只替换眉毛 / 眨眼历史',fontsize=16)
    fig.text(.5,.015,'同五条已知链 · 每条件95窗 · 固定噪声与原归档前缀 · 无更新/平滑 · 独立窗口干预，非连续修复效果',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.05,1,.95]);fig.savefig(OUT/'intervention_comparison.png',dpi=160);plt.close(fig)
    r.write('verification.json',{'status':'PASS','bitwise_replay_windows':95,'verified_output_windows':380,
        'chain_condition_cases':20,'every_prefix_checked':True,'non_target_prefix_exact':True,
        'input_hashes_unchanged':True,'model_and_checkpoint_unchanged':True,'within_budgets':True,
        'metric_checks':checks,'no_cross_window_derivative_or_closed_loop_claim':True,'cpu_seconds':time.perf_counter()-started})
    print(json.dumps({'verification':r.read(OUT/'verification.json'),'paired_changes':result['paired_changes']},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('analyze',))
    parser.parse_args();analyze()
