"""Summarize a completed benchmark without loading models or using a GPU."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run_v5_memorization_benchmark as benchmark

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/memorization_benchmark_v2"


def main(OUT=OUT, parent_dir=None, tracking_dir=None):
    report = json.loads((OUT/"report.json").read_text(encoding="utf-8"))
    assert report["status"] in ("BOUNDED_BENCHMARK_COMPLETE_NOT_PRODUCTION","BOUNDED_CONTINUATION_COMPLETE_NOT_PRODUCTION","BOUNDED_CONTINUATION_TIME_CAP_SEEN_SAVED")
    tracking=None
    if tracking_dir is not None:
        assert report['heldout'] is None
        tracking=json.loads((tracking_dir/'report.json').read_text())
        assert tracking['status']=='FIXED_MODEL_TRACKING_COMPLETE_NO_UPDATES'
        assert tracking['checkpoint_sha256']==report['checkpoint_sha256']
        assert tracking['model_state_sha256']==report['final_state_sha256']
        report['heldout']=tracking['evaluation']
    history = report["history"]
    training = [json.loads(line) for line in (OUT/"training.jsonl").read_text().splitlines()]
    if parent_dir is not None:
        parent=json.loads((parent_dir/'report.json').read_text(encoding='utf-8'))
        assert parent['updates']==history[0]['step']
        assert parent['history'][-1]==history[0]
        history=parent['history'][:-1]+history
        training=[json.loads(line) for line in (parent_dir/'training.jsonl').read_text().splitlines()]+training
        assert [r['step'] for r in training]==list(range(1,report['updates']+1))
    plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False,
        "font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    ax=axes[0,0]
    steps=np.array([r['step'] for r in training])
    vals=np.array([r['losses']['loss_model_pred'] for r in training])
    if len(vals)>=32:
        ax.plot(steps[31:],np.convolve(vals,np.ones(32)/32,mode='valid'),color='#7a92b2',label='训练主损失（32步均值）')
    ax.plot([r['step'] for r in history],[r['fixed_bridge_losses']['loss_model_pred'] for r in history],
        'o-',color='#293f69',label='固定噪声桥主损失')
    ax.set_yscale('log');ax.set_title('是否确实学到了这些动作');ax.set_ylabel('主 FM loss（对数轴）');ax.legend(fontsize=9)
    specs=[(axes[0,1],'arm_jerk_ratio','窗口内部抖动','手臂 jerk / GT',1),
           (axes[1,0],'arm_pose_rms_deg','姿态复现误差','手臂角误差 RMS / 度',None),
           (axes[1,1],'arm_excursion_ratio','减抖是否伴随动作缩小','窗口内手臂幅度 / GT',1)]
    for ax,key,title,ylabel,reference in specs:
        for mode,color,label in [('teacher','#426db5','真实历史'),('rolling','#d75c7b','自身历史')]:
            ax.plot([r['step'] for r in history],[r['means'][mode][key] for r in history],'o-',color=color,label=label)
        if reference is not None:ax.axhline(reference,color='#849b83',ls='--',label='GT参照')
        if key=='arm_jerk_ratio':ax.axhline(1.5,color='#b79855',ls=':',label='预设能力筛线 1.5×')
        if key=='arm_excursion_ratio':ax.axhline(.8,color='#b79855',ls=':',label='幅度保留筛线 80%')
        ax.set_title(title);ax.set_ylabel(ylabel);ax.set_yscale('log');ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.set_xlabel('参数更新次数');ax.grid(alpha=.16)
    initialization='同一模型与Adam连续训练' if parent_dir is not None else '全新初始化'
    fig.suptitle(f'v5 小规模能力测试：16个已见训练窗口\n{initialization} · 两条链 × 两个种子 · RK4/50 · 无后处理',fontsize=15)
    fig.savefig(OUT/'learning_curves.png',dpi=160)
    plt.close(fig)
    rows=[]
    for split,record in [('seen',history[-1]),('heldout_train',report['heldout'])]:
        if record is None:continue
        for row in record['cases']:
            rows.append({'split':split,**row})
    data={'updates':report['updates'],'seconds':report['seconds'],
          'seen_final':history[-1]['means'],'heldout_final':report['heldout']['means'] if report['heldout'] else None,
          'seen_pass_counts':{m:sum(r['metrics']['pass'] for r in history[-1]['cases'] if r['mode']==m) for m in ('teacher','rolling')},
          'heldout_pass_counts':{m:sum(r['metrics']['pass'] for r in report['heldout']['cases'] if r['mode']==m) for m in ('teacher','rolling')} if report['heldout'] else None,
          'fixed_main_loss_start':history[0]['fixed_bridge_losses']['loss_model_pred'],
          'fixed_main_loss_final':history[-1]['fixed_bridge_losses']['loss_model_pred'],
          'per_case':rows}
    if parent_dir is not None:
        data.update(additional_updates=report['additional_updates'],stop_reason=report['stop_reason'],
            parent_updates=parent['updates'],heldout_note='Previously observed train holdout; tracking only, not independent confirmation.')
    if tracking is not None:data.update(tracking_completed_separately=True,tracking_seconds=tracking['seconds'])
    bank=dict(np.load(OUT/'data.npz',allow_pickle=False))
    later=[]
    group_diagnostics=[]
    for split in (('seen','heldout_train') if report['heldout'] else ('seen',)):
        output_dir=tracking_dir if split=='heldout_train' and tracking is not None else OUT
        outputs=np.load(output_dir/f"{split}_step{report['updates']:04d}_outputs.npz",allow_pickle=False)
        for seed in benchmark.SEEDS:
            for mode in ('teacher','rolling'):
                for chain in range(2):
                    later.append({'split':split,'seed':seed,'mode':mode,'chain':chain,
                        'metrics':benchmark.score(outputs[f'{mode}_{seed}'][1:,chain],outputs['target'][1:,chain],bank)})
                    pv=benchmark.velocity(benchmark.rotations(outputs[f'{mode}_{seed}'][:,chain],bank)[:,20:30])
                    gv=benchmark.velocity(benchmark.rotations(outputs['target'][:,chain],bank)[:,20:30])
                    pj,gj=np.diff(pv,n=2,axis=1),np.diff(gv,n=2,axis=1)
                    for group,joints in [('arms',benchmark.ARMS),('fingers',benchmark.FINGERS),
                        ('torso',[j for j in range(47) if j not in benchmark.ARMS+benchmark.FINGERS])]:
                        pred_rms=float(np.sqrt(np.mean(pj[:,:,joints]**2)))
                        gt_rms=float(np.sqrt(np.mean(gj[:,:,joints]**2)))
                        group_diagnostics.append({'split':split,'seed':seed,'mode':mode,'chain':chain,
                            'group':group,'jerk':pred_rms,'gt_jerk':gt_rms,'ratio':pred_rms/max(gt_rms,1e-8)})
    data['later_seven_windows_sensitivity']=later
    data['later_window_note']='Descriptive check excluding the shared first window; primary frozen gates still use all eight windows.'
    data['posthoc_joint_group_jerk']=group_diagnostics
    data['posthoc_group_note']='Descriptive joint-group check only. No new thresholds or changes to the frozen arm-based gate.'
    group_progress=[]
    for record in history:
        path=OUT/f"seen_step{record['step']:04d}_outputs.npz"
        if not path.exists() and parent_dir is not None:path=parent_dir/path.name
        archived=np.load(path,allow_pickle=False)
        for mode in ('teacher','rolling'):
            values={'arms':[],'fingers':[]}
            for seed in benchmark.SEEDS:
                for chain in range(2):
                    pv=benchmark.velocity(benchmark.rotations(archived[f'{mode}_{seed}'][:,chain],bank)[:,20:30])
                    gv=benchmark.velocity(benchmark.rotations(archived['target'][:,chain],bank)[:,20:30])
                    pj,gj=np.diff(pv,n=2,axis=1),np.diff(gv,n=2,axis=1)
                    for group,joints in [('arms',benchmark.ARMS),('fingers',benchmark.FINGERS)]:
                        values[group].append(float(np.sqrt(np.mean(pj[:,:,joints]**2))/max(np.sqrt(np.mean(gj[:,:,joints]**2)),1e-8)))
            group_progress.append({'step':record['step'],'mode':mode,
                **{group:float(np.mean(v)) for group,v in values.items()}})
    data['posthoc_joint_group_progress']=group_progress
    (OUT/'summary.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in data.items() if k not in ('per_case','later_seven_windows_sensitivity','posthoc_joint_group_jerk','posthoc_joint_group_progress')},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--parent-dir',type=Path)
    parser.add_argument('--tracking-dir',type=Path)
    args=parser.parse_args()
    main(args.output_dir,args.parent_dir,args.tracking_dir)
