# -*- coding: utf-8 -*-
"""Plot physical summaries from the completed CPU-reviewed actual ablation."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p
NS='logs/e290_reconstruction_trial_review_20261014';ARM='original_plus_rollout_reconstruction'

def main():
    path=NS+'/author_review_v1.json';r=json.loads((ROOT/path).read_bytes());p.require(r['status']=='AUTHOR_REVIEW_COMPLETE_REAL_RECONSTRUCTION_TWO_UPDATE_TRIAL' and r['new_optimizer_updates']==2,'Actual completed and CPU-reviewed result')
    for key in ('raw_binding','old_raw_binding','full_saved_inference_weight_binding'):p.require(p.snapshot(r[key]['path'])['binding']==r[key],'Actual raw and inference weight bindings retained')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    p.require('torch' not in sys.modules and 'models' not in sys.modules,'Plot reads only saved physical summaries')
    modes=('cold_start','self_history');stages=('initial','original_only','original_plus_rollout',ARM);labels=['Initial E9','CFM baseline: 2 updates','Full8 rollout: 2 updates','Reconstruction rollout: 2 updates'];colors=['#64748b','#2563eb','#d97706','#059669']
    data={x['mode']:x['stages'] for x in r['physical_descriptions']}
    panels=[('Whole-body pose RMS (degrees)',lambda d:d['pose_RMS_degrees'],False),('Output gesture jerk RMS / GT',lambda d:d['jerk_energy']['gesture']['own_RMS_over_GT'],True),('Right-finger activity / GT',lambda d:d['physical_activity']['gesture_pairwise_rms_radians']['right_fingers']['ratio'],True),('Right-arm pose RMS (degrees)',lambda d:d['right_arm_pose_RMS_degrees'],False),('Output face jerk RMS / GT',lambda d:d['jerk_energy']['face']['own_RMS_over_GT'],True),('Face activity / GT',lambda d:d['physical_activity']['face_temporal_std_coefficients']['face']['ratio'],True)]
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained')
    for ax,(title,extract,is_ratio) in zip(axes.ravel(),panels):
        for i,(stage,label,color) in enumerate(zip(stages,labels,colors)):
            values=[extract(data[m][stage]) for m in modes];bars=ax.bar([k+(i-1.5)*.19 for k in range(2)],values,width=.18,color=color,label=label)
            for bar,v in zip(bars,values):ax.annotate(f'{v:.2f}',(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7)
        if is_ratio:ax.axhline(1,color='#334155',linestyle='--',linewidth=1)
        ax.set_ylim(0,ax.get_ylim()[1]*1.15);ax.set_xticks([0,1],['Cold start','Own-history continuation']);ax.set_title(title,fontsize=10);ax.set_ylabel('Ratio (GT = 1)' if is_ratio else 'Degrees');ax.spines[['top','right']].set_visible(False)
    handles,names=axes[0,0].get_legend_handles_labels();fig.legend(handles,names,loc='outside lower center',ncols=2,frameon=False,fontsize=9)
    fig.suptitle('Reconstruction-only rollout: local two-update ablation\nSame Scott clip and seed; baseline/full8 are frozen historical references',fontsize=13)
    out=ROOT/NS;fig.savefig(out/'reconstruction_ablation_v1.png',dpi=220);fig.savefig(out/'reconstruction_ablation_v1.pdf');plt.close(fig)
    receipt=dict(status='ACTUAL_RECONSTRUCTION_ABLATION_FIGURE_EXPORTED',source_binding=p.snapshot('assets/plot_e290_reconstruction_ablation_v1.py')['binding'],review_binding=p.snapshot(path)['binding'],figure_bindings=[p.snapshot(NS+'/reconstruction_ablation_v1.'+x)['binding'] for x in ('png','pdf')],scope='Four actual saved stages, two overlapping local modes; frozen historical controls, no significance or generalization claim',GT1_line='Reference only, no new quality threshold',optimizer_updates=0,GPU=False,independent_review=False)
    with (out/'figure_receipt_v1.json').open('x',encoding='utf8') as f:json.dump(receipt,f,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=receipt['status'],binding=p.snapshot(NS+'/figure_receipt_v1.json')['binding'])))

if __name__=='__main__':main()
