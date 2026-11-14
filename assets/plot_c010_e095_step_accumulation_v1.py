"""Scientific figure from already audited actual-node measurements."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_step_accumulation_CPU_20261102'


def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    assert read(OUT/'independent_readback_v1.json')['status']=='PASS'
    rows=read(OUT/'node_energies_v1.json')['records'];result=read(OUT/'step_accumulation_result_v1.json')
    source=read(ROOT/'logs/c010_e095_own_path_20261102/own_path_result_v1.json')
    values=lambda model,region:np.array([r['energy'] for r in rows if r['model']==model and r['window']==3 and r['phase']=='conditioned_interior' and r['region']==region])
    colors=dict(e9='#3a628e',control='#c33b42',low_lr='#28826d');labels=dict(e9='E9',control='E14 original LR',low_lr='E14 low LR')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    steps=np.arange(51)
    for model in colors:ax[0,0].semilogy(steps,values(model,'right_arm'),label=labels[model],color=colors[model],linewidth=2)
    ax[0,0].set(title='A. Actual RK4 nodes: right arm, last window',xlabel='Completed solver steps (t: 1 to 0)',ylabel='Local frame-jerk energy (log scale)');ax[0,0].legend(frameon=False)
    joint_colors=['#8b91a0','#d29231','#844991','#258b99']
    for name,color in zip(('RShoulder','RArm','RArm1','RHand'),joint_colors):
        contribution=(values('control',name)-values('e9',name))/4
        ax[0,1].plot(steps,contribution,label=name,color=color,linewidth=1.7)
    ax[0,1].plot(steps,values('control','right_arm')-values('e9','right_arm'),label='Right-arm total',color='#20232c',linewidth=2.2)
    ax[0,1].axhline(0,color='#a8adb4',linewidth=.8);ax[0,1].axvline(10,color='#adb4bd',linestyle='--',linewidth=.8)
    ax[0,1].set(title='B. Original-LR excess over E9: joint contributions',xlabel='Completed solver steps',ylabel='Energy excess (joint / 4)');ax[0,1].legend(frameon=False,ncol=2,fontsize=8)
    blocks=[r for r in result['blocks'] if r['model']=='control' and r['window']==3 and r['phase']=='conditioned_interior' and r['region']=='right_arm']
    x=np.arange(5);self_values=[r['self_term_difference'] for r in blocks];align=[r['alignment_term_difference'] for r in blocks];total=[r['excess_change'] for r in blocks]
    ax[1,0].bar(x-.17,self_values,.32,label='Squared jerk-increment difference',color='#8d99aa')
    ax[1,0].bar(x+.17,align,.32,label='Alignment-term difference',color='#bd666c')
    ax[1,0].plot(x,total,'ko-',markersize=4,label='Net excess change',linewidth=1)
    ax[1,0].axhline(0,color='#a8adb4',linewidth=.8);ax[1,0].set_xticks(x,['1–10','11–20','21–30','31–40','41–50'])
    ax[1,0].set(title='C. Exact step-energy identity, fixed 10-step blocks',xlabel='Actual solver steps',ylabel='Change in E14-minus-E9 energy');ax[1,0].legend(frameon=False,fontsize=8)
    for i,model in enumerate(colors):
        vals=[]
        for region in ('left_arm','right_arm'):
            row=next(r for r in source['actual_output_pooled'] if r['model']=='control' and r['phase']=='conditioned_interior' and r['region']==region) if model=='e9' else next(r for r in source['actual_output_pooled'] if r['model']==model and r['phase']=='conditioned_interior' and r['region']==region)
            vals.append(row['baseline_energy'] if model=='e9' else row['candidate_energy'])
        ax[1,1].bar(np.arange(2)+(i-1)*.24,vals,.22,color=colors[model],label=labels[model])
    ax[1,1].set_xticks([0,1],['Left arm','Right arm']);ax[1,1].set(title='D. Final output: all 3 conditioned windows',ylabel='Local frame-jerk energy');ax[1,1].legend(frameon=False,fontsize=8)
    fig.suptitle('One exposed TRAIN case, Wayne111 / seed1234 — saved actual trajectories, no new sampling',fontsize=12)
    for suffix in ('png','pdf'):
        path=OUT/('actual_step_accumulation_v1.'+suffix);assert not path.exists();fig.savefig(path,dpi=180)
    plt.close(fig)
    with (OUT/'figure_receipt_v1.json').open('x',encoding='utf8') as f:json.dump(dict(status='COMPLETE_FROM_AUDITED_SAVED_READOUTS',model_calls=0,labels_read=0,parameter_updates=0),f,indent=2)
    print(str(OUT/'actual_step_accumulation_v1.png'))


if __name__=='__main__':main()
