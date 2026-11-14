"""Layout-only revision of the saved-data figure; v1 assets stay intact."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_feedback_results_draft_CPU_20261102'


def binding(p):
    p=Path(p);data=p.read_bytes()
    return dict(path=str(p),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def main():
    assert not (OUT/'layout_revision_v2.json').exists()
    source=binding(OUT/'figure_data_v1.json')
    rows=json.loads(Path(source['path']).read_text('utf8'))['rows']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,
                         'svg.fonttype':'none','pdf.fonttype':42})
    fields=('amplitude_absolute_GT_error_cm','position_MSE_cm2','local_arm_jerk_energy_rad2_per_frame6')
    bins=tuple('steps_'+str(s+1)+'_'+str(s+10) for s in (0,10,20,30,40))
    terms=('arm','shared','interaction','total')
    colors=dict(arm='#0072B2',shared='#D55E00',interaction='#009E73',total='#333333')
    labels=dict(arm='Arm output U',shared='Shared Spine P',interaction='Arm-Spine interaction',total='Full arm-input effect')
    ylabels=('Amplitude error change (cm)','Position MSE change (cm$^2$)',
             'Local jerk energy change\n'+r'($10^{-3}$ rad$^2$/frame$^6$)')
    fig,axes=plt.subplots(3,2,figsize=(11.8,8.4),sharex=True)
    positions=np.arange(5)
    for col,model in enumerate(('control','low_lr')):
        axes[0,col].set_title('Original-LR E14' if model=='control' else 'Low-LR E14')
        for ri,field in enumerate(fields):
            ax=axes[ri,col];scale=1000 if ri==2 else 1
            for term in terms:
                if ri==2 and term in ('shared','interaction'):continue
                dd=[next(r for r in rows if r['model']==model and r['field']==field and r['term']==term and r['step_bin']==b) for b in bins]
                ax.fill_between(positions,[r['minimum']*scale for r in dd],[r['maximum']*scale for r in dd],color=colors[term],alpha=.10,linewidth=0)
                ax.plot(positions,[r['mean']*scale for r in dd],color=colors[term],label=labels[term],linewidth=1.8,
                        linestyle='--' if term=='total' else '-',marker='o' if term=='arm' else None,markersize=3)
            ax.axhline(0,color='#777777',linewidth=.8);ax.grid(axis='y',alpha=.18)
            ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
            ax.set_xticks(positions);ax.set_xticklabels(('1-10','11-20','21-30','31-40','41-50'))
            if col==0:ax.set_ylabel(ylabels[ri])
            if ri==2:ax.set_xlabel('Original RK4 step bin')
    handles,legendlabels=axes[0,0].get_legend_handles_labels()
    fig.suptitle('Arm-input feedback: output routes and metric tradeoffs',y=.985,fontsize=14)
    fig.legend(handles,legendlabels,loc='upper center',bbox_to_anchor=(.5,.956),ncol=4,frameon=False,fontsize=10)
    fig.text(.5,.025,'Wayne111 / seed1234 / right hand 40:50 / fixed own carry. Lines: context mean; bands: observed min-max, not confidence intervals.',ha='center',fontsize=8.2)
    fig.text(.5,.008,'Saved algebraic diagnostics only. Shared Spine and interaction are exactly zero for the local-arm metric by definition.',ha='center',fontsize=8.2)
    fig.subplots_adjust(left=.10,right=.98,bottom=.105,top=.88,hspace=.28,wspace=.23)
    artifacts=[]
    for suffix in ('png','pdf','svg'):
        dest=OUT/('arm_output_routes_v2.'+suffix);assert not dest.exists()
        fig.savefig(dest,dpi=180,facecolor='white');artifacts.append(binding(dest))
    plt.close(fig)
    assert binding(source['path'])==source
    receipt=dict(status='COMPLETE_LAYOUT_ONLY_V2_SAME_SAVED_DATA',reason='Shorten overlapping long local-jerk axis label; clarify interaction legend and metric title',
                 source_data=source,script=binding(Path(__file__)),artifacts=artifacts,v1_preserved=True,
                 new_model_calls=0,new_scores=0,parameter_updates=0)
    with (OUT/'layout_revision_v2.json').open('x',encoding='utf8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(status=receipt['status'],data_sha256=source['sha256']),ensure_ascii=False))


if __name__=='__main__':main()
