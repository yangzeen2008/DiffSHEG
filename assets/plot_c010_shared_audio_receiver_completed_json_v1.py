"""Scientific figure from completed scalar archives; no new measurements."""
import csv
import json
import os
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_shared_audio_receiver_CPU_20261109_v1/analysis'

def main():
    start=time.monotonic();assert not (P/'frontend_receiver_contrasts_and_costs.svg').exists()
    os.environ['MPLCONFIGDIR']=str(P/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    with (P/'all_five_source_causal_contrasts.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    fact=json.loads((P/'scientific_summary.json').read_text('utf-8'))
    panels=json.loads((P/'six_pair_summary.json').read_text('utf-8'))
    aliases=json.loads((P.parent/'evidence/quality_decision/index.json').read_text('utf-8'))['aliases']
    fig,(ax,bx)=plt.subplots(2,1,figsize=(10,8),layout='constrained',gridspec_kw={'height_ratios':[1.15,1]})
    width=.23;x=list(range(5))
    for off,key,label,color in [(-width,'P','Recipient branch: D10 - D00','#bd6115'),(0,'F','Shared features: D01 - D00','#287bac'),(width,'interaction','Interaction','#8e77aa')]:
        ax.bar([v+off for v in x],[1000*float(r[key]) for r in rows],width,label=label,color=color)
    ax.scatter(x,[1000*float(r['total']) for r in rows],color='#202020',marker='D',s=28,label='Total: D11 - D00',zorder=4)
    ax.axhline(0,color='#555555',linewidth=.7);ax.set_xticks(x,[r['source'].replace('val_chain_','') for r in rows])
    ax.set_ylabel('Left amplitude absolute-error contrast (mrad)')
    ax.set_xlabel('Source (two fixed generation seeds averaged)')
    status='supported' if fact['H_private_sign'] else 'refuted'
    ax.set_title('Frozen private-branch signature (+,+,+,+,-): '+status+' ('+str(fact['matching_sign_sources'])+'/5 match)',loc='left',fontsize=11)
    ax.legend(fontsize=8,ncols=2);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    y=list(range(len(panels)));left=[0]*len(y)
    for key,label,color in [('improvements','Improved','#4e9274'),('regressions','Regressed','#bd4d4d'),('equal','Equal','#bcbcbc')]:
        vals=[r[key] for r in panels];bx.barh(y,vals,left=left,label=label,color=color)
        for i,(v,l) in enumerate(zip(vals,left)):
            if v:bx.text(l+v/2,i,str(v),ha='center',va='center',fontsize=8,color='white' if key!='equal' else '#252525')
        left=[a+b for a,b in zip(left,vals)]
    labels=[aliases[r['candidate_track']]+' / '+aliases[r['baseline_track']]+(' (carried)' if r['comparison']=='AA_vs_EE' else '') for r in panels]
    bx.set_yticks(y,labels);bx.invert_yaxis();bx.set_xlim(0,2890);bx.set_xlabel('Original cost coordinates per comparison (all 2890 retained)')
    bx.set_title('All six full-quality gates: '+('REGRESSION_STOP' if fact['all_six_regression_stop'] else 'see archived individual gates'),loc='left',fontsize=12)
    bx.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5));bx.legend(ncols=3,fontsize=8,loc='lower right')
    fig.suptitle('Finite fixed-interface effects; no intrinsic component blame or quality admission',fontsize=12)
    fig.savefig(P/'frontend_receiver_contrasts_and_costs.svg');fig.savefig(P/'frontend_receiver_contrasts_and_costs.png',dpi=170);plt.close(fig)
    receipt=dict(status='EXPORTED_COMPLETED_JSON_SCALARS_NOT_NEW_MEASUREMENT',wall_seconds=time.monotonic()-start,
        new_model_motion_array_GT_or_Q_calls=0,source_means_not_independent_population_replicates=True)
    with (P/'plot_receipt.json').open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt))

if __name__=='__main__':main()
