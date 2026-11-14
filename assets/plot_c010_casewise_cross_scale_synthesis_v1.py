"""Scientific export of completed casewise scalar coordinates only."""
import csv
import json
import os
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_casewise_cross_scale_synthesis_JSON_20261109_v1'
def main():
    start=time.monotonic();os.environ['MPLCONFIGDIR']=str(P/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    with (P/'all_320_casewise_cross_scale_rows.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
    colours=dict(zip(['val_chain_%05d'%x for x in (0,1000,2000,3000,4000)],['#4477aa','#ee7733','#228833','#aa3377','#777777']))
    fig,axes=plt.subplots(1,2,figsize=(11,5.5),layout='constrained')
    for ax,group,label in zip(axes,('left_arm','right_arm'),('Left arm','Right arm')):
        chosen=[x for x in rows if x['track']=='AE'and x['group']==group];assert len(chosen)==10
        xs=[float(x['cold_mean_signed_error'])*1000 for x in chosen];ys=[float(x['full_signed_error'])*1000 for x in chosen]
        lowx=min(0,min(xs))-10;highx=max(0,max(xs))+10;lowy=min(0,min(ys))-20;highy=max(0,max(ys))+20
        ax.add_patch(Rectangle((0,lowy),highx,-lowy,facecolor='#f8e8d5',edgecolor='none',zorder=0))
        for x,u,v in zip(chosen,xs,ys):
            ax.scatter(u,v,c=colours[x['source']],marker='o'if x['seed']=='1234'else's',s=45,edgecolors='white',linewidths=.6,zorder=3)
            if group=='left_arm'and u>0 and v<0:ax.annotate(x['source'].replace('val_chain_','')+'/'+x['seed'],(u,v),xytext=(4,5),textcoords='offset points',fontsize=7)
        count=sum(u>0 and v<0 for u,v in zip(xs,ys))
        ax.axhline(0,color='#555555',linewidth=.7);ax.axvline(0,color='#555555',linewidth=.7)
        ax.set_xlim(lowx,highx);ax.set_ylim(lowy,highy);ax.set_title(label+': '+str(count)+'/10 cold-over / full-under cases',loc='left',fontsize=11)
        ax.set_xlabel('Mean signed error of first three blocks (mrad)');ax.set_ylabel('Full60 signed amplitude error (mrad)')
        ax.grid(alpha=.2);ax.set_axisbelow(True)
    handles=[Line2D([0],[0],color=c,marker='o',linestyle='',label=k.replace('val_chain_',''))for k,c in colours.items()]
    handles.extend([Line2D([0],[0],color='#222222',marker=m,linestyle='',label='seed '+str(seed))for seed,m in [(1234,'o'),(4321,'s')]])
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.08),ncols=7,fontsize=8)
    fig.suptitle('D10 same-case support conflict: shaded quadrant is local excess with full-sequence deficit',fontsize=11)
    assert not (P/'same_case_support_conflict.svg').exists()
    fig.savefig(P/'same_case_support_conflict.svg',bbox_inches='tight');fig.savefig(P/'same_case_support_conflict.png',dpi=160,bbox_inches='tight');plt.close(fig)
    with (P/'plot_receipt.json').open('x',encoding='utf-8')as f:json.dump(dict(status='COMPLETED_SCALAR_EXPORT_NOT_NEW_MEASUREMENT',wall_seconds=time.monotonic()-start,
        complete_analysis_case_count=40,plotted_prespecified_D10_cases_per_arm=10,all_other_cases_and_original_groups_retained_in_CSV=True,new_arrays_GT_physical_models_Q_calls=0),f,indent=2)
    print('Completed scalar scatter export; no new measurement')
if __name__=='__main__':main()
