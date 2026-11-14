"""Export completed signed-amplitude scalars; no physical/data/model evaluation."""
import json
import os
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v2/analysis'
def main():
    start=time.monotonic();fact=json.loads((P/'analysis_result.json').read_text('utf-8'))
    assert fact['H_P_DEFICIT_ONLY'] is False
    os.environ['MPLCONFIGDIR']=str(P/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(11,8),layout='constrained');grid=fig.add_gridspec(2,2,height_ratios=[1.15,1])
    ax=fig.add_subplot(grid[0,:]);a=fig.add_subplot(grid[1,0]);b=fig.add_subplot(grid[1,1])
    values=fact['all_five_source_UO'];x=list(range(5));w=.3
    ax.bar([t-w/2 for t in x],[v['delta_U']*1000 for v in values],w,color='#4179a5',label='Change in deficit contribution U')
    ax.bar([t+w/2 for t in x],[v['delta_O']*1000 for v in values],w,color='#c7772f',label='Change in excess contribution O')
    ax.scatter(x,[v['original_delta_J']*1000 for v in values],marker='D',s=30,color='#222222',zorder=4,label='Original absolute error: change in J')
    ax.axhline(0,color='#555555',linewidth=.7);ax.set_xticks(x,[v['source'].replace('val_chain_','')for v in values])
    ax.set_ylabel('D10 - D00 cold left-arm error contribution (mrad)')
    ax.set_title('Frozen deficit-only explanation refuted at 00000, 01000 and 03000',loc='left',fontsize=12)
    ax.set_xlabel('All five sources, each averaging two seeds and the first three original blocks')
    ax.set_ylim(-10,14);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend(fontsize=8,ncols=3,loc='upper center')
    for dest,group,label in [(a,'left_arm','Left arm'),(b,'right_arm','Right arm')]:
        rows=[v for v in fact['group_summaries']if v['group']==group];y=list(range(4))
        dest.barh(y,[-1000*v['deficit_mean']for v in rows],color='#4179a5',label='Deficit U, drawn left')
        dest.barh(y,[1000*v['excess_mean']for v in rows],color='#c7772f',label='Excess O, drawn right')
        dest.scatter([1000*v['signed_error_mean']for v in rows],y,color='#222222',marker='D',s=22,zorder=4,label='Mean signed error O - U')
        dest.axvline(0,color='#555555',linewidth=.7);dest.set_yticks(y,[v['alias']+(' (carried)'if v['track']=='EE'else'')for v in rows]);dest.invert_yaxis()
        dest.set_title(label+': full60, complete ten-case means',loc='left',fontsize=11)
        dest.set_xlabel('Amplitude error contributions (mrad)');dest.grid(axis='x',alpha=.2);dest.set_axisbelow(True)
    handles,labels=a.get_legend_handles_labels();fig.legend(handles,labels,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.045),ncols=3)
    fig.suptitle('Local excess and full-sequence deficit are different supports; no quality admission',fontsize=12)
    assert not (P/'signed_support_result_final.svg').exists()
    fig.savefig(P/'signed_support_result_final.svg',bbox_inches='tight');fig.savefig(P/'signed_support_result_final.png',dpi=170,bbox_inches='tight');plt.close(fig)
    result=dict(status='EXPORTED_COMPLETED_SCALARS_NOT_NEW_MEASUREMENT',wall_seconds=time.monotonic()-start,model_arrays_GT_physical_metric_Q_calls=0)
    with (P/'plot_final_receipt.json').open('x',encoding='utf-8')as f:json.dump(result,f,indent=2)
    print(json.dumps(result))
if __name__=='__main__':main()
