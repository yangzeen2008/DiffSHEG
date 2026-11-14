"""Correct shared-x display orientation; preserve original v1 evidence."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'logs/c010_E32_stage_trace_20261026'
    v=json.loads((out/'scalar_readback_and_all50_v1.json').read_text('utf8'))
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True,constrained_layout=True)
    for ax,w in zip(axes.flat,v['windows']):
        curve=w['all50_cumulative'];x=[1.]+[r['tau'] for r in curve]
        for key,label,color,style in [('direct_AC_RMS','D: direct residual integral','#2878b5','-'),('response_AC_RMS','B: parent-field response','#e69526','--'),('sum_AC_RMS','D+B: on-path sum','#2d945e','-')]:
            ax.plot(x,[0.]+[r[key] for r in curve],label=label,color=color,linestyle=style,linewidth=1.8)
        ax.set_title('Window '+str(w['window'])+(' (cold)' if w['window']==0 else ' (own history)'))
        ax.set_xlim(1.,0.);ax.grid(alpha=.2);ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
        ax.set_xlabel('Solver tau (1 = noise, 0 = final)');ax.set_ylabel('AC RMS, normalized coordinates')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('One fixed E32 case: temporal variation in accumulated RK4 terms',fontsize=12)
    fig.text(.5,-.025,'Four dependent windows of Wayne seed1234. D and B are path terms, not alternative motions or physical jerk.',ha='center',fontsize=9)
    for ext in ['png','pdf']:
        path=out/('accumulated_AC_v2.'+ext);require(not path.exists(),'Exclusive corrected figure');fig.savefig(path,dpi=170,bbox_inches='tight')
    plt.close(fig)
    old=out/'final_handoff_v1.json';meta=json.loads(old.read_text('utf8'))
    meta.update(schema='c010_E32_stage_trace_handoff_v2',plot_correction='Shared-axis invert_xaxis toggled the common orientation four times in v1. V2 uses idempotent set_xlim(1,0); numbers unchanged. Original v1 files preserved.',
        preferred_figures=[file_binding(out/('accumulated_AC_v2.'+ext)) for ext in ['png','pdf']],
        v1_handoff_binding=file_binding(old),figure_publisher_binding=file_binding(Path(__file__)))
    bounded_json(out/'final_handoff_v2.json',meta)
    print('CORRECTED_FIGURE_AND_HANDOFF_V2_PUBLISHED_NO_NEW_METRICS')


if __name__=='__main__':main()
