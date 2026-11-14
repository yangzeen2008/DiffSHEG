"""Plot verified signed normalized-coordinate effects, never quality scores."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'logs/c010_E32_state_history_20261026';root=out/'CPU_recovery_v1'
    r=json.loads((root/'stage_analysis_v1.json').read_text('utf8'))
    independent=json.loads((out/'independent_readback_v1.json').read_text('utf8'))
    require(independent['status']=='E32_STATE_HISTORY_INDEPENDENT_SCALAR_READBACK_PASS','Verified inputs before figure')
    fig,axes=plt.subplots(2,2,figsize=(11,7.4),layout='constrained')
    colors=['#2879b9','#d48024','#8c53a5','#505963'];keys=['S','H','I','B']
    for ax,row in zip(axes.ravel(),r['windows']):
        values=[row['terms'][k]['signed_AC_projection_over_direct_energy'] for k in keys]
        bars=ax.bar(['Free state','History package','Interaction','Total response'],values,color=colors)
        ax.axhline(0,color='black',lw=.7)
        pad=max(max(abs(v) for v in values)*.08,.04)
        ax.set_ylim(min(0,min(values))-3*pad,max(0,max(values))+3*pad)
        for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,v+(pad if v>=0 else -pad),f'{v:+.3f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=10)
        ax.set_title(f"Window {row['window']} (commit {row['committed_frames'][0]}:{row['committed_frames'][1]})")
        ax.set_ylabel('Signed projection / direct AC energy')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('E32: on-path parent response to free state and history\nNegative = opposes the direct time-varying correction',fontsize=14)
    fig.supxlabel('One exposed case; reference-anchored contrasts; no quality or physical-jerk attribution',fontsize=10)
    paths=[]
    for ext in ('png','pdf'):
        path=out/('signed_response_v1.'+ext);require(not path.exists(),'Exclusive figure')
        fig.savefig(path,dpi=180);paths.append(file_binding(path))
    plt.close(fig)
    bounded_json(out/'figure_receipt_v1.json',dict(status='SIGNED_CONTRAST_FIGURE_COMPLETE',bindings=paths,
        input_binding=file_binding(root/'stage_analysis_v1.json'),readback_binding=file_binding(out/'independent_readback_v1.json'),source_binding=file_binding(Path(__file__))))
    print('SIGNED_CONTRAST_FIGURE_COMPLETE')


if __name__=='__main__':main()
