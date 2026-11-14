"""Plot exact saved-output contribution summaries; no new model or metric work."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,file_binding,bounded_json
from assets.analyze_c010_AC_saved_coupling_v2 import read,verify,OUT


def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h=read(OUT/'final_handoff_v1.json');verify(h['bindings'])
    r=read(OUT/'analysis_result_v1.json');panels=[]
    for condition in ('DC32','DC544'):
        for side in ('left_arm','right_arm'):
            q=r['summaries'][condition][side]
            panels.append((condition,side,q['joints']))
    arrays=[(np.array([j['segment_pooled_jerk_RMS_contributions'] for j in rows]),
             1e4*np.array([j['segment_error_contributions'] for j in rows])) for _,_,rows in panels]
    limits=[max(float(np.abs(a[col]).max()) for a in arrays) for col in range(2)]
    fig,axes=plt.subplots(4,2,figsize=(13,12))
    fig.subplots_adjust(left=.09,right=.97,top=.90,bottom=.14,hspace=.38,wspace=.30)
    images=[]
    for i,(condition,side,rows) in enumerate(panels):
        for col in range(2):
            ax=axes[i,col];a=arrays[i][col]
            im=ax.imshow(a,cmap='RdBu_r',vmin=-limits[col],vmax=limits[col],aspect='auto')
            ax.set_xticks(range(4),['0:30','30:40','40:50','50:60']);ax.set_yticks(range(4),[j['joint'] for j in rows])
            ax.set_title(f'{condition} fixed / '+side.replace('_',' ')+' / '+('jerk' if col==0 else 'amplitude error'),fontsize=11)
            for y in range(4):
                for x in range(4):
                    ax.text(x,y,f'{a[y,x]:+.3f}' if col==0 else f'{a[y,x]:+.2f}',ha='center',va='center',fontsize=9,
                        color='white' if abs(a[y,x])>.55*limits[col] else 'black')
            if i==0:images.append(im)
    fig.suptitle('AC544 minus AC32: location of benefit and cost\nSaved four-corner outputs; blue lowers the metric, red raises it',fontsize=15)
    for col,x in enumerate((.105,.585)):
        cb=fig.colorbar(images[col],cax=fig.add_axes([x,.078,.32,.015]),orientation='horizontal')
        cb.set_label('Pooled arm jerk RMS contribution' if col==0 else 'Mean arm amplitude error contribution (1e-4 rad)',fontsize=10)
    fig.text(.5,.015,'Committed frame segments; amplitude cells allocate full-arm error, not joint/segment GT errors.\nAll16 paired cases (8 clips x 2 seeds); no significance claim.',ha='center',fontsize=10)
    path=OUT/'AC_joint_segment_contributions_v2.png';require(not path.exists(),'Exclusive figure output');fig.savefig(path,dpi=150);plt.close(fig)
    bounded_json(OUT/'figure_handoff_v2.json',dict(schema='c010_AC_localization_figure_v1',source_binding=file_binding(__file__),analysis_binding=file_binding(OUT/'analysis_result_v1.json'),figure_binding=file_binding(path),new_model_calls=0,new_sampling=0,new_metrics=0,label_payload_reads=0))
    print(str(path))


if __name__=='__main__':main()
