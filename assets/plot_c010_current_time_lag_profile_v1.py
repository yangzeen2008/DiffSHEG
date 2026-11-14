"""Render already aggregated scalar curves only; no new scientific estimates."""
import csv,gzip,hashlib,io,json,os,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_current_time_lag_profile_CPU_20261109_v1'
OUT=P/'publication_lossless_v1'
def main():
    start=time.monotonic();source=P/'analysis/all_5616_paired_panel_lag_changes.csv.gz'
    os.environ['MPLCONFIGDIR']=str(P/'figure_support_v1')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with gzip.open(source,'rt',encoding='utf-8-sig',newline='')as f:
        rows=[r for r in csv.DictReader(f)if r['comparison']=='AE_vs_EE'and r['support']=='full60']
    assert len(rows)==8*59
    names=[('gesture/all','All joints'),('gesture/left_arm','Left arm'),('gesture/right_arm','Right arm'),
        ('gesture/left_fingers','Left fingers'),('gesture/right_fingers','Right fingers'),
        ('face/face','Face'),('face/mouth_jaw','Mouth / jaw'),('face/other_face','Other face')]
    fig,axes=plt.subplots(2,4,figsize=(12,7));plt.rcParams.update({'font.size':8})
    for ax,(key,title)in zip(axes.flat,names):
        data=sorted([r for r in rows if r['group']==key],key=lambda r:int(r['lag']));assert len(data)==59
        x=[int(r['lag'])for r in data]
        for column,label,color in [('target','GT','#303030'),('baseline','D00 / EE','#2767b1'),('candidate','D10 / AE','#cf4b34')]:
            ax.plot(x,[float(r[column])for r in data],label=label,color=color,lw=1.3)
        ax.axvline(9.5,color='#999999',ls=':',lw=.7);ax.axvline(29.5,color='#999999',ls=':',lw=.7)
        ax.set_title(title,fontsize=10);ax.set_xlabel('Lag (frames)',fontsize=8)
        ax.set_ylabel('Mean squared distance ('+('rad²'if key.startswith('gesture/')else'coeff²')+')',fontsize=7)
        ax.set_xticks([1,9,30,59]);ax.tick_params(labelsize=7);ax.grid(alpha=.2);ax.set_xlim(1,59)
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.955),fontsize=9)
    fig.suptitle('Current full60 lag-distance profiles: existing source / seed means',fontsize=12,y=.99)
    fig.text(.5,.012,'Each panel has its own scale. No population confidence or joint-quality admission.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,.91));buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=80);plt.close(fig);raw=buffer.getvalue()
    assert sum(q.stat().st_size for q in OUT.iterdir()if q.is_file())+len(raw)+4096<4<<20
    target=OUT/'full60_existing_lag_profiles.png'
    with target.open('xb')as f:f.write(raw)
    meta=dict(status='RENDERED_EXISTING_SCALAR_VALUES_ONLY',source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        rows=472,groups=8,comparison='AE_vs_EE',support='full60',new_aggregation_or_metric_or_array_payload_reads=False,
        image=dict(path=str(target),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),seconds=time.monotonic()-start)
    with(OUT/'figure_rendering.json').open('x',encoding='utf-8')as f:json.dump(meta,f,indent=2)
    print(json.dumps(dict(status=meta['status'],PNG_bytes=len(raw),publication_directory_bytes=sum(q.stat().st_size for q in OUT.iterdir()if q.is_file()))))
if __name__=='__main__':main()
