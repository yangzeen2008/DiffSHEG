import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(r'F:\study\DiffSHEG')
OUT=ROOT/'logs/c010_finite_risk_ordering_CPU_20261102'


def main():
    path=OUT/'result_v3.json'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    d=json.loads(path.read_text(encoding='utf-8'))
    target=OUT/'finite_step_counterexample_v1.png'
    assert not target.exists()
    H=np.array([[x['float'] for x in row] for row in d['objective_H']])
    pp,qq=np.meshgrid(np.linspace(-0.1,1.15,220),np.linspace(-0.05,0.24,160))
    zz=H[0,0]*pp*pp+2*H[0,1]*pp*qq+H[1,1]*qq*qq
    p,q=d['endpoints'][1]['p']['float'],d['endpoints'][1]['q']['float']
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    ax=axes[0]
    cs=ax.contour(pp,qq,zz,levels=[0.005,0.02,0.05,0.1,0.2,0.4,0.7],colors='#94a3b8',linewidths=0.8)
    ax.clabel(cs,fmt='%g',fontsize=8)
    ax.axhline(0,color='#16a34a',lw=1.5,label='Correct endpoint law (q=0)')
    ax.scatter([0],[0],marker='*',s=160,c='#16a34a',zorder=5)
    ax.annotate('Global optimum',(0,0),xytext=(0.02,0.025),fontsize=9)
    ax.scatter([1,p],[0,q],c=['#2563eb','#dc2626'],s=55,zorder=5)
    ax.annotate('Before',(1,0),xytext=(1.02,-0.025),fontsize=9)
    ax.annotate('After one step',(p,q),xytext=(0.56,0.17),fontsize=9)
    ax.annotate('',(p,q),(1,0),arrowprops={'arrowstyle':'->','color':'#7c3aed','lw':2})
    ax.set(xlabel='p (contribution cancels at endpoint)',ylabel='q (contribution remains at endpoint)',title='Lower objective, farther from correct endpoint')
    ax.legend(loc='upper left',fontsize=8,frameon=False)
    ax=axes[1]
    ratios=[d['FM_total_display_after_step']/d['FM_total_display_A']]+[x['after_step_risk']['float']/x['A_risk']['float'] for x in d['auxiliary_components']]
    labels=['CFM','Reconstruction','Velocity','Acceleration','Third difference']
    ax.bar(range(5),ratios,color='#2563eb',width=0.65)
    ax.axhline(1,color='#64748b',ls='--',lw=1)
    for i,x in enumerate(ratios):ax.text(i,x+0.025,f'{x:.3f}',ha='center',fontsize=9)
    ax.set_xticks(range(5),labels,rotation=24,ha='right')
    ax.set(ylim=(0,1.35),ylabel='After / before (each training component)',title='All five quadratic training risks decrease')
    ax.text(0.02,0.97,'Endpoint W2 squared / dimension: 0 -> 4/225\nExpected own third-difference energy: +5.69%',transform=ax.transAxes,va='top',fontsize=9,color='#b91c1c')
    fig.suptitle('Exact Gaussian FM counterexample: correct optimum does not imply monotone output quality\nOne algebraic step; no model training or empirical motion result',fontsize=12)
    fig.savefig(target,dpi=160,bbox_inches='tight')
    fig.savefig(OUT/'finite_step_counterexample_v1.pdf',bbox_inches='tight')
    plt.close(fig)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    print(json.dumps({'figure':str(target),'source_unchanged':True}))


if __name__=='__main__':main()
