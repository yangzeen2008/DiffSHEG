"""Independent CPU scalar readback of the fixed state/history experiment."""
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def main():
    import numpy as np
    start=time.monotonic();out=ROOT/'logs/c010_E32_state_history_20261026';root=out/'CPU_recovery_v1';actual=out/'actual_run'
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    p=read(out/'enabled_protocol_v1.json');g=read(root/'generation_result_v1.json');c=read(root/'completion_v1.json');r=read(root/'stage_analysis_v1.json')
    require(c['resources_closed'] and c['fields']==3200 and g['states_unchanged'] and g['label_payload_reads']==0,'Closed zero-update run')
    for b in p['input_bindings']+c['bindings']+[g['trace_binding'],r['derived_binding']]:require(file_binding(b['path'])==b,'Unchanged source/artifact')
    for stage,code in (('worker',0),('scorer',1)):
        q=read(actual/(stage+'_owner_receipt_v1.json'));require(q['return_code']==code and not q['kernel_job_remaining'] and not Identity(**q['child']).alive(),'Exact original child exited')
    capture=actual/'capture/capture_arrays_v1.npz'
    with np.load(p['case']['arrays_binding']['path'],allow_pickle=False) as a,np.load(capture,allow_pickle=False) as b:
        require(set(a.files)==set(b.files) and len(a.files)==34,'Exact capture keys')
        for name in a.files:require(a[name].dtype==b[name].dtype and a[name].shape==b[name].shape and a[name].tobytes()==b[name].tobytes(),'All original arrays byte equal: '+name)
    checks=0;largest=0.;rows=[]
    def equal(a,b):
        nonlocal checks,largest
        checks+=1;err=abs(a-b);largest=max(largest,err);require(err<1e-12,'Independent scalar integration')
    def ac(v):return v-v.mean(axis=0,keepdims=True)
    def rms(v):return math.sqrt(float(np.mean(v*v)))
    with np.load(g['trace_binding']['path'],allow_pickle=False) as z,np.load(r['derived_binding']['path'],allow_pickle=False) as derived:
        grid=z['solver_grid'].astype(np.float64);coef=[1.,2.,2.,1.]
        for w,row in enumerate(r['windows']):
            lo,hi=row['committed_frames'];raw={k:z[n][w,:,:,lo:hi].astype(np.float64) for k,n in [('rr','reference_field'),('cc','candidate_base'),('cr','field_CR'),('rc','field_RC'),('d','candidate_residual')]}
            for step in range(50):
                for frame in range(hi-lo):
                    for coord in range(24):
                        values={k:[float(v[step,j,frame,coord]) for j in range(4)] for k,v in raw.items()}
                        fields={'S':[values['cr'][j]-values['rr'][j] for j in range(4)],
                            'H':[values['rc'][j]-values['rr'][j] for j in range(4)],
                            'I':[math.fsum([values['cc'][j],-values['cr'][j],-values['rc'][j],values['rr'][j]]) for j in range(4)],
                            'B':[values['cc'][j]-values['rr'][j] for j in range(4)],'D':values['d']}
                        for k,v in fields.items():equal(math.fsum(coef[j]*v[j] for j in range(4))*(float(grid[step+1])-float(grid[step]))/6,float(derived[f'w{w}_{k}'][step,frame,coord]))
                require(time.monotonic()-start<90,'Bounded CPU readback')
            final={k:derived[f'w{w}_{k}'].sum(axis=0) for k in ('S','H','I','B','D')};d=ac(final['D']);energy=float(np.sum(d*d))
            compact={}
            for k,v in final.items():
                projection=math.fsum(float(x*y) for x,y in zip(ac(v).ravel(),d.ravel()))/energy
                equal(projection,row['terms'][k]['signed_AC_projection_over_direct_energy'])
                compact[k]=dict(AC_RMS=rms(ac(v)),signed_AC_projection_over_direct_energy=projection)
            equal(sum(compact[k]['signed_AC_projection_over_direct_energy'] for k in ('S','H','I')),compact['B']['signed_AC_projection_over_direct_energy'])
            rows.append(dict(window=w,terms=compact))
    require('torch' not in sys.modules,'Framework-free independent CPU reader')
    result=dict(status='E32_STATE_HISTORY_INDEPENDENT_SCALAR_READBACK_PASS',checks=checks,maximum_absolute_error=largest,
        CPU_seconds=time.monotonic()-start,original_capture_arrays_byte_equal=34,fields=0,AD=0,updates=0,label_reads=0,
        windows=rows,resources_closed=True,source_binding=file_binding(Path(__file__)),bindings=[file_binding(root/n) for n in ('completion_v1.json','stage_analysis_v1.json','derived_integrals_v1.npz')]+[g['trace_binding']])
    bounded_json(out/'independent_readback_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('bindings','source_binding')},ensure_ascii=False))


if __name__=='__main__':main()
