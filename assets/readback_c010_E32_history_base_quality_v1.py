"""Independent saved-cost arithmetic and SciPy physical jerk readback."""
import ast
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def main():
    import numpy as np
    from scipy.spatial.transform import Rotation
    start=time.monotonic();out=ROOT/'logs/c010_E32_history_base_quality_20261026';root=out/'CPU_recovery_v1';actual=out/'actual_run'
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    p=read(out/'enabled_protocol_v1.json');g=read(root/'generation_result_v1.json');c=read(root/'completion_v1.json')
    r=read(root/'quality_result_v1.json');m=read(root/'metrics_v1.json')['metrics'];q=read(ROOT/'logs/c010_E32_authorized_single_20261026T060759Z/enabled_quality_protocol_v2.json')
    require(c['resources_closed'] and c['fields']==2400 and c['label_reads_total']==2 and g['label_payload_reads']==0 and g['states_unchanged'],'Closed zero-update capture and explicit CPU-only recovery')
    for b in p['input_bindings']+c['bindings']+[g['capture_binding']]:require(file_binding(b['path'])==b,'Retained frozen evidence')
    for kind,code in [('worker',0),('scorer',1)]:
        a=read(actual/(kind+'_owner_receipt_v1.json'));require(a['return_code']==code and not a['kernel_job_remaining'] and not Identity(**a['child']).alive(),'Exact original child exited')
    with np.load(p['case']['arrays_binding']['path'],allow_pickle=False) as f:old={k:f[k] for k in f.files}
    with np.load(g['capture_binding']['path'],allow_pickle=False) as f:new={k:f[k] for k in f.files}
    def byte_equal(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
    invariant=0
    for k,v in new.items():
        if k.startswith('reference_') or k.startswith('noise_') or k.startswith('candidate_mask_'):
            require(byte_equal(v,old[k]),'Independent invariant bytes: '+k);invariant+=1
    require(invariant==25 and byte_equal(new['candidate_window_0'],old['candidate_window_0']),'25 invariant arrays and original first window')
    arm=p['arm_coordinates'];protected=[i for i in range(192) if i not in arm]
    for track in ('reference','candidate'):
        pieces=[]
        for w in range(4):
            window,prefix,mask=[new[f'{track}_{k}_{w}'] for k in ('window','prefix','mask')]
            require(np.array_equal(window[mask],prefix[mask]),'Known output exactly owns its original prefix')
            if w:require(np.array_equal(prefix[:,:20],new[f'{track}_window_{w-1}'][:,10:30]),'Own published history propagated')
            pieces.append(window[:,(0 if w==0 else 20):30])
        require(np.array_equal(np.concatenate(pieces,axis=1),new[track+'_committed']),'Unique sixty committed frames')
    require(byte_equal(new['candidate_committed'][...,protected],new['reference_committed'][...,protected]),'Protected published coordinates byte equal')
    checks=0;max_error=0.
    def equal(a,b,tol=1e-12):
        nonlocal checks,max_error
        checks+=1;err=abs(a-b);max_error=max(max_error,err);require(err<=tol,'Independent scalar arithmetic')
    for baseline,comp in r['comparisons'].items():
        for row in comp['all_289_cost_differences']:
            domain,key=row['metric'].split('/',1);a,b=m[baseline][domain][key],m['new'][domain][key]
            equal(a,row['baseline']);equal(b,row['candidate']);equal(math.fsum([b,-a]),row['delta'])
        require(comp['cost_counts']['increase']==len(comp['cost_regressions']),'Exact strict cost regression count')
        for row in comp['core']:
            def value(name):
                if row['metric'].startswith('gesture_jerk/'):return math.sqrt(m[name]['self_motion'][row['metric']]['prediction_energy'])
                if row['metric']=='combined_arm_pose_RMS':return math.sqrt(math.fsum(m[name]['native173']['component_mse/gesture_pose/full/'+s] for s in ('left_arm','right_arm'))/2)
                return m[name]['native173'][row['metric']]
            a,b=value(baseline),value('new');equal(a,row['baseline']);equal(b,row['candidate'])
            require(row['passed']==(a>0 and b<=.95*a),'Original five-percent threshold')
    source=ROOT/'assets/analyze_v5_physical_motion_spectrum.py'
    funcs=[n for n in ast.parse(source.read_text('utf8')).body if isinstance(n,ast.FunctionDef) and n.name in ('axis_angle_rotations','velocity')]
    require(len(funcs)==2,'Independent established SciPy rotation/log helpers')
    ns=dict(np=np,Rotation=Rotation,math=math);exec(compile(ast.fix_missing_locations(ast.Module(body=funcs,type_ignores=[])),str(source),'exec'),ns)
    mean=np.load(q['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64)
    std=np.maximum(np.load(q['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    layout=ROOT/'datasets/beat_bvh_layout.py'
    names=ast.literal_eval(next(n.value for n in ast.parse(layout.read_text('utf8')).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    ends=np.arange(3,60);interior=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in ends])
    motion=dict(E9=old['reference_committed'][0],E32=old['candidate_committed'][0],new=new['candidate_committed'][0]);energy_errors=[]
    for name,x in motion.items():
        rotations=ns['axis_angle_rotations'](x[:,:141].astype(np.float64),mean,std)
        jerk=np.diff(ns['velocity'](rotations)*math.pi/180*15,n=2,axis=0)*15**2
        for side,initial in [('left_arm','L'),('right_arm','R')]:
            ids=[i for i,s in enumerate(names) if i*3 in arm and s.startswith(initial)];require(len(ids)==4,'Existing four arm joints per side')
            for region,mask in [('full',np.ones(57,dtype=bool)),('interior',interior),('seam',~interior)]:
                energy=float(np.mean(np.sum(jerk[mask][:,ids]**2,axis=-1)));expected=m[name]['self_motion']['gesture_jerk/'+region+'/'+side]['prediction_energy']
                error=abs(energy-expected);require(error<1e-7+1e-9*abs(expected),'Independent physical jerk energy');energy_errors.append(error)
        require(time.monotonic()-start<90,'CPU readback bound')
    require('torch' not in sys.modules,'No model or framework in independent reader')
    bounded_json(out/'independent_readback_v1.json',dict(status='ONE_REAL_HISTORY_BASE_SCALARS_AND_PHYSICAL_JERK_PASS',
        scalar_checks=checks,maximum_scalar_error=max_error,physical_energy_checks=len(energy_errors),maximum_energy_error=max(energy_errors),
        invariant_arrays_byte_equal=25,first_window_byte_equal=True,own_published_history_verified=True,fields=0,AD=0,updates=0,label_reads=0,
        CPU_seconds=time.monotonic()-start,decision=r['decision'],bindings=[file_binding(Path(__file__)),file_binding(source),file_binding(layout),file_binding(root/'quality_result_v1.json'),file_binding(root/'completion_v1.json')]))
    print(json.dumps(dict(status='ONE_REAL_HISTORY_BASE_READBACK_PASS',scalar_checks=checks,physical_energy_checks=18,maximum_energy_error=max(energy_errors),decision=r['decision'])))


if __name__=='__main__':main()
