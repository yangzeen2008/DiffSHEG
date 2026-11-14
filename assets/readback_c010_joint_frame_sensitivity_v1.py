"""Independent quaternion-product/log readback of the matrix-log diagnostic."""
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
OUT=ROOT/'logs/c010_joint_frame_sensitivity_CPU_20261027'


def main():
    start=time.monotonic()
    p=json.loads((OUT/'plan_v1.json').read_text('utf8'))
    result=json.loads((OUT/'result_v1.json').read_text('utf8'))
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    def check():require(time.monotonic()-start<120 and psutil.Process().memory_info().rss<512<<20,'Readback bound')
    def load(path):return json.loads(Path(path).read_text('utf8'))
    protocol=load(ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z/enabled_protocol_v1.json')
    worker=load(ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z/actual_run/generation_result_v1.json')
    mean=np.load(protocol['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64)
    std=np.maximum(np.load(protocol['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    # x/y/z/w Hamilton products, without matrix log or Rotation.apply.
    def product(a,b):
        av,aw=a[...,:3],a[...,3:];bv,bw=b[...,:3],b[...,3:]
        return np.concatenate([aw*bv+bw*av+np.cross(av,bv),aw*bw-np.sum(av*bv,axis=-1,keepdims=True)],axis=-1)
    def conjugate(q):return q*np.array([-1,-1,-1,1])
    def log(q):
        q=q/np.linalg.norm(q,axis=-1,keepdims=True)
        q=np.where(q[...,3:]<0,-q,q)
        v=q[...,:3];n=np.linalg.norm(v,axis=-1,keepdims=True)
        factor=np.full_like(n,2.)
        np.divide(2*np.arctan2(n,q[...,3:]),n,out=factor,where=n>1e-14)
        return factor*v
    def rotate(q,v):
        t=2*np.cross(q[...,:3],v)
        return v+q[...,3:]*t+np.cross(q[...,:3],t)
    def scalar_energy(a):return math.fsum(float(v)*float(v) for v in a.ravel())/(a.shape[0]*a.shape[1])
    checks=0;max_relative=0.;max_abs=0.
    def compare(a,b):
        nonlocal checks,max_relative,max_abs
        err=abs(a-b);rel=err/max(abs(a),abs(b),1e-30)
        require(err<=1e-8+2e-10*max(abs(a),abs(b)),'Independent quaternion scalar agreement')
        checks+=1;max_relative=max(max_relative,rel);max_abs=max(max_abs,err)
    # The canonical arm indices are independently read from declared coordinate
    # ordering: names only select left/right; no matrix analyzer imported.
    import ast
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8'))
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    ids={s:[j for j,n in enumerate(names) if j*3 in protocol['arm_coordinates'] and n.startswith(prefix)]
         for s,prefix in [('left_arm','L'),('right_arm','R')]}
    masks={region:np.array([region=='full' or (any(k-3<s<=k for s in [30,40,50])==(region=='seam'))
                           for k in range(3,60)]) for region in ['full','interior','seam']}
    for case in worker['branches']['E']['quality_cases']:
        check()
        rs=[r for r in result['rows'] if r['identity']==case['identity']]
        require(len(rs)==6,'All six group/region rows')
        with np.load(case['arrays_binding']['path'],allow_pickle=False) as z:
            for label,key in [('E9','reference_committed'),('E64','candidate_committed')]:
                x=z[key][0,:,:141].astype(np.float64)*std+mean
                q=Rotation.from_rotvec(x.reshape(-1,3)).as_quat().reshape(60,47,4)
                b=log(product(conjugate(q[:-1]),q[1:]))*15
                a=log(product(q[1:],conjugate(q[:-1])))*15
                jb=(b[2:]-2*b[1:-1]+b[:-2])*225
                ja=(a[2:]-2*a[1:-1]+a[:-2])*225
                diff=ja-rotate(q[1:-2],jb)
                for r in rs:
                    side,region=r['group_region'].split('/');sel=ids[side];mask=masks[region];saved=r[label]
                    eb=scalar_energy(jb[mask][:,sel]);ea=scalar_energy(ja[mask][:,sel]);ed=scalar_energy(diff[mask][:,sel])
                    for v,f in [(eb,'body_energy'),(ea,'parent_axis_energy'),(ed,'frame_difference_energy')]:compare(v,saved[f])
                    angle=float(np.linalg.norm(b[:,sel]/15,axis=-1).max())
                    compare(angle,saved['max_adjacent_angle_rad'])
                    compare(math.pi-angle,saved['min_pi_margin_rad'])
    for b in p['bindings']:require(file_binding(b['path'])==b,'Original evidence unchanged')
    require(not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'No model/AD imports')
    receipt=dict(status='INDEPENDENT_QUATERNION_LOG_READBACK_PASS',scalar_checks=checks,max_relative_error=max_relative,
        max_absolute_error=max_abs,geometry='Hamilton products, principal quaternion log, explicit quaternion rotation; math.fsum energy',
        CPU_seconds=time.monotonic()-start,new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,
        bindings=[file_binding(Path(__file__)),file_binding(OUT/'plan_v1.json'),file_binding(OUT/'result_v1.json')])
    bounded_json(OUT/'quaternion_readback_v1.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='bindings'},indent=2))


if __name__=='__main__':main()
