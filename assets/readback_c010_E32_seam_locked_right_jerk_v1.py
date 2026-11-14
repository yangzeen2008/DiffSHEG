"""Independent SciPy right-interior jerk check of the saved post-hoc probe."""
import ast
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    import numpy as np
    from scipy.spatial.transform import Rotation
    out=ROOT/'logs/c010_E32_seam_locked_right_AC_CPU_20261026'
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    p=read(out/'frozen_plan_v1.json');r=read(out/'result_v1.json');m=read(out/'virtual_metric_evaluations_v1.json')['metrics'];base=p['inherited']
    require(file_binding(p['direction_binding']['path'])==p['direction_binding'],'Bound projected direction')
    with np.load(base['capture_binding']['path'],allow_pickle=False) as z:x=z['candidate_committed'][0].astype(np.float64)
    with np.load(p['direction_binding']['path'],allow_pickle=False) as z:u=z['unit_direction']
    mean=np.load(base['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64);std=np.maximum(np.load(base['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    source=ROOT/'assets/analyze_v5_physical_motion_spectrum.py'
    funcs=[n for n in ast.parse(source.read_text('utf8')).body if isinstance(n,ast.FunctionDef) and n.name in ['axis_angle_rotations','velocity']]
    require(len(funcs)==2,'Bound old SciPy definitions')
    ns=dict(np=np,Rotation=Rotation,math=math);exec(compile(ast.fix_missing_locations(ast.Module(body=funcs,type_ignores=[])),str(source),'exec'),ns)
    ids=sorted({i//3 for i in p['right_coordinates']});ends=np.arange(3,60);mask=np.array([not any(t-3<s<=t for s in [30,40,50]) for t in ends])
    names=['anchor','plus_h','minus_h','plus_half','minus_half'];values=[];errors=[]
    for name,alpha in zip(names,p['points']):
        point=x+alpha*u;rot=ns['axis_angle_rotations'](point[:,:141],mean,std)
        jerk=np.diff(ns['velocity'](rot)*math.pi/180*15,n=2,axis=0)*15**2
        energy=float(np.mean(np.sum(jerk[mask][:,ids]**2,axis=-1)));expected=m[name]['self_motion']['gesture_jerk/interior/right_arm']['prediction_energy']
        error=abs(energy-expected);require(error<1e-7+1e-9*abs(expected),'New projected probe physical parity');errors.append(error);values.append(math.sqrt(energy))
    h=p['points'][1];coarse=(values[1]-values[2])/(2*h);fine=(values[3]-values[4])/h
    original=next(x for x in r['core'] if x['metric']=='gesture_jerk/interior/right_arm')
    require(coarse>0 and fine>0 and values[1]>values[0] and values[3]>values[0],'Independent increase confirmed')
    require(abs(fine-original['central_half_h'])<base['FD_atol']+base['FD_rtol']*abs(fine),'Independent slope agreement')
    require('torch' not in sys.modules,'No Torch in physical reader')
    for b in p['inputs']:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Frozen sources unchanged')
    bounded_json(out/'right_jerk_physical_readback_v1.json',dict(status='POSTHOC_RIGHT_INTERIOR_JERK_INCREASE_INDEPENDENTLY_CONFIRMED',
        energy_checks=5,maximum_energy_error=max(errors),coarse_slope=coarse,fine_slope=fine,
        source='Original SciPy rotation/log math, separate from original Torch metric implementation',
        model_calls=0,AD=0,updates=0,label_payload_reads=0,bindings=[file_binding(Path(__file__)),file_binding(source),file_binding(out/'result_v1.json')]))
    print(json.dumps(dict(status='RIGHT_INTERIOR_JERK_INCREASE_CONFIRMED',checks=5,max_energy_error=max(errors),fine_slope=fine)))


if __name__=='__main__':main()
