# -*- coding: utf-8 -*-
"""Separate NumPy/SciPy reductions from raw outputs, no Torch/model/GPU."""
from pathlib import Path
import ast,importlib.util,json,math,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_pair_executor_v3 as p
NS='logs/e288_rollout_quality_tradeoff_20261014'

def literal(path,name):
    tree=ast.parse((ROOT/path).read_bytes())
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id==name for x in node.targets):return ast.literal_eval(node.value)
    raise AssertionError('Missing bound literal '+name)

def main():
    started=time.monotonic();p.namespace('trial');protocol=p.load('protocol_v1.json');result=json.loads((ROOT/NS/'descriptive_result_v1.json').read_bytes());plan=json.loads((ROOT/NS/'descriptive_plan_v1.json').read_bytes())
    for b in [result['raw_binding'],result['plan_binding'],plan['source_binding'],plan['bank_binding']]+result['figure_bindings']:p.require(p.snapshot(b['path'])['binding']==b,'Exact existing result material binding')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;from scipy.spatial.transform import Rotation
    p.require('torch' not in sys.modules and 'models' not in sys.modules,'Separate non-Torch CPU verification')
    names=literal('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');faces=literal('utils/deployment_contract.py','FACIAL_CHANNELS')
    gg={'all':list(range(47))};fg={'face':list(range(51))}
    for side,prefix in [('left','L'),('right','R')]:
        gg[side+'_arm']=[names.index(prefix+x) for x in ('Shoulder','Arm','Arm1','Hand')];gg[side+'_fingers']=[i for i,n in enumerate(names) if n.startswith(prefix+'Hand') and n!=prefix+'Hand']
    fg['mouth_jaw']=[i for i,n in enumerate(faces) if n.startswith(('mouth','jaw'))];fg['other_face']=[i for i in range(51) if i not in fg['mouth_jaw']]
    with np.load(ROOT/plan['bank_binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/result['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files if not k.startswith(('buffer_value_','sample_'))}
    expected={(x['mode'],x['stage'],x['component'],x['region'],x['group']):x for x in result['energy_rows']};p.require(len(expected)==432,'All unique energy rows')
    checked=0;max_abs=0;max_scaled=0
    def derivatives(m):
        aa=(m[:,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']).reshape(-1,47,3);face=m[:,141:]*bank['face_std']+bank['face_mean']
        previous=Rotation.from_rotvec(aa[:-1].reshape(-1,3));following=Rotation.from_rotvec(aa[1:].reshape(-1,3));velocity=(previous.inv()*following).as_rotvec().reshape(-1,47,3)*15
        gesture=[velocity];facial=[np.diff(face,axis=0)*15]
        for _ in range(2):gesture.append(np.diff(gesture[-1],axis=0)*15);facial.append(np.diff(facial[-1],axis=0)*15)
        return gesture,facial
    for mode in plan['units']:
        hist=0 if mode=='cold_start' else 20;count=60 if hist==0 else 40;start=0 if hist==0 else 30
        gt=bank['gt_normalized'][0,start:start+count].astype(np.float64)
        if hist:gt=np.concatenate((bank['gt_normalized'][0,10:30].astype(np.float64),gt))
        gesturegt,facegt=derivatives(gt)
        for stage in plan['stages']:
            pred=raw[stage+'_'+mode+'_commit'][0]
            if hist:pred=np.concatenate((raw[stage+'_'+mode+'_history'][0],pred))
            gesturepred,facepred=derivatives(pred)
            for modal,pa,ga,groups in [('gesture',gesturepred,gesturegt,gg),('face',facepred,facegt,fg)]:
                for order,(vp,vg) in enumerate(zip(pa,ga),1):
                    comp=modal+'_'+('velocity','acceleration','jerk')[order-1];endpoints=np.arange(order,hist+count);full=endpoints>=hist;seam=np.zeros(len(endpoints),dtype=bool)
                    for boundary in ((30,40,50) if not hist else (20,30,40,50)):seam|=(endpoints-order<boundary)&(endpoints>=boundary)
                    seam&=full
                    for region,mask in [('full',full),('seam',seam),('interior',full&~seam)]:
                        for group,ids in groups.items():
                            a=vp[mask][:,ids];b=vg[mask][:,ids];reduce=lambda v:float((v.sum(-1) if modal=='gesture' else v).mean())
                            values=dict(prediction_energy=reduce(a*a),target_energy=reduce(b*b),inner_product=reduce(a*b),matching_error_MSE=reduce((a-b)**2))
                            row=expected[mode,stage,comp,region,group];p.require(row['stencil_count']==int(mask.sum()),'Separate stencil endpoint identity')
                            for key,v in values.items():
                                delta=abs(v-row[key]);scaled=delta/max(1,abs(v),abs(row[key]));max_abs=max(max_abs,delta);max_scaled=max(max_scaled,scaled)
                                p.require(math.isclose(v,row[key],rel_tol=1e-9,abs_tol=1e-8),'SciPy/NumPy raw scalar replay '+key)
                            checked+=1
    p.require(checked==432 and 'torch' not in sys.modules and 'models' not in sys.modules,'All432 separate CPU energy reductions')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    report=dict(status='PASS_SEPARATE_SCIPY_NUMPY_432_ENERGY_ROWS',source_binding=p.snapshot('assets/verify_e288_quality_energy_scipy_v1.py')['binding'],result_binding=p.snapshot(NS+'/descriptive_result_v1.json')['binding'],checked_rows=checked,checked_scalar_count=checked*4,max_abs_difference=max_abs,max_scaled_difference=max_scaled,replay_tolerance=dict(relative=1e-9,absolute=1e-8),rule_tolerance_NOT_changed=True,wall_seconds=time.monotonic()-started,Torch_imported=False,model_loaded=False,GPU=False,optimizer_updates=0,independent_review=False,scope='Separate implementation of SO3 temporal derivatives via SciPy and supports/reductions via NumPy, by the same author; not external independent review or GPU re-execution')
    with (ROOT/NS/'scipy_numpy_review_v1.json').open('x',encoding='utf8') as f:json.dump(report,f,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=report['status'],binding=p.snapshot(NS+'/scipy_numpy_review_v1.json')['binding'],max_abs_difference=max_abs,max_scaled_difference=max_scaled)))

if __name__=='__main__':main()
