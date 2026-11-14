"""Quaternion-only readback of the completed partial-constraint diagnostic."""
import io
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,OUT as FINITE,context,read,binding,verified
PANEL=ROOT/'logs/c010_hand_factor_panel_CPU_20261031'
CASE_INDEX=0
OUT=PANEL/'case_00'


def main():
    import numpy as np
    from scipy.spatial.transform import Rotation
    start=time.monotonic();plan=read(OUT/'plan_v1.json');g=read(OUT/'generation_result_v1.json')
    assert not (OUT/'failure_v1.json').exists() and g['labels']==0
    assert len(g['position_solves'])==120 and all(s['success'] for s in g['position_solves'])
    for b in plan['input_bindings']:verified(b)
    gen,sources,headers,names,stats,mean,std,unused,C=context();case=gen['cases'][CASE_INDEX]
    assert case['identity']==g['identity']==plan['identity']
    source=sources[case['identity']['clip']]
    with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:R,A=(z[t+'_committed'][0] for t in ('reference','composite'))
    kb=read(FINITE/'generation_result_v1.json')['cases'][CASE_INDEX]['output']
    with np.load(io.BytesIO(verified(kb)),allow_pickle=False) as z:K=z['repaired_committed']
    physical=lambda x:(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
    def qfk(x):
        aa=physical(x);local=[Rotation.identity(60) for n in source['nodes']]
        for j,n in enumerate(source['joint_nodes']):local[n]=Rotation.from_rotvec(aa[:,j])
        world=[];pos=[]
        for i,node in enumerate(source['nodes']):
            p=node['parent']
            if p<0:world.append(local[i]);pos.append(np.zeros((60,3)))
            else:
                world.append(world[p]*local[i]);pos.append(pos[p]+world[p].apply(np.tile(np.asarray(node['offset'])/100,(60,1))))
        return aa,world,np.stack(pos,axis=1)
    ar,wr,pr=qfk(R);aa,wa,pa=qfk(A);ak,wk,pk=qfk(K)
    ids={s:[names.index(s+n) for n in ('Shoulder','Arm','Arm1','Hand')] for s in ('L','R')}
    active=[3*j+k for s in ids for j in ids[s] for k in range(3)]
    protected=np.setdiff1d(np.arange(192),active);rows=[]
    for track,out in g['outputs'].items():
        with np.load(io.BytesIO(verified(out['binding'])),allow_pickle=False) as z:
            assert z.files==['offline_committed'];P=z['offline_committed']
        assert P.shape==(60,192) and P.dtype==np.float64 and np.isfinite(P).all()
        assert np.array_equal(P[:,protected],R[:,protected])
        ap,wp,pp=qfk(P)
        for side,joints in ids.items():
            hand=source['joint_nodes'][joints[-1]]
            pos=np.linalg.norm(pp[:,hand]-pr[:,hand],axis=-1)
            ori=(wr[hand].inv()*wp[hand]).magnitude()
            if track=='position_only':
                assert pos.max()<=1e-9
                e=(Rotation.from_rotvec(aa[:,joints[-1]]).inv()*Rotation.from_rotvec(ap[:,joints[-1]])).magnitude()
                assert e.max()<=1e-12
            else:assert ori.max()<=1e-9
            rel=lambda a,b:(Rotation.from_rotvec(a[:,joints].reshape(-1,3)).inv()*Rotation.from_rotvec(b[:,joints].reshape(-1,3))).magnitude().reshape(60,4)
            objective=np.sum(rel(aa,ap)**2,axis=1);control=np.sum(rel(aa,ak)**2,axis=1)
            assert np.max(objective-control)<1e-9
            if track=='orientation_only':
                checks=[r for r in g['orientation_constructive_checks'] if r['side']==side]
                assert len(checks)==60
                assert np.max(np.abs(objective-[r['lower_bound'] for r in checks]))<1e-10
            rows.append(dict(track=track,side=side,position_RMS_to_R_cm=float(np.sqrt(np.mean(pos**2))*100),
                max_position_to_R_m=float(pos.max()),orientation_RMS_to_R_degrees=float(np.rad2deg(np.sqrt(np.mean(ori**2)))),
                max_orientation_to_R_rad=float(ori.max()),mean_objective_to_A=float(objective.mean()),
                mean_K_both_objective_to_A=float(control.mean())))
    assert 'torch' not in sys.modules
    result=dict(status='PARTIAL_FACTOR_OUTPUTS_QUATERNION_READBACK_PASS',rows=rows,
        protected_value_checks=2*60*168,position_frames=120,orientation_frames=120,
        analytic_orientation_objective_checks=120,labels=0,optimizer_calls=0,
        never_promote_partial_protection=True,CPU_seconds=time.monotonic()-start,queued_actions=[])
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--case-index',type=int,required=True,choices=range(1,16))
    args=p.parse_args();CASE_INDEX=args.case_index;OUT=PANEL/f'case_{CASE_INDEX:02d}';main()
