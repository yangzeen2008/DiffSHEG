"""Apply the frozen quaternion output auditor and inspect bounded Armijo receipts."""
import io
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_bounded_temporal_backtracking_CPU_20261031'
from assets.repair_c010_reference_hand_pose_finite_v1 import read,binding,verified,context,OUT as FINITE


def main():
    import numpy as np
    from scipy.spatial.transform import Rotation
    import assets.verify_c010_amplitude_matched_temporal_v1 as original
    plan=read(OUT/'plan_v1.json');result=read(OUT/'result_v1.json')
    assert len(result['solvers'])==2 and result['labels']==0
    for b in plan['input_bindings']:verified(b)
    original.OUT=OUT
    original.main()  # Exact existing final-output auditor, no solver/model/label reads.
    checks=0;attempts=0;rejections=[]
    for side in result['solvers']:
        assert len(side['steps'])==4
        for receipt in side['steps']:
            assert read(OUT/f"{side['side']}_step_{receipt['step']:02d}_receipt_v1.json")==receipt
            assert receipt['accepted'] and 1<=len(receipt['trials'])<=6
            assert not any(t['accepted'] for t in receipt['trials'][:-1]) and receipt['trials'][-1]['accepted']
            for i,t in enumerate(receipt['trials']):
                assert t['attempt']==i+1 and t['factor']==2.**(-i)
                st=t['restoration'][-1]
                feasible=(st['position_m']<=1e-9 and st['amplitude_squared_error']<=1e-8
                    and st['pose_budget_slack']>=-1e-8 and st['chart_max']<=np.pi/2)
                assert t['accepted']==(feasible and t['energy_ratio_K']<=t['armijo_limit'])
                assert t['armijo_limit']<receipt['before_energy_ratio_K']
                assert len(t['restoration'])<=7
                attempts+=1;checks+=1
                if not t['accepted']:rejections.append(dict(side=side['side'],step=receipt['step'],trial=i+1,
                    reason='infeasible' if not feasible else 'insufficient_decrease'))
    # Independent initial target check against the original stopped left pilot.
    gen,sources,headers,names,stats,mean,std,unused,C=context()
    kb=read(FINITE/'generation_result_v1.json')['cases'][0]['output']
    with np.load(io.BytesIO(verified(kb)),allow_pickle=False) as z:K=z['repaired_committed']
    physical=(K[:,:141]*std+mean).reshape(60,47,3)
    ids=[names.index('L'+n) for n in ('Shoulder','Arm','Arm1','Hand')]
    q=Rotation.from_rotvec(physical[:,ids].reshape(-1,3)).as_quat().reshape(60,4,4);amp=[]
    for a,b in [(i,i+10) for i in range(0,60,10)]+[(0,60)]:
        i,j=np.triu_indices(b-a,1)
        angles=(Rotation.from_quat(q[a+i].reshape(-1,4)).inv()*Rotation.from_quat(q[a+j].reshape(-1,4))).magnitude().reshape(len(i),4)
        amp.extend((np.sum(angles**2,axis=0)*2/(b-a)**2).tolist())
    previous_path=ROOT/'logs/c010_amplitude_matched_temporal_pilot_CPU_20261031/failure_v1.json'
    previous=read(previous_path)['solvers'][0]['squared_amplitude_targets']
    target_error=float(np.max(np.abs(np.array(amp)-previous)));assert target_error<1e-12
    assert 'torch' not in sys.modules
    with (OUT/'algorithm_readback_v1.json').open('x',encoding='utf8') as f:
        json.dump(dict(status='BOUNDED_ARMIJO_AND_TARGET_READBACK_PASS',outer_steps=8,
            total_trials=attempts,rejections=rejections,receipt_checks=checks,
            initial_left_target_max_difference=target_error,extra_prior_binding=binding(previous_path),
            first_acceptable_trial_selection=True,quality_selection=False,labels=0,models=0,
            solver_calls=0,queued_actions=[]),f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status='ALGORITHM_READBACK_PASS',total_trials=attempts,rejections=rejections)))


if __name__=='__main__':main()
