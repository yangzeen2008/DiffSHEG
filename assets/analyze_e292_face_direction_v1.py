"""Exact facial radial-gradient decomposition from bound real output arrays.

No update or transformed animation. A positive radial derivative means the
local negative gradient favors contraction in that coordinate. This cannot
establish the complete optimizer or model's behavior.
"""
from pathlib import Path
import importlib.util
import json
import sys
ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p
NS='logs/e292_centered_motion_audit_20261014'
OUT=ROOT/NS


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False)
        f.write('\n')
    return p.snapshot(NS+'/'+name)['binding']


def main():
    review=json.loads((OUT/'objective_review_v1.json').read_bytes())
    original=json.loads((OUT/'offline_plan_v1.json').read_bytes())
    bindings=original['raw_bindings']+[original['bank_binding'],review['cotangent_binding']]
    bindings += [p.snapshot('assets/analyze_e292_face_direction_v1.py')['binding'],
                 p.snapshot('utils/deployment_contract.py')['binding']]
    for b in bindings:
        p.require(p.snapshot(b['path'])['binding']==b,'Bound direction inputs')
    plan_binding=save('face_direction_plan_v1.json',dict(bindings=bindings,
        formula='per normalized facial group: loss=P+G-2C; '
                'd(loss(alpha))/d(alpha) at alpha1 =2(P-C); '
                'alpha scales centered prediction about its time mean',
        projection='complete saved objective gradient dotted centered facial output; '
                   'divide by groups6 and blocks count; no new VJP',
        interpret='P<G plus positive radial derivative is a local contraction '
                  'direction despite subtarget activity in this normalized metric',
        units='training-normalized coefficients; not original physical aggregate '
              'activity ratios and not an animation quality threshold',
        gradient_abs=1e-12, scalar_abs=1e-12, GPU=False, model=False, updates=0))
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    spec=importlib.util.spec_from_file_location('e292_contract',ROOT/'utils/deployment_contract.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mouth=[i for i,n in enumerate(module.FACIAL_CHANNELS) if n.startswith(('mouth','jaw'))]
    groups={'mouth_jaw':mouth,'other_face':[i for i in range(51) if i not in mouth]}
    with np.load(ROOT/original['bank_binding']['path'],allow_pickle=False) as z:
        targets=z['gt_normalized'].astype(np.float64)
    outputs=[]
    for b in original['raw_bindings']:
        with np.load(ROOT/b['path'],allow_pickle=False) as z:
            outputs.append({k:z[k].copy() for k in z.files if k.endswith('_commit')})
    with np.load(ROOT/review['cotangent_binding']['path'],allow_pickle=False) as z:
        gradients={k:z[k].copy() for k in z.files}
    rows=[]
    for case in review['actual_output_review']:
        stage,mode,scope=case['stage'],case['mode'],case['scope']
        raw=outputs[0] if stage in ('initial','original_plus_rollout_reconstruction') else outputs[1]
        pred=raw[stage+'_'+mode+'_commit']
        gt=targets[0,0:60][None] if mode=='cold_start' else targets[0,30:70][None]
        grad=gradients[stage+'_'+mode+'_'+scope]
        width=10 if scope=='block10' else pred.shape[1]
        for group,ids in groups.items():
            P=G=C=projection=0.
            for start in range(0,pred.shape[1],width):
                stop=start+width
                a=pred[:,start:stop,141:][:,:,ids]
                b=gt[:,start:stop,141:][:,:,ids]
                a=a-a.mean(axis=1,keepdims=True)
                b=b-b.mean(axis=1,keepdims=True)
                P+=float(np.square(a).mean());G+=float(np.square(b).mean())
                C+=float((a*b).mean())
                projection+=float((grad[:,start:stop,141:][:,:,ids]*a).sum())
            blocks=pred.shape[1]//width
            P/=blocks;G/=blocks;C/=blocks
            analytic=2*(P-C)/6
            p.require(abs(projection-analytic)<1e-12,'Exact saved gradient radial projection')
            loss=next(x['loss'] for x in case['component_losses'] if x['group']==group) if blocks==1 else sum(x['loss'] for x in case['component_losses'] if x['group']==group)/blocks
            p.require(abs(loss-(P+G-2*C))<1e-12,'Facial residual energy decomposition')
            rows.append(dict(stage=stage,mode=mode,scope=scope,group=group,
                prediction_energy=P,target_energy=G,inner_product=C,
                amplitude_ratio=(P/G)**.5,loss=loss,
                complete_objective_radial_derivative=projection,
                scalar_group_optimal_alpha=C/P if P>0 else None,
                subtarget_activity_and_local_contraction=P<G and projection>1e-12))
    for b in bindings:
        p.require(p.snapshot(b['path'])['binding']==b,'Inputs unchanged')
    result=dict(status='EXACT_FACE_DIRECTION_DECOMPOSITION_ACTIVITY_GUARANTEE_NOT_ESTABLISHED',
        plan_binding=plan_binding,rows=rows,row_count=len(rows),
        local_subtarget_contraction_rows=sum(x['subtarget_activity_and_local_contraction'] for x in rows),
        model_or_parameter_update=False,new_VJPs=0,training_admitted=False,
        implication='Centered reconstruction supplies a tested local direction but '
                    'does not impose an activity floor. Phase/direction disagreement '
                    'can favor more contraction when target energy is already larger. '
                    'Do not describe it as a validated amplitude guard or quality gain.')
    print(json.dumps(dict(binding=save('face_direction_review_v1.json',result),
        status=result['status'],rows=len(rows),counterexamples=result['local_subtarget_contraction_rows'],
        full_scope_counterexamples=[x for x in rows if x['scope']=='full' and x['subtarget_activity_and_local_contraction']])))


if __name__=='__main__':main()
