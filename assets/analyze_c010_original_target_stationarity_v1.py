"""Source-bound population stationarity derivation support; standard library only.

Does not import archived code, torch, data, labels, weights or any model.
Scalar rational checks validate the derivative formula, not motion quality.
"""
import ast
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_original_target_stationarity_CPU_20261102'
BASE = ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4'
OLD = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'

def bind(p):
    data = p.read_bytes()
    return dict(path=str(p), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

def save(name, value):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')

def frac(x):
    return {'num':x.numerator,'den':x.denominator}

def smooth(r):
    return r*r/2 if abs(r)<=1 else abs(r)-F(1,2)

def clip(r):
    return max(F(-1),min(F(1),r))

def main():
    OUT.mkdir(exist_ok=False)
    protocol = json.loads((OLD/'protocol.json').read_text(encoding='utf-8'))
    cfg = json.loads((OLD/'config.json').read_text(encoding='utf-8'))
    sources = {
        'trainers/ddpm_beat_trainer.py':BASE/'archived_loss_source.py',
        'models/flow_matching.py':BASE/'archived_sources/models/flow_matching.py',
        'utils/temporal_training.py':BASE/'archived_sources/utils/temporal_training.py',
        'utils/prefix_conditioning.py':BASE/'archived_sources/utils/prefix_conditioning.py'
    }
    before = [bind(p) for p in sources.values()]+[bind(OLD/'protocol.json'),bind(OLD/'config.json')]
    snippets = {}
    wanted = {'backward_G','training_losses','_masked_batch_mean',
        '_gesture_angular_kinematics','_joint_expression_temporal_loss',
        'expression_temporal_errors','topk_temporal_tail_loss','anchor_known_prefix'}
    for name,p in sources.items():
        assert bind(p)['sha256']==protocol['source_hashes'][name], name
        text = p.read_text(encoding='utf-8')
        for node in ast.walk(ast.parse(text)):
            if isinstance(node,ast.FunctionDef) and node.name in wanted:
                snippets[name+':'+node.name] = dict(start=node.lineno,end=node.end_lineno,
                    source=ast.get_source_segment(text,node))
    trainer = sources['trainers/ddpm_beat_trainer.py'].read_text(encoding='utf-8')
    fm = sources['models/flow_matching.py'].read_text(encoding='utf-8')
    assert 'x0_pred = xt - t_expand * model_output' in fm
    assert 'target_v = x1 - x0' in fm
    assert 'semantic_weight = self.in_sem.unsqueeze(2) + 1' in trainer
    assert 'x0_target / 0.1' in trainer and "reduction='none'," in trainer
    assert cfg['x0_rec_weight']==100 and cfg['rot_6d'] is False
    assert cfg['diversity_loss_weight']==0 and cfg['fm_joint_expression_temporal'] is True
    assert cfg['sem_rep']=='sem' and cfg['fm_prefix_loss_free_only'] is True
    beta = F(1,10)
    checks = []
    # Both smooth-L1 branches, both signs, three times and two semantic scales.
    # The central difference is exact on each piece; no numerical tolerance.
    for t in [F(1,4),F(1,2),F(3,4)]:
        for s in [F(1),F(2)]:
            for r in [F(-2),F(-1,4),F(1,4),F(2)]:
                x,y = F(3,7),F(-2,9)
                m = y+beta*r/s
                v = (x-m)/t
                h = F(1,10**6)
                def loss(vv):
                    return beta*smooth(s*(x-t*vv-y)/beta)
                fd = (loss(v+h)-loss(v-h))/(2*h)
                analytic = -t*s*clip(r)
                assert fd==analytic
                checks.append(dict(t=frac(t),semantic_scale=frac(s),scaled_residual=frac(r),
                    exact_slope=frac(analytic),central_difference=frac(fd)))
    # Exact linear-quadratic cancellation identity as polynomial coefficients:
    # E[D'WD(m-Y)] = D'WD (m-E[Y]) for fixed D,W.
    save('source_and_scalar_derivative_v1.json',dict(
        status='PASS_SOURCE_IDENTITY_AND_%d_EXACT_DERIVATIVES'%len(checks),sources=before,
        archive_functions=snippets,scalar_checks=checks,
        actual={'new_model_calls':0,'training_updates':0,'new_native_quality_scores':0,
                'motion_label_checkpoint_payload_reads':0,'archived_source_imports':0},
        limitation='Derivative checks are implementation-independent scalar formula checks, not conditional-population moment measurements or a motion counterexample.'))
    save('stationarity_conditions_v1.json',dict(
        status='ORIGINAL_AUXILIARIES_NOT_AUTOMATICALLY_CFM_TARGET_PRESERVING',
        scope='Free output coordinates; unrestricted deterministic conditional field; t>0; fixed observable masks and normalization; differentiable branches or valid subgradients.',
        conditioning='K=(X_t,t,model-observable conditions,prefix,masks,length). sem is not added to inference conditions.',
        mean_identity='u_star=E[Z-Y|K]; m=X_t-t*u_star=E[Y|K]',
        full_gradient_at_cfm='-t*sum(lambda_j E[partial_m ell_j(m,Y,S)|K]); primary MSE contribution is zero.',
        huber='partial_m ell_H=S*clip(S*(m-Y)/beta,-1,1), beta=0.1; include fixed mask/feature normalization.',
        huber_quadratic_region='E[partial_m ell_H|K]=-(1/beta) Cov(S^2,Y|K) when all residuals are in the quadratic region.',
        classification={
            'primary_CFM':'Conditional mean field on positively weighted free coordinates.',
            'expression_linear_temporal_3':'Zero expected gradient at m if masks/scales/anchor are K-measurable; these terms alone retain the conditional mean minimizer.',
            'semantic_Huber':'Zero mean residual is insufficient after clipping or label-dependent semantic weighting.',
            'gesture_SO3_temporal_3':'Nonlinear feature expectation need not equal feature of conditional mean; branch and anchor assumptions matter.',
            'topk_tail':'Active set depends on prediction-target errors, even if the feature map were linear; nonsmooth ties require subgradient treatment.'},
        necessary_condition='Zero vector in the weighted total auxiliary conditional gradient/subgradient almost everywhere on free coordinates; component nonzero gradients may cancel.',
        not_proved=['Actual conditional auxiliary gradient is nonzero','Current original target has a wrong optimal endpoint distribution',
                    'This is the cause of measured jitter','Deleting an auxiliary improves full joint quality','Training is sufficient or useless'],
        next_scientific_boundary='A real bias claim needs conditional-population expectations at the Bayes field, or a separately justified estimate; one GT per input and gradients at the current network cannot supply that certificate.',
        training_allowed=False,new_repair_admitted=False,old_quality_STOP=True,queue_created=False))
    assert before==[bind(p) for p in sources.values()]+[bind(OLD/'protocol.json'),bind(OLD/'config.json')]
    save('analysis_handoff_v1.json',dict(status='COMPLETE_FORMULA_ANALYSIS_ONLY',source_bindings=before,
        exact_scalar_checks=len(checks),original_source_unchanged=True,
        outputs=[bind(OUT/'source_and_scalar_derivative_v1.json'),bind(OUT/'stationarity_conditions_v1.json'),bind(Path(__file__))]))
    print(json.dumps({'status':'PASS','bound_sources':len(before),'exact_scalar_derivatives':len(checks),'model_calls':0,'training_updates':0}))

if __name__=='__main__':
    main()
