"""One CPU-only synthetic loss-unit verification, without model or data loading."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'logs/c010_conditional_energy_score_unit_20261025'


def binding(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    began = time.monotonic()
    OUT.mkdir(exist_ok=False)
    unit_path = ROOT / 'utils/c010_conditional_energy_score.py'
    save('frozen_plan_v1.json', dict(
        scope='CPU synthetic tensors and derivatives of standalone physical matrix loss only',
        bindings=[binding(Path(__file__)), binding(unit_path)],
        dtype='float64 analytical/finite-difference checks, float32 numerical smoke',
        norm='exact unsquared, zero subgradient at coincidence, no epsilon tuning',
        gradient_check='two 2D synthetic angle vectors through physical rotation maps',
        deadline_seconds=120, model_calls=0, real_motion_reads=0, optimizer_updates=0,
        forbidden_modules=['models', 'trainers', 'runner', 'datasets'],
        optimizer_instances=0, optimizer_module_may_be_imported_internally_by_torch=True,
        no_old_experiment_reruns=True, original_quality_gates_unchanged=True))
    import torch
    from utils.c010_conditional_energy_score import (
        ARM_ORDER, ConditionalPairDeclaration, EMBEDDING_SCALE, conditional_energy_score)
    torch.set_num_threads(2)
    declaration = ConditionalPairDeclaration(('synthetic-c',) * 3, ('draw-1', 'draw-2'))
    checks, evidence = [], {}

    def check(name, fn):
        if time.monotonic() - began > 120:
            raise TimeoutError('Bounded CPU objective-unit verification expired')
        fn()
        checks.append(name)

    def require(value):
        if not value:
            raise AssertionError('Synthetic objective assertion failed')

    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('Invalid unit input was accepted')

    def rotations(theta, *, patterned=True):
        # Differentiable exact SO(3), all eight joints, no dataset/converter import.
        template = torch.sin(torch.arange(60, dtype=theta.dtype) * (2 * math.pi / 59))
        angle = theta[0] * template + theta[1] if patterned else theta[1].expand(60)
        c, s, z, o = angle.cos(), angle.sin(), angle * 0, angle * 0 + 1
        axes = (torch.stack((o,z,z,z,c,-s,z,s,c), -1),
                torch.stack((c,z,s,z,o,z,-s,z,c), -1),
                torch.stack((c,-s,z,s,c,z,z,z,o), -1))
        return torch.stack([axes[j % 3] for j in range(8)], 1).reshape(1,60,8,3,3)

    def pair(a=(.2,.03), b=(-.17,-.02), dtype=torch.float64):
        p = torch.tensor(a, dtype=dtype, requires_grad=True)
        q = torch.tensor(b, dtype=dtype, requires_grad=True)
        y = rotations(torch.tensor((.11,.04), dtype=dtype))
        return p, q, rotations(p), rotations(q), y

    def score(x, u, y, **kwargs):
        return conditional_energy_score(x, u, y, declaration=declaration, **kwargs)

    def scalar_reference():
        p,q,x,u,y = pair()
        dist = lambda a,b: math.sqrt(math.fsum(float(v)**2 for v in (a-b).detach().reshape(-1))) / EMBEDDING_SCALE
        expected = .5 * (dist(x,y) + dist(u,y) - dist(x,u))
        value = score(x,u,y)
        require(abs(float(value.score)-expected) < 1e-13)
        require(torch.equal(value.score, value.attraction-value.repulsion))
        evidence['score_against_independent_scalar_reference'] = dict(actual=float(value.score), expected=expected)
    check('exact_unsquared_formula_and_normalization', scalar_reference)

    def analytic_gradient():
        _,_,x,u,y = pair()
        terms = score(x,u,y)
        g1,g2 = torch.autograd.grad(terms.score,(x,u),retain_graph=True)
        norm = lambda a: torch.linalg.vector_norm(a)
        e1 = .5/EMBEDDING_SCALE*((x-y)/norm(x-y)-(x-u)/norm(x-u))
        e2 = .5/EMBEDDING_SCALE*((u-y)/norm(u-y)-(u-x)/norm(u-x))
        r1,r2 = torch.autograd.grad(terms.repulsion,(x,u))
        err = max(float((g1-e1).abs().max()),float((g2-e2).abs().max()))
        require(err < 1e-13 and r1.norm()>0 and r2.norm()>0)
        require(torch.allclose(r1,-r2,atol=1e-14,rtol=1e-12))
        evidence['two_sided_analytic_derivative'] = dict(max_error=err, repulsion_gradient_norms=[float(r1.norm()),float(r2.norm())])
    check('both_candidates_receive_analytic_attraction_and_repulsion_derivatives', analytic_gradient)

    def physical_gradcheck():
        p,q,_,_,y = pair()
        fn = lambda a,b: score(rotations(a),rotations(b),y).score
        require(torch.autograd.gradcheck(fn,(p,q),eps=1e-6,atol=1e-7,rtol=1e-5))
        grads = torch.autograd.grad(fn(p,q),(p,q))
        require(all(torch.isfinite(g).all() and g.norm()>0 for g in grads))
        require(p.grad is None and q.grad is None)
        evidence['physical_angle_gradients'] = [g.tolist() for g in grads]
    check('finite_difference_gradcheck_through_physical_rotations', physical_gradcheck)

    def shared_upstream():
        p,q,_,_,y = pair()
        separate = score(rotations(p),rotations(q),y).score
        gp,gq = torch.autograd.grad(separate,(p,q))
        shared = torch.zeros(2,dtype=torch.float64,requires_grad=True)
        value = score(rotations(p.detach()+shared),rotations(q.detach()+shared),y).score
        combined, = torch.autograd.grad(value,(shared,))
        require(torch.allclose(combined,gp+gq,atol=1e-13,rtol=1e-12))
        evidence['shared_upstream_derivative_max_error'] = float((combined-gp-gq).abs().max())
    check('both_paths_sum_at_shared_synthetic_upstream_parameters', shared_upstream)

    def exact_match():
        theta = torch.tensor((0.,0.), dtype=torch.float64)
        y = rotations(theta)
        x,u = y.clone().requires_grad_(),y.clone().requires_grad_()
        terms = score(x,u,y)
        grads = torch.autograd.grad(terms.score,(x,u))
        require(float(terms.score)==0 and all(torch.equal(g,torch.zeros_like(g)) for g in grads))
        evidence['all_coincident_score_and_gradient_norms'] = [float(terms.score),*[float(g.norm()) for g in grads]]
    check('all_coincident_exact_zero_value_finite_zero_subgradients', exact_match)

    def collapsed_pair():
        p,q,x,u,y = pair(a=(0.,0.), b=(0.,0.))
        terms = score(x,u,y)
        r1,r2 = torch.autograd.grad(terms.repulsion,(p,q),retain_graph=True)
        g1,g2 = torch.autograd.grad(terms.score,(p,q))
        require(torch.equal(r1,torch.zeros_like(r1)) and torch.equal(r2,torch.zeros_like(r2)))
        require(torch.isfinite(g1).all() and torch.equal(g1,g2))
        evidence['collapsed_pair'] = dict(repulsion_gradient_norms=[float(r1.norm()),float(r2.norm())],attraction_moves_both_together=True, no_guaranteed_split=True)
    check('coincident_draws_do_not_gain_artificial_repulsion_gradient', collapsed_pair)

    def one_matches_label():
        _,_,_,u,y = pair()
        x = y.clone().requires_grad_()
        terms = score(x,u,y)
        g1,g2 = torch.autograd.grad(terms.score,(x,u))
        require(torch.isfinite(g1).all() and torch.isfinite(g2).all())
        require(float(terms.score)==0 and g2.abs().max()<1e-13)
        require(g1.norm()>0)
        evidence['one_draw_matches_label'] = dict(score=float(terms.score),matching_draw_gradient_norm=float(g1.norm()),other_draw_gradient_norm=float(g2.norm()), note='A single pair can score zero without identifying the conditional law')
    check('one_zero_distance_has_finite_documented_subgradient', one_matches_label)

    def fp32():
        for a,b in [((.2,.03),(-.17,-.02)),((1e-7,0.),(-1e-7,0.)),((0.,0.),(0.,0.))]:
            p,q,x,u,y = pair(a,b,torch.float32)
            terms = score(x,u,y)
            grads = torch.autograd.grad(terms.score,(p,q))
            require(torch.isfinite(terms.score) and all(torch.isfinite(g).all() for g in grads))
        evidence['fp32_cases'] = 3
    check('fp32_separated_near_coincident_and_coincident_values_and_gradients', fp32)

    def swap():
        _,_,x,u,y = pair()
        require(torch.equal(score(x,u,y).score,score(u,x,y).score))
    check('draw_exchange_symmetry', swap)

    def periodic():
        _,_,x,u,y = pair()
        theta = torch.tensor((.2,.03+2*math.pi),dtype=torch.float64,requires_grad=True)
        require(abs(float(score(x,u,y).score-score(rotations(theta),u,y).score))<1e-13)
    check('equivalent_physical_rotation_parameterization', periodic)

    def invalid_declarations():
        _,_,x,u,y = pair()
        bad = [replace(declaration,condition_keys=('c','d','c')),
               replace(declaration,draw_ids=('same','same')),
               replace(declaration,sampling='antithetic'),
               replace(declaration,history='shared_first_draw_history'),
               replace(declaration,label_use='in_generation'),
               replace(declaration,arm_order=tuple(reversed(ARM_ORDER)))]
        for item in bad:
            reject(lambda: conditional_energy_score(x,u,y,declaration=item))
        evidence['invalid_declarations_rejected'] = len(bad)
    check('mismatched_condition_draw_identity_sampling_history_label_and_layout_rejected', invalid_declarations)

    def detached_candidates():
        _,_,x,u,y = pair()
        reject(lambda: score(x,u.detach(),y))
        reject(lambda: score(x.detach(),u,y))
        reject(lambda: score(x,u,y.clone().requires_grad_()))
        reject(lambda: score(x,x,y))
        reject(lambda: score(x,x.view_as(x),y))
        with torch.no_grad():
            reject(lambda: score(x,u,y))
    check('one_sided_detach_label_gradient_same_tensor_and_disabled_ad_rejected', detached_candidates)

    def invalid_matrices():
        _,_,x,u,y = pair()
        reflection = y.clone(); reflection[...,0,:] *= -1
        bad_values = [x[:,:59],x.float(),x.to(torch.int32),x.detach().clone()*2,reflection]
        nan = x.detach().clone(); nan[0,0,0,0,0] = float('nan'); bad_values.append(nan)
        for bad in bad_values:
            reject(lambda: score(bad,u,y))
        evidence['invalid_matrix_or_dtype_cases_rejected'] = len(bad_values)
    check('invalid_shape_mixed_dtype_integer_nonorthogonal_reflection_nan_rejected', invalid_matrices)

    def immutable():
        p,q,x,u,y = pair()
        saved = [v.detach().clone() for v in (p,q,x,u,y)]
        versions = [v._version for v in (p,q,x,u,y)]
        rng = torch.get_rng_state().clone()
        terms = score(x,u,y)
        torch.autograd.grad(terms.score,(p,q))
        require(all(torch.equal(v.detach(),s) and v._version==n for v,s,n in zip((p,q,x,u,y),saved,versions)))
        require(all(v.grad is None for v in (p,q)))
        require(torch.equal(rng,torch.get_rng_state()))
    check('inputs_versions_rng_and_leaf_grad_buffers_unchanged', immutable)

    def readout():
        _,_,x,u,y = pair()
        expected = score(x,u,y).score.detach()
        value = score(x.detach(),u.detach(),y,differentiable=False)
        require(torch.equal(value.score,expected) and not value.score.requires_grad)
        reject(lambda: score(x,u,y,differentiable=False))
    check('explicit_no_grad_readout_matches_differentiable_value', readout)

    forbidden = [name for name in sys.modules if name.split('.')[0] in ('models','trainers','runner','datasets')]
    require(not forbidden)
    require(not torch.cuda.is_initialized())
    result = dict(status='STANDALONE_SYNTHETIC_LOSS_UNIT_PASS_NOT_MODEL_OR_TRAINING_ADMISSION',
        tests_passed=len(checks),checks=checks,evidence=evidence,
        torch_version=torch.__version__,cuda_initialized=False,
        model_calls=0,real_motion_reads=0,optimizer_instances=0,optimizer_updates=0,
        only_synthetic_tensor_autodiff=True,real_model_gradients_measured=False,
        metadata_is_caller_declaration_not_iid_proof=True,
        original_quality_gate_changed=False,production_or_executor_wiring=False,
        old_screen_status='REGRESSION_STOP',queued_actions=[],
        wall_seconds=time.monotonic()-began)
    save('verification_result_v1.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
