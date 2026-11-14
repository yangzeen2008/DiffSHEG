"""Original-source E-direct objective and three exact references; no project imports."""
import ast
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_expression_direct_objective_CPU_20261108_v1'


def binding(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path.relative_to(ROOT)), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def encode(x):
    if isinstance(x, F):
        return dict(exact=str(x), approximate=float(x))
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [encode(v) for v in x]
    return x


def write(name, data):
    raw = json.dumps(encode(data), indent=2, allow_nan=False)
    assert len(raw.encode()) < 1 << 20
    with (OUT / name).open('x', encoding='utf-8') as f:
        f.write(raw)


def dot(x, y):
    return sum((a * b for a, b in zip(x, y)), F(0))


def matvec(A, x):
    return [dot(row, x) for row in A]


def difference(x):
    return [b - a for a, b in zip(x, x[1:])]


def main():
    start = time.perf_counter()
    OUT.mkdir(exist_ok=False)
    try:
        question = ROOT / 'logs/c010_causal_synthesis_v8_JSON_20261108_v1/next_expression_objective_question.json'
        proposal = json.loads(question.read_text())
        for b in proposal['evidence']:
            actual = binding(ROOT / b['path'])
            assert actual['bytes'] == b['bytes'] and actual['sha256'] == b['sha256']
        definition = ROOT / 'logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/definition_v1.json'
        spec = json.loads(definition.read_text())['training_definition']['backend_spec']
        inputs = [binding(question), binding(definition)]
        data = {}
        for name in ('original_config', 'original_protocol', 'source_archive'):
            b = spec[name]
            raw = Path(b['path']).read_bytes()
            assert len(raw) == b['bytes'] and hashlib.sha256(raw).hexdigest() == b['sha256']
            inputs.append(binding(b['path']))
            if name != 'source_archive':
                data[name] = json.loads(raw)
        cfg, protocol = data['original_config'], data['original_protocol']
        assert cfg['fm_joint_expression_temporal'] and cfg['fm_prefix_loss_free_only']
        assert not cfg['expression_only'] and not cfg['gesCondition_expression_only']
        assert cfg['expr_weight'] == 1 and cfg['split_pos'] == 141 and cfg['net_dim_pose'] == 192
        assert cfg['fm_prefix_frames'] == 20 and cfg['fm_prefix_context_noise_std'] == .02
        assert [cfg['expression_' + name + '_loss_weight'] for name in ('vel','acc','jerk')] == [1000,500,100]
        assert cfg['x0_rec_weight'] == 100 and cfg['n_poses'] == 34
        selected = {
            'trainers/ddpm_beat_trainer.py': {'forward','backward_G','_joint_expression_temporal_loss','_reduce_temporal_loss','_masked_batch_mean'},
            'models/flow_matching.py': {'training_losses'},
            'models/transformer.py': {'_forward_impl'},
            'utils/training_safety.py': {'weighted_prediction_mse'},
            'utils/temporal_training.py': {'expression_temporal_errors'},
            'utils/prefix_conditioning.py': {'make_training_prefix_condition','normalize_prefix_condition','anchor_known_prefix','prediction_frame_mask','future_derivative_mask','known_frame_mask'},
        }
        evidence, functions = [], {}
        with zipfile.ZipFile(spec['source_archive']['path']) as archive:
            for member, names in selected.items():
                raw = archive.read(member)
                assert hashlib.sha256(raw).hexdigest() == protocol['source_hashes'][member]
                text = raw.decode('utf-8'); tree = ast.parse(text)
                nodes = [n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
                assert {n.name for n in nodes} == names
                excerpts = []
                for node in nodes:
                    functions[(member,node.name)] = ast.unparse(node)
                    excerpts.append(dict(name=node.name,line=node.lineno,end_line=node.end_lineno,
                        source=ast.get_source_segment(text,node),AST_sha256=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()))
                evidence.append(dict(member=member,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),functions=excerpts))
        flow = functions[('models/flow_matching.py','training_losses')]
        anchor = functions[('utils/prefix_conditioning.py','anchor_known_prefix')]
        trainer = functions[('trainers/ddpm_beat_trainer.py','forward')]
        backward = functions[('trainers/ddpm_beat_trainer.py','backward_G')]
        joint = functions[('trainers/ddpm_beat_trainer.py','_joint_expression_temporal_loss')]
        assert "x0 = torch.where(condition['outpainting_mask'], condition['gt'].detach(), x_start)" in flow
        assert "'target_x0': x0" in flow and 'target_v = x1 - x0' in flow
        assert "self.real_x0 = output['target_x0']" in trainer
        assert "return torch.where(mask, condition['gt'].detach(), prediction)" in anchor
        assert 'temporal_prediction = anchor_known_prefix(self.fake_x0, self.real_x0, self.fm_prefix_condition)' in backward
        assert 'expression_temporal_errors(prediction, self.real_x0, self.opt.split_pos, self.face_std)' in joint
        assert 'weighted_frames=False' in joint and "F.smooth_l1_loss(x0_target / 0.1, x0_prediction / 0.1, reduction='none') * 0.1" in backward
        source_facts = dict(prefix_target='Same provided noisy prefix inserted in FlowMatching x0/target_x0 before target derivatives',
            temporal_prediction='Same provided prefix inserted by anchor; target arg not used there because target already anchored upstream',
            mismatch_found=False,quadratic_E='Three raw-coefficient derivative MSE with fixed std and masks; not squared predicted derivative alone',
            main_E='Positive free-coordinate isotropic quadratic in clean residual, scaled by1/t^2,expr_weight1',
            Huber='delta.1 SmoothL1 with sem+1 applied to both arguments; not quadratic',
            semantic_dependence='Batch sem is supervised; determinacy given all E-visible information not established',
            parameter_scope='E-direct output-space only; detached G numerical dependence and shared audio gradients not claimed resolved')
        write('source_evidence.json',dict(status='BOUND_ORIGINAL_SIX_SOURCES_TEXT_AST_ONLY',inputs=inputs,members=evidence,facts=source_facts))

        # 1: coherent non-diagonal quadratic has the mean as unique optimum.
        Q = [[F(5),F(-3)],[F(-3),F(5)]]
        ys, probabilities = [[F(0),F(1)],[F(2),F(-1)]], [F(1,4),F(3,4)]
        mu = [sum((p*y[i] for p,y in zip(probabilities,ys)),F(0)) for i in range(2)]
        gradient = [sum((2*p*matvec(Q,[mu[j]-y[j] for j in range(2)])[i]
                         for p,y in zip(probabilities,ys)),F(0)) for i in range(2)]
        perturbation = [F(1,10),F(-1,5)]
        risk_excess = dot(perturbation,matvec(Q,perturbation))
        assert mu == [F(3,2),F(-1,2)] and gradient == [0,0] and risk_excess == F(37,100)

        # 2: a deliberately mismatched affine prefix WOULD shift the optimum.
        # This is a rejected countercontrol, not the authenticated project path.
        alpha, lam, c, mean_known, mean_free = F(2),F(3),F(1,10),F(0),F(1,2)
        mismatch_optimum = mean_free + lam/(alpha+lam)*(c-mean_known)
        mismatch_gradient = 2*alpha*(mismatch_optimum-mean_free)+2*lam*(mismatch_optimum-c-mean_free+mean_known)
        assert mismatch_optimum == F(14,25) and mismatch_gradient == 0

        # 3: original relative main/Huber weights at t=.5 on a finite prior.
        # One E channel over34 cold frames, Y=S*u, S~Bernoulli(1/5).
        # At X=u/4, the two Gaussian likelihoods agree, so posterior p=1/5.
        # Other E coordinates are deterministic0; no actual data are sampled.
        u = [F(1)]*34;u[1] = F(2)
        p,t,delta,alpha,beta = F(1,5),F(1,2),F(1,10),F(4000),F(100)
        mean = [p*x for x in u]
        offset = -beta/(2*alpha)*(1-2*p)
        optimum = [x+offset for x in mean]
        assert all(x>delta and x-y < -delta for x,y in zip(optimum,u))
        expected_huber_gradient = F(1)-2*p
        total_gradient = [2*alpha*(x-y)+beta*expected_huber_gradient for x,y in zip(optimum,mean)]
        assert total_gradient == [0]*34 and offset == F(-3,400)
        # Every temporal quadratic expectation has zero gradient here, for ANY
        # positive original weights/std/reductions: D_order(optimum-mean)=0.
        error = [x-y for x,y in zip(optimum,mean)]
        for order in range(1,4):
            error = difference(error)
            assert all(v == 0 for v in error)
        score_factor = (1-t)/t**2*p*(1-p)
        mprime = [x+beta/alpha for x in u]
        J = [[score_factor*mprime[i]*u[j] for j in range(2)] for i in range(2)]
        assert J[0][1] == F(82,125) and J[1][0] == F(81,125)
        assert J[0][1]-J[1][0] == F(1,125)
        assert difference(optimum) == difference(mean)
        result = dict(status='COMPLETE_E_DIRECT_OBJECTIVE_SCREEN_NOT_PROJECT_QUALITY',source_facts=source_facts,
            coherent_quadratic=dict(Q=Q,mean=mu,mean_gradient=gradient,perturbation=perturbation,risk_excess=risk_excess),
            hypothetical_mismatch=dict(alpha=F(2),lambda_=lam,c=c,mean_known=mean_known,mean_free=mean_free,optimum=mismatch_optimum,gradient=mismatch_gradient,actual_source_has_this_mismatch=False),
            original_shape_Huber_reference=dict(frames=34,prior='Y=S*u;u=(1,2,1,...,1),S Bernoulli1/5; Gaussian bridge,t=.5,X=u/4;gamma1',
                main_alpha=alpha,Huber_beta=beta,delta=delta,posterior=p,mean_first_two=mean[:2],optimum_first_two=optimum[:2],constant_shift=offset,
                expected_Huber_gradient_at_mean=expected_huber_gradient,total_gradient_at_optimum=total_gradient,
                temporal_quadratic_gradient_at_optimum='Exactly0 for all3 orders; conditional expected residual is constant',
                input_Jacobian_first_two=J,Jacobian_antisymmetry=F(1,125),
                derivative_targets_equal_conditional_mean=True,
                caveat='Constructed after E9 measurements; existence proof, not a fit or independent confirmation. Not physical amplitude shrinkage, density transport or actual main-cause proof.'),
            general_result='Coherent fixed quadratic metric preserves the E-visible conditional mean; actual noisy-prefix mismatch suspicion ruled out. Nonquadratic Huber can shift that mean and yield nonsymmetric readout at the exact E-direct population optimum.',
            output_gradient_alignment='For coherent targets, Euclidean E-direct quadratic/Huber auxiliary gradients have nonnegative dot with the E-main output gradient, per sample. Not a parameter/Adam/shared-gradient certificate.',
            new_project_arrays=0,new_models=0,random_samples=0,VJP=0,updates=0,quality_scores=0,remote_roles=0,
            old_formal_neural_RNG_flags='UNKNOWN_PRESERVED',elapsed_seconds=time.perf_counter()-start,
            source_binding=binding(__file__),input_bindings=inputs)
        assert time.perf_counter()-start < 5
        write('result.json',result)
        print(json.dumps(dict(status=result['status'],elapsed_seconds=result['elapsed_seconds'],model_calls=0)),flush=True)
    except BaseException as error:
        write('STOP.json',dict(status='STOP_NO_AUTOMATIC_RETRY',error=repr(error),elapsed_seconds=time.perf_counter()-start))
        raise


if __name__ == '__main__':
    main()
