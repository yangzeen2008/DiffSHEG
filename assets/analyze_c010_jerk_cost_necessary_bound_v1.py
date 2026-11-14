"""Saved-scalar necessary bound; no trajectories, scoring, or model calls.

Protecting squared error ||j-g||^2 <= e implies ||j|| >= (||g||-sqrt(e))_+.
The bound relaxes all kinematic, pose, amplitude, seam, world and other costs.
It is never a candidate generator or an admissible surrogate quality gate.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2'
OUT=ROOT/'logs/c010_jerk_cost_necessary_bound_CPU_20261107_v1'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def main():
    OUT.mkdir(exist_ok=False)
    inputs=[bind(RUN/'metrics_result.json'),bind(RUN/'quality_decision/index.json')]
    for path in ('utils/rollout_objectives.py','utils/c010_arm_screen_metrics.py',
                 'utils/c010_arm_screen_gate.py','utils/c010_es_control_evaluation.py',
                 'utils/c010_auxiliary_bundle_quality_v1.py',
                 'assets/experimental_rollout_pair_quality_v1.py'):
        inputs.append(bind(ROOT/path))
    save('plan_v1.json',dict(status='FIXED_QUESTION_BEFORE_SAVED_SCALAR_ANALYSIS',
        question='Does preserving each E9 interior arm jerk matching MSE already rule out a five-percent reduction of pooled own jerk?',
        formula='l_i=max(0,sqrt(target_energy_i)-sqrt(E9_matching_MSE_i)); L=sqrt(mean_source(mean_seed(l_i^2)))',
        interpretation='L > .95*E9_RMS rules out this necessary condition; L <= threshold is only inconclusive for the full original gate.',
        scope='Exactly ten exposed E9 metric JSONs, two arms, same interior support, 15fps, vector-norm-squared reduction.',
        exclusions=['No motion/GT arrays or checkpoints.','No candidate construction, mixing, solving, scoring, or altered gate.',
                    'No claim that an arbitrary derivative array is integrable into a legal SO3 trajectory.'],
        initial_bindings=inputs))
    result=read(RUN/'metrics_result.json');index=read(RUN/'quality_decision/index.json')
    assert bind(RUN/'quality_decision/index.json')==result['decision_index']
    entries=[r for r in result['metric_result']['cases'] if r['track']=='E9']
    assert len(entries)==10
    records=[]
    for entry in entries:
        path=Path(entry['path'])
        assert path.resolve().parent==(RUN/'metrics').resolve()
        receipt=bind(path);assert receipt['sha256']==entry['sha256'];inputs.append(receipt)
        packet=read(path);m=packet['metrics']
        definition=m['measurement_definition']
        assert definition['fps']==15 and definition['unique_committed_frames']==60
        # Source frozen arithmetic is inspected but never imported or executed.
        for path,sha in packet['frozen_math_bindings'].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha
        for arm in ('left_arm','right_arm'):
            field='gesture_jerk/interior/'+arm
            energy=m['self_motion'][field]
            p=energy['prediction_energy'];g=energy['target_energy']
            e=m['native173']['component_mse/'+field]
            assert all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in (p,g,e))
            lower=max(0.,math.sqrt(g)-math.sqrt(e))
            # A scalar consistency check on the saved norms, not a gate tolerance.
            assert lower <= math.sqrt(p)+1e-10*max(1.,math.sqrt(p))
            records.append(dict(case_id=entry['case_id'],arm=arm,
                E9_prediction_energy=p,target_energy=g,E9_matching_MSE=e,
                necessary_own_jerk_RMS_lower_bound=lower,
                zero_jerk_allowed_by_this_single_relaxed_constraint=e>=g))
    outcomes=[]
    for arm in ('left_arm','right_arm'):
        rows=[r for r in records if r['arm']==arm]
        # Fixed support: five sources, each with the same two seeds.
        # Equal ten-row mean equals the unchanged nested source/seed mean.
        groups={}
        for row in rows:
            clip,seed=row['case_id'].rsplit('_seed_',1)
            groups.setdefault(clip,{})[int(seed)]=row
        assert len(groups)==5 and all(set(v)=={1234,4321} for v in groups.values())
        pooled=lambda key,transform:math.sqrt(math.fsum(
            math.fsum(transform(r[key]) for r in group.values())/2
            for group in groups.values())/5)
        baseline=pooled('E9_prediction_energy',lambda x:x)
        lower=pooled('necessary_own_jerk_RMS_lower_bound',lambda x:x*x)
        saved=next(c for c in index['comparisons']['A_vs_E9']['benefit_checks']
                   if c['metric']=='gesture_jerk/interior/'+arm)['baseline']
        assert math.isclose(baseline,saved,rel_tol=1e-14,abs_tol=1e-12)
        threshold=.95*baseline
        outcomes.append(dict(arm=arm,E9_pooled_RMS=baseline,
            original_five_percent_threshold=threshold,pooled_necessary_lower_bound=lower,
            lower_bound_ratio_to_E9=lower/baseline,
            rules_out_original_five_percent_target=lower>threshold,
            zero_jerk_allowed_cases=sum(r['zero_jerk_allowed_by_this_single_relaxed_constraint'] for r in rows),
            source_count=5,cases=10))
    ruled_out=any(r['rules_out_original_five_percent_target'] for r in outcomes)
    save('necessary_bound_result_v1.json',dict(
        status='SAVED_SCALAR_NECESSARY_BOUND_NOT_NEW_MOTION_EVALUATION',
        records=records,arms=outcomes,
        decision='NECESSARY_SUBSET_INCOMPATIBLE' if ruled_out else 'NO_INCOMPATIBILITY_CERTIFICATE_FROM_THIS_BOUND',
        complete_gate_feasibility='NOT_ESTABLISHED',
        complete_gate_infeasibility_proven=ruled_out,
        deployable_correction_direction='NOT_PROVIDED',
        limits=['A weak relaxed bound passing does not prove a full feasible trajectory exists.',
                'No minimum or threshold is proposed for deployment; the calculation uses saved GT-dependent statistics.',
                'Original local untransported jerk convention, not world or covariant jerk.',
                'Existing pool selection impossibility and this any-derivative lower bound have different scopes.',
                'No numerical robustness theorem or population inference.']))
    assert all(bind(Path(row['path']))==row for row in inputs)
    save('completion_v1.json',dict(status='COMPLETE',input_bindings=inputs,inputs_unchanged=True,
        script=bind(Path(__file__)),output_bindings=[bind(OUT/'plan_v1.json'),bind(OUT/'necessary_bound_result_v1.json')],
        model_calls=0,parameter_updates=0,new_generation=0,new_motion_measurements=0,
        new_quality_evaluator_calls=0,arrays_or_weights_loaded=0,background_queue=[]))
    print(json.dumps(dict(arms=outcomes,decision='NECESSARY_SUBSET_INCOMPATIBLE' if ruled_out
                         else 'NO_INCOMPATIBILITY_CERTIFICATE_FROM_THIS_BOUND',inputs_unchanged=True)))


if __name__=='__main__':
    main()
