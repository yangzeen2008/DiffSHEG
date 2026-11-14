"""Dormant links between new cold/learning/monitor and existing evaluation.

No owner/token issuer or launcher is supplied. Public dispatch is closed.
Services/transport must come from a future separately admitted process owner.
"""
import copy
from pathlib import Path
import types

from assets.c010_antithetic_learning_backend_v1 import DisabledLearningBackend, OwnedOutput, require
from assets.c010_antithetic_pair_cold_v1 import ColdArmFactory, compile_private_cold_type
from assets.c010_antithetic_pair_flow_v1 import GenerationBarrier, SLOTS, digest
from assets.c010_antithetic_pair_supervision_v1 import StageSupervisor
from utils.c010_antithetic_learning_cpu_v1 import BatchPlan


def relabel_full_nine_risk(summary):
    """Copy metadata only; original nine/four means and directions stay intact."""
    result = copy.deepcopy(summary)
    row = result['comparisons']['B_vs_E9']
    for split in ('train', 'development'):
        cell = row['splits'][split]
        cell['own_objective'] = 'original_nine_total'
        cell['own_objective_all_sources_decline'] = cell['fields']['original_nine_total']['all_sources_decline']
    row['own_objective_declines_on_both_fixed_supports'] = all(
        row['splits'][split]['own_objective_all_sources_decline'] for split in ('train', 'development'))
    result['paired_learning_semantics'] = dict(A_nine='I_full_nine', B_four='AT_full_nine',
        selected_four_total='AUXILIARY_REPORT_ONLY_NOT_AT_OBJECTIVE')
    return result


def _function_globals(function, **changes):
    namespace = dict(function.__globals__, **changes)
    result = types.FunctionType(function.__code__, namespace, function.__name__,
                                function.__defaults__, function.__closure__)
    result.__kwdefaults__ = copy.copy(function.__kwdefaults__)
    return result


def current_risk_type():
    """Reuse loss/grid/scalar code; replace only full-nine objective metadata."""
    from assets import c010_auxiliary_bundle_fixed_risk_v1 as R
    from assets.c010_saved_endpoint_evaluation_backend_v1 import evaluation_risk_type
    Parent = evaluation_risk_type()
    def summarize(rows, grid):
        return relabel_full_nine_risk(R.summarize_rows(rows, grid))
    Writer = type('CurrentPairRiskWriter', (R.RiskWriter,),
                  {'complete': _function_globals(R.RiskWriter.complete, summarize_rows=summarize)})
    return type('CurrentPairFixedRisk', (Parent,),
                {'run': _function_globals(Parent.run, RiskWriter=Writer)})


def train_stage_body(services, arm, family):
    """Dormant current training-child body; no next arm or evaluation here."""
    services.authorize('TRAIN_'+arm)
    result, endpoint, anchor = None, None, None
    with ColdArmFactory()._open_body(services, arm) as (runtime, orders, anchor):
        output = OwnedOutput(services.exclusive_learning_root(arm), services.budget)
        result = DisabledLearningBackend()._train_restored_arm(runtime, arm=arm, plan=BatchPlan(),
            orders=orders, budget=services.budget, output=output)
        if result['status'] == 'PASS_TRAINING_ARM_ONLY_NOT_QUALITY':
            services.check(runtime.backend)
            endpoint = dict(result['clean_checkpoints'][-1], source_arm=arm, family=family,
                epoch=14, additional_updates=755,
                model_sha256=runtime.backend.nested_hash(runtime.trainer.encoder.state_dict()))
    c = result['counters']
    return dict(status=result['status'], arm=arm, family=family, worker=services.current_worker_identity,
        restore_parent_sha256=services.backend_spec['parent']['sha256'], loaded_from='ORIGINAL_PARENT_ONLY',
        restore_anchor=anchor, endpoint=endpoint,
        counts=dict(root_calls=c['root_calls'], VJPs=c['VJPs_completed'], updates=c['steps_completed'],
                    Adam_step=1510+c['steps_completed']),
        raw_learning_result=result, automatic_retry=False, queue=[])


def evaluation_stage_body(services, endpoints, family):
    """Dormant reuse of existing no-optimizer evaluation numerical bodies."""
    services.authorize('EVALUATE')
    from assets.c010_saved_endpoint_evaluation_backend_v1 import EvaluationBackend
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    from utils import c010_auxiliary_bundle_prepare_v1 as C
    PrivateCold = compile_private_cold_type(services.helper_bindings)
    mapping = {'E9': 'E9', **SLOTS}
    slots = {slot: dict(copy.deepcopy(endpoints[track]), arm=slot, source_arm=track)
             for slot, track in mapping.items()}
    context, spec = services.new_evaluation_context(
        saved_endpoints={k: v for k, v in slots.items() if k != 'E9'}, family=family)
    require(spec['training_authorized'] is False and spec['evaluation_authorized'] is True,
            'New evaluation role forbids learning, never reuses training permit')

    class CurrentEvaluation(EvaluationBackend):
        _install_archive = PrivateCold._install_archive

        def _check(self): services.check(self)
        def _phase(self, name, seconds=None): services.evaluation_phase(name)
        def _save_json(self, relative, value): services.evaluation_json(relative, value)
        def _event(self, name, **fields): services.event(name, **fields)

        def _generate(self, selected):
            # Original parent/endpoint hash checks and solver body; no early label unlock.
            receipts, captures = B.RealBackend._generate(self, selected)
            barrier = GenerationBarrier(family, endpoints, [c['id'] for c in C.cases()])
            for row in receipts:
                converted = dict(row, track=mapping[row['track']], family=family,
                                 endpoint_sha256=slots[row['track']]['sha256'])
                barrier.add(converted)
            self.current_generation_unlock = barrier.open_labels()
            for row in receipts:
                self.context.io.seal_file(row['file']['path'])
            self.context.io.unlock_generation_inputs(receipts)  # Current all30 only.
            return receipts, captures

        def _scoring_bundles(self, receipts, captures):
            services.require_generation_unlock(self.current_generation_unlock)
            definition = services.read_bound_json('fixed_risk_definition')
            self.fixed_risk_result = current_risk_type()(self, definition, self.saved_endpoints, receipts).run()
            jobs = B.RealBackend._scoring_bundles(self, receipts, captures)
            for job in jobs:
                self.context.io.seal_file(job['bundle']['path'])
            return jobs

    backend = CurrentEvaluation(spec, context)
    decision = backend.run_evaluation()  # Existing guards forbid optimizer/autodiff/checkpoint APIs.
    counts = decision['actual_counts']
    require(counts == dict(model_calls=24768, training_model_calls=0, generation_model_calls=24000,
                           update_attempts=0, completed_updates=0), 'Actual full no-update evaluation counts')
    return dict(status='COMPLETE_NUMERICAL_EVALUATION_NOT_QUALITY_PASS', family=family,
        worker=services.current_worker_identity,
        evaluation=dict(family=family, numerical_complete=True, default_promotion=False, quality_rules_changed=False,
            counts=dict(generation_root_calls=24000, risk_root_calls=768, generation_receipts=30,
                        scoring_inputs=30, updates=0, VJPs=0),
            semantic_slots=mapping, generation_barrier=backend.current_generation_unlock,
            current_endpoints_digest=digest(endpoints), original_decision=decision),
        automatic_retry=False, queue=[])


class DormantPairPorts:
    synthetic_only = False

    def train_fresh_parent(self, *args, **kwargs):
        raise RuntimeError('PAIR_TRAIN_TRANSPORT_DISABLED_NO_CURRENT_OWNER')

    def evaluate_fresh_process(self, *args, **kwargs):
        raise RuntimeError('PAIR_EVALUATION_TRANSPORT_DISABLED_NO_CURRENT_OWNER')

    def _stage_body(self, transport, stage, payload, expected, limits, owner_started):
        # Transport is a future owner-owned source/payload audit and registration
        # service; this module issues no authorization or process by itself.
        job, controls = transport.new_registered_stage(stage, payload, expected)
        observed = StageSupervisor()._watch_body(job, controls, expected=expected,
                                               limits=limits, owner_started=owner_started)
        if observed['status'] != 'PASS_STAGE_HANDOFF_ONLY':
            return dict(status='STOP', stage=stage, family=payload['family'], supervisor=observed,
                        automatic_retry=False, queue=[])
        packet = copy.deepcopy(observed['handoff'])
        packet['all_owned_identities_exited'] = observed['exits']['all_recorded_owned_identities_exited']
        packet['supervisor'] = observed
        return packet
