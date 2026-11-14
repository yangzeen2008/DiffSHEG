"""Prepared, default-closed REAL learning-path acceptance body. Not run.

Two independent cold workers would each observe one batch128 pair (2 roots,
2 VJPs), restore state, and roundtrip ONE diagnostic E9 snapshot: zero updates,
zero generated motion, zero quality scores. No entry/owner activation exists.
"""
import copy
import sys

from assets.c010_antithetic_learning_backend_v1 import Counters, TensorPairState, require
from assets.c010_antithetic_pair_cold_v1 import ColdArmFactory
from utils.c010_antithetic_learning_cpu_v1 import BatchPlan, PairSchedule


def disabled_probe_contract():
    return dict(schema='c010_new_learning_path_zero_update_acceptance_v1',
        execution_enabled=False, training_authorized=False, generation_authorized=False,
        scoring_authorized=False, activation_created=False,
        arms=['I', 'AT'], stage_order=['PROBE_I', 'PROBE_AT'], independent_fresh_workers=True,
        parent='E9_Adam1510', epochs=[10], microbatch=128, microbatch_index=0,
        per_arm=dict(root_calls=2, VJPs=2, optimizer_constructions=1, optimizer_step_attempts=0,
                     updates=0, diagnostic_checkpoint_roundtrips=1),
        total=dict(root_calls=4, VJPs=4, updates=0, generation=0, quality_scores=0),
        limits_proposal=dict(total_seconds=1200, setup_seconds=120, per_arm_seconds=420,
            publication_seconds=120, cleanup_seconds=120, host_RSS_bytes=16 << 30,
            CUDA_allocated_bytes=10 << 30, CUDA_reserved_bytes=11 << 30,
            owned_output_bytes=8 << 30, checkpoint_bytes=3 << 30),
        diagnostics='New batch128 paired graph/state and serialization only; not more noise/variance research',
        checkpoint_name='probe_roundtrip_E9.tar', snapshot_is_not_trained_endpoint=True,
        no_clip_or_step=True, restore_model_Adam_buffers_RNG=True,
        accepts_sealed_inputs=False, automatic_retry=False, queue=[])


def run(*args, **kwargs):
    raise RuntimeError('NEW_ZERO_UPDATE_PROBE_DISABLED_PREPARED_NOT_ACTIVATED')


def _owned_body(services, arm, family):
    """Dormant; caller must first install the new role and audited IO service."""
    services.lease.check('PROBE_PAIR')
    require(arm == services.lease.contract['stage'].removeprefix('PROBE_'), 'Current one-arm probe only')
    result = None
    try:
        with ColdArmFactory()._open_body(services, arm) as (runtime, orders, anchor):
            backend, torch, trainer = runtime.backend, runtime.torch, runtime.trainer
            runtime.begin_epoch(10)
            counter = Counters(BatchPlan(), synthetic=False)
            runtime.attach_counter(counter)
            runtime.prepare_batch(orders[0][:128])
            before = TensorPairState(runtime)
            entry_model = backend.nested_hash(trainer.encoder.state_dict())
            entry_adam = backend.nested_hash(trainer.opt_encoder.state_dict())
            snapshot = None
            try:
                draw = PairSchedule(arm).next(10, 0)
                counter.begin_pair(10, 0)
                with services.guard.action('PAIR'):
                    runtime.paired_microbatch(draw, 2., services.budget)
                require(counter.root_calls == counter.vjps_completed == 2 and counter.steps_completed == 0
                    and counter.step_attempts == counter.clip_calls == 0, 'Exact pair, no clip/step')
            finally:
                trainer.opt_encoder.zero_grad(set_to_none=True)
                before.restore(before.entry)  # Undo diagnostic BN/RNG commit, never restore parameters.
            require(backend.nested_hash(trainer.encoder.state_dict()) == entry_model
                and backend.nested_hash(trainer.opt_encoder.state_dict()) == entry_adam
                and {int(v['step']) for v in trainer.opt_encoder.state.values()} == {1510},
                'Original model/Adam unchanged after learning-path observation')
            del before
            state = dict(encoder=trainer.encoder.state_dict(), opt_encoder=trainer.opt_encoder.state_dict(),
                ep=9, total_it=3010, diagnostic_only=True, zero_update_probe=True, arm=arm, family=family)
            try:
                services.lease.check('CHECKPOINT_ROUNDTRIP')
                with services.guard.action('ROUNDTRIP'):
                    snapshot = services.output.publish('probe_roundtrip_E9.tar',
                        lambda stream: torch.save(state, stream), checkpoint=True)
                services.io.seal(snapshot['path'])
            finally:
                del state
            restored = torch.load(snapshot['path'], map_location='cpu', mmap=True)
            try:
                require(restored['ep'] == 9 and restored['zero_update_probe'] is True
                    and backend.nested_hash(restored['encoder']) == entry_model
                    and backend.nested_hash(restored['opt_encoder']) == entry_adam,
                    'Bounded serialized E9/Adam roundtrip content')
            finally:
                del restored
            require(services.guard.grad_attempts == 2 and services.guard.optimizer_constructions == 1
                and services.guard.save_attempts == 1, 'Actual API limits, no hidden optimizer/smoke')
            result = dict(status='COMPLETE_ZERO_UPDATE_LEARNING_PATH_ACCEPTANCE_ONLY', family=family,
                arm=arm, worker=copy.deepcopy(services.current_worker_identity),
                counters=counter.receipt(), restore_anchor=anchor, snapshot=snapshot,
                model_unchanged=True, Adam_unchanged=True, buffers_and_RNG_restored=True,
                updates=0, generation=0, quality_scores=0, no_quality_claim=True,
                automatic_retry=False, queue=[])
        return result
    finally:
        services.close()
