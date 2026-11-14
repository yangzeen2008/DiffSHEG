"""Dormant partial-epoch update-boundary diagnostic; never a training launcher."""
from assets.c010_antithetic_learning_backend_v1 import Counters, require
from assets.c010_antithetic_probe_source_v4 import ClosedSourceV4Factory
from utils.c010_antithetic_learning_cpu_v1 import BatchPlan, PairSchedule


def run(*args, **kwargs):
    raise RuntimeError('MINIMUM_UPDATE_BODY_PREPARED_NO_ACTIVATION')


def _owned_body(services, arm, family):
    services.lease.check('MINIMUM_UPDATE')
    require(arm == services.lease.contract['stage'].removeprefix('MINSTEP_'), 'Current independent arm')
    try:
        with ClosedSourceV4Factory()._open_body(services, arm) as (runtime, orders, anchor):
            backend, torch, trainer = runtime.backend, runtime.torch, runtime.trainer
            runtime.begin_epoch(10)
            counter = Counters(BatchPlan(), synthetic=False)
            runtime.attach_counter(counter)
            services.guard.bind_runtime(runtime)
            entry_model = backend.nested_hash(trainer.encoder.state_dict())
            entry_Adam = backend.nested_hash(trainer.opt_encoder.state_dict())
            entry_parameters = backend.nested_hash(dict(trainer.encoder.named_parameters()))
            bn_entry = {name: int(value.item()) for name, value in trainer.encoder.named_buffers()
                        if name.endswith('num_batches_tracked')}
            require(len(bn_entry) == 2, 'Original two BN counters')
            schedule = PairSchedule(arm)
            try:
                for micro in (0, 1):
                    runtime.prepare_batch(orders[0][128*micro:128*(micro+1)])
                    counter.begin_pair(10, micro)
                    with services.guard.action('PAIR_'+str(micro)):
                        runtime.paired_microbatch(schedule.next(10, micro), 2., services.budget)
                with services.guard.action('UPDATE'):
                    runtime.optimizer_boundary(services.budget)
                require(counter.cursor == 2 and counter.root_calls == counter.vjps_completed == 4
                        and counter.clip_calls == counter.step_attempts == counter.steps_completed == 1,
                        'Exact two-microbatch one-update diagnostic')
                require(all(p.grad is None for _, p in runtime.parameters), 'Clean update boundary')
                require({int(v['step']) for v in trainer.opt_encoder.state.values()} == {1511}, 'Original Adam1511')
                bn_after = {name: int(value.item()) for name, value in trainer.encoder.named_buffers()
                            if name.endswith('num_batches_tracked')}
                require(bn_after == {name: value+2 for name, value in bn_entry.items()},
                        'Commit exactly one BN increment per original microbatch')
                updated_model = backend.nested_hash(trainer.encoder.state_dict())
                updated_Adam = backend.nested_hash(trainer.opt_encoder.state_dict())
                updated_parameters = backend.nested_hash(dict(trainer.encoder.named_parameters()))
                require(updated_model != entry_model and updated_Adam != entry_Adam
                        and updated_parameters != entry_parameters, 'Actual parameter change, not just BN buffers')
                state = dict(encoder=trainer.encoder.state_dict(), opt_encoder=trainer.opt_encoder.state_dict(),
                             ep=9, total_it=3012, epoch_in_progress=10, completed_epoch=False,
                             diagnostic_only=True, minimum_update_only=True, clean_update_boundary=True,
                             automatic_resume=False, arm=arm, family=family, counters=counter.receipt(),
                             rng=backend._rng())
                try:
                    services.lease.check('CHECKPOINT_ROUNDTRIP')
                    with services.guard.action('ROUNDTRIP'):
                        snapshot = services.output.publish('minimum_update_'+arm+'.tar',
                            lambda stream: torch.save(state, stream), checkpoint=True)
                    services.io.seal(snapshot['path'])
                finally:
                    del state
                restored = torch.load(snapshot['path'], map_location='cpu', mmap=True)
                try:
                    require(restored['completed_epoch'] is False and restored['clean_update_boundary'] is True
                            and restored['epoch_in_progress'] == 10 and restored['automatic_resume'] is False
                            and restored['minimum_update_only'] is True and restored['ep'] == 9
                            and restored['total_it'] == 3012 and restored['counters'] == counter.receipt()
                            and backend.nested_hash(restored['encoder']) == updated_model
                            and backend.nested_hash(restored['opt_encoder']) == updated_Adam,
                            'Partial epoch diagnostic roundtrip; never a completed-epoch endpoint')
                finally:
                    del restored
                return dict(status='COMPLETE_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE_ONLY', arm=arm, family=family,
                            worker=services.current_worker_identity, counters=counter.receipt(), restore_anchor=anchor,
                            snapshot=snapshot, entry_model=entry_model, updated_model=updated_model,
                            entry_parameters=entry_parameters, updated_parameters=updated_parameters,
                            entry_Adam=entry_Adam, updated_Adam=updated_Adam, Adam_step=1511,
                            bn_entry=bn_entry, bn_after=bn_after, clean_update_boundary=True,
                            completed_epoch=False, updates=1, generation=0, quality_scores=0,
                            no_quality_claim=True, automatic_resume=False, automatic_retry=False, queue=[])
            finally:
                trainer.opt_encoder.zero_grad(set_to_none=True)
    finally:
        services.close()
