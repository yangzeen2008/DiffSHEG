"""Scope-only wrappers around the existing complete loop and original math.

No execution on import, public launcher, new gradient algorithm or activation.
"""
from assets.c010_antithetic_learning_backend_v1 import DisabledLearningBackend, OwnedOutput, require
from assets.c010_antithetic_probe_source_v4 import ClosedSourceV4Factory
from utils.c010_antithetic_learning_cpu_v1 import BatchPlan


class ScopedTrainingRuntime:
    def __init__(self,runtime,services): self.core,self.services = runtime,services
    def __getattr__(self,name): return getattr(self.core,name)

    def attach_counter(self,counter):
        self.core.attach_counter(counter)
        self.services.observation_counter = counter
        self.services.guard.bind_runtime(self.core)

    def paired_microbatch(self,draw,div,budget):
        self.services.lease.check('LEARNING_SCOPE')
        with self.services.guard.pair(draw.key):
            return self.core.paired_microbatch(draw,div,budget)

    def optimizer_boundary(self,budget):
        self.services.lease.check('LEARNING_SCOPE')
        with self.services.guard.update():
            return self.core.optimizer_boundary(budget)

    def checkpoint(self,arm,epoch,schedule,output):
        self.services.lease.check('EPOCH_CHECKPOINT')
        with self.services.guard.checkpoint(epoch):
            result = self.core.checkpoint(arm,epoch,schedule,output)
            self.services.io.seal(result['path'])
            return result


def run(*args,**kwargs):
    raise RuntimeError('FULL_TRAINING_PORT_DISABLED_NO_FORMAL_ACTIVATION')


def _owned_training_stage(services,arm,family):
    services.lease.check('LEARNING_SCOPE')
    require(arm == services.lease.contract['stage'].removeprefix('TRAIN_'),'Current full training arm')
    try:
        with ClosedSourceV4Factory()._open_body(services,arm) as (runtime,orders,anchor):
            output = OwnedOutput(services.exclusive_learning_root(arm),services.budget)
            scoped = ScopedTrainingRuntime(runtime,services)
            result = DisabledLearningBackend()._train_restored_arm(scoped,arm=arm,plan=BatchPlan(),
                orders=orders,budget=services.budget,output=output)
            endpoint = None
            if result['status'] == 'PASS_TRAINING_ARM_ONLY_NOT_QUALITY':
                services.guard.verify_complete()
                require(len(result['clean_checkpoints']) == 5,'Five original clean epoch checkpoints')
                services.check(runtime.backend)
                endpoint = dict(result['clean_checkpoints'][-1],source_arm=arm,family=family,
                    epoch=14,additional_updates=755,
                    model_sha256=runtime.backend.nested_hash(runtime.trainer.encoder.state_dict()))
            c = result['counters']
            return dict(status=result['status'],arm=arm,family=family,worker=services.current_worker_identity,
                restore_parent_sha256=services.backend_spec['parent']['sha256'],loaded_from='ORIGINAL_PARENT_ONLY',
                restore_anchor=anchor,endpoint=endpoint,
                counts=dict(root_calls=c['root_calls'],VJPs=c['VJPs_completed'],updates=c['steps_completed'],
                            Adam_step=1510+c['steps_completed']),
                native_counters=c,API_counts=services.guard.receipt(),raw_learning_result=result,
                possible_partial_step=c['possible_partial_step'],
                actual_updates_certified=None if c['possible_partial_step'] else c['steps_completed'],
                generation=0,quality_scores=0,automatic_retry=False,automatic_resume=False,queue=[])
    finally: services.close()
