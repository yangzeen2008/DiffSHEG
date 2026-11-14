"""C7-only owned execution source. Its owner/context gate stays closed.

No standalone activation or historical permit can start this module. Sources
and numerical reuse can be reviewed without creating a backend instance.
"""
import json
from pathlib import Path

from assets.c010_c7_training_backend_v1 import C7TrainingBackend, ARM
from assets import c010_c7_execution_adapters_v1 as A
from utils import c010_auxiliary_bundle_real_backend_v1 as B
from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_c7_quality_join_v1 as J


class OwnedBackend(C7TrainingBackend):
    def _admission(self,permit=None):
        self.context.authorize()  # New runtime gate is permanently closed in this version.
        B.require(self.context.protocol['training_arms']==[ARM],'Single C7 protocol only')

    def run_owned(self):
        self._admission()
        hand=json.loads(B.read_bound(self.context.protocol['reference_handoff_binding']).read_text('utf-8'))
        self.reference_receipts=hand['generation_receipts']
        self.c7_methods,self.source_adaptations=A.methods(self)
        return self.c7_methods['run'](self)

    def run(self,*args,**kwargs):
        raise RuntimeError('C7_REQUIRES_NEW_OWNED_CONTEXT')

    def _new_trainer(self,arm):
        trainer=super()._new_trainer(arm)
        if self.phase=='GENERATE_C7_ALL10':
            B.require(not hasattr(trainer,'opt_encoder') and trainer.opt.mode=='test','No generation optimizer')
            trainer.encoder.requires_grad_(False)
        return trainer

    def _generate(self,endpoints):
        B.require(set(endpoints)=={ARM},'No regeneration of saved E9/A/B')
        self.c7_endpoint=endpoints[ARM]
        receipts,captures=self.c7_methods['generate'](self,endpoints)
        for row in receipts:self.context.io.seal_file(row['file']['path'])
        self.context.io.unlock_generation_inputs(receipts)
        return receipts,captures

    def _save_json(self,relative,value):
        if relative=='generation_complete.json':
            value=dict(value,c7_endpoint=self.c7_endpoint)
        return super()._save_json(relative,value)

    def _release_trainer(self):
        if self.phase=='GENERATE_C7_ALL10' and self.trainer is not None:
            B.require(all(not p.requires_grad and p.grad is None for p in self.trainer.encoder.parameters()),
                      'Generation parameters remain frozen')
            B.require(self.nested_hash(self.trainer.encoder.state_dict())==self.c7_endpoint['model_sha256'],
                      'C7 generation endpoint state unchanged')
        return super()._release_trainer()

    def _scoring_bundles(self,receipts,captures):
        J.generation_barrier(self.reference_receipts,receipts)
        definition=json.loads(B.read_bound(self.spec['fixed_risk_definition']).read_text('utf-8'))
        self.fixed_risk_result=self.c7_methods['risk_type'](self,definition,{ARM:self.c7_endpoint},receipts).run()
        jobs=self.c7_methods['bundles'](self,receipts,captures)
        for job in jobs:self.context.io.seal_file(job['bundle']['path'])
        return jobs

    def _score_cpu(self,jobs):
        return self.c7_methods['score'](self,jobs)

    def describe(self):
        return dict(status='C7_OWNED_SOURCE_CHAIN_ONLY_NOT_ACTIVATED',execution_enabled=False,
            training_authorized=False,execution_ready=False,actual_state_verified=False,
            actual_runtime_verified=False,default_promotion=False,queue=[])
