"""Independent evaluation of immutable saved models; no training entry.

Reuses the original numerical generation/risk/quality bodies. Admission,
external endpoint identities and actual zero-training call counts are explicit.
"""
import ast
import copy
import json
from pathlib import Path
import sys
import time

from assets.c010_owned_backend_v6 import OwnedBackend as PublicationBackend
from assets import c010_auxiliary_bundle_fixed_risk_v1 as R
from assets import c010_owned_backend_v5 as V
from assets.c010_owned_runtime_control_v5 import checked, read_json, require
from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_auxiliary_bundle_real_backend_v1 as B


def evaluation_risk_guard(adapter):
    b = adapter.backend
    b.context.authorize()
    require(b.spec['training_authorized'] is False and b.spec['evaluation_authorized'] is True,
            'Evaluation only; no training authorization')
    require(b.context.io.installed and b.context.io.generation_unlocked, 'All30 barrier before risk')
    require(adapter.definition == read_json(checked(b.spec['fixed_risk_definition'])), 'Original risk definition')
    require(b.training_model_calls == b.update_attempts == b.completed_updates == 0, 'No hidden training')


def risk_models(adapter):
    b = adapter.backend
    require(adapter.endpoints == b.saved_endpoints and set(adapter.endpoints) == set(C.ARMS), 'Exact saved pair')
    models = [dict(track='E9', binding=b.spec['parent'],
                   model_sha256=b.protocol['parent_model_sha256'], epoch=9, total_it=3010)]
    for arm in C.ARMS:
        endpoint = adapter.endpoints[arm]
        require(Path(endpoint['path']).resolve() == Path(b.context.protocol['saved_endpoints'][arm]['path']).resolve()
                and endpoint['arm'] == arm and endpoint['epoch'] == 14 and endpoint['additional_updates'] == 755
                and C.sha(endpoint['model_sha256']), 'Exact saved e014 endpoint provenance')
        models.append(dict(track=arm, binding={k: endpoint[k] for k in ('path', 'bytes', 'sha256')},
                           model_sha256=endpoint['model_sha256'], epoch=14, total_it=4515))
    return models


class RiskCountAdmission(ast.NodeTransformer):
    def __init__(self):
        self.changes = []

    def visit_Compare(self, node):
        # Only counter assertions; numerical constants in loss/grid stay intact.
        if isinstance(node.left, ast.Attribute) and isinstance(node.left.value, ast.Name) and node.left.value.id == 'b':
            mapping = {('training_model_calls', 3010): 0, ('model_calls', 27010): 24000, ('model_calls', 27778): 24768}
            if len(node.comparators) == 1 and isinstance(node.comparators[0], ast.Constant):
                key = (node.left.attr, node.comparators[0].value)
                if key in mapping:
                    self.changes.append(key)
                    node.comparators[0].value = mapping[key]
        return self.generic_visit(node)


def evaluation_risk_type():
    tree = ast.parse(Path(R.__file__).read_text('utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FixedRiskAdapter')
    original = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    require('FIXED_RISK_DISABLED_WITH_FULL_RUN' in ast.unparse(original.body[0]), 'Original first admission guard')
    method = copy.deepcopy(original)
    method.body[0] = ast.parse('evaluation_risk_guard(self)').body[0]
    transform = RiskCountAdmission()
    method = transform.visit(method)
    require(transform.changes == [('training_model_calls', 3010), ('model_calls', 27010), ('model_calls', 27778)],
            'Only three actual counter constants changed')
    namespace = dict(vars(R), evaluation_risk_guard=evaluation_risk_guard)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(R.__file__)+':evaluation_admission_only', 'exec'), namespace)
    return type('SavedEndpointFixedRiskAdapter', (R.FixedRiskAdapter,),
                dict(run=namespace['run'], _models=risk_models))


def evaluation_score_method():
    tree = ast.parse(Path(V.__file__).read_text('utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OwnedBackend')
    method = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_score_cpu'))
    class TransportAndCount(ast.NodeTransformer):
        def __init__(self): self.counts = 0; self.transports = 0
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == 'spawn_role':
                require(ast.unparse(node.args[0]) == 'self.context', 'Exact original role parent')
                node.func = ast.parse('self.context.spawn_role', mode='eval').body
                node.args = node.args[1:]
                self.transports += 1
            return self.generic_visit(node)
        def visit_Compare(self, node):
            if ast.unparse(node.left) == 'self.model_calls' and len(node.comparators) == 1:
                require(isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value == 27778,
                        'Exact original final score counter')
                node.comparators[0].value = 24768
                self.counts += 1
            return self.generic_visit(node)
    transform = TransportAndCount()
    method = transform.visit(method)
    require(transform.counts == 1 and transform.transports == 2, 'One counter and two role transports only')
    namespace = dict(vars(V))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(V.__file__)+':evaluation_transport_and_count_only', 'exec'), namespace)
    return namespace['_score_cpu']


class EvaluationBackend(PublicationBackend):
    @staticmethod
    def _forbidden(*args, **kwargs):
        raise RuntimeError('EVALUATION_ONLY_TRAINING_OPTIMIZER_BACKWARD_OR_CHECKPOINT_FORBIDDEN')

    run_owned = _forbidden
    run = _forbidden
    _restore_parent = _forbidden
    _train_arm = _forbidden
    _clean_checkpoint = _forbidden

    def _new_trainer(self, track):
        trainer = super()._new_trainer(track)
        require(trainer.opt.mode == 'test' and not hasattr(trainer, 'opt_encoder'), 'Inference trainer without optimizer')
        trainer.encoder.requires_grad_(False)
        self.expected_current_model_sha = (self.protocol['parent_model_sha256'] if track == 'E9'
                                           else self.saved_endpoints[track]['model_sha256'])
        return trainer

    def _release_trainer(self):
        if self.trainer is not None:
            require(not hasattr(self.trainer, 'opt_encoder'), 'No optimizer on release')
            require(all(p.grad is None and not p.requires_grad for p in self.trainer.encoder.parameters()),
                    'Frozen inference parameters and no gradients')
            require(self.nested_hash(self.trainer.encoder.state_dict()) == self.expected_current_model_sha,
                    'Generation left selected endpoint parameters and buffers unchanged')
        super()._release_trainer()

    def _scoring_bundles(self, receipts, captures):
        definition = read_json(checked(self.spec['fixed_risk_definition']))
        Adapter = evaluation_risk_type()
        self.fixed_risk_result = Adapter(self, definition, self.saved_endpoints, receipts).run()
        jobs = B.RealBackend._scoring_bundles(self, receipts, captures)
        for job in jobs:
            self.context.io.seal_file(job['bundle']['path'])
        return jobs

    def _score_cpu(self, jobs):
        return evaluation_score_method()(self, jobs)

    def run_evaluation(self):
        self.context.authorize()
        require(self.context.io.installed and not self.used, 'Fresh single evaluation context')
        require(self.spec['training_authorized'] is False and self.spec['evaluation_authorized'] is True,
                'Explicit separate zero-update evaluation')
        self.used = True
        self.out = self.context.root
        self.started = self.context.grant['worker_active_started']
        self.spec['owner_budget'] = copy.deepcopy(self.context.protocol['evaluation_backend_budget'])
        self.spec['output'] = str(self.out)
        self.context.enter_phase('SETUP')
        import numpy as np
        import torch
        from unittest.mock import patch
        self.np, self.torch, self.device = np, torch, torch.device('cuda:0')
        host = None; host_flags = None
        try:
            require(torch.cuda.is_available() and torch.get_default_dtype() == torch.float32
                    and not torch.is_autocast_enabled(), 'Original CUDA FP32 setup')
            host = self._rng()
            host_flags = dict(threads=torch.get_num_threads(), deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(), benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32)
            torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
            torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
            self.cfg = read_json(checked(self.spec['original_config']))
            require((self.cfg['batch_size'], self.cfg['grad_accum_steps'], self.cfg['n_poses'], self.cfg['dim_pose'])
                    == (128, 2, 34, 141), 'Original fixed configuration')
            self.saved_endpoints = read_json(checked(self.context.protocol['saved_endpoints_binding']))
            require(self.saved_endpoints == self.context.protocol['saved_endpoints'], 'Exact immutable saved endpoints')
            self._install_archive()
            self.Dataset = self._forbidden  # No raw Dataset reads needed for these inference/loss inputs.
            # Guard actual APIs for this fresh numerical process, not just counters.
            with patch.object(torch.optim.Optimizer, '__init__', self._forbidden), \
                 patch.object(torch.Tensor, 'backward', self._forbidden), \
                 patch.object(torch.autograd, 'backward', self._forbidden), \
                 patch.object(torch.autograd, 'grad', self._forbidden):
                self._save_json('endpoints.json', self.saved_endpoints)
                receipts, captures = self._generate(self.saved_endpoints)
                jobs = self._scoring_bundles(receipts, captures)
                decision = self._score_cpu(jobs)
                self._phase('FINAL_EVIDENCE_AUDIT')
                require(self._counts() == dict(model_calls=24768, training_model_calls=0,
                    generation_model_calls=24000, update_attempts=0, completed_updates=0), 'Exact evaluation-only counts')
                decision.update(evaluation_only=True, actual_counts=self._counts(),
                    historical_training_counts=self.context.protocol['historical_training_counts'],
                    saved_endpoint_provenance=self.context.protocol['training_closure_binding'],
                    optimizer_constructions=0, backward_or_VJP=0, checkpoint_writes=0)
                self.context.check(self._counts(), force=True)
                self._save_json('metrics_result.json', decision)
                self._event('complete_metrics_only')
                return decision
        except BaseException as exc:
            try:
                self._event('STOP_NO_AUTOMATIC_RETRY', error=type(exc).__name__+': '+str(exc),
                            partial_optimizer_step_possible=False, evaluation_only=True)
            except BaseException:
                pass
            raise
        finally:
            self.context.observe_resources(torch, self.device, force=True)
            self.context.begin_cleanup()
            self._release_trainer()
            if host is not None: self._restore_rng(host)
            if host_flags is not None:
                torch.set_num_threads(host_flags['threads'])
                torch.use_deterministic_algorithms(host_flags['deterministic'], warn_only=host_flags['warn_only'])
                torch.backends.cudnn.benchmark=host_flags['benchmark']
                torch.backends.cudnn.deterministic=host_flags['cudnn_deterministic']
                torch.backends.cuda.matmul.allow_tf32=host_flags['matmul_tf32']
                torch.backends.cudnn.allow_tf32=host_flags['cudnn_tf32']
            if hasattr(self, 'old_utils_path'): sys.modules['utils'].__path__=self.old_utils_path
            if hasattr(self, 'archive_path') and self.archive_path in sys.path: sys.path.remove(self.archive_path)
