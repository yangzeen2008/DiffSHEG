"""Dormant adapter for an already restored, independently owned original trainer.

No model imports, checkpoint reads, restore factory, optimizer construction or
activation entry. Production construction requires a future verified owner;
this version's runner dispatches synthetic adapters only.
"""
import ast
from contextlib import contextmanager, ExitStack
import hashlib
import types

from assets import c010_antithetic_components_v1 as C
from assets.c010_antithetic_observer_v1 import (TERMS, SEEDS, PrivateBridgeSchedule,
                                               require, digest)


def _original_methods(source_text, expected_sha256, namespace):
    require(hashlib.sha256(source_text.encode('utf-8')).hexdigest() == expected_sha256,
            'Bound original trainer source mismatch')
    tree = ast.parse(source_text)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DDPMTrainer_beat']
    require(len(classes) == 1, 'Unique original trainer class')
    methods = {}
    for name in ('forward', 'backward_G'):
        nodes = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == name]
        require(len(nodes) == 1 and not nodes[0].decorator_list, 'Original undecorated trainer method: '+name)
        scope = dict(namespace)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<bound-original-trainer-method>', 'exec'), scope)
        methods[name] = scope[name]
    return methods


class RestoredNineTermAdapter:
    def __init__(self, *, backend, trainer_source, trainer_sha256, trainer_namespace,
                 flow_source, flow_sha256, flow_namespace, batch, branch_rng,
                 branch_rng_seed, guard_type, parent_moment_reader, adam,
                 authenticate_parent, synthetic_only=False):
        self.backend, self.trainer, self.torch = backend, backend.trainer, backend.torch
        self.synthetic_only = synthetic_only is True
        self.batch, self.branch_rng = batch, branch_rng
        self.guard_type, self.moment_reader, self.adam = guard_type, parent_moment_reader, adam
        adam.validate()
        require(adam.source_step == 1510 and adam.learning_rate == 2e-5,
                'Original Adam1510 and fixed readout LR required')
        self.authenticate_parent = authenticate_parent
        require(branch_rng_seed == SEEDS['other_randomness'], 'Fixed non-endpoint RNG seed binding')
        self.methods = _original_methods(trainer_source, trainer_sha256, trainer_namespace)
        self.flow_source, self.flow_sha256, self.flow_namespace = flow_source, flow_sha256, flow_namespace
        require(set(batch) == {'motion', 'aud_feat', 'pretrain_aud_feat', 'id', 'sem', 'indices'},
                'Exact exposed train-bank fields')
        require(tuple(batch['motion'].shape) == (16, 34, 192) and tuple(batch['sem'].shape) == (16, 34),
                'Original diagnostic batch shape')
        require(batch['indices'].tolist() == list(range(664, 680)), 'Fixed exposed train indices')
        self.parameters = tuple(self.trainer.encoder.named_parameters())
        require(bool(self.parameters) and all(p.requires_grad and p.dtype == self.torch.float32 and
                p.grad is None for _, p in self.parameters), 'Full original FP32 trainable scope with empty .grad')
        self.layout = [(name, tuple(p.shape)) for name, p in self.parameters]
        self.used, self.closed, self._grad_allowed = False, False, False
        self.close_errors, self.branch_receipts = [], []

    def _hash(self, value):
        return self.backend.nested_hash(value)

    def _rng_digest(self, state):
        def encode(value):
            if self.torch.is_tensor(value):
                value = value.detach().cpu().contiguous().numpy()
            if isinstance(value, self.backend.np.ndarray):
                return dict(shape=list(value.shape), dtype=value.dtype.str,
                            sha256=hashlib.sha256(value.tobytes()).hexdigest())
            if isinstance(value, dict): return {k:encode(v) for k,v in sorted(value.items())}
            if isinstance(value, (list, tuple)): return [encode(v) for v in value]
            return value
        return digest(encode(state))

    def _input_hash(self):
        return self._hash(self.batch)

    @contextmanager
    def open(self, ledger):
        require(not self.used, 'Restored adapter single attempt only')
        self.used, self.ledger = True, ledger
        # The parent authenticator must check actual E9/Adam1510/layout/source/role
        # against the future contract, not merely accept a declared receipt.
        self.authenticate_parent()
        self.before = dict(model=self._hash(self.trainer.encoder.state_dict()),
            optimizer=self._hash(self.trainer.opt_encoder.state_dict()), inputs=self._input_hash(),
            rng=self._rng_digest(self.backend._rng()))
        self.entry_rng = self.backend._rng()
        self.schedule = PrivateBridgeSchedule(self.torch, (16, 34, 192), self.backend.device)
        from unittest.mock import patch
        grad = self.torch.autograd.grad
        def guarded_grad(*args, **kwargs):
            if not self._grad_allowed:
                ledger.forbid('unexpected_autograd_grad')
            ledger.vjp()
            return grad(*args, **kwargs)
        def deny(name):
            def fail(*args, **kwargs): return ledger.forbid(name)
            return fail
        handle = self.trainer.encoder.register_forward_pre_hook(lambda *args: ledger.model())
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(self.torch.autograd, 'grad', guarded_grad))
                for obj, name in [(self.torch.Tensor, 'backward'), (self.torch.autograd, 'backward'),
                                  (self.torch, 'save'), (self.torch.optim.Adam, 'step'),
                                  (self.trainer.opt_encoder, 'step')]:
                    stack.enter_context(patch.object(obj, name, deny(name)))
                for name in ('update', 'step', 'save'):
                    if hasattr(self.trainer, name):
                        stack.enter_context(patch.object(self.trainer, name, deny('trainer_'+name)))
                yield self
        finally:
            for label, action in [('root_hook', handle.remove),
                    ('outer_RNG', lambda:self.backend._restore_rng(self.entry_rng))]:
                try:
                    action()
                except BaseException as exc:
                    self.close_errors.append(dict(stage=label, type=type(exc).__name__, message=str(exc)))
            self.closed = True

    @contextmanager
    def branch(self, label):
        torch, trainer = self.torch, self.trainer
        require(self._input_hash() == self.before['inputs'], 'Training inputs changed before branch')
        owners = [trainer, trainer.diffusion]
        owners += [m for _, m in trainer.encoder.named_modules() if hasattr(m, 'opt')]
        bindings = [(o, 'opt') for o in owners if hasattr(o, 'opt')]
        txn = C.BranchTransaction(option_bindings=bindings, graph_owner=trainer,
            capture_rng=self.backend._rng, restore_rng=self.backend._restore_rng,
            branch_rng=self.branch_rng, rng_digest=self._rng_digest,
            immutable_option_types=(torch.device,),
            guard_factory=lambda: self.guard_type(trainer.encoder, torch, self._hash,
                expected_batch_norm_names=('encoder_exp.hubert_encoder.1', 'encoder_ges.hubert_encoder.1')))
        self.branch_receipts.append(dict(label=label, transaction=txn.receipt))
        tape = self.schedule.next(label)
        try:
            with txn:
                with C.installed_fixed_training_loss(trainer.diffusion, self.flow_source,
                        self.flow_sha256, self.flow_namespace, tape):
                    yield txn.receipt
        finally:
            # Record input or optimizer mutation even when the body already failed.
            for label, read in [('inputs_unchanged', lambda:self._input_hash() == self.before['inputs']),
                    ('optimizer_unchanged', lambda:self._hash(trainer.opt_encoder.state_dict()) == self.before['optimizer'])]:
                try:
                    txn.receipt[label] = read()
                except BaseException as exc:
                    txn.receipt[label] = False
                    txn.receipt['cleanup_errors'].append(dict(stage=label, type=type(exc).__name__, message=str(exc)))
        require(txn.receipt['inputs_unchanged'] and txn.receipt['optimizer_unchanged'],
                'Branch changed inputs or original optimizer')

    @contextmanager
    def gradients(self, label):
        t, torch, data = self.trainer, self.torch, self.batch
        t.epoch = 10
        t.in_sem = data['sem'].to(self.backend.device)
        self.methods['forward'](t, [data['aud_feat'], data['motion'],
            t.one_hot(data['id'], t.opt.speaker_dim)],
            add_cond={'pretrain_aud_feat':data['pretrain_aud_feat'].to(self.backend.device)}, inpaint_dict={})
        self.methods['backward_G'](t)  # Original method computes loss only.
        terms, chosen = t.loss_terms, t.final_loss
        require(set(terms) == set(TERMS) and all(v.numel() == 1 and torch.isfinite(v).item()
                for v in terms.values()) and torch.isfinite(chosen).item(), 'Finite original nine weighted terms')
        grads = iterator = None
        try:
            self._grad_allowed = True
            try:
                grads = torch.autograd.grad(chosen, tuple(terms.values())+tuple(p for _,p in self.parameters),
                    allow_unused=True, create_graph=False, retain_graph=False)
            finally:
                self._grad_allowed = False
            require(len(grads) == 9+len(self.parameters), 'Complete full-network VJP return')
            for (name, term), adjoint in zip(terms.items(), grads[:9]):
                require(adjoint is not None and torch.equal(adjoint, torch.ones_like(term)),
                        'Nine-term adjoint must be one: '+name)
            def arrays():
                for grad in grads[9:]:
                    self.ledger.budget.check()
                    yield None if grad is None else grad.detach().cpu().contiguous().numpy()
            iterator = arrays()
            yield iterator
            require(all(p.grad is None for _,p in self.parameters), 'VJP must not populate .grad')
        finally:
            if iterator is not None: iterator.close()
            del grads, iterator

    def moments(self, name, start, count):
        return self.moment_reader(name, start, count)

    def verify_closed(self):
        require(self.closed, 'Adapter did not finish its outer context')
        require(not self.close_errors, 'Adapter cleanup errors: '+str(self.close_errors))
        require(self._hash(self.trainer.encoder.state_dict()) == self.before['model'], 'Original model changed')
        require(self._hash(self.trainer.opt_encoder.state_dict()) == self.before['optimizer'], 'Original Adam changed')
        require(self._input_hash() == self.before['inputs'], 'Original batch changed')
        require(self._rng_digest(self.backend._rng()) == self.before['rng'], 'Entry RNG not restored')
        require(all(p.grad is None for _,p in self.parameters), 'Unexpected accumulated gradients')
        require(all(not r['transaction']['cleanup_errors'] and r['transaction'].get('inputs_unchanged') and
                    r['transaction'].get('optimizer_unchanged') for r in self.branch_receipts),
                'One or more branch restoration receipts failed')
