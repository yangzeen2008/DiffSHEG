"""Read-only provenance seams. Import performs no payload, process or model IO."""
from contextlib import contextmanager
import copy
import hashlib
import json
import inspect
import os
from pathlib import Path
import re

from assets.c010_antithetic_observer_v1 import TERMS, digest, require

ROOT = Path(__file__).resolve().parents[1]
BLUEPRINT = ROOT/'logs/c010_C7_source_chain_CPU_20261107_v1/source_chain_blueprint_final_v1.json'
BANK = ROOT/'logs/e580_matched_pilot_bank_and_driver_20261020/training_bank_v1.npz'
FIELDS = ('motion', 'aud_feat', 'pretrain_aud_feat', 'id', 'sem', 'indices')


def file_sha(stream):
    h = hashlib.sha256()
    for block in iter(lambda:stream.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def metadata_json(binding):
    path = Path(binding['path']).resolve()
    require(path.suffix == '.json' and path.stat().st_size <= 1 << 20, 'Bound small metadata only')
    raw = path.read_bytes()
    require(len(raw) == binding['bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256'],
            'Metadata binding changed')
    return json.loads(raw)


def proposal_references():
    """Copy selected known payload bindings, WITHOUT opening/statting payloads."""
    raw = BLUEPRINT.read_bytes()
    require(len(raw) <= 1 << 20, 'Bounded source blueprint')
    blueprint = json.loads(raw)
    spec = blueprint['backend_spec']
    protocol = metadata_json(spec['original_protocol'])
    config = metadata_json(spec['original_config'])
    selected = {'parent':copy.deepcopy(spec['parent']),
                'source_archive':copy.deepcopy(spec['source_archive'])}
    bank = [r for r in blueprint['io_manifest_template']['read_only_files'] if Path(r['path']) == BANK]
    require(len(bank) == 1, 'Unique exposed training bank binding')
    selected['training_bank'] = {k:bank[0][k] for k in ('path','bytes','sha256')}
    for label, suffix in [('axis_mean','axis_angle_mean.npy'), ('axis_std','axis_angle_std.npy'),
                          ('face_mean','facial52/json_mean.npy'), ('face_std','facial52/json_std.npy')]:
        path = Path(spec['cache_root'])/'train'/suffix
        found = [r for r in blueprint['io_manifest_template']['read_only_files'] if Path(r['path']) == path]
        require(len(found) == 1, 'Unique training normalization binding')
        selected[label] = {k:found[0][k] for k in ('path','bytes','sha256')}
    return dict(schema='c010_antithetic_provenance_proposal_v1',
        blueprint=dict(path=str(BLUEPRINT),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
        original_protocol=copy.deepcopy(spec['original_protocol']),
        original_config=copy.deepcopy(spec['original_config']),
        backend_spec={key:copy.deepcopy(spec[key]) for key in
                      ('parent','original_protocol','original_config','source_archive','cache_root')},
        config=config, payloads=selected, cache_root=spec['cache_root'],
        expected=dict(model=protocol['parent_model_sha256'],
            adam_state=protocol['parent_adam_state_sha256'],
            trainable_layout=blueprint['reference_restore_anchor']['trainable_layout']),
        archived_source_hashes=protocol['source_hashes'],
        payloads_verified_now=False, real_state_authenticated=False, activation=None)


class RoleGuard:
    """Process/role binding, not an issuer or an OS security boundary."""
    def __init__(self, grant, expected_contract_sha256, output_root, *, identity=None):
        self.grant = copy.deepcopy(grant)
        self.contract = expected_contract_sha256
        self.root = str(Path(output_root).resolve())
        self.identity = identity or self._identity

    def _identity(self):
        import psutil
        owner = psutil.Process(self.grant['owner_pid'])
        worker = psutil.Process(os.getpid())
        ancestry=[]
        for parent in worker.parents():
            ancestry.append(dict(pid=parent.pid,create_time=parent.create_time()))
            if parent.pid == owner.pid:break
        return dict(owner_pid=owner.pid,owner_create_time=owner.create_time(),owner_alive=owner.is_running(),
                    worker_pid=worker.pid,worker_create_time=worker.create_time(),parent_pid=os.getppid(),ancestry=ancestry)

    def __call__(self):
        g, actual = self.grant, self.identity()
        require(g.get('schema') == 'c010_antithetic_role_v1' and
                g.get('scope') in ('ZERO_UPDATE_OBSERVATION_ONLY','SYNTHETIC_CONTROL_ONLY'), 'Exact zero-update role')
        require(g.get('contract_sha256') == self.contract and g.get('output_root') == self.root,
                'Current contract/output role binding')
        require(re.fullmatch('[0-9a-f]{64}', str(g.get('nonce'))) is not None, 'Current role nonce')
        require(actual.get('owner_alive') is True,'Live current owner required')
        if 'ancestry' in g:
            require(bool(g['ancestry']) and actual.get('ancestry') == g['ancestry'] and
                    g['ancestry'][-1] == dict(pid=g['owner_pid'],create_time=g['owner_create_time']),
                    'Exact owner-approved process ancestry required')
        else:
            require(actual.get('parent_pid') == g['owner_pid'],'Live direct owner required')
        for field in ('owner_pid','owner_create_time','worker_pid','worker_create_time'):
            require(g.get(field) == actual.get(field), 'Process identity mismatch: '+field)
        return dict(role_scope=g['scope'],contract_sha256=self.contract,worker_pid=g['worker_pid'])


class BoundPayloads:
    def __init__(self, bindings, role_guard):
        self.bindings, self.role_guard = copy.deepcopy(bindings), role_guard
        self.verified = {}

    @contextmanager
    def open(self, label):
        self.role_guard()  # Identity is checked before even looking at a payload path.
        require(label in self.bindings, 'Payload not selected for this observation')
        binding = self.bindings[label]
        path = Path(binding['path']).resolve()
        require('sealed' not in str(path).lower(), 'Sealed payload forbidden')
        with path.open('rb') as stream:
            before = os.fstat(stream.fileno())
            require(before.st_size == binding['bytes'] and file_sha(stream) == binding['sha256'],
                    'Selected payload content mismatch: '+label)
            stream.seek(0)
            yield stream
            stream.seek(0)
            after = os.fstat(stream.fileno())
            require((before.st_dev,before.st_ino,before.st_size) == (after.st_dev,after.st_ino,after.st_size)
                    and file_sha(stream) == binding['sha256'], 'Payload changed while reading: '+label)
        self.verified[label] = copy.deepcopy(binding)

    def read_bank(self, np):
        with self.open('training_bank') as stream:
            with np.load(stream, allow_pickle=False) as bank:
                require(all(name in bank.files for name in FIELDS), 'Bank HuBERT/semantic fields missing')
                data = {name:bank[name][:16].copy() for name in FIELDS}
                require(tuple(data['motion'].shape) == (16,34,192) and
                        tuple(data['sem'].shape) == (16,34), 'Exact diagnostic training batch')
                require(data['indices'].tolist() == list(range(664,680)), 'Wrong training rows')
                for name, value in data.items():
                    require(value.shape[0] == 16 and np.isfinite(value).all(), 'Finite bank field: '+name)
        return data


class ParentAuthenticator:
    """Checks actual loaded values against original provenance, never a receipt alone."""
    def __init__(self, backend, references, reader, source_paths, batch, expected_batch_hash, role_guard):
        self.b, self.refs, self.reader = backend, references, reader
        self.paths, self.batch, self.batch_hash, self.role_guard = source_paths,batch,expected_batch_hash,role_guard
        self.receipt = None

    def __call__(self):
        self.role_guard()
        b, t, expected = self.b, self.b.trainer, self.refs['expected']
        require(all(label in self.reader.verified for label in ('parent','training_bank','axis_mean','axis_std')),
                'Parent, bank and normalization must be read with current content checks')
        for label in ('parent','training_bank','axis_mean','axis_std'):
            require(self.reader.verified[label] == self.refs['payloads'][label], 'Current verified payload identity')
        for relative, path in self.paths.items():
            require(relative in self.refs['archived_source_hashes'], 'Unbound numerical source')
            with Path(path).open('rb') as stream:
                require(file_sha(stream) == self.refs['archived_source_hashes'][relative], 'Loaded archive source changed')
        require({'models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py'} <= set(self.paths),
                'Complete neural source binding')
        for obj, relative in [(t.encoder,'models/transformer.py'),(t,'trainers/ddpm_beat_trainer.py'),
                              (t.diffusion,'models/flow_matching.py')]:
            require(Path(inspect.getfile(type(obj))).resolve() == Path(self.paths[relative]).resolve(),
                    'Actual numerical class must come from bound archive: '+relative)
        require(b.nested_hash(t.encoder.state_dict()) == expected['model'], 'Actual E9 model mismatch')
        state = t.opt_encoder.state_dict()
        require(b.nested_hash(state['state']) == expected['adam_state'], 'Actual original Adam moments mismatch')
        require({int(v['step']) for v in state['state'].values()} == {1510}, 'Actual Adam step must be 1510')
        named = list(t.encoder.named_parameters())
        layout = [(name,list(p.shape),str(p.dtype)) for name,p in named]
        require(digest(layout) == expected['trainable_layout'], 'Actual full-network layout mismatch')
        require(all(p.requires_grad and p.dtype == b.torch.float32 and p.grad is None for _,p in named),
                'Original full FP32 trainable parameter scope')
        ids = [id(p) for group in t.opt_encoder.param_groups for p in group['params']]
        require(ids == [id(p) for _,p in named], 'Actual Adam parameter order mismatch')
        require(len(t.opt_encoder.param_groups) == 1, 'Original single Adam group')
        group = t.opt_encoder.param_groups[0]
        require(group['lr'] == 2e-5 and tuple(group['betas']) == (.9,.999) and group['eps'] == 1e-8 and
                group['weight_decay'] == 0 and not group['amsgrad'] and not group.get('maximize',False) and
                group.get('foreach') in (None,False) and not group.get('capturable',False) and
                not group.get('differentiable',False) and group.get('fused') in (None,False), 'Original Adam formula settings')
        # All scientific options must match. Only the exact old restore's operational overrides are exempt.
        runtime = {'mode','device','lr','reset_lr','resume','new_cache','rebuild_motion_cache','workers',
                   'num_epochs','name','save_root','model_dir','meta_dir','train_data_path','val_data_path',
                   'test_data_path','mean_pose_path'}
        for key, value in self.refs['config'].items():
            if key not in runtime:
                require(getattr(t.opt,key,object()) == value, 'Original scientific option: '+key)
        require(tuple(t.opt.c010_backward_terms) == TERMS and t.opt.c010_auxiliary_bundle_arm == 'A_nine',
                'Nine-term restore selector only')
        require(all(m.training for _,m in t.encoder.named_modules()), 'Original train mode required')
        require(b.nested_hash(self.batch) == self.batch_hash, 'Actual batch differs from verified bank read')
        torch, np = b.torch,b.np
        require(torch.equal(t.axis_angle_mean,torch.as_tensor(b.dataset.mean_pose_axis_angle,
                    device=b.device,dtype=torch.float32)) and
                torch.equal(t.axis_angle_std,torch.as_tensor(np.maximum(b.dataset.std_pose_axis_angle,.01),
                    device=b.device,dtype=torch.float32)), 'Bound training normalization tensors')
        self.receipt = dict(status='ACTUAL_PARENT_AND_EXPOSED_BANK_AUTHENTICATED',
            model=expected['model'],adam_state=expected['adam_state'],trainable_layout=expected['trainable_layout'],
            Adam_step=1510,updates=0,quality_admission=False)
        return self.receipt
