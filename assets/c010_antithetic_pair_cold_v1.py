"""New default-closed fresh-worker cold restoration, no imports of neural code.

Private factory body is dormant. It reuses frozen original restoration and
dataset transforms in a private namespace, never a historical execution grant.
"""
import ast
from contextlib import contextmanager
import copy
import hashlib
from pathlib import Path
import sys
import types

from assets.c010_antithetic_learning_backend_v1 import LearningStop, TorchPairedRuntime, require
from assets.c010_antithetic_pair_flow_v1 import digest

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    'utils/c010_auxiliary_bundle_real_backend_v1.py': '1acf2fa0c871385bbdfa81c04c4309fbd6cbd11ea800ce396f6954bd1db5d788',
    'utils/c010_auxiliary_bundle_prepare_v1.py': 'f2c75adbb69e78359b72da035e6bdbb4d02828132ae12b39a110ce73d266a1a3',
    'assets/c010_lmdb_mapping_cycle_v1.py': 'd8c5505eac0a3be2af6c5cd357c322a00e544078d1b5465a58f92483959a3df2',
}


def _checked_helpers(bindings):
    loaded = {k for k in sys.modules if k.startswith('utils.')}
    require(loaded <= set(bindings), 'Undeclared live helper in fresh training worker')
    require(list(sys.modules['utils'].__path__) == [str(ROOT/'utils')], 'Fresh workspace helper path')
    for name in loaded:
        path = Path(sys.modules[name].__file__).resolve()
        require(path == ROOT/(name.replace('.', '/')+'.py')
            and hashlib.sha256(path.read_bytes()).hexdigest() == bindings[name], 'Pinned helper identity: '+name)
    return {'utils'} | set(bindings)


def compile_private_cold_type(helper_bindings):
    """Declarations only; no cold restoration or model allocation here."""
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    from utils import c010_auxiliary_bundle_prepare_v1 as C
    for relative, expected in PINS.items():
        require(hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected, 'Frozen cold source: '+relative)
    facade = types.SimpleNamespace(**vars(C))
    facade.ARMS, facade.TRACKS = ('I', 'AT'), ('E9', 'I', 'AT')
    def original_nine(terms, total, arm):
        require(arm in ('I', 'AT'), 'Only the new two arms')
        return C.select_backward_scalar(terms, total, 'A_nine')
    facade.select_backward_scalar = original_nine
    tree = ast.parse(Path(B.__file__).read_text(encoding='utf-8'))
    cls = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RealBackend'))
    loader = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_install_archive')
    before = copy.deepcopy(loader)
    slots = [n for n in loader.body if isinstance(n, ast.Assign) and len(n.targets) == 1
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'allowed']
    require(len(slots) == 1, 'One original helper-allowlist seam')
    old = copy.deepcopy(slots[0].value)
    slots[0].value = ast.parse('new_checked_helpers()', mode='eval').body
    masked = copy.deepcopy(loader)
    next(n for n in masked.body if isinstance(n, ast.Assign) and
         isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'allowed').value = old
    require(ast.dump(before) == ast.dump(masked), 'All archive-loader operations outside allowlist preserved')
    ns = dict(vars(B), C=facade, new_checked_helpers=lambda: _checked_helpers(helper_bindings))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                 '<new-pair-private-original-backend>', 'exec'), ns)
    return ns['RealBackend']


class ColdArmFactory:
    def __init__(self):
        self.used = False

    def open_arm(self, *args, **kwargs):
        raise LearningStop('PAIR_COLD_FACTORY_DISABLED_NO_NEW_PROCESS_ROLE')

    @contextmanager
    def _open_body(self, services, arm):
        require(arm in ('I', 'AT') and not self.used, 'One original-parent restore per fresh worker')
        services.authorize('TRAIN_'+arm)  # Future current-process role, never an old permit.
        self.used = True
        import numpy as np
        import torch
        from assets.c010_lmdb_mapping_cycle_v1 import training_dataset_with_bounded_mapping
        Original = compile_private_cold_type(services.helper_bindings)
        b = Original(copy.deepcopy(services.backend_spec))
        b.cfg = services.read_bound_json('original_config')
        require((b.cfg['batch_size'], b.cfg['grad_accum_steps'], b.cfg['n_poses'], b.cfg['dim_pose'])
                == (128, 2, 34, 141), 'Original fixed learning configuration')
        b.torch, b.np, b.device = torch, np, torch.device('cuda:0')
        b.out = services.exclusive_cold_root(arm)
        b._check = lambda: services.check(b)
        b._event = lambda event, **fields: services.event(event, arm=arm, **fields)
        b._save_json = lambda relative, value: services.setup_json(arm, relative, value)
        runtime, primary = None, None
        try:
            require(torch.cuda.is_available(), 'Original CUDA worker required')
            torch.set_num_threads(4)
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            b._install_archive()
            b.Dataset = training_dataset_with_bounded_mapping(b.Dataset)
            b.dataset = b.Dataset(b._options('train_cache'), loader_type='train')
            require(len(b.dataset) == 38468, 'Complete original train cache, not old sixteen-row bank')
            receipt = b._restore_parent(arm)  # Private C facade selects the original nine for BOTH arms.
            if b.training_hook is not None:
                b.training_hook.remove()
                b.training_hook = None
            protocol = b.protocol
            paths = {n: b.out/'bound_sources'/n for n in
                     ('trainers/ddpm_beat_trainer.py', 'models/flow_matching.py')}
            text = {n: p.read_text(encoding='utf-8') for n, p in paths.items()}
            for n, source in text.items():
                require(hashlib.sha256(source.encode()).hexdigest() == protocol['source_hashes'][n],
                        'Exact extracted numerical source: '+n)
            layout = services.read_bound_json('parameter_layout')
            expected_layout = [(p['name'], p['shape']) for p in layout['parameters']]
            require(layout['coordinates'] == 156042224 and len(expected_layout) == 552, 'Bound original full layout')
            runtime = TorchPairedRuntime(b,
                trainer_source=text['trainers/ddpm_beat_trainer.py'],
                trainer_sha256=protocol['source_hashes']['trainers/ddpm_beat_trainer.py'],
                trainer_namespace=vars(sys.modules[type(b.trainer).__module__]),
                flow_source=text['models/flow_matching.py'],
                flow_sha256=protocol['source_hashes']['models/flow_matching.py'],
                flow_namespace=vars(sys.modules[type(b.trainer.diffusion).__module__]),
                authenticated_layout=expected_layout)
            orders_np = [torch.randperm(38468, generator=torch.Generator(device='cpu').manual_seed(620925+e)).numpy()
                         for e in range(10, 15)]
            orders = [v.tolist() for v in orders_np]
            anchor = dict(model=receipt['model'], Adam_state=protocol['parent_adam_state_sha256'],
                Adam_step=1510, layout=receipt['trainable_layout'], initial_RNG=receipt['rng_after_restore'],
                orders=hashlib.sha256(b''.join(v.tobytes() for v in orders_np)).hexdigest(),
                first_endpoint_schedule=digest(dict(seed=2026110711, algorithm='NumPy-PCG64', version=np.__version__)),
                time_schedule=digest(dict(seed=2026110713, algorithm='NumPy-PCG64', version=np.__version__)),
                other_schedule=digest(dict(seed=2026110714, algorithm='NumPy-PCG64', version=np.__version__,
                    conversion='Python/Torch full63; NumPy legacy modulo2**32')))
            del orders_np
            yield runtime, orders, anchor
        except BaseException as exc:
            primary = exc
            raise
        finally:
            # Release one arm before its process exits; do not keep a second model/Adam copy.
            errors = []
            def attempt(stage, action):
                try:
                    action()
                except BaseException as exc:
                    errors.append(dict(stage=stage, type=type(exc).__name__, message=str(exc)))
            def release_runtime():
                if runtime is not None:
                    try:
                        runtime.close()
                    finally:
                        runtime.parameters = ()
                        runtime.trainer = runtime.backend = None
            def release_dataset():
                if b.dataset is not None:
                    try:
                        environment = getattr(b.dataset, 'lmdb_env', None)
                        if environment is not None:
                            environment.close()
                    finally:
                        b.dataset = None
            def restore_namespace():
                if hasattr(b, 'old_utils_path'):
                    sys.modules['utils'].__path__ = b.old_utils_path
                if hasattr(b, 'archive_path') and b.archive_path in sys.path:
                    sys.path.remove(b.archive_path)
            attempt('runtime', release_runtime)
            attempt('dataset', release_dataset)
            attempt('trainer', b._release_trainer)
            attempt('namespace', restore_namespace)
            if errors:
                attempt('cleanup_evidence', lambda: services.event('PAIR_COLD_CLEANUP_STOP', errors=errors))
                if primary is None:
                    raise LearningStop('Cold worker cleanup failed: '+str(errors))
