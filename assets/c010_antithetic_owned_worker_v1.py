"""Dormant cold restoration and role-bound observation. Public entry is closed.

No torch/numpy/model imports or payload reads at module scope. Intended only
for a fresh, independently owned worker; not the current process or training.
"""
import ast
import copy
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

from assets import c010_antithetic_observer_v1 as O
from assets.c010_antithetic_provenance_v1 import BoundPayloads,ParentAuthenticator,RoleGuard,metadata_json

ROOT = Path(__file__).resolve().parents[1]
OBSERVER_SHA = 'de5eba09335b5bdccd7ee975c5c080efd30dad23024c4b4fde3012204d383d8e'


def compile_owned_body(role_guard):
    """Change only synthetic dispatch/receipt fields and the active-start seam."""
    raw = Path(O.__file__).read_bytes()
    O.require(hashlib.sha256(raw).hexdigest() == OBSERVER_SHA, 'Frozen observer source')
    tree = ast.parse(raw.decode('utf-8'))
    original = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == '_execute_bound')
    after = copy.deepcopy(original)
    gate = [n for n in ast.walk(after) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and
            n.func.id == 'require' and n.args and ast.unparse(n.args[0]) == 'adapter.synthetic_only is True']
    O.require(len(gate) == 1, 'One synthetic dispatch seam')
    gate[0].args = [ast.parse("role_guard()['role_scope'] == 'ZERO_UPDATE_OBSERVATION_ONLY'",mode='eval').body,
                    ast.Constant('Current independently owned zero-update role required')]
    starts = [n for n in ast.walk(after) if isinstance(n,ast.Call) and ast.unparse(n.func) == 'budget.begin_active']
    O.require(len(starts) == 1, 'One active budget seam')
    starts[0].func = ast.Name(id='require',ctx=ast.Load())
    starts[0].args = [ast.parse('budget.active_started is not None',mode='eval').body,
                     ast.Constant('Owned active budget must start before cold restoration')]
    changes = dict(synthetic_only=ast.Constant(False),real_model_dispatch=ast.Constant(True),
        actual_research_model_calls=ast.parse('ledger.model_calls',mode='eval').body,
        actual_research_VJPs=ast.parse('ledger.VJPs',mode='eval').body)
    counts = {key:0 for key in changes}
    for node in ast.walk(after):
        if isinstance(node,ast.keyword) and node.arg in changes:
            node.value = copy.deepcopy(changes[node.arg]);counts[node.arg] += 1
        if isinstance(node,ast.keyword) and node.arg == 'observed_synthetic_resource_maxima':
            node.arg = 'observed_resource_maxima'
        if isinstance(node,ast.Constant) and node.value == 'PASS_SYNTHETIC_INTEGRATION_ONLY':
            node.value = 'PASS_ZERO_UPDATE_OBSERVATION_ONLY'
    O.require(counts == dict(synthetic_only=1,real_model_dispatch=1,
              actual_research_model_calls=2,actual_research_VJPs=2), 'Exact receipt seam counts')
    extras=('observation_nonce','provenance_sha256','actual_parent_authentication')
    for node in ast.walk(after):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id == 'dict':
            names={k.arg for k in node.keywords}
            if 'synthetic_only' in names or 'worker_result_sha256' in names:
                for name in extras[:2]:
                    key='nonce' if name == 'observation_nonce' else name
                    node.keywords.append(ast.keyword(arg=name,value=ast.parse(
                        "role_guard.grant['"+key+"']",mode='eval').body))
            if 'synthetic_only' in names:
                node.keywords.append(ast.keyword(arg=extras[2],value=ast.parse(
                    'adapter.authenticate_parent.receipt',mode='eval').body))
    # Reverse the adaptation and compare every other AST node, not just a diff summary.
    masked = copy.deepcopy(after)
    original_gate = next(n for n in ast.walk(original) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                         and n.func.id == 'require' and n.args and ast.unparse(n.args[0]) == 'adapter.synthetic_only is True')
    replacement_gate = next(n for n in ast.walk(masked) if isinstance(n,ast.Call) and
                            isinstance(n.func,ast.Name) and n.func.id == 'require' and n.args and
                            'role_guard()' in ast.unparse(n.args[0]))
    replacement_gate.args = copy.deepcopy(original_gate.args)
    for node in ast.walk(masked):
        if isinstance(node,ast.Call): node.keywords=[k for k in node.keywords if k.arg not in extras]
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id == 'require' and node.args and ast.unparse(node.args[0]) == 'budget.active_started is not None':
            node.func = ast.parse('budget.begin_active',mode='eval').body;node.args = []
        if isinstance(node,ast.keyword) and node.arg in changes:
            node.value = ast.Constant(True if node.arg == 'synthetic_only' else False if node.arg == 'real_model_dispatch' else 0)
        if isinstance(node,ast.keyword) and node.arg == 'observed_resource_maxima': node.arg = 'observed_synthetic_resource_maxima'
        if isinstance(node,ast.Constant) and node.value == 'PASS_ZERO_UPDATE_OBSERVATION_ONLY': node.value = 'PASS_SYNTHETIC_INTEGRATION_ONLY'
    O.require(ast.dump(masked) == ast.dump(original), 'All numerical/transaction/control AST outside named seams identical')
    ns = dict(vars(O),role_guard=role_guard)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[after],type_ignores=[])), '<owned-zero-update-body>', 'exec'), ns)
    return ns['_execute_bound']


@contextmanager
def restored_adapter(grant, refs, root, budget, resources):
    """Actual payload bodies remain dormant until a separately issued current role."""
    role = RoleGuard(grant,O.digest(O.disabled_contract()),root)
    O.require(role()['role_scope'] == 'ZERO_UPDATE_OBSERVATION_ONLY', 'Research role required before payload imports')
    O.require(grant.get('provenance_sha256') == O.digest(refs), 'Current provenance bundle role binding')
    from assets.c010_owned_dependency_io_v1 import OwnedDependencyIO
    policy = OwnedDependencyIO(root,payload_allowlist=[b['path'] for b in refs['payloads'].values()])
    policy.install()
    def forbid_descendants(event,args):
        if event.startswith(('subprocess.','os.system')):
            raise PermissionError('No research worker descendants; dependency fallback only')
    sys.addaudithook(forbid_descendants)
    import numpy as np
    import torch
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    from assets import c010_c7_archive_namespace_v1 as N
    from assets.c010_c7_readonly_training_state_v1 import ReadonlyTrainingState
    from assets.c010_antithetic_nine_term_adapter_v1 import RestoredNineTermAdapter
    from assets.c010_antithetic_components_v1 import AdamReadout
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    O.require(torch.cuda.is_available(), 'Original active CUDA device required')
    device = torch.device('cuda:0')
    torch.cuda.mem_get_info(device);torch.cuda.reset_peak_memory_stats(device)
    resources.torch,resources.device = torch,device
    reader = BoundPayloads(refs['payloads'],role)
    setup = Path(root)/'setup';setup.mkdir(exist_ok=False)
    class ColdBackend(B.RealBackend):
        _install_archive = N.install_archive
        def _check(self): role();budget.check()
        def _event(self,*args,**kwargs): pass
        def run(self,*args,**kwargs): raise RuntimeError('No training loop entry')
        def _train_arm(self,*args,**kwargs): raise RuntimeError('No training loop entry')
    b = ColdBackend(refs['backend_spec']);b.out=setup
    b.torch,b.np,b.device=torch,np,device
    b.cfg=metadata_json(refs['original_config'])
    b._install_archive()
    try:
        stats={}
        for label in ('axis_mean','axis_std','face_mean','face_std'):
            with reader.open(label) as f: stats[label]=np.load(f,allow_pickle=False).copy()
        b.dataset=SimpleNamespace(mean_pose_axis_angle=stats['axis_mean'],std_pose_axis_angle=stats['axis_std'])
        data=reader.read_bank(np)
        with reader.open('parent'):
            # Unchanged original A_nine restoration: no seven-term selector and no update.
            b._restore_parent('A_nine')
            parent=torch.load(refs['payloads']['parent']['path'],map_location='cpu',mmap=True)
        bank={name:torch.from_numpy(value) for name,value in data.items()}
        paths={name:setup/'bound_sources'/name for name in
               ('models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py')}
        auth=ParentAuthenticator(b,refs,reader,paths,bank,b.nested_hash(bank),role)
        auth()
        ids=[i for group in parent['opt_encoder']['param_groups'] for i in group['params']]
        names=[name for name,_ in b.trainer.encoder.named_parameters()]
        O.require(len(ids)==len(names),'Parent moment layout order')
        moments_by_name=dict(zip(names,ids))
        def moments(name,start,count):
            role();budget.check()
            state=parent['opt_encoder']['state'][moments_by_name[name]]
            return (state['exp_avg'].reshape(-1)[start:start+count].numpy(),
                    state['exp_avg_sq'].reshape(-1)[start:start+count].numpy(),int(state['step']))
        entry=b._rng()
        try:
            b._seed(O.SEEDS['other_randomness']);branch_rng=b._rng()
        finally: b._restore_rng(entry)
        flow_source=paths['models/flow_matching.py'].read_text(encoding='utf-8')
        trainer_source=paths['trainers/ddpm_beat_trainer.py'].read_text(encoding='utf-8')
        adapter=RestoredNineTermAdapter(backend=b,trainer_source=trainer_source,
            trainer_sha256=hashlib.sha256(trainer_source.encode()).hexdigest(),
            trainer_namespace=vars(sys.modules[type(b.trainer).__module__]),
            flow_source=flow_source,flow_sha256=hashlib.sha256(flow_source.encode()).hexdigest(),
            flow_namespace=vars(sys.modules[type(b.trainer.diffusion).__module__]),
            batch=bank,branch_rng=branch_rng,branch_rng_seed=O.SEEDS['other_randomness'],
            guard_type=ReadonlyTrainingState,parent_moment_reader=moments,
            adam=AdamReadout(2e-5,.9,.999,1e-8,1510),authenticate_parent=auth,synthetic_only=False)
        yield adapter,role
    finally:
        if b.training_hook is not None: b.training_hook.remove();b.training_hook=None
        if hasattr(b,'archive_path') and b.archive_path in sys.path: sys.path.remove(b.archive_path)
        if hasattr(b,'old_utils_path'): sys.modules['utils'].__path__=b.old_utils_path


def child_main(*args,**kwargs):
    raise RuntimeError('OWNED_RESEARCH_RESTORATION_DISABLED_NO_CURRENT_ACTIVATION')


def _child_body(grant,refs,root):
    """Cold worker composition, unreachable from this version's public entry."""
    from assets.c010_antithetic_resources_v1 import ReadonlyResources
    from assets.c010_antithetic_supervisor_v1 import save
    root=Path(root).resolve()
    role=RoleGuard(grant,O.digest(O.disabled_contract()),root)
    O.require(role()['role_scope'] == 'ZERO_UPDATE_OBSERVATION_ONLY', 'Current research role')
    O.require(grant.get('provenance_sha256') == O.digest(refs), 'Current source bundle role')
    resources=ReadonlyResources(root,gpu_free_reader=lambda:grant['preflight']['GPU_free_bytes'])
    budget=O.Budget(sample=resources,stop_requested=lambda:(root/'STOP_REQUESTED').exists())
    budget.begin_active()
    save(root/'hello_v1.json',{k:grant[k] for k in ('worker_pid','worker_create_time','nonce','contract_sha256')})
    with restored_adapter(grant,refs,root,budget,resources) as (adapter,guard):
        body=compile_owned_body(guard)
        return body(adapter,root/'observation',budget,O.disabled_contract())


def validate_real_handoff(output,grant):
    """Current identity and complete restored eight-branch evidence, never a bare PASS."""
    from assets.c010_antithetic_supervisor_v1 import read
    root=Path(output)/'observation'
    completion=read(root/'completion_v1.json')
    O.require(completion.get('contract_sha256') == grant['contract_sha256'] and
        completion.get('observation_nonce') == grant['nonce'] and
        completion.get('provenance_sha256') == grant['provenance_sha256'] and
        completion.get('status') == 'PASS_ZERO_UPDATE_OBSERVATION_ONLY' and
        completion.get('actual_research_model_calls') == completion.get('actual_research_VJPs') == 8 and
        completion.get('optimizer_updates') == 0 and completion.get('quality_admission') is False,
        'Exact zero-update observation completion')
    for file,key in [('worker_result_v1.json','worker_result_sha256'),('readout_v1.json','readout_sha256')]:
        raw=(root/file).read_bytes()
        O.require(len(raw) <= 1 << 20 and hashlib.sha256(raw).hexdigest() == completion.get(key),
                  'Bound observation evidence bytes')
    worker=read(root/'worker_result_v1.json')
    refs=read(Path(output)/'provenance_v1.json')
    O.require(O.digest(refs) == grant['provenance_sha256'],'Current provenance evidence bytes')
    O.require(worker.get('status') == completion['status'] and worker.get('failure') is None and
        worker.get('observation_nonce') == grant['nonce'] and worker.get('provenance_sha256') == grant['provenance_sha256'] and
        worker.get('cleanup_failure') is None and worker.get('real_model_dispatch') is True and
        worker.get('synthetic_only') is False, 'Actual worker restored without failure')
    O.require(worker['actual_parent_authentication']['status'] == 'ACTUAL_PARENT_AND_EXPOSED_BANK_AUTHENTICATED'
              and worker['actual_parent_authentication']['Adam_step'] == 1510,
              'Current actual parent authentication receipt required')
    for key in ('model','adam_state','trainable_layout'):
        O.require(worker['actual_parent_authentication'][key] == refs['expected'][key],
                  'Current parent authentication value: '+key)
    counts=worker['counts']
    O.require(counts['model_call_attempts'] == counts['VJP_attempts'] == 8 and not counts['forbidden_attempts']
              and counts['optimizer_updates'] == 0 and counts['completed_branches'] == list(O.C.LABELS),
              'Actual full observation counters')
    O.require([r['label'] for r in worker['branches']] == list(O.C.LABELS),'Eight branch restoration receipts')
    starts=[]
    for row in worker['branches']:
        txn=row['transaction']
        O.require(not txn['cleanup_errors'] and all(txn.get(k) is True for k in
            ('options_restored','graph_references_restored','RNG_restored','inputs_unchanged','optimizer_unchanged')),
            'Branch state restoration')
        g=txn['buffer_guard']
        O.require(g.get('parameter_values_unchanged') is True and g.get('full_model_state_restored') is True
            and g.get('temporary_hooks_removed') is True and not g.get('errors') and
            g.get('batch_norm_calls') == {'encoder_exp.hubert_encoder.1':1,'encoder_ges.hubert_encoder.1':1},
            'Original full model/BN transaction')
        starts.append(txn['branch_start_rng'])
    O.require(len(set(starts)) == 1,'Common actual branch RNG starts')
    return completion
