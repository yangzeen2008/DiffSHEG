"""One zero-update observation bridge. Preparation does not issue activation.

Records bind a concrete current scope; they are not cryptographic proof of chat
authorization. No training grant is accepted, and old literal gates stay intact.
"""
import ast
import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time

from assets import c010_antithetic_observer_v1 as O
from assets import c010_antithetic_supervisor_v1 as S
from assets.c010_antithetic_provenance_v1 import RoleGuard

ROOT=Path(__file__).resolve().parents[1]
RUN_ID='c010_antithetic_E9_nine_20261107_single_v1'


@dataclass(frozen=True)
class Paths:
    prep: Path
    activation: Path
    output: Path
    run_id: str = RUN_ID


PATHS=Paths(ROOT/'logs/c010_antithetic_one_shot_CPU_20261107_v1',
            ROOT/'logs/c010_antithetic_activation_20261107_single_v1',
            ROOT/'logs/c010_antithetic_observation_real_20261107_single_v1')
RUNTIME_SOURCES=tuple(ROOT/name for name in (
    'assets/c010_antithetic_one_shot_bridge_v1.py','assets/c010_antithetic_one_shot_entry_v1.py',
    'assets/c010_antithetic_owned_worker_v1.py','assets/c010_antithetic_supervisor_v1.py',
    'assets/c010_antithetic_resources_v1.py','assets/c010_antithetic_provenance_v1.py',
    'assets/c010_antithetic_observer_v1.py','assets/c010_antithetic_nine_term_adapter_v1.py',
    'assets/c010_antithetic_components_v1.py','assets/c010_c7_archive_namespace_v1.py',
    'assets/c010_c7_readonly_training_state_v1.py','assets/c010_owned_dependency_io_v1.py',
    'utils/c010_auxiliary_bundle_prepare_v1.py','utils/c010_auxiliary_bundle_real_backend_v1.py',
    'assets/c010_owned_runtime_control_v5.py'))
PRIOR_EVIDENCE=tuple(ROOT/'logs'/name/'completion_v1.json' for name in (
    'c010_antithetic_components_CPU_20261107_v1','c010_antithetic_observer_CPU_20261107_v1',
    'c010_antithetic_control_CPU_20261107_v3'))


def binding(path):
    path=Path(path).resolve()
    O.require(path.suffix in ('.py','.json') and 'sealed' not in str(path).lower(), 'Source/metadata only')
    raw=path.read_bytes()
    O.require(len(raw)<=1 << 20,'Bounded source/metadata')
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def checked(row,expected=None):
    O.require(type(row) is dict and (expected is None or Path(row['path']).resolve()==Path(expected).resolve()),
              'Exact prepared binding path')
    O.require(binding(row['path'])==row,'Prepared source/metadata changed')
    return Path(row['path']).resolve()


def read(path):
    path=Path(path)
    O.require(path.suffix=='.json' and path.stat().st_size<=1 << 20,'Bounded admission JSON')
    return json.loads(path.read_text(encoding='utf-8'))


def validate_contract(contract,paths):
    O.require(contract.get('schema')=='c010_antithetic_one_shot_contract_v1' and
        contract.get('run_id')==paths.run_id and contract.get('output_root')==str(paths.output.resolve()),
        'Exact independent one-shot identity')
    O.require(contract.get('numerical_contract')==O.disabled_contract() and
        O.digest(contract.get('numerical_contract'))==O.digest(O.disabled_contract()) and
        contract.get('numerical_contract_sha256')==O.digest(O.disabled_contract()),
        'Entire fixed numerical contract, including no training')
    O.require(contract.get('single_attempt') is True and contract.get('automatic_retry') is False and
        contract.get('automatic_resume') is False and contract.get('training_authorized') is False and
        contract.get('evaluation_authorized') is False and contract.get('queue')==[], 'One observation, no retry/queue/training')
    O.require(contract.get('execution_enabled') is False and contract.get('current_request',{}).get('action')=='PREPARE_BRIDGE_ONLY',
              'Preparation contract cannot issue execution')


def prepared(paths):
    completion=read(paths.prep/'completion_v1.json')
    O.require(completion.get('status')=='PASS_ONE_SHOT_BRIDGE_PREPARED_NOT_ACTIVATED','Completed new bridge preparation')
    contract=read(checked(completion['contract_binding'],paths.prep/'execution_contract_v1.json'))
    validate_contract(contract,paths)
    refs=read(checked(contract['provenance_binding'],paths.prep/'provenance_v1.json'))
    O.require(O.digest(refs)==contract['provenance_sha256'],'Exact prepared provenance')
    O.require([Path(r['path']).resolve() for r in contract['runtime_source_bindings']]==list(RUNTIME_SOURCES),
              'Entire fixed runtime source set')
    O.require([Path(r['path']).resolve() for r in contract['prior_evidence_bindings']]==list(PRIOR_EVIDENCE),
              'Original component/control acceptance references')
    for row in contract['runtime_source_bindings']:checked(row)
    for row in contract['prior_evidence_bindings']:checked(row)
    checked(contract['entry_binding'],ROOT/'assets/c010_antithetic_one_shot_entry_v1.py')
    return contract,refs


def load_activation(paths=PATHS,*,starting=False,wall_clock=time.time):
    activation_path=paths.activation/'activation_v1.json'
    # This existence check precedes source factories, hardware, run roots and claims.
    O.require(activation_path.is_file(),'ANTITHETIC_NOT_ACTIVATED_PREPARATION_ONLY')
    active=read(activation_path)
    O.require(active.get('activation_enabled') is True and active.get('scope')=='EXECUTE_THIS_ZERO_UPDATE_OBSERVATION_ONCE'
        and active.get('run_id')==paths.run_id and active.get('training_authorized') is False,
        'Current exact zero-update activation required; training permits cannot substitute')
    contract,refs=prepared(paths)
    O.require(active.get('contract_binding')==binding(paths.prep/'execution_contract_v1.json') and
        active.get('provenance_sha256')==contract['provenance_sha256'] and
        active.get('output_root')==str(paths.output.resolve()) and active.get('single_attempt') is True and
        active.get('automatic_retry') is False,'Current contract and source activation identity')
    context=active.get('context',{})
    O.require(context.get('scoped_action')=='EXECUTE_THIS_ZERO_UPDATE_OBSERVATION_ONCE' and
        type(context.get('user_instruction_verbatim')) is str and bool(context['user_instruction_verbatim'].strip()) and
        type(context.get('scope_explanation')) is str and bool(context['scope_explanation'].strip()) and
        context.get('expected_counts')==dict(model_calls=8,VJPs=8,updates=0) and
        context.get('training_authorized') is False,'Preserve literal instruction and concrete zero-update context')
    issued,expires=active.get('issued_at_unix'),active.get('expires_at_unix')
    O.require(all(type(v) in (float,int) and math.isfinite(v) for v in (issued,expires)) and
        0 < expires-issued <= 1800,'Bounded activation lifetime')
    if starting:O.require(issued <= wall_clock() <= expires,'Fresh single-start activation')
    return active,contract,refs


def live_claim(paths,active,*,identity=None,clock=time.monotonic):
    claim=read(paths.activation/'exclusive_owner_claim_v1.json')
    O.require(claim.get('run_id')==paths.run_id and claim.get('activation_sha256')==O.digest(active) and
        claim.get('output_root')==str(paths.output.resolve()) and claim.get('owner_launches_allowed')==1 and
        claim.get('absolute_seconds')==1200 and claim.get('automatic_retry') is False,'Current consumed observation claim')
    O.require(clock()<claim['started_monotonic']+1200,'Original claim deadline, never renewed')
    if identity is None:
        import psutil
        current=psutil.Process();owner=psutil.Process(claim['owner_pid'])
        identity=dict(owner_alive=owner.is_running(),owner_pid=owner.pid,owner_create_time=owner.create_time(),
            current_pid=current.pid,ancestors=[(p.pid,p.create_time()) for p in current.parents()])
    O.require(identity['owner_alive'] is True and identity['owner_pid']==claim['owner_pid'] and
        identity['owner_create_time']==claim['owner_create_time'] and
        (identity['current_pid']==claim['owner_pid'] or
         (claim['owner_pid'],claim['owner_create_time']) in identity['ancestors']), 'Live exact claimed owner ancestry')
    return claim


def owned_launcher(claim,source_binding):
    """Only the overall start-time RHS changes; all original launcher nodes remain."""
    path=checked(source_binding,S.__file__)
    tree=ast.parse(path.read_text(encoding='utf-8'))
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_launch_owned_once')
    after=copy.deepcopy(original)
    slots=[n for n in after.body if isinstance(n,ast.Assign) and len(n.targets)==1 and
           isinstance(n.targets[0],ast.Name) and n.targets[0].id=='start']
    O.require(len(slots)==1 and ast.unparse(slots[0].value)=='time.monotonic()','Exact owner start slot')
    before=copy.deepcopy(slots[0].value)
    slots[0].value=ast.parse("current_claim['started_monotonic']",mode='eval').body
    masked=copy.deepcopy(after)
    next(n for n in masked.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and
         n.targets[0].id=='start').value=before
    O.require(ast.dump(masked)==ast.dump(original),'Only claim clock seam changed')
    namespace=dict(vars(S),current_claim=claim)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[after],type_ignores=[])), '<claimed-antithetic-owner>', 'exec'),namespace)
    return namespace['_launch_owned_once']


def dispatch_owner(paths=PATHS,*,launch=None):
    active,contract,refs=load_activation(paths,starting=True)
    O.require(not paths.output.exists(),'No existing or failed observation root may be reused')
    import psutil
    owner=psutil.Process()
    claim=dict(run_id=paths.run_id,activation_sha256=O.digest(active),output_root=str(paths.output.resolve()),
        owner_pid=owner.pid,owner_create_time=owner.create_time(),started_monotonic=time.monotonic(),
        absolute_seconds=1200,owner_launches_allowed=1,automatic_retry=False)
    # Exclusive creation consumes the attempt even if hardware admission/restoration later fails.
    S.save(paths.activation/'exclusive_owner_claim_v1.json',claim)
    live_claim(paths,active)
    source=next(r for r in contract['runtime_source_bindings'] if Path(r['path']).resolve()==Path(S.__file__).resolve())
    factory=launch or owned_launcher(claim,source)
    try:
        result=factory(paths.output,refs,contract['entry_binding'])
        return result
    finally:
        S.save(paths.activation/'owner_dispatch_closed_v1.json',dict(claim_consumed=True,automatic_retry=False,
            run_id=paths.run_id,real_counts_must_come_from_owner_receipt=True,training_authorized=False))


def _wait_published(path,deadline,root):
    while not Path(str(path)+'.ready').exists():
        O.require(time.monotonic()<deadline and not (root/'STOP_REQUESTED').exists(),'Owned bootstrap deadline/STOP')
        time.sleep(.01)
    return S.read(path)


def validate_child_packet(packet,paths,contract,claim):
    O.require(packet.get('scope')=='ZERO_UPDATE_OBSERVATION_ONLY' and
        packet.get('output_root')==str(paths.output.resolve()) and
        packet.get('contract_sha256')==contract['numerical_contract_sha256'] and
        packet.get('provenance_sha256')==contract['provenance_sha256'] and
        packet.get('owner_pid')==claim['owner_pid'] and packet.get('owner_create_time')==claim['owner_create_time'],
        'Child bootstrap matches current consumed observation scope')


def dispatch_child(output,paths=PATHS):
    O.require(Path(output).resolve()==paths.output.resolve(),'Exact independent child root')
    active,contract,refs=load_activation(paths)
    claim=live_claim(paths,active)
    O.require(os.getpid()!=claim['owner_pid'],'Distinct registered worker required')
    root=paths.output.resolve()
    deadline=min(claim['started_monotonic']+1200,time.monotonic()+120)
    bootstrap=_wait_published(root/'bootstrap_v1.json',deadline,root)
    validate_child_packet(bootstrap,paths,contract,claim)
    identity=S.control_functions()['current_identity']()
    S.save(root/'registration_v1.json',dict(**identity,nonce=bootstrap['nonce'],contract_sha256=bootstrap['contract_sha256']))
    grant=_wait_published(root/'grant_v1.json',deadline,root)
    validate_child_packet(grant,paths,contract,claim)
    RoleGuard(grant,contract['numerical_contract_sha256'],root)()
    now,_,_=load_activation(paths)
    O.require(O.digest(now)==O.digest(active),'Activation metadata remained fixed across registration')
    from assets.c010_antithetic_owned_worker_v1 import _child_body
    return _child_body(grant,refs,root)


def owner_main():return dispatch_owner()
def child_main(output):return dispatch_child(output)
