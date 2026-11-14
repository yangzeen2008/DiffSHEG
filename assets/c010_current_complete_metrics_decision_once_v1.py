"""One standalone JSON-only decision on this task's complete current metrics.

Reads immutable current inputs; writes a fresh sibling root. No model, metric
producer, sampling, risk computation, optimizer, numerical library or training.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import consume_c010_auxiliary_bundle_quality_v1 as Original
from assets.c010_saved_endpoint_evaluation_runtime_v1 import RuntimeIO
from assets.c010_antithetic_full_owner_controls_v1 import FamilyQuota
from utils import c010_auxiliary_bundle_prepare_v1 as C

PREP=ROOT/'logs/c010_current_complete_metrics_decision_CPU_20261108_v1'
INPUT_ROOT=ROOT/'logs/c010_completed_generation_scoring_real_LAN_20261108_once_v1/evaluation'
OUTPUT=ROOT/'logs/c010_current_complete_metrics_decision_real_LAN_20261108_once_v1'


def binding(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read_bound(row):
    C.require(row['bytes']<=1<<20 and binding(row['path'])==row,'Bound current metadata')
    return json.loads(Path(row['path']).read_text(encoding='utf-8'))


def adapted_consumer(input_root,output_root,role_check):
    """Only exact input/output ownership and the extra bounded role check."""
    tree=ast.parse(Path(Original.__file__).read_text(encoding='utf-8'))
    cls=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Consumer'))
    old=copy.deepcopy(cls);saved=[]
    for method in cls.body:
        if not isinstance(method,ast.FunctionDef):continue
        if method.name=='__init__':
            guard=next(n for n in ast.walk(method) if isinstance(n,ast.Call)
                       and ast.unparse(n.func)=='C.require' and 'self.root.parent' in ast.unparse(n.args[0]))
            saved.append((guard,copy.deepcopy(guard.args[0])))
            guard.args[0]=ast.parse('self.root == INPUT_ROOT and self.root.is_dir()',mode='eval').body
            assignment=next(n for n in method.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='self.out')
            saved.append((assignment,copy.deepcopy(assignment.value)))
            assignment.value=ast.parse("OUTPUT_ROOT / 'quality_decision'",mode='eval').body
        elif method.name=='raw':
            guard=next(n for n in ast.walk(method) if isinstance(n,ast.Call)
                       and ast.unparse(n.func)=='C.require' and ast.unparse(n.args[0])=='not owned or path.is_relative_to(self.root)')
            saved.append((guard,copy.deepcopy(guard.args[0])))
            guard.args[0]=ast.parse('not owned or path.is_relative_to(self.root) or path.is_relative_to(self.out)',mode='eval').body
        elif method.name=='check':method.body.insert(0,ast.parse('role_check(self)').body[0])
    C.require(len(saved)==3,'Only three original ownership expressions')
    # Revert just these seams and the additional monitor to compare the entire
    # original class, including collect/evaluate/pack/unpack and every limit.
    masked=copy.deepcopy(cls)
    for method in masked.body:
        if isinstance(method,ast.FunctionDef) and method.name=='check':method.body.pop(0)
    actual_changed=[]
    for method in masked.body:
        if not isinstance(method,ast.FunctionDef):continue
        for node in ast.walk(method):
            if isinstance(node,ast.Call) and ast.unparse(node.func)=='C.require':
                if ast.unparse(node.args[0])=='self.root == INPUT_ROOT and self.root.is_dir()':
                    node.args[0]=saved[0][1];actual_changed.append('input')
                elif ast.unparse(node.args[0])=='not owned or path.is_relative_to(self.root) or path.is_relative_to(self.out)':
                    node.args[0]=saved[2][1];actual_changed.append('raw')
            elif isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='self.out':
                node.value=saved[1][1];actual_changed.append('output')
    C.require(sorted(actual_changed)==['input','output','raw'] and ast.dump(masked)==ast.dump(old),
              'Every numerical decision, shard, byte and time check stays original')
    namespace=dict(vars(Original),INPUT_ROOT=Path(input_root).resolve(),OUTPUT_ROOT=Path(output_root).resolve(),role_check=role_check)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),
                 '<current-complete-metrics-exact-input-fresh-output-only>','exec'),namespace)
    return namespace['Consumer']


class DecisionIO(RuntimeIO):
    def __init__(self,*args,input_root,**kwargs):
        self.input_root=Path(input_root).resolve()
        super().__init__(*args,**kwargs)
        self.rules['decision_role_completion.json']=dict(kind='json',cap=1<<20,writers=['decision_consumer'],mode='create_once')

    def unlock_generation_inputs(self,receipts):
        C.require(not self.generation_unlocked and self.installed,'One current all30 unlock')
        C.check_generation_barrier(receipts)
        for row in receipts:
            expected=self.input_root/'captures'/(row['case_id']+'_'+row['track']+'.npz')
            C.require(Path(row['file']['path']).resolve()==expected and binding(expected)==row['file'],
                      'Explicit complete same-task captures, unchanged bytes')
        self.generation_unlocked=True


def validate(context,definition):
    C.require(context['schema']=='c010_current_complete_metrics_decision_start_v1'
              and context['formal_start_authorized'] is True and context['training_authorized'] is False
              and context['json_decision_authorized'] is True and context['single_attempt'] is True
              and context['automatic_retry'] is False and bool(context['user_instruction'].strip()),'Exact standalone JSON role')
    C.require(Path(context['output_root'])==OUTPUT and Path(definition['input_root'])==INPUT_ROOT
              and context['definition_binding']==binding(PREP/'definition.json')
              and context['definition_sha256']==C.digest(definition),'Exact current data and fresh independent output')
    C.require(binding(Original.__file__)==definition['consumer_binding'],'Unmodified original complete JSON consumer source')
    proof=read_bound(definition['measurement_exit_proof']);previous=read_bound(definition['previous_owner_result'])
    C.require(proof['all_identities_exited'] is True and proof['all_30_metrics_and_inputs_SHA_match'] is True
              and proof['probe_identity_exited'] is True and proof['controller_matching_identity_alive'] is False
              and proof['probe_native_exit']==0 and proof['metric_packets']==30,'Complete actual measurements and exited creators')
    C.require(previous['status']=='STOP' and previous['actual_updates_certified']==1510
              and previous['additional_updates']==0 and previous['possible_partial_step'] is False
              and len(previous['immutable_full_SHA_readbacks'])==11,'Original STOP and immutable model evidence survive')
    risk=proof['risk_completion']
    C.require(risk['risk_root_calls']==768 and risk['whole_root_calls']==24768 and risk['rows']==11136
              and risk['phase_RNG_restored'] is True and all(r['before_sha256']==r['after_sha256'] for r in risk['model_states']),
              'Original full fixed risk and unchanged model states')
    debit=max(1.,proof['elapsed_seconds'])
    C.require(definition['carried_research_seconds']==previous['cumulative_research_elapsed_seconds']+debit
              and definition['carried_evaluation_seconds']==previous['cumulative_evaluation_seconds']+debit
              and definition['score_seconds_remaining']==900-previous['elapsed_seconds']-debit,
              'Cumulative original budgets, conservative prior whole-attempt debit to score stage')
    for name,sha in definition['source_bindings'].items():
        C.require(binding(ROOT/name)['sha256']==sha,'Unchanged exact source: '+name)


def main(context_path):
    import psutil
    issued=time.monotonic();context=json.loads(Path(context_path).read_text(encoding='utf-8'))
    definition=read_bound(context['definition_binding']);validate(context,definition)
    C.require(not OUTPUT.exists(),'Never reuse a decision root or old claim')
    OUTPUT.mkdir()
    identity=dict(pid=os.getpid(),create_time=psutil.Process().create_time())
    nonce=hashlib.sha256(os.urandom(32)).hexdigest()
    proof=read_bound(definition['measurement_exit_proof'])
    def initial(name,value):
        with (OUTPUT/name).open('xb') as stream:stream.write(json.dumps(value,indent=2).encode())
    initial('owner_token_v1.json',dict(identity=identity,role='standalone_json_decision_consumer',nonce=nonce,
        context=binding(context_path),single_attempt=True,automatic_retry=False))
    initial('runtime_spec_v1.json',definition)
    generation=next(r for r in proof['input_bindings'] if r['path']==str(INPUT_ROOT/'generation_complete.json'))
    raw=Path(generation['path']).read_bytes();C.require(hashlib.sha256(raw).hexdigest()==generation['sha256'],'Immutable original all30 manifest')
    with (OUTPUT/'generation_complete.json').open('xb') as stream:stream.write(raw)
    deadline=min(issued+60,issued+definition['score_seconds_remaining'],
        issued+4200-definition['carried_evaluation_seconds'],issued+10800-definition['carried_research_seconds']-300)
    quotas=[FamilyQuota(path) for path in definition['shared_family_roots']]+[FamilyQuota(OUTPUT)]
    manifest=dict(execution_enabled=True,training_authorized=False,output_root=str(OUTPUT),writer_pid=os.getpid(),
        archived_source_names=[],read_only_files=[dict(r,readers=['decision_consumer']) for r in proof['input_bindings']],
        read_only_trees=[],generation_gated_files=[],protocol_sha256=C.digest(definition))
    attestation=dict(owner_pid=os.getpid(),owner_create_time=identity['create_time'],subject_pid=os.getpid(),
        subject_create_time=identity['create_time'],role='decision_consumer',nonce=nonce,
        protocol_sha256=manifest['protocol_sha256'],registration='attach',existing_inventory_verified_by_owner=True,
        generation_manifest_binding=binding(OUTPUT/'generation_complete.json'))
    os.environ['C010_TRAINING_NONCE']=nonce
    io=DecisionIO(OUTPUT,manifest,role='decision_consumer',input_root=INPUT_ROOT);io.install(attestation)
    high_water=0;last_quota_scan=-1e9
    def check(consumer):
        nonlocal high_water,last_quota_scan
        now=time.monotonic()
        C.require(now<deadline,'Original bounded JSON role and cumulative deadlines')
        C.require(psutil.Process().memory_info().rss<=16<<30 and psutil.virtual_memory().available>=4<<30,'Original CPU RSS/free-memory bounds')
        if now-last_quota_scan>=.2:
            total=sum(q.scan() for q in quotas);high_water=max(high_water,total);last_quota_scan=now
            C.require(total<=32<<30,'All current task output families share original 32GiB')
        C.require(not (OUTPUT/'STOP_REQUESTED').exists(),'Current explicit stop')
    error=None
    try:
        adapted_consumer(INPUT_ROOT,OUTPUT,check)(INPUT_ROOT).run()
        status=json.loads((OUTPUT/'quality_decision/consumer_status.json').read_text())
        C.require(status['status']=='JSON_DECISION_CONSUMER_COMPLETED' and status['error'] is None,'Complete original bounded JSON decision')
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    now=time.monotonic()
    result=dict(status='COMPLETE_ORIGINAL_JSON_QUALITY_DECISION_NOT_RUNTIME_ADMISSION' if error is None else 'STOP',
        error=error,identity=identity,elapsed_seconds=now-issued,
        cumulative_research_elapsed_seconds=definition['carried_research_seconds']+now-issued,
        cumulative_evaluation_seconds=definition['carried_evaluation_seconds']+now-issued,
        new_measurements=0,new_model_calls=0,new_optimizer_updates=0,numerical_imports=False,
        historical_training_updates_certified=1510,observed_generation_calls=24000,observed_risk_calls=768,
        previous_neural_worker_final_RNG_flags='UNOBSERVED_AFTER_DECISION_LAYOUT_STOP_NOT_RETROACTIVELY_CERTIFIED',
        shared_family_max_observed_named_bytes=high_water,shared_family_cap_bytes=32<<30,
        io_snapshot=io.snapshot(),default_promotion=False,quality_rules_changed=False,automatic_retry=False)
    with io.open_bounded(OUTPUT/'decision_role_completion.json','x') as stream:
        stream.write(json.dumps(result,allow_nan=False))
    print(json.dumps(dict(status=result['status'],elapsed_seconds=result['elapsed_seconds'])),flush=True)
    if error:raise SystemExit(1)


if __name__=='__main__':
    C.require(sys.argv[1:2]==['--context'] and len(sys.argv)==3,'One explicit current CPU JSON context')
    main(sys.argv[2])
