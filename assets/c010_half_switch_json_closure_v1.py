"""Only derived scalar risk and original full JSON decision on completed v2 data.

No neural, physical-producer, generation, optimizer or checkpoint entry exists.
Original STOP/source/nulls stay immutable; output is a new sibling family.
"""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import time

ENTRY_STARTED=time.monotonic()
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_checkpoint_half_switch_once_lan_v1 as R
from assets import c010_checkpoint_half_switch_once_lan_v2 as V
from assets import c010_checkpoint_half_switch_math_v1 as M
from assets import c010_owned_training_io_v1 as O

PREP=ROOT/'logs/c010_half_switch_json_closure_CPU_20261108_v1'
OUT=ROOT/'logs/c010_half_switch_json_closure_real_LAN_20261108_once_v1'
INPUT=ROOT/'logs/c010_checkpoint_half_switch_real_LAN_20261108_once_v2'
ENTRY=Path(__file__).resolve()
CAPS=dict(R.CAPS)


def unlock_method():
    return M.compile_method(O,'OwnedTrainingIO','unlock_generation_inputs',
        {"self.root / 'captures' / (row['case_id'] + '_' + row['track'] + '.npz')":
         "INPUT / 'captures' / (row['case_id'] + '_' + row['track'] + '.npz')"},dict(C=M.facade(),INPUT=INPUT))


class IO(V.IO):
    unlock_generation_inputs=unlock_method()


def manifest(plan,pid):
    return dict(execution_enabled=True,training_authorized=False,output_root=str(OUT),writer_pid=pid,archived_source_names=[],
        read_only_files=[dict(row,readers=['decision_consumer']) for row in plan['json_read_only_inputs']],read_only_trees=[],
        generation_gated_files=plan['json_gated_inputs'],protocol_sha256=R.C.digest(plan))


def role_init(self,grant):
    M.require(grant['kind']=='decision' and grant['role']=='decision_consumer','Strict JSON-only independent role')
    return M.clone(R.Role.__init__,IO=IO,OUT=OUT,manifest=manifest)(self,grant)


Role=V._clone_class(R.Role,'OnlyJSONRole',dict(OUT=OUT,CAPS=CAPS),{'__init__':role_init})


def decision_method():
    node=copy.deepcopy(next(n for n in ast.parse(Path(R.__file__).read_text('utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='decision'))
    old=copy.deepcopy(node);changed=[]
    for n in ast.walk(node):
        if isinstance(n,ast.Call) and ast.unparse(n.func)=='adapted_consumer':
            M.require(ast.unparse(n.args[0])==ast.unparse(n.args[1])=='OUT','Original exact same-root adapter seam')
            n.args[0]=ast.Name(id='INPUT',ctx=ast.Load());changed.append('consumer-input')
        elif isinstance(n,ast.Call) and ast.unparse(n.func)=='Consumer':
            M.require(ast.unparse(n.args[0])=='OUT','Original consumer constructor seam')
            n.args[0]=ast.Name(id='INPUT',ctx=ast.Load());changed.append('constructor-input')
    M.require(sorted(changed)==['constructor-input','consumer-input'],'Only two exact immutable input-root seams')
    mask=copy.deepcopy(node)
    for n in ast.walk(mask):
        if isinstance(n,ast.Call) and ast.unparse(n.func) in ('adapted_consumer','Consumer'):n.args[0]=ast.Name(id='OUT',ctx=ast.Load())
    M.require(ast.dump(mask)==ast.dump(old),'Every risk selection/aggregation/collect/pair/core/cost/shard/interaction operation unchanged')
    ns=dict(vars(R),OUT=OUT,INPUT=INPUT)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<only-current-input-fresh-json-output-seams>','exec'),ns)
    return ns['decision']


def no_neural(*args,**kwargs):raise RuntimeError('JSON_CLOSURE_NEURAL_GENERATION_METRIC_PRODUCER_TRAINING_FORBIDDEN')


child=M.clone(R.child,OUT=OUT,Role=Role,decision=decision_method(),neural=no_neural)


def initialize(self,plan):
    R.Owner.__init__(self,plan)
    self.started=ENTRY_STARTED;self.deadline=self.started+plan['remaining_research_seconds']
    self.phase='JSON_FIVE_COMPARISONS';self.phase_started={self.phase:self.started}
    self.phase_deadline=min(self.started+plan['remaining_JSON_phase_seconds'],self.started+plan['remaining_single_JSON_role_seconds'],self.deadline-30)


Owner=V._clone_class(R.Owner,'OnlyJSONOwner',dict(OUT=OUT,ENTRY=ENTRY,CAPS=CAPS),{'__init__':initialize})


def owner():
    plan=json.loads((PREP/'plan.json').read_text('utf-8'))
    start=json.loads((PREP/'start_AUTHORIZED.json').read_text('utf-8'))
    M.require(os.environ.get('COMPUTERNAME')=='WIN-V3J7UIJ7742' and os.environ.get('USERNAME','').lower()=='administrator','Only authorized LAN host/account')
    M.require(start['standing_autonomy_authorized'] is True and start['plan_binding']==R.binding(PREP/'plan.json')
        and start['scope']=='ONLY_COMPLETE_CURRENT_HALF_SWITCH_JSON_CLOSURE','Exact original current data and no new measurement authorization')
    M.require(plan['status']=='FROZEN_HALF_SWITCH_EXECUTABLE_CLOSURE' and plan['continuation']=='ONLY_COMPLETE_CURRENT_JSON'
        and 0<plan['remaining_single_JSON_role_seconds']<60 and 0<plan['remaining_JSON_phase_seconds']<120
        and 0<plan['remaining_research_seconds']<2700 and 0<plan['remaining_final_audit_seconds']<120,'Strict carried clocks, no renewed role/phase/global cap')
    proof=R.read(plan['opaque_current_proof_binding'])
    M.require(proof['status']=='COMPLETE_OPAQUE_CURRENT_BYTES_AND_MODEL_SHA' and proof['generation_count']==40 and proof['metric_count']==40
        and proof['new_generation_root_calls']==16000 and proof['native_root_hooks']==dict(E=8000,A=8000)
        and proof['current_neural_RNG_restored'] is True and proof['current_neural_flags_restored'] is True,'Actual completed neural/metric inputs, not a fake ledger')
    exits=R.read(plan['current_exit_proof_binding'])
    M.require(all(row['matching_identity_alive'] is False for row in exits['rows']),'All prior current creators and opaque probe exited')
    for name,sha in plan['source_bindings'].items():M.require(R.binding(ROOT/name)['sha256']==sha,'Original/current source SHA: '+name)
    M.require(not OUT.exists(),'Independent JSON output, old root read-only')
    CAPS['FINAL_AUDIT_CLEANUP']=plan['remaining_final_audit_seconds']
    OUT.mkdir();o=Owner(plan)
    R.save(OUT/'claim.json',dict(identity=o.me,nonce=plan['nonce']))
    R.save(OUT/'owner_token_v1.json',dict(identity=o.me,nonce=plan['nonce']))
    R.save(OUT/'runtime_spec_v1.json',plan)
    raw=R.checked(plan['generation_input_binding']).read_bytes()
    with (OUT/'generation_complete.json').open('xb') as f:f.write(raw)
    error=None
    try:
        o.run('decision')
        o.enter('FINAL_AUDIT_CLEANUP')
        for row in plan['json_read_only_inputs']:R.checked(row,lambda:o.check(True))
        # Full checkpoint SHA was already independently performed after every
        # neural creator exited; no neural/checkpoint read is allowed afterward.
        for row in proof['immutable_model_files']:
            st=Path(row['path']).stat();M.require(st.st_size==row['bytes'] and st.st_mtime_ns==row['mtime_ns'],'Final model identity metadata still unchanged')
        files=[R.binding(q,lambda:o.check(True)) for q in OUT.rglob('*') if q.is_file()]
        R.save(OUT/'final_outputs.json',dict(files=files));o.check()
    except BaseException:
        error=R.traceback.format_exc()
        if not (OUT/'STOP_REQUESTED').exists():R.save(OUT/'STOP_REQUESTED',dict(error=error,automatic_retry=False))
    finally:
        R.stop_known(o.known,min(time.monotonic()+5,o.deadline));exit_state=R._owned_exit_observation(o.known)
        if not exit_state['all_recorded_owned_identities_exited']:error=(error or '')+'\nOwned JSON identity not exited'
        result=dict(status='COMPLETE_HALF_SWITCH_FULL_PANEL_NOT_DEFAULT_ADMISSION' if error is None else 'STOP',error=error,identity=o.me,
            elapsed_seconds=time.monotonic()-o.started,prior_conservative_research_seconds=plan['prior_conservative_research_seconds'],
            cumulative_research_elapsed_upper_seconds=plan['prior_conservative_research_seconds']+time.monotonic()-o.started,
            remaining_research_seconds_at_start=plan['remaining_research_seconds'],role_exits=o.exits,all_current_children_exit_observation=exit_state,
            current_new_model_calls=0,current_new_generation_calls=0,current_new_metric_producers=0,current_optimizer_updates=0,
            completed_generation_calls_carried=16000,completed_metric_packets_carried=40,new_risk_root_calls=0,
            prior_raw_owner_updates_certified=None,prior_raw_owner_possible_partial_step=None,
            current_completed_neural_RNG_restored=True,current_completed_neural_flags_restored=True,old_host_RNG_flags='UNKNOWN_PRESERVED',
            final_audit_seconds=time.monotonic()-o.phase_started['FINAL_AUDIT_CLEANUP'] if 'FINAL_AUDIT_CLEANUP' in o.phase_started else None,
            peak_tree_RSS=o.max_RSS,peak_combined_named_bytes=o.max_named,default_promotion=False,automatic_retry=False)
        R.save(OUT/'owner_result.json',result)
        print(json.dumps(dict(status=result['status'],elapsed_seconds=result['elapsed_seconds'])),flush=True)
    raise SystemExit(0 if error is None else 1)


if __name__=='__main__':
    M.require(sys.argv[1:] in (['--owner'],['--child']),'JSON-only independent owner/child')
    M.require('torch' not in sys.modules and 'numpy' not in sys.modules,'No neural/array imports')
    if sys.argv[1]=='--owner':owner()
    else:child()
