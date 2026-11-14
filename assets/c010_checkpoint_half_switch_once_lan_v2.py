"""Exact project-local stdlib read fix and cumulatively bounded continuation.

All v1 source and consumed roots remain immutable. Numerical functions are
reused as code objects; only output/entry paths, IO and remaining clocks change.
"""
import copy
import json
import os
from pathlib import Path
import random
import sys
import time

ENTRY_STARTED=time.monotonic()
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_checkpoint_half_switch_once_lan_v1 as R
from assets import c010_checkpoint_half_switch_math_v1 as M

PREP=ROOT/'logs/c010_checkpoint_half_switch_CPU_20261108_v2'
OUT=ROOT/'logs/c010_checkpoint_half_switch_real_LAN_20261108_once_v2'
ENTRY=Path(__file__).resolve()
CONTROL=ROOT/'logs/c010_checkpoint_half_switch_stdlib_control_LAN_20261108_v1'
BASE=ROOT/'.lan-runtime/python3913'
CAPS=dict(R.CAPS)


def library_path(path):
    base=Path(sys.base_prefix).resolve()
    M.require(sys.version_info[:3]==(3,9,13) and base==BASE.resolve(),'Exact existing remote Python3913 base prefix')
    return path.is_relative_to(base/'Lib') or path.is_relative_to(base/'DLLs') or path==base/'python39.zip'


class IO(R.IO):
    def _authorize_open(self,path,mode,flags):
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if not writing and library_path(path):
            # Bypass only v1's new exact-project-source check. All inherited
            # payload, read-only, role, quota and write rules still execute.
            return super(R.IO,self)._authorize_open(path,mode,flags)
        return super()._authorize_open(path,mode,flags)


manifest=M.clone(R.manifest,OUT=OUT)


def _role_init(self,grant):
    CAPS.update(grant['plan']['cumulative_limits']['effective_phase_caps_remaining'])
    return M.clone(R.Role.__init__,IO=IO,OUT=OUT,manifest=manifest)(self,grant)


def _clone_class(old,name,changes,extra):
    methods={key:M.clone(value,**changes) for key,value in vars(old).items() if callable(value) and hasattr(value,'__code__')}
    methods.update(extra)
    return type(name,(old,),methods)


Role=_clone_class(R.Role,'CumulativeRole',dict(OUT=OUT,CAPS=CAPS),{'__init__':_role_init})
neural=M.clone(R.neural,OUT=OUT)
decision=M.clone(R.decision,OUT=OUT)
child=M.clone(R.child,OUT=OUT,Role=Role,neural=neural,decision=decision)


def publish(path,value,io=None):
    if Path(path)==OUT/'owner_result.json':
        ledger=json.loads((PREP/'plan.json').read_text('utf-8'))['cumulative_limits']
        value.update(original_research_cap_seconds=2700,prior_conservative_research_debit_seconds=ledger['cumulative_conservative_research_debit_seconds'],
            current_attempt_cap_seconds=ledger['research_remaining_seconds'],
            cumulative_research_elapsed_upper_seconds=ledger['cumulative_conservative_research_debit_seconds']+value['elapsed_seconds'],
            old_v1_raw_nulls_and_STOP_preserved=True,stdlib_io_fix_only=True)
    return R.save(path,value,io)


def _owner_init(self,plan):
    R.Owner.__init__(self,plan)
    self.started=ENTRY_STARTED
    self.deadline=self.started+plan['cumulative_limits']['research_remaining_seconds']
    self.phase_deadline=self.started+CAPS['SETUP']
    self.phase_started={'SETUP':self.started}


Owner=_clone_class(R.Owner,'CumulativeOwner',dict(OUT=OUT,ENTRY=ENTRY,CAPS=CAPS,save=publish),{'__init__':_owner_init})
owner_body=M.clone(R.owner,PREP=PREP,OUT=OUT,Owner=Owner,CAPS=CAPS,save=publish)


def owner():
    plan=json.loads((PREP/'plan.json').read_text('utf-8'))
    prior=R.read(plan['previous_budget_binding'])
    old_exit=R.read(plan['previous_exit_binding'])
    old_stop=R.read(plan['previous_owner_binding'])
    limits=plan['cumulative_limits'];debit=plan['stdlib_control_conservative_debit_seconds']
    M.require(old_stop['status']=='STOP' and old_stop['actual_updates_certified'] is None
        and old_stop['possible_partial_step'] is None and old_stop['new_generation_root_calls'] is None,'Original raw STOP/null unchanged')
    M.require(all(row['matching_identity_alive'] is False for row in old_exit['rows']),'Previous matching research identities exited')
    M.require(0<debit<=15 and limits['research_remaining_seconds']==prior['research_remaining_seconds']-debit
        and limits['cumulative_conservative_research_debit_seconds']==prior['cumulative_conservative_research_debit_seconds']+debit,
        'No fresh research budget')
    for name,cap in prior['effective_phase_caps_remaining'].items():
        expected=cap-debit if name in ('SETUP','MODEL_PREP') else cap
        M.require(limits['effective_phase_caps_remaining'][name]==expected,'No renewed phase: '+name)
    control=R.read(plan['stdlib_control_result_binding'])
    M.require(control['status']=='PASS_ACTUAL_REMOTE_STDLIB_ONLY_IO_FIX' and control['torch_imported'] is False
        and control['numpy_imported'] is False and control['all_refusals_passed'] is True,'Actual remote affected IO verification')
    M.require(plan['runtime_base_prefix']==str(BASE) and library_path(BASE/'Lib/__future__.py'),'Same original runtime, no migration')
    CAPS.update(limits['effective_phase_caps_remaining'])
    owner_body()


def stdlib_control():
    import psutil
    began=time.monotonic();me=R.identity()
    M.require(os.environ.get('COMPUTERNAME')=='WIN-V3J7UIJ7742' and library_path(BASE/'Lib/__future__.py'),'Only actual authorized runtime')
    plan=json.loads((PREP/'control_plan.json').read_text('utf-8'))
    R.checked(plan['entry_binding']);R.checked(plan['parent_binding'])
    M.require('torch' not in sys.modules and 'numpy' not in sys.modules and 'platformdirs' not in sys.modules,'Fresh stdlib-only actor before IO.install')
    CONTROL.mkdir(exist_ok=False)
    R.save(CONTROL/'claim.json',dict(identity=me,nonce=plan['nonce']))
    os.environ['C010_TRAINING_NONCE']=plan['nonce']
    manifest=dict(execution_enabled=True,training_authorized=False,output_root=str(CONTROL),writer_pid=me['pid'],archived_source_names=[],
        read_only_files=[dict(row,readers=['worker']) for row in plan['read_only_sources']],read_only_trees=[],generation_gated_files=[],protocol_sha256=R.C.digest(plan))
    io=IO(CONTROL,manifest,role='worker');host=random.getstate()
    io.install(R.attest(me,me,'worker',plan['nonce'],R.C.digest(plan),'attach',existing_inventory_verified_by_owner=True))
    M.require('platformdirs' in sys.modules,'Original dependency installation has really completed')
    actual=BASE/'Lib/__pycache__/__future__.cpython-39.pyc'
    with actual.open('rb') as stream:content=stream.read(1<<20)
    M.require(0<len(content)<1<<20,'Actual previously-denied stdlib bytes now readable')
    checks=[]
    def refuse(action):
        try:action()
        except (RuntimeError,ValueError,PermissionError):checks.append(True);return
        raise AssertionError('Unexpected audit admission')
    refuse(lambda:actual.open('ab'))
    refuse(lambda:Path(plan['unselected_labels_path']).open('rb'))
    refuse(lambda:(BASE/'Lib/unselected_research_payload.npz').open('rb'))
    refuse(lambda:(CONTROL/'unknown.json').open('xb'))
    refuse(lambda:(CONTROL/'checkpoint.tar').open('xb'))
    refuse(lambda:ENTRY.open('wb'))
    random.setstate(host)
    M.require(random.getstate()==host and not me.children(recursive=True) and me.memory_info().rss<=256<<20 and time.monotonic()-began<10,'Bounded pure stdlib control/state/no spawn')
    result=dict(status='PASS_ACTUAL_REMOTE_STDLIB_ONLY_IO_FIX',identity=me,nonce=plan['nonce'],elapsed_seconds=time.monotonic()-began,
        runtime_base_prefix=str(Path(sys.base_prefix).resolve()),Python_version=list(sys.version_info[:3]),stdlib_bytes=len(content),
        all_refusals_passed=all(checks) and len(checks)==6,refusal_checks=len(checks),torch_imported='torch' in sys.modules,
        numpy_imported='numpy' in sys.modules,model_or_array_reads=0,Python_RNG_restored=True,io_snapshot=io.snapshot())
    R.save(CONTROL/'neural_completion.json',result,io)
    print(json.dumps(dict(status=result['status'],identity=me)),flush=True)


if __name__=='__main__':
    M.require(sys.argv[1:] in (['--owner'],['--child'],['--stdlib-control']),'Exact independent continuation role')
    if sys.argv[1]=='--owner':owner()
    elif sys.argv[1]=='--child':child()
    else:stdlib_control()
