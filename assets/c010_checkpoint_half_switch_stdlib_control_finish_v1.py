"""Finish the actual stdlib control after its Process-vs-identity reporting bug.

The earlier six denial tests completed; only current bootstrap, resource/state
query and terminal/exit publication are completed here, with carried evidence
explicitly distinguished. No model/array libraries or formal research entry.
"""
import ast
import copy
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_checkpoint_half_switch_once_lan_v2 as V

CONTROL=ROOT/'logs/c010_checkpoint_half_switch_stdlib_control_finish_LAN_20261108_v1'
ENTRY=Path(__file__).resolve()


def ready(plan,me):
    import psutil
    old=plan['previous_failed_actor_identity']
    try:alive=psutil.Process(old['pid']).create_time()==old['create_time']
    except psutil.NoSuchProcess:alive=False
    V.M.require(not alive,'Previous failed stdlib actor matching identity exited')
    path=Path(plan['monitor_ready_path'])
    V.M.require(path==ROOT/'.lan-runtime/checkpoint_half_switch_stdlib_control_finish_v1/monitor_ready.json','Exact parent readiness path')
    deadline=time.monotonic()+2
    while not path.exists():
        V.M.require(time.monotonic()<deadline,'Actual native parent registration before continuing')
        time.sleep(.02)
    packet=json.loads(path.read_text('utf-8-sig'))
    V.M.require(packet['nonce']==plan['nonce'] and packet['identity']==me,'Same fresh control identity/token')


def main():
    tree=ast.parse(Path(V.__file__).read_text('utf-8'))
    node=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stdlib_control'))
    edits=[]
    class Finish(ast.NodeTransformer):
        def visit_Expr(self,n):
            if isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='refuse':
                edits.append('carried-denial');return ast.Pass()
            return self.generic_visit(n)
        def visit_Assign(self,n):
            if ast.unparse(n.targets[0])=='checks':
                n.value=ast.parse("list(plan['carried_six_refusals'])",mode='eval').body;edits.append('explicit-carried-six')
            return self.generic_visit(n)
        def visit_Call(self,n):
            if ast.unparse(n.func)=='me.children':
                n.func=ast.parse("psutil.Process(me['pid']).children",mode='eval').body;edits.append('Process-children')
            elif ast.unparse(n.func)=='me.memory_info':
                n.func=ast.parse("psutil.Process(me['pid']).memory_info",mode='eval').body;edits.append('Process-memory')
            return self.generic_visit(n)
        def visit_Constant(self,n):
            if n.value=='control_plan.json':n.value='finish_control_plan.json';edits.append('fresh-control-plan')
            return n
    node=Finish().visit(node)
    insertion=next(i+1 for i,n in enumerate(node.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                   and ast.unparse(n.value.func)=='R.save' and 'claim.json' in ast.unparse(n))
    node.body.insert(insertion,ast.parse('ready(plan,me)').body[0])
    result=next(n for n in node.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='result')
    result.value.keywords.extend(ast.parse("dict(refusal_evidence=plan['previous_control_traceback_binding'],six_refusals_reexecuted=False,"
        "current_bootstrap_and_resource_terminal_checked=True,previous_actor_matching_identity_exited=True)",mode='eval').body.keywords)
    V.M.require(edits.count('carried-denial')==6 and sorted(x for x in edits if x!='carried-denial')==sorted([
        'explicit-carried-six','Process-children','Process-memory','fresh-control-plan']),'Only the actual control failure and terminal witness seams')
    ns=dict(vars(V),CONTROL=CONTROL,ENTRY=ENTRY,ready=ready)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<stdlib-control-resource-terminal-completion-only>','exec'),ns)
    ns['stdlib_control']()


if __name__=='__main__':
    V.M.require(sys.argv[1:]==['--stdlib-control'],'No neural or training role')
    main()
