"""Source-only C7 owner/IO/child-dispatch wiring; every start gate is closed.

Private namespaces reuse established process identity, deadlines, bounded
pipes, quotas, STOP and cleanup code. No import, factory build, or review
starts a process or inspects hardware. A future activation must be separate.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from assets import c010_owned_runtime_control_v5 as R
from assets import c010_owned_training_io_v1 as I
from assets.c010_c7_execution_adapters_v1 import compile_node
from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_c7_quality_join_v1 as J

ROOT=Path(__file__).resolve().parents[1]
LIVE_C7_RUNTIME_ENABLED=False
PINS={R.__file__:'070435d0a301e1b566a0c5dcf299ef7ac27a031ccf81bb69293d82c0e7d3ddf9',
      I.__file__:'bd5512ae27742524f937979720fb4c32113a5e28cd16d410494116a11916be7c'}


def closed_gate(*args,**kwargs):
    raise RuntimeError('C7_RUNTIME_SOURCE_ONLY_NO_NEW_ACTIVATION')


def _tree(module):
    raw=Path(module.__file__).read_bytes()
    R.require(hashlib.sha256(raw).hexdigest()==PINS[module.__file__],'Frozen C7 control source')
    return ast.parse(raw.decode('utf-8'))


def runtime_namespace(protocol):
    """Compile a private control graph, without calling any control method."""
    R.require(protocol['training_arms']==['C7_group'] and protocol['proposed_expected_new_counts']['model_calls']==9761,
              'Only the separately designed C7 protocol')
    hand=json.loads(R.checked(protocol['reference_handoff_binding']).read_text(encoding='utf-8'))
    def barrier(receipts):return J.generation_barrier(hand['generation_receipts'],receipts)
    facade=SimpleNamespace(**{**vars(C),'ARMS':('C7_group',),'TRACKS':('C7_group',),'check_generation_barrier':barrier})
    io_namespace=dict(vars(I),C=facade)
    io_tree=_tree(I);audits=[]
    for name in ('output_rules','OwnedTrainingIO'):
        value=next(n for n in io_tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
        mapping={44:15,'A_vs_E9':'C7_vs_E9','B_vs_E9':'C7_vs_B','B_vs_A':'C7_vs_A'} if name=='output_rules' else {}
        _,audit=compile_node(value,io_namespace,mapping);audits.append(audit)
    namespace=dict(vars(R),OwnedTrainingIO=io_namespace['OwnedTrainingIO'],
        LIVE_OWNED_RUNTIME_ENABLED=False,closed_gate=closed_gate,
        PHASES=tuple((p['name'],p['seconds']) for p in protocol['proposed_budget']['stages']))
    for value in _tree(R).body:
        if not isinstance(value,(ast.FunctionDef,ast.ClassDef)) or value.name in ('closed_gate','child_main'):
            continue
        changes={}
        if value.name=='Context':changes={27778:9761,3010:1505,24000:8000,1510:755}
        if value.name=='owner_main':changes={7200:6000,6780:5580,6900:5700,6960:5760,7080:5880}
        _,audit=compile_node(value,namespace,changes);audits.append(audit)
    base=namespace['Context']
    def spawn(self,role,**kwargs):return namespace['spawn_role'](self,role,**kwargs)
    namespace['Context']=type('C7Context',(base,),{'spawn_role':spawn})
    def dispatch_child():
        # This version cannot reach a handshake, grant read or model import.
        R.require(namespace['LIVE_OWNED_RUNTIME_ENABLED'] and LIVE_C7_RUNTIME_ENABLED,
                  'C7_CHILD_SOURCE_ONLY_NO_ACTIVATION')
        sys=namespace['sys'];prefix=namespace['PREFIX'];identity=namespace['current_identity']()
        sys.stdout.buffer.write(prefix+json.dumps(dict(kind='HELLO',**identity)).encode()+b'\n');sys.stdout.buffer.flush()
        raw=sys.stdin.buffer.readline(namespace['MIB']+1)
        R.require(len(raw)<=namespace['MIB'] and raw.endswith(b'\n'),'Bounded C7 activation grant')
        context=namespace['Context'](json.loads(raw));context.install_io()
        if context.role=='worker':
            from assets.c010_c7_execution_backend_v1 import OwnedBackend
            return OwnedBackend(context.grant['backend_spec'],context).run_owned()
        if context.role=='physical_scorer':
            import runpy
            job=context.grant['job'];name=job['case_id']+'_'+job['track']
            R.require(job['track']=='C7_group','Only a new C7 physical packet')
            producer=namespace['checked'](context.grant['backend_spec']['metric_producer'])
            sys.argv=[str(producer),'--bundle',str(namespace['checked'](job['bundle'])),
                '--metadata',str(namespace['checked'](job['metadata'])),
                '--out',str(context.root/'metrics'/(name+'.json'))]
            return runpy.run_path(str(producer),run_name='__main__')
        if context.role=='decision_consumer':
            from assets.consume_c010_c7_quality_v1 import C7Consumer
            namespace['checked'](context.grant['backend_spec']['quality_consumer'])
            return C7Consumer(context.root).run_owned(context)
        raise RuntimeError('Unknown C7 role')
    namespace['child_main']=dispatch_child
    return namespace,audits


def owner_main(plan,permit):
    closed_gate(plan,permit)  # Before factory/source/metadata reads or hardware/process operations.
    namespace,_=runtime_namespace(plan)
    return namespace['owner_main'](plan,permit)


def child_main():
    closed_gate()


if __name__=='__main__':
    closed_gate()
