"""Exactly one new E restore in a fresh worker; C stays at its old path."""
import json
from pathlib import Path
from utils import c010_ce64_e59_resume_v1 as R
from utils.c010_ce64_ports_v1 import RealPorts as NativePorts
from utils.c010_es_owned_process import bounded_json,require,Identity

ORIGIN='prospective_E59_suffix_with_readonly_old_C_and_E_prefix'

# Reuse the native parent/input/hook initialization body exactly. Its R global
# selects only the new E59 restore; no dataset unloading or fresh-router bypass.
import ast
_native_source=(R.ROOT/'utils/c010_ce64_ports_v1.py').read_text('utf8')
_native_class=next(n for n in ast.parse(_native_source).body if isinstance(n,ast.ClassDef) and n.name=='RealPorts')
_begin=next(n for n in _native_class.body if isinstance(n,ast.FunctionDef) and n.name=='begin')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_begin],type_ignores=[])), '<unchanged_native_parent_begin_E59_restore>', 'exec'), globals())
class RealPorts(NativePorts):
    begin=begin


def generate(plan,token,root,check):
    root=Path(root);R.fresh_E_worker();C=R.verify_carried_C(plan)
    branches=dict(C=C);ports=None;failure=None;current=None;restores=0
    with (root/'progress_v1.jsonl').open('x',encoding='utf8',buffering=1) as stream:
        def event(row):stream.write(json.dumps(dict(row,origin=ORIGIN),allow_nan=False)+'\n')
        ledger=R.Ledger(plan,check,event)
        try:
            for t in plan['tasks']:
                ledger.begin(t);kind=t['kind']
                if kind=='restore':
                    require(restores==0 and t['family']=='E','Only one E parent initialization')
                    restores+=1;folder=root/'E';folder.mkdir(exist_ok=False)
                    current=dict(family='E',snapshots=[],monitors=[],update_readouts=[],failure=None)
                    ports=RealPorts(plan,token,folder,check,event,'E');ports.begin(ledger)
                    snapshot=ports.snapshot(59)
                    require(snapshot['head_sha256']==plan['start_snapshots']['E']['head_sha256'] and not snapshot['Adam_empty'],'Own E59 full restore')
                    current['snapshots'].append(snapshot)
                elif kind=='snapshot':
                    require(ledger.absolute['E']==t['step'],'Absolute E step before snapshot')
                    current['snapshots'].append(ports.snapshot(t['step']))
                elif kind in ('endpoint_update','endpoint_monitor','original_monitor'):
                    if kind=='original_monitor':values,gradient=ports.original_graphs(t)
                    else:values,gradient=ports.pair(t,ledger)
                    require(all(type(v) in (int,float) and __import__('math').isfinite(v) for v in values.values()),'Finite original readouts')
                    if kind=='endpoint_update':
                        ledger.before_update();norm=ports.update(gradient,ledger.updated)
                        current['update_readouts'].append(dict(step=t['step'],source_index=t['source_index'],values=values,gradient_L2=norm))
                    else:current['monitors'].append(dict(kind=kind,step=t['step'],source_index=t['source_index'],values=values))
                elif kind=='quality_capture':ports.quality_capture(t,current['snapshots'][-1])
                elif kind=='close':
                    require(ports.parents_unchanged() and ledger.absolute['E']==64 and len(current['snapshots'])==6
                        and len(ports.traces)==5 and len(ports.quality_cases)==16,'Complete new E branch')
                    current['status']='OWN59_TO64_SUFFIX_COMPLETE_NOT_QUALITY';ports.close(current)
                    branches['E']=current;ports=None;current=None
                else:raise ValueError('Forbidden recovery task: '+kind)
                ledger.finish()
            require(restores==1 and (ledger.fields,ledger.AD_completed,ledger.updates)==(62432,5,5)
                and ledger.absolute==dict(C=64,E=64) and set(branches)=={'C','E'},'Exact new E work only')
            require(branches['C']==R.verify_carried_C(plan),'Read-only old C retained')
        except BaseException as exc:
            failure=dict(type=type(exc).__name__,message=str(exc))
            if current is not None:current['failure']=failure
            raise
        finally:
            if ports is not None:
                try:ports.close(current)
                except BaseException as exc:failure=failure or dict(type=type(exc).__name__,message=str(exc))
            import torch
            bounded_json(root/'generation_result_v1.json',dict(schema='c010_CE64_E59_suffix_worker_v1',origin=ORIGIN,
                failure=failure,protocol_sha256=R.digest(plan),attempt_nonce=token['nonce'],branches=branches,**ledger.accounting(),
                E_parent_restore_calls=restores,carried_C_branch_binding=plan['carried_C']['branch_binding'],
                prior_completed_work=dict(fields=51488,AD=32,updates=32,attempt_nonce=plan['carried_C']['original_attempt_nonce']),
                prior_E_prefix=dict(confirmed_fields=129600,AD=27,updates=27,attempt_nonce=plan['carried_E']['attempt_nonce'],
                    audit_binding=plan['carried_E']['audit_binding'],extra_interrupted_fields='UNKNOWN_NOT_INFERRED'),
                combined_completed_work=plan['combined_completed_target'] if failure is None else None,
                new_worker_identity=Identity.observe(__import__('os').getpid()).__dict__,
                development_label_reads=0,quality_evaluated=False,queued_actions=[],
                peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
                peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0))
