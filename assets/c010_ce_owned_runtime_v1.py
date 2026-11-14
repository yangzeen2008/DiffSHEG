"""C/E worker callbacks and clock serialization, with a disabled public entry.

This is NOT a Windows owner/scorer launcher. Existing Job lifecycle primitives
have not yet been assembled/sealed under the C/E identity. No convenience flag
or import enables execution; no model/checkpoint is loaded by this module.
"""
from pathlib import Path
import math
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import require_execution_admission,protocol_sha
from utils.c010_original_endpoint_driver import require


def normalize_completed(rows,*,owner_start,worker_completed):
    """Ledger stores monotonic ticks. Export ONE elapsed owner time basis."""
    require(all(type(x) in (int,float) and math.isfinite(x) for x in (owner_start,worker_completed))
            and worker_completed>=owner_start,'Finite ordered owner/worker ticks')
    result=[];previous=owner_start
    for row in rows:
        tick=row['completed_elapsed']
        require(type(tick) in (int,float) and math.isfinite(tick) and previous<=tick<=worker_completed,
                'Completed task tick outside owner/worker clock')
        item=dict(row,seeds=list(row['seeds']),completed_elapsed=tick-owner_start)
        result.append(item);previous=tick
    return result


def monitor_row(task,values,receipt):
    require(task.kind in ('original_monitor','endpoint_monitor'),'Only fixed monitor tasks')
    row=dict(task_index=task.index,recipe=task.recipe,kind=task.kind,step=task.step,
             source_index=task.source_index,seeds=list(task.seeds),values=dict(values))
    if task.kind=='endpoint_monitor':
        require(receipt['labels_read_after_both_returns'] is True,'Post-generation label receipt required')
        row['labels_read_after_both_returns']=True
    else:
        require(receipt['objective']=='unchanged_full_original_nine_terms' and receipt['graphs']==8,
                'Original nine-term eight-draw receipt required')
    return row


def connect_supplied_worker(*,plan,token,executor,original_sources,endpoint_inputs,
                            resource_check,cancelled,snapshot,readout,close_owned,event):
    """Future owner-provided component connection, currently blocked at entry.

    Keeps process ownership/loading/sealing outside this function. No caller may
    treat constructing a supplied backend as admission or a cleanup certificate.
    """
    require_execution_admission()  # always stops before component imports/actions
    from utils.c010_original_endpoint_driver import Ledger,SuppliedBackend
    from utils.c010_ce_capture import capture_endpoint
    require(token['protocol_sha256']==protocol_sha(plan),'C/E owner protocol mismatch')
    ledger=Ledger(plan,deadline=token['worker_deadline'],phase_seconds=plan['limits']['phase_seconds'],
                  cancelled=cancelled,resource_check=resource_check,event=event)
    def capture(e,t,l):
        source=plan['data']['development'][t.source_index]
        features,identity=endpoint_inputs.conditions(source,device=e.device)
        identity=dict(identity,seed=t.seeds[0])
        return capture_endpoint(e,t,l,features,identity,output_dir=Path(token['output_dir'])/'captures'/str(t.index),
                                deadline=token['worker_deadline'],cancelled=cancelled,attempt_nonce=token['nonce'])
    def monitored(t,values,receipt):
        readout(t,values,receipt,monitor_row(t,values,receipt) if t.kind.endswith('_monitor') else None)
    backend=SuppliedBackend(plan,executor,original_sources,endpoint_inputs,deadline=token['worker_deadline'],
                            cancelled=cancelled,snapshot=snapshot,readout=monitored,capture=capture,close_owned=close_owned)
    return backend,ledger


def main():
    require_execution_admission()


if __name__=='__main__':main()
