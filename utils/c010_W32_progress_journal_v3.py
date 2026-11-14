"""Durable sparse task/VJP/update/checkpoint evidence, no per-field I/O."""
from pathlib import Path
from unittest.mock import patch
from utils import c010_W32_owned_contract_v3 as C
from utils import c010_W32_continuation_ports_v2 as BASE
from utils.c010_es_owned_process import bounded_json,file_binding,require


class JournaledPorts(BASE.RealPorts):
    def record(self,kind,index,**data):
        bounded_json(self.root/f'journal_{kind}_{index:06d}.json',dict(schema='c010_W32_progress_v3',kind=kind,index=index,origin=self.origin,
            protocol_sha256=C.digest(self.p),attempt_nonce=self.token['nonce'],**data))

    def initialize(self):
        # The frozen v2 numerical/restore body is reused in this one worker.
        # Only admission changes to the exact v3 protocol, restored in finally.
        with patch.object(BASE.C,'admit',C.admit):return super().initialize()

    def graphs(self,task,tick,before_vjp):
        self.record('task_started',task['index'],task=task)
        def before():
            self.record('fields_done',task['index'],task=task,fields=8)
            before_vjp();self.record('vjp_started',task['relative_step'],absolute_step=task['absolute_step'])
        result=super().graphs(task,tick,before)
        if task['kind']=='monitor':self.record('fields_done',task['index'],task=task,fields=8)
        else:self.record('vjp_done',task['relative_step'],absolute_step=task['absolute_step'])
        return result

    def apply(self,task,payload,committed):
        self.record('update_started',task['relative_step'],absolute_step=task['absolute_step'])
        def returned():
            committed()
            self.record('update_returned',task['relative_step'],absolute_step=self.stepper.step)
        return super().apply(task,payload,returned)

    def snapshot(self,absolute):
        row=super().snapshot(absolute);self.record('snapshot_published',absolute-32,row=row);return row

    def close(self,state):
        state.update(progress_journal_version=3,actual_optimizer_absolute_step=None if self.stepper is None else self.stepper.step)
        return super().close(state)


def failure_accounting(p,root,token):
    """Diagnostic only, never a partial checkpoint/quality admission."""
    root=Path(root)
    def collect(kind):
        values=[]
        for path in sorted(root.glob('journal_'+kind+'_*.json')):
            x=C.read(path);require(x['schema']=='c010_W32_progress_v3' and x['kind']==kind and x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'],'Exact journal origin')
            require(path.name==f'journal_{kind}_{x["index"]:06d}.json','Journal filename identity');values.append(x)
        return values
    try:
        started=collect('task_started');done=collect('fields_done');vs=collect('vjp_started');vd=collect('vjp_done');us=collect('update_started');ur=collect('update_returned');snaps=collect('snapshot_published')
        require([x['index'] for x in started]==list(range(len(started))) and len(started)<=528,'Contiguous task starts')
        require([x['index'] for x in done]==list(range(len(done))) and len(done)<=len(started)<=len(done)+1,'Contiguous finished fieldsets')
        for x in started:require(x['task']==p['tasks'][x['index']],'Exact fixed task')
        for x in done:require(x['fields']==8 and x['task']==p['tasks'][x['index']],'Exact complete8 fields')
        for rows in (vs,vd,us,ur):
            require([x['index'] for x in rows]==list(range(1,len(rows)+1)) and len(rows)<=512 and all(x['absolute_step']==32+x['index'] for x in rows),'Contiguous new update/VJP identities')
        require(len(ur)<=len(us)<=len(ur)+1 and len(us)<=len(vd)<=len(vs)<=len(vd)+1,'One uncertain active VJP/update at most')
        require([x['index'] for x in snaps]==list(range(len(snaps))) and len(snaps)<=513 and len(snaps)<=len(ur)+1,'Checkpoint cannot precede its returned update')
        for x in snaps:
            row=x['row'];C.CORE.snapshot_identity(row,32+x['index'],x['origin']);require(file_binding(row['binding']['path'])==row['binding'],'Published checkpoint bytes complete')
        fields=[8*len(done),8*len(done)+(8 if len(started)>len(done) else 0)];updates=[len(ur),len(us)];vjps=[len(vd),len(vs)]
        worker=root/'worker_result_v1.json';worker_binding=None
        if worker.exists():
            w=C.read(worker);require(w['protocol_sha256']==C.digest(p) and w['attempt_nonce']==token['nonce'],'Exact durable Python terminal result')
            require(type(w['fields']) is int and 0<=w['fields']<=4224,'Bounded durable field count');fields=[w['fields']]*2
            absolute=w.get('actual_optimizer_absolute_step');known=w['updates'] if absolute is None else absolute-32
            require(type(known) is int and 0<=known<=512,'Bounded durable optimizer step');updates=[known,known+(1 if w.get('optimizer_step_outcome_unknown',False) else 0)];worker_binding=file_binding(worker)
        return dict(schema='c010_W32_failure_accounting_v3',status='PARTIAL_ACCOUNTING_ONLY_NO_RESUME_OR_QUALITY',new_fields_exact=fields[0] if fields[0]==fields[1] else None,new_fields_interval=fields,
            new_updates_exact=updates[0] if updates[0]==updates[1] else None,new_updates_interval=updates,new_VJP_interval=vjps,
            last_published_absolute_step=31+len(snaps) if snaps else None,worker_binding=worker_binding,partial_checkpoint_admission=False,automatic_retry=False,queued_actions=[])
    except BaseException as exc:
        return dict(schema='c010_W32_failure_accounting_v3',status='JOURNAL_INVALID_COUNTS_UNKNOWN',diagnostic_error=dict(type=type(exc).__name__,message=str(exc)),new_fields_exact=None,new_fields_interval=[0,4224],new_updates_exact=None,new_updates_interval=[0,512],partial_checkpoint_admission=False,automatic_retry=False,queued_actions=[])
