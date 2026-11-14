"""Only new sparse-journal accounting/dispatch cases; no models or children."""
import argparse
import copy
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_W32_owned_contract_v3 as C
from utils import c010_W32_progress_journal_v3 as J
from utils.c010_es_owned_process import bounded_json,file_binding,require


def checks(out):
    start=time.monotonic();out=Path(out).resolve();out.mkdir(exist_ok=False);p=C.load();results=[]
    from assets import run_c010_W32_owned_training_v3 as R
    def reject(name,fn):
        try:fn()
        except ValueError:results.append(dict(name=name,rejected=True));return
        raise ValueError('Unexpected acceptance '+name)
    with patch.object(R,'owned_pair',side_effect=AssertionError('No new owner allowed')):reject('v3_disabled_before_resource_or_child',lambda:R.run(p,out/'no_run',None))
    with patch.object(R,'await_release',side_effect=AssertionError('No handshake allowed')):reject('v3_disabled_stage_before_handshake',lambda:R.stage(p,out/'none','none','worker'))
    root=out/'synthetic_journal';root.mkdir();token=dict(nonce='a'*48,protocol_sha256=C.digest(p),launch_scope=None);ports=J.JournaledPorts(p,token,root,lambda:None);ports.origin='synthetic_fixture';ports.stepper=SimpleNamespace(step=32)
    before=J.BASE.C.admit
    reject('v3_initialize_still_disabled',ports.initialize);require(J.BASE.C.admit is before,'Admission binding restored after exception')
    results.append(dict(name='version_admission_binding_restored',passed=True))
    context=dict(mode='normal',ticks=0)
    def graph(self,task,tick,ad):
        count=2 if context['mode']=='partial_fields' else 8
        for _ in range(count):tick()
        if context['mode']=='partial_fields':raise ValueError('Synthetic native-like stop after2 fields')
        if task['kind']=='update':
            ad()
            if context['mode']=='partial_VJP':raise ValueError('Synthetic stop inside VJP')
            return {},dict(origin='synthetic_fixture')
        return {},None
    def apply(self,task,payload,committed):
        if context['mode']=='unknown_update':raise ValueError('Synthetic optimizer return unknown')
        self.stepper.step=task['absolute_step'];committed()
        if context['mode']=='after_return':raise ValueError('Synthetic delta write failure after return')
    def snapshot(self,absolute):
        path=root/f'fake_checkpoint_{absolute}.txt';path.write_text('synthetic fixture only',encoding='utf-8')
        return dict(schema='c010_W32_extension_snapshot_row_v1',origin='synthetic_fixture',scheme=C.W,absolute_step=absolute,relative_step=absolute-32,binding=file_binding(path))
    def tick():context['ticks']+=1
    with patch.object(J.BASE.RealPorts,'graphs',graph),patch.object(J.BASE.RealPorts,'apply',apply),patch.object(J.BASE.RealPorts,'snapshot',snapshot):
        ports.snapshot(32)
        for task in p['tasks'][:5]:
            ports.graphs(task,tick,lambda:None)
            if task['kind']=='update':ports.apply(task,{},lambda:None);ports.snapshot(task['absolute_step'])
        a=J.failure_accounting(p,root,token)
        require(a['new_fields_exact']==40 and a['new_updates_exact']==1 and a['last_published_absolute_step']==33 and not a['partial_checkpoint_admission'],'Sparse journal known prefix')
        results.append(dict(name='known40_fields_one_update_checkpoint33',passed=True))
        # Each fault uses an isolated copy of committed JSON evidence. No
        # candidate or snapshot tensor is copied, updated or resumed.
        seed_files=[(f.name,f.read_bytes()) for f in root.iterdir() if f.is_file()]
        for mode in ('partial_fields','partial_VJP','unknown_update','after_return'):
            case=out/mode;case.mkdir()
            for name,data in seed_files:(case/name).write_bytes(data)
            # Rebind dummy checkpoint bytes in the copied receipt only.
            for f in case.glob('journal_snapshot_published_*.json'):
                x=C.read(f);x['row']['binding']=file_binding(case/Path(x['row']['binding']['path']).name);f.write_text(__import__('json').dumps(x),encoding='utf-8')
            ports.root=case;ports.stepper.step=33;context['mode']=mode;task=p['tasks'][5]
            try:
                ports.graphs(task,tick,lambda:None);ports.apply(task,{},lambda:None)
            except ValueError:pass
            else:raise ValueError('Missing injected failure')
            a=J.failure_accounting(p,case,token)
            if mode=='partial_fields':require(a['new_fields_exact'] is None and a['new_fields_interval']==[40,48] and a['new_updates_exact']==1,'Unknown partial field count stays interval')
            elif mode=='partial_VJP':require(a['new_fields_exact']==48 and a['new_VJP_interval']==[1,2] and a['new_updates_exact']==1,'Completed fields but uncertain VJP')
            elif mode=='unknown_update':require(a['new_fields_exact']==48 and a['new_updates_exact'] is None and a['new_updates_interval']==[1,2],'Unknown optimizer return stays interval')
            else:require(a['new_updates_exact']==2 and a['last_published_absolute_step']==33,'Known returned update despite no checkpoint34')
            require(a['partial_checkpoint_admission'] is False and not a['automatic_retry'],'No automatic partial resume')
            results.append(dict(name=mode+'_exact_or_interval_preserved',passed=True))
    corrupt=out/'corrupt';corrupt.mkdir();(corrupt/'journal_task_started_000000.json').write_text('{}',encoding='utf-8');a=J.failure_accounting(p,corrupt,token)
    require(a['status']=='JOURNAL_INVALID_COUNTS_UNKNOWN' and a['new_fields_interval']==[0,4224] and a['new_updates_interval']==[0,512],'Corrupt journal cannot hide original error or invent counts')
    results.append(dict(name='corrupt_progress_returns_unknown_not_completion',passed=True))
    negative=out/'old_worker_negative';negative.mkdir();bounded_json(negative/'worker_result_v1.json',dict(schema='c010_W32_continuation_worker_v2',origin='prospective_learning',protocol_sha256=C.digest(p),attempt_nonce=token['nonce']))
    reject('old_worker_without_journal_version_rejected_before_reader',lambda:R.scorer(p,token,negative,lambda:None))
    proof=C.read(ROOT/'logs/c010_W32_owned_runtime_CPU_v2_20261025/CPU_check_v2.json')
    for b in proof['source_bindings']:require(file_binding(b['path'])==b,'Full v2 numeric test remains exact, no duplicate512 run')
    C.sources(p);require(not __import__('torch').cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No GPU or parent model')
    bounded_json(out/'CPU_check_v3.json',dict(schema='c010_W32_progress_CPU_check_v3',status='NEW_SPARSE_PROGRESS_AND_NATIVE_FAILURE_ACCOUNTING_PASS_NOT_GPU_ADMISSION',checks=results,check_count=len(results),CPU_seconds=time.monotonic()-start,
        protocol_binding=file_binding(C.DEFAULT),inherited_full_reader_test_binding=file_binding(ROOT/'logs/c010_W32_owned_runtime_CPU_v2_20261025/CPU_check_v2.json'),
        actual_candidate_updates=0,actual_parent_fields=0,actual_AD=0,actual_sampling=0,label_payload_reads=0,synthetic_tensor_optimizer_updates=0,child_processes=0,
        journal_cases_are_metadata_only=True,quality_runner_implemented=False,real_GPU_training_not_run=True,
        source_bindings=[file_binding(ROOT/x) for x in ('utils/c010_W32_owned_contract_v3.py','utils/c010_W32_progress_journal_v3.py','assets/run_c010_W32_owned_training_v3.py','assets/verify_c010_W32_progress_v3.py')],queued_actions=[]))
    print(dict(status='NEW_W32_PROGRESS_CPU_PASS',checks=len(results),actual_updates=0,CPU_seconds=time.monotonic()-start))


if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args();checks(a.out)
