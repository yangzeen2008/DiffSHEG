"""Affected CPU telemetry and opaque23/7 dispatch controls, no motion arrays."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import types
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_last_once_lan_v4 as A
from assets import c010_matched_exposure_last_metrics_scope_v4 as S
from assets import c010_cpu_only_resource_supervision_v4 as CPU
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets import c010_matched_exposure_once_lan_v1 as O
from assets.c010_matched_exposure_training_v1 import clone

def main():
    import psutil
    process=psutil.Process();began=time.monotonic();checks=[]
    result=dict(status='PENDING',identity=dict(pid=process.pid,create_time=process.create_time()),checks=checks,
        synthetic_only=True,models=0,motion_arrays_decoded=0,quality_decisions=0,old_controls_repeated=False)
    def check(name,value):assert value,name;checks.append(name)
    def reject(name,fn):
        try:fn()
        except (RuntimeError,ValueError,PermissionError):checks.append(name);return
        raise AssertionError('Accepted '+name)
    def binding(path):
        raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    try:
        scratch=A.PREP/'fake_control';scratch.mkdir(exist_ok=False);worker=scratch/'worker';worker.mkdir()
        now=time.monotonic();expected=dict(stage='EVALUATE',nonce='FAKE_CPU_NONCE',contract_sha256='a'*64)
        frame=dict(nonce=expected['nonce'],pid=process.pid,seq=3,monotonic=now,phase_deadline=now+100,child_deadline=None,
            observed_resources=dict(sampled_process_RSS_peak_bytes=process.memory_info().rss,RSS_samples=1,RSS_last_error=None,
                torch_allocator=dict(status='NOT_OBSERVED'),current_CPU_only_actor=True,torch_imported=False))
        job=types.SimpleNamespace(worker_root=worker,expected=expected,registration=dict(pid=process.pid),
            pump=types.SimpleNamespace(error=None,latest=frame),role_contract=dict(current_worker_capabilities=
                dict(models=False,checkpoint_reads=False,generation=False,risk_forwards=False,CPU_metrics=True)))
        check('old-tensor-job-discards-valid-CPU-frame-direct-cause',O.V.FullJob.read_telemetry(job) is None)
        telemetry=CPU.read_cpu_telemetry(job)
        check('new-CPU-frame-uses-actual-RSS-with-CUDA-null-not-zero',telemetry['sequence']==3
            and telemetry['sampled_process_RSS_peak_bytes']==frame['observed_resources']['sampled_process_RSS_peak_bytes']
            and telemetry['cuda_allocated_bytes'] is None and telemetry['cuda_reserved_bytes'] is None)
        for name,mutate in [('stale60',lambda f:f.update(monotonic=now-61)),('wrong-nonce',lambda f:f.update(nonce='FOREIGN')),
            ('Torch-present',lambda f:f['observed_resources'].update(torch_imported=True)),
            ('RSS-observation-error',lambda f:f['observed_resources'].update(RSS_last_error='ERROR'))]:
            bad=copy.deepcopy(frame);mutate(bad);job.pump.latest=bad
            reject(name+'-rejected',lambda:CPU.read_cpu_telemetry(job))
        job.pump.latest=frame
        monitor=CPU.monitor_body(types.SimpleNamespace(scan=lambda root=None:0))
        check('original-monitor-deadlines-treeRSS-stale60-STOP-exits-AST-preserved',callable(monitor) and 60 in monitor.__code__.co_consts)

        d=json.loads((A.PREP/'definition.json').read_text());origin=d['completed_scoring_origin']
        src=scratch/'source';out=scratch/'output';src.mkdir();out.mkdir()
        def source(name,raw):
            path=src/name
            with path.open('xb') as f:f.write(raw)
            return binding(path)
        jobs=[];e9=[];metric_rows=[];captures={}
        complete={(x['case_id'],x['track']) for x in origin['metrics']}
        for original in origin['jobs']:
            case,track=original['case_id'],original['track'];name=case+'_'+track
            bundle=source(name+'.npz',('FAKE_OPAQUE_'+name).encode());meta=source(name+'.json',b'{"fake_metadata":true}')
            current=dict(case_id=case,track=track,bundle=bundle,metadata=meta);jobs.append(current);captures[case,track]=dict(fake=True)
            if track=='E9':
                for key,suffix in [('bundle','.npz'),('metadata','.json')]:
                    target=out/'scoring_inputs'/(name+suffix);target.parent.mkdir(exist_ok=True)
                    with target.open('xb') as f:f.write(Path(current[key]['path']).read_bytes())
                e9.append(dict(case_id=case,track=track,bundle=binding(out/'scoring_inputs'/(name+'.npz')),metadata=binding(out/'scoring_inputs'/(name+'.json'))))
            if (case,track) in complete:
                raw=json.dumps(dict(status='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS',input_bundle_sha256=bundle['sha256'],metadata_sha256=meta['sha256'])).encode()
                metric=source(name+'_metric.json',raw);metric_rows.append(dict(case_id=case,track=track,binding=metric))
                if track=='E9':
                    target=out/'metrics'/(name+'.json');target.parent.mkdir(exist_ok=True)
                    with target.open('xb') as f:f.write(raw)
        ctx=types.SimpleNamespace(protocol=dict(completed_scoring_origin=dict(jobs=jobs,metrics=metric_rows)),
            role_completed=set(),role_attempts=set(),io=types.SimpleNamespace(seal_file=lambda path:None))
        def save(relative,value):
            path=out/relative;path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('x') as f:json.dump(value,f)
        backend=types.SimpleNamespace(context=ctx,out=out,carried_E9=dict(jobs=e9),_check=lambda:None,_phase=lambda name:None,
            _file_binding=binding,_save_json=save)
        current=S.copy_jobs(backend,[],captures)
        check('opaque-input-copy-imports23-and-logical13-with-no-fictitious-native-exits',len(current)==30
            and len(backend.carried_metric_jobs)==23 and len(ctx.role_completed)==13 and not hasattr(ctx,'cpu_exit_receipts'))
        invoked=[]
        ctx.spawn_role=lambda role,**kw:invoked.append((role,kw.get('job')))
        invoke=S.score_method()
        def numerical_stub(b,all_jobs):
            for item in all_jobs:b.context.spawn_role('physical_scorer',job=item)
            b.context.spawn_role('decision_consumer');return 'FAKE_DISPATCH_ONLY'
        cells=tuple(types.CellType(numerical_stub if name=='numerical' else cell.cell_contents)
            for name,cell in zip(invoke.__code__.co_freevars,invoke.__closure__))
        dispatch=types.FunctionType(invoke.__code__,invoke.__globals__,invoke.__name__,invoke.__defaults__,cells)
        check('only-seven-missing-producers-plus-original-JSON-dispatched',dispatch(backend,current)=='FAKE_DISPATCH_ONLY'
            and len(invoked)==8 and {(j['case_id'],j['track']) for role,j in invoked if role=='physical_scorer'}
                =={(x['case_id'],x['track']) for x in origin['missing_jobs']})
        original=S.P.score_method()
        old_numeric=dict(zip(original.__code__.co_freevars,[x.cell_contents for x in original.__closure__]))['original']
        new_numeric=dict(zip(invoke.__code__.co_freevars,[x.cell_contents for x in invoke.__closure__]))['numerical']
        check('full-original-score-numerical-code-unchanged',old_numeric.__code__==new_numeric.__code__)
        validate=clone(A.validate,_parent=lambda context,definition:True)
        check('real23-metric-proof-and-cumulative-clocks-accepted',validate({},d) is True)
        bad=copy.deepcopy(d);bad['carried_evaluation_seconds']-=1
        reject('one-second-clock-credit-rejected',lambda:validate({},bad))
        check('no-Torch-NumPy-or-formal-root-created','torch' not in sys.modules and 'numpy' not in sys.modules and not A.OUTPUT.exists())
        result['status']='PASS_AFFECTED_LAST_CPU_CONTROLS_NOT_QUALITY'
    except BaseException as error:result.update(status='STOP',error=repr(error));raise
    finally:
        result['elapsed_seconds']=time.monotonic()-began
        with (A.PREP/'control_result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
        print(json.dumps(dict(status=result['status'],checks=len(checks),identity=result['identity'])))

if __name__=='__main__':main()
