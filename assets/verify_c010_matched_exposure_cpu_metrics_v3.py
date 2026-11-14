"""Affected CPU-only manifest/risk-carry/score-body controls; fake scalars."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import types
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_metrics_only_scope_v3 as S
from assets import c010_matched_exposure_metrics_only_once_lan_v3 as A
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets.c010_matched_exposure_training_v1 import clone
from assets.c010_saved_endpoint_evaluation_backend_v1 import evaluation_score_method
from utils import c010_auxiliary_bundle_prepare_v1 as C

def main():
    import psutil
    p=psutil.Process();began=time.monotonic()
    report=dict(status='PENDING',identity=dict(pid=p.pid,create_time=p.create_time()),checks=[],
        fake_scalars_only=True,models=0,array_reads=0,new_quality_measurements=0,old_controls_repeated=False)
    def check(name,value):assert value,name;report['checks'].append(name)
    def reject(name,fn):
        try:fn()
        except (RuntimeError,ValueError,PermissionError):report['checks'].append(name);return
        raise AssertionError('Accepted '+name)
    try:
        d=json.loads((A.PREP/'definition.json').read_text());material=json.loads((ROOT/'logs/c010_matched_exposure_materials_CPU_20261108_v2/material_index.json').read_text())
        small=dict(path=str(A.OUTPUT/'endpoints_update0030.json'),bytes=17,sha256='a'*64);issued=10000.
        proto=E.protocol_from_definition(d['evaluation_definition'],family=str(A.OUTPUT),family_root=A.OUTPUT,endpoints=d['endpoints'],
            saved_endpoints_binding=small,training_closure_binding=d['origin']['closure'],owner_started=issued-d['carried_research_seconds'],
            worker_active_started=issued-d['carried_evaluation_seconds'],nonce='FAKE_CPU_ONLY_NO_GRANT',material=material)
        proto.update(completed_training_origin=d['origin'],completed_generation_origin=d['completed_generation_origin'],
            completed_risk_origin=d['completed_risk_origin'],continuation_issued=issued,continuation_phase_caps=d['continuation_phase_caps'])
        manifest=S.manifest(proto,123)
        check('worker-cannot-read-any-checkpoint-and-all45-risk-inputs-gated',
            not any(Path(x['path']).suffix.lower() in ('.tar','.pt','.pth','.ckpt','.rng') for x in manifest['read_only_files'])
            and all(x['path'] in manifest['generation_gated_files'] for x in [d['completed_risk_origin']['STOP']]+d['completed_risk_origin']['parts']))
        bad=copy.deepcopy(proto);bad['completed_risk_origin']['parts'][0]['path']=str(ROOT/'foreign.json')
        reject('foreign-risk-file-rejected',lambda:S.manifest(bad,123))
        check('new-worker-zero-neural-and-phase-budgets-decrease',d['new_worker_counts']==dict(generation_root_calls=0,risk_root_calls=0,physical_scorers=20,JSON_consumers=1,updates=0)
            and 0<d['completed_risk_origin']['remaining_phase_seconds']<600 and min(d['continuation_phase_caps'].values())>0)
        fixture=A.PREP/'fake_scalar_control';fixture.mkdir(exist_ok=False)
        def packet(name,value):
            raw=json.dumps(value).encode();path=fixture/name
            with path.open('xb') as f:f.write(raw)
            return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        def bound(binding):
            path=Path(binding['path']);raw=path.read_bytes()
            if len(raw)!=binding['bytes'] or hashlib.sha256(raw).hexdigest()!=binding['sha256']:raise ValueError('Bound scalar bytes changed')
            return path
        rows=[dict(track=track,fake_scalar=i) for track in ('E9','A_nine','B_four') for i in range(3712)]
        parts=[packet('part%02d.json'%i,rows[j:j+256]) for i,j in enumerate(range(0,11136,256))]
        states=[dict(track=track,before_sha256='a'*64,after_sha256='a'*64,root_calls=256) for track in ('E9','A_nine','B_four')]
        stop=packet('STOP.json',dict(risk_root_calls=768,whole_root_calls=24512,rows=11136,unpersisted_rows=0,partial_flush_error=None,partial_parts=parts,completed_model_states=states))
        origin=dict(STOP=stop,parts=parts,model_states=states,row_canonical_sha256=C.digest(rows))
        definition=packet('risk_definition.json',dict(grid=dict(fake_original_grid=True)))
        completed=[]
        class FakeWriter:
            def __init__(self,backend):self.rows=[]
            def append(self,row):self.rows.append(row)
        class FakeComplete:
            def complete(self,grid,receipt):
                completed.append(dict(grid=grid,receipt=receipt,rows=self.rows))
                return dict(root_calls=768,rows=11136)
        fake_run=types.SimpleNamespace(__globals__=dict(RiskWriter=FakeComplete))
        call=clone(S.reuse_risk,R=types.SimpleNamespace(RiskWriter=FakeWriter),B=types.SimpleNamespace(read_bound=bound),
            N=types.SimpleNamespace(risk_type=lambda:types.SimpleNamespace(run=fake_run)))
        backend=types.SimpleNamespace(context=types.SimpleNamespace(protocol=dict(completed_risk_origin=origin)),
            _phase=lambda name:None,spec=dict(fixed_risk_definition=definition),model_calls=24000)
        result=call(backend)
        check('all11136-scalar-values-carried-with-no-neural-callback',completed[0]['rows']==rows and result['current_worker_new_risk_calls']==0)
        check('derived24768-and-raw24512-both-retained-with-UNKNOWN',backend.model_calls==24768
            and completed[0]['receipt']['raw_source_whole_root_calls']==24512
            and completed[0]['receipt']['explicit_carried_E9_risk_calls']==256 and completed[0]['receipt']['phase_RNG_restored'] is None)
        Path(parts[0]['path']).write_bytes(b'TAMPER')
        reject('changed-risk-byte-input-rejected',lambda:call(backend))
        original=evaluation_score_method();invoke=S.score_method()
        revised=dict(zip(invoke.__code__.co_freevars,[x.cell_contents for x in invoke.__closure__]))['original']
        def normalized(code):
            values=tuple(normalized(x) if isinstance(x,types.CodeType) else
                ('FIXED_RISK_NEW_ENDPOINTS_COMPLETE' if x=='REUSED_COMPLETE_RISK_ROWS' else x) for x in code.co_consts)
            return code.co_code,code.co_names,values
        check('original-score-math-transport-counts-identical-only-risk-status-admission',normalized(original.__code__)==normalized(revised.__code__)
            and all(revised.__globals__[key] is value for key,value in original.__globals__.items()))
        current_validate=clone(A.validate,_validate=lambda context,definition:True)
        check('complete-current-risk-provenance-and-cumulative-clocks-accepted',current_validate({},d) is True)
        changed=copy.deepcopy(d);changed['carried_evaluation_seconds']-=1
        reject('one-second-evaluation-credit-rejected',lambda:current_validate({},changed))
        check('no-Torch-NumPy-or-new-research-root','torch' not in sys.modules and 'numpy' not in sys.modules and not A.OUTPUT.exists())
        report['status']='PASS_AFFECTED_CPU_ONLY_CONTROLS_NOT_QUALITY'
    except BaseException as error:report.update(status='STOP',error=repr(error));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-began
        with (A.PREP/'CPU_control_result.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
        print(json.dumps(dict(status=report['status'],checks=len(report['checks']),identity=report['identity'])))

if __name__=='__main__':main()
