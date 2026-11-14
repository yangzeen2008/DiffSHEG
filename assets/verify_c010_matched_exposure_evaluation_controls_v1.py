"""Affected opaque-carry/schema/child-count/quota controls, fake files only."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_training_v1 as T
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets import c010_matched_exposure_once_lan_v1 as O
from assets import c010_matched_exposure_cpu_entry_lan_v1 as CPU
from utils import c010_auxiliary_bundle_prepare_v1 as C


def main():
    import psutil
    began=time.monotonic();out=ROOT/'logs/c010_matched_exposure_evaluation_controls_CPU_20261108_v1';out.mkdir(exist_ok=False)
    me=psutil.Process();report=dict(status='PENDING',synthetic_only=True,real_payload_reads=0,new_model_calls=0,
        actual_quality_decisions=0,identity=dict(pid=me.pid,create_time=me.create_time()),checks=[])
    def check(name,value):
        assert value,name
        report['checks'].append(name)
    def reject(name,action):
        try:action()
        except (RuntimeError,ValueError,PermissionError):report['checks'].append(name);return
        raise AssertionError('Accepted '+name)
    def fake_file(name,raw):
        p=out/'fake_inputs'/name;p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as f:f.write(raw)
        return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    try:
        captures=[];jobs=[];metrics=[]
        for case in C.cases():
            name=case['id']+'_E9'
            capture=fake_file(name+'.npz',b'FAKE-OPAQUE-PREDICTION-NOT-ARRAY')
            bundle=fake_file(name+'_bundle.npz',b'FAKE-TARGET-BUNDLE-NOT-ARRAY')
            meta=fake_file(name+'_meta.json',b'{"fake_metadata":true}')
            metric=fake_file(name+'_metric.json',json.dumps(dict(status='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS',input_bundle_sha256=bundle['sha256'],metadata_sha256=meta['sha256'])).encode())
            captures.append(dict(case_id=case['id'],track='E9',frames=60,label_payload_reads=0,mode='cold_self_history',status='GENERATION_COMPLETE',file=capture))
            jobs.append(dict(case_id=case['id'],track='E9',bundle=bundle,metadata=meta))
            metrics.append(dict(case_id=case['id'],track='E9',binding=metric))
        baseline=dict(captures=captures,jobs=jobs,metrics=metrics,risk_parts=[],carried_generation_root_calls=8000,
            carried_risk_root_calls=256,carried_risk_rows=3712,new_risk_forwards=0)
        material=dict(status='COMPLETE_MATCHED_EXPOSURE_BANK_AND_BASELINE_IDENTITIES',baseline=baseline)
        target=out/'fake_carry';target.mkdir()
        io=SimpleNamespace(generation_unlocked=False,seal_file=lambda p:None)
        def save(relative,value):
            p=target/relative;p.parent.mkdir(exist_ok=True,parents=True)
            with p.open('x',encoding='utf-8') as f:json.dump(value,f)
        backend=SimpleNamespace(out=target,model_calls=0,generation_model_calls=0,training_model_calls=0,
            context=SimpleNamespace(io=io),_check=lambda:None,_save_json=save)
        N.install_current_E9(backend,material)
        check('generation-phase-only-ten-opaque-predictions-no-target-bundles',len(backend.carried_E9['receipts'])==10
            and not (target/'scoring_inputs').exists() and not (target/'metrics').exists())
        reject('carried-targets-before-new-all30-rejected',lambda:N.install_current_E9_score_inputs(backend))
        reject('duplicate-baseline-install-rejected',lambda:N.install_current_E9(backend,material))
        io.generation_unlocked=True;N.install_current_E9_score_inputs(backend)
        check('all30-gated-ten-E9-bundle-metric-bytes-exact',len(backend.carried_E9['jobs'])==len(backend.carried_E9['metrics'])==10
            and all(Path(r['path']).read_bytes()==Path(m['binding']['path']).read_bytes()
                    for r,m in zip(backend.carried_E9['metrics'],metrics)))
        reject('second-scoring-copy-rejected',lambda:N.install_current_E9_score_inputs(backend))
        check('carry-counts-distinct-from-new-neural-work',backend.model_calls==backend.generation_model_calls==8000 and backend.training_model_calls==0)
        check('original-generation-bundle-risk-checkpoint-AST-seams-compile',all((N.generation_method(),N.scoring_bundle_method(),N.risk_type(),T.checkpoint_method(),CPU.body())))

        previous=json.loads((ROOT/'logs/c010_completed_generation_scoring_CPU_20261108_v1/definition.json').read_text('utf-8'))['evaluation_definition']
        family=ROOT/'logs/c010_matched_exposure_fake_contract_NEVER_CREATED'
        parent=previous['backend_spec_template']['parent'];endpoints=dict(E9=parent)
        for slot,scientific in T.SLOTS.items():
            endpoints[slot]=dict(path=str(family/('TRAIN_'+slot)/'evidence/learning'/slot/'update0030.tar'),bytes=17,sha256='a'*64,
                source_arm=slot,scientific_arm=scientific,estimator='independent_double_noise_I',family=str(family),epoch=10,total_it=3070,
                additional_updates=30,fixed_update_endpoint=30,model_sha256='b'*64)
        small=dict(path=str(family/'fake_metadata.json'),bytes=17,sha256='c'*64)
        protocol=E.protocol_from_definition(previous,family=str(family),family_root=family,endpoints=endpoints,
            saved_endpoints_binding=small,training_closure_binding=small,owner_started=0.,worker_active_started=10.,nonce='FAKE_ONLY',material=material)
        permit=dict(schema='c010_matched_exposure_evaluation_permit_v1',protocol_sha256=E.E.digest(protocol),single_attempt=True,family=str(family))
        E.closed_gate(protocol,permit);manifest=E.manifest(protocol,123)
        check('independent7200-evaluation4200-short-endpoint-contract',protocol['limits']==T.SHORT_LIMITS
            and protocol['worker_active_deadline']==4210 and protocol['historical_training_counts']==dict(training_model_calls=240,optimizer_updates=60))
        all_gated=set(manifest['generation_gated_files'])
        check('all-carried-target-and-metric-inputs-gated',all(x['bundle']['path'] in all_gated and x['metadata']['path'] in all_gated for x in jobs)
            and all(x['binding']['path'] in all_gated for x in metrics))
        changed=copy.deepcopy(protocol);changed['current_endpoints']['I']['additional_updates']=755
        reject('old755-endpoint-rejected',lambda:E.manifest(changed,123))
        changed=copy.deepcopy(protocol);changed['worker_active_deadline']+=1
        changed_permit=dict(permit,protocol_sha256=E.E.digest(changed))
        reject('evaluation-deadline-renewal-rejected',lambda:E.closed_gate(changed,changed_permit))

        # Only the new child-count seam is exercised; no OS process is spawned.
        children=[]
        def transport(parent,role,*,job=None):children.append((role,job));return None
        spawn=T.clone(E.EvaluationContext.spawn_role,C=E._new_facade,transport=transport)
        ctx=SimpleNamespace(check=lambda **k:None,role='worker',phase='CPU_SCORE_ONLY',role_failed=False,
            io=SimpleNamespace(generation_unlocked=True),root=family/'evaluation',role_attempts=set(),role_completed=set(),
            child_deadline=None,grant=dict(entry_source=O.V.binding(O.CPU_ENTRY)))
        reject('consumer-before-new20-score-completions-rejected',lambda:spawn(ctx,'decision_consumer'))
        for case in C.cases():
            for track in N.NEW_TRACKS:
                name=case['id']+'_'+track
                job=dict(case_id=case['id'],track=track,bundle=dict(small,path=str(ctx.root/'scoring_inputs'/(name+'.npz'))),
                         metadata=dict(small,path=str(ctx.root/'scoring_inputs'/(name+'.json'))))
                spawn(ctx,'physical_scorer',job=job)
        spawn(ctx,'decision_consumer')
        check('exact-new20-plus-one-CPU-dispatch-not-fabricated31',len(children)==len(ctx.role_completed)==21)
        reject('CPU-role-retry-rejected',lambda:spawn(ctx,'decision_consumer'))
        quota=object.__new__(O.SharedQuota);quota.root=family;quota.stopped=False;quota.maximum=quota.samples=0;quota.last=None
        quota.quotas=[SimpleNamespace(scan=lambda:20<<30),SimpleNamespace(scan=lambda:11<<30)]
        check('old-and-new-family-shared31GiB-accepted',quota.scan()==31<<30)
        quota.quotas.append(SimpleNamespace(scan=lambda:2<<30))
        reject('old-plus-new33GiB-rejected',quota.scan)
        check('aggregate-quota-stop-terminal',quota.stopped)
        reject('quota-after-STOP-cannot-reset',quota.scan)
        check('no-neural-array-library-import','torch' not in sys.modules and 'numpy' not in sys.modules)
        report.update(status='PASS_AFFECTED_OPAQUE_CARRY_SCOPE_COUNTER_QUOTA_NOT_QUALITY',research_admitted=False,
            real_neural_worker_started=False,real_evaluation_executed=False,full_runtime_lifecycle_pass=False)
    except BaseException as exc:
        report.update(status='STOP_CONTROL_ONLY',error=repr(exc));raise
    finally:
        report['elapsed_seconds']=time.monotonic()-began
        with (out/'control_result.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
        print(json.dumps(dict(status=report['status'],checks=len(report['checks']),identity=report['identity'])),flush=True)


if __name__=='__main__':main()
