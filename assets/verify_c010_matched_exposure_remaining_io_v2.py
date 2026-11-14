"""Resume only unrun real-IO checks from the retained fake-copy fixture."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets.c010_matched_exposure_carried_metric_io_v1 import CarriedMetricIO
from assets.c010_matched_exposure_remaining_scope_v1 import evaluation_port
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets import c010_saved_endpoint_evaluation_runtime_v1 as R
from utils import c010_auxiliary_bundle_prepare_v1 as C

PREP=ROOT/'logs/c010_matched_exposure_remaining_evaluation_CPU_20261108_v1'


def actor():
    import psutil
    me=psutil.Process();identity=dict(pid=me.pid,create_time=me.create_time())
    print(json.dumps(dict(kind='ACTOR_IDENTITY',identity=identity)),flush=True)
    family=PREP/'fixture_family';out=family/'evaluation';source=PREP/'fake_inputs'
    packet=json.loads((source/'generation_complete.json').read_text('utf-8'))
    receipts=[];bindings=[];metrics=[]
    def binding(path):
        raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    for row in packet['receipts']:
        name=row['case_id']+'_'+row['track'];current=json.loads((out/'captures'/(name+'.json')).read_text('utf-8'))
        assert current['file']==binding(out/'captures'/(name+'.npz'))
        assert current['file']['sha256']==row['file']['sha256']
        receipts.append(current);bindings.append(dict(row['file'],readers=['worker']))
    assert len(receipts)==30
    for case in C.cases():
        b=binding(source/'metrics'/(case['id']+'_E9.json'));metrics.append(dict(case_id=case['id'],track='E9',binding=b))
        bindings.append(dict(b,readers=['worker']))
    old=json.loads((ROOT/'logs/c010_matched_exposure_execution_CPU_20261108_v1/definition.json').read_text('utf-8'))
    manifest=copy.deepcopy(old['evaluation_definition']['io_manifest_template'])
    manifest.update(execution_enabled=True,output_root=str(out),family_root=str(family),family='FAKE_CURRENT_FAMILY',writer_pid=me.pid,
        protocol_sha256='d'*64,current_endpoints={t:dict(sha256=str(i+1)*64) for i,t in enumerate(('E9','I','AT'))},
        read_only_files=bindings,read_only_trees=[],generation_gated_files=[m['binding']['path'] for m in metrics],
        carried_current_E9_metric_bindings={'metrics/'+m['case_id']+'_E9.json':m['binding'] for m in metrics})
    io=CarriedMetricIO(out,manifest,role='worker');nonce='FAKE_RESUME_CONTROL_ONLY';os.environ['C010_TRAINING_NONCE']=nonce
    io.install(R.attest(identity,identity,'worker',nonce,manifest['protocol_sha256'],'attach',existing_inventory_verified_by_owner=True))
    checks=['retained30-fake-byte-copies-SHA-match-without-recopy']
    def reject(name,fn):
        try:fn()
        except (RuntimeError,PermissionError,FileExistsError):checks.append(name);return
        raise AssertionError('Accepted '+name)
    first='metrics/'+metrics[0]['case_id']+'_E9.json'
    reject('actual-IO-still-blocks-E9-output-before-all30',lambda:io.open_bounded(out/first,'xb'))
    context=SimpleNamespace(root=out,io=io,authorize=lambda:None)
    services=object.__new__(E.EvaluationServices);services.context=context
    # Exercise the real existing service root-save branch, not the bad fake callback.
    services.evaluation_json('reused_generation_origin.json',dict(fake=True,not_replayed=True,source_array_reads=0))
    services.evaluation_json('generation_complete.json',dict(receipts=receipts,model_calls=24000,generation_model_calls=24000,
        training_model_calls=0,label_payload_reads=0,synthetic_only=True))
    checks.append('actual-production-root-JSON-save-no-redundant-mkdir')
    io.unlock_generation_inputs(receipts);assert io.generation_unlocked
    checks.append('actual-current-file-hash-all30-unlock')
    backend=SimpleNamespace(out=out,context=context,_check=lambda:io.inventory())
    b=metrics[0]['binding'];copied=N._copy_binding(backend,b,first)
    assert copied['sha256']==b['sha256'];checks.append('actual-failing-E9-copy-now-byte-exact-under-installed-policy')
    reject('published-E9-overwrite-retry-denied',lambda:N._copy_binding(backend,b,first))
    reject('new-candidate-metric-still-only-physical-producer',lambda:io.open_bounded(out/'metrics'/(C.cases()[0]['id']+'_A_nine.json'),'xb'))
    reject('unknown-E9-output-denied',lambda:io.open_bounded(out/'metrics/unknown_E9.json','xb'))
    reject('checkpoint-write-still-denied',lambda:io.open_bounded(out/'A_nine/model/e014.tar','xb'))
    second='metrics/'+metrics[1]['case_id']+'_E9.json'
    def wrong():
        with io.open_bounded(out/second,'xb') as f:f.write(b'WRONG_CERTIFIED_BYTES')
    reject('tampered-E9-bytes-not-sealed',wrong)
    assert evaluation_port() and 'torch' not in sys.modules and 'numpy' not in sys.modules
    checks.append('remaining-producer-only-AST-seam-compiles-no-neural-import')
    print(json.dumps(dict(status='PASS_RESUMED_REMAINING_REAL_IO_CONTROLS_NOT_QUALITY',identity=identity,checks=checks,
        fake_copy_loop_repeated=False,real_model_or_array_reads=0,model_calls=0,quality_decisions=0,
        real_policy_installed=True,fake_self_owned_attestation=True,original_fixture_STOP_preserved=True)),flush=True)


def main():
    import psutil
    began=time.monotonic()
    with (PREP/'io_control_STOP_v1.json').open('x',encoding='utf-8') as f:json.dump(dict(native_exit=1,
        cause='Fake save callback called mkdir on existing policy root; actual production service already avoids this call',
        first_actor_identity='NOT_RETAINED_NATIVE_EXIT1',first_launcher_identity='NOT_RETAINED_NATIVE_EXIT1',
        copied30_by_control_flow_before_failure=True,whole_control_pass=False,neural_actor_started=False),f,indent=2)
    with (PREP/'io_control_claim_v2.json').open('x',encoding='utf-8') as f:json.dump(dict(resume_only_unrun_controls=True,automatic_retry=False),f)
    child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--actor'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    launcher=dict(pid=child.pid,create_time=psutil.Process(child.pid).create_time())
    with (PREP/'io_actor_launcher_v2.json').open('x',encoding='utf-8') as f:json.dump(launcher,f)
    stdout,stderr=child.communicate(timeout=30)
    (PREP/'io_actor_v2.stdout.bin').write_bytes(stdout);(PREP/'io_actor_v2.stderr.bin').write_bytes(stderr)
    assert child.returncode==0,stderr.decode('utf-8','replace')
    lines=[json.loads(x) for x in stdout.splitlines()];result=lines[-1]
    assert result['identity']==lines[0]['identity'] and result['status']=='PASS_RESUMED_REMAINING_REAL_IO_CONTROLS_NOT_QUALITY'
    exits=[]
    for identity in [launcher,result['identity']]:
        try:p=psutil.Process(identity['pid']);exited=abs(p.create_time()-identity['create_time'])>.0001
        except psutil.NoSuchProcess:exited=True
        exits.append(dict(identity=identity,original_exited=exited))
    assert all(x['original_exited'] for x in exits)
    result.update(native_exit=0,exit_readbacks=exits,elapsed_seconds=time.monotonic()-began)
    with (PREP/'io_control_result_v2.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(status=result['status'],checks=len(result['checks']),native_exit=0,elapsed_seconds=result['elapsed_seconds'])),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--actor']:actor()
    else:main()
