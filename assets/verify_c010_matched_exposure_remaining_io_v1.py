"""Affected real RuntimeIO actor using fake bytes; no Torch/NumPy/models."""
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
from assets.c010_matched_exposure_remaining_scope_v1 import reuse_current_all30,evaluation_port
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets import c010_saved_endpoint_evaluation_runtime_v1 as R
from utils import c010_auxiliary_bundle_prepare_v1 as C

PREP=ROOT/'logs/c010_matched_exposure_remaining_evaluation_CPU_20261108_v1'


def actor():
    import psutil
    me=psutil.Process();identity=dict(pid=me.pid,create_time=me.create_time())
    family=PREP/'fixture_family';out=family/'evaluation';out.mkdir(parents=True,exist_ok=False)
    source=PREP/'fake_inputs';source.mkdir(exist_ok=False)
    bindings=[];receipts=[];captures=[];metrics=[];metric_raw={}
    def put(path,raw):
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb') as f:f.write(raw)
        b=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());bindings.append(dict(b,readers=['worker']));return b
    for case in C.cases():
        for track in C.TRACKS:
            b=put(source/'captures'/(case['id']+'_'+track+'.npz'),('FAKE-NOT-ARRAY:'+case['id']+track).encode())
            receipts.append(dict(case_id=case['id'],track=track,status='GENERATION_COMPLETE',frames=60,split='val',cache_id=C.VAL_CACHE_ID,
                mode='cold_self_history',label_payload_reads=0,conditions_sha256=hashlib.sha256(case['source_key'].encode()).hexdigest(),
                noise_sha256=hashlib.sha256(str(case['seed']).encode()).hexdigest(),committed_sha256=b['sha256'],file=b))
            captures.append(b)
        relative='metrics/'+case['id']+'_E9.json';raw=json.dumps(dict(fake=True,case=case['id'])).encode()
        b=put(source/relative,raw);metrics.append(dict(case_id=case['id'],track='E9',binding=b));metric_raw[relative]=raw
    packet=put(source/'generation_complete.json',json.dumps(dict(receipts=receipts,model_calls=24000,generation_model_calls=24000,
        training_model_calls=0,label_payload_reads=0)).encode())
    old=json.loads((ROOT/'logs/c010_matched_exposure_execution_CPU_20261108_v1/definition.json').read_text('utf-8'))
    manifest=copy.deepcopy(old['evaluation_definition']['io_manifest_template'])
    manifest.update(execution_enabled=True,output_root=str(out),family_root=str(family),family='FAKE_CURRENT_FAMILY',writer_pid=me.pid,
        protocol_sha256='d'*64,current_endpoints={t:dict(sha256=str(i+1)*64) for i,t in enumerate(('E9','I','AT'))},
        read_only_files=bindings,read_only_trees=[],generation_gated_files=[m['binding']['path'] for m in metrics],
        carried_current_E9_metric_bindings={'metrics/'+m['case_id']+'_E9.json':m['binding'] for m in metrics})
    io=CarriedMetricIO(out,manifest,role='worker');nonce='FAKE_CONTROL_NONCE_ONLY';os.environ['C010_TRAINING_NONCE']=nonce
    io.install(R.attest(identity,identity,'worker',nonce,manifest['protocol_sha256'],'creator'))
    checks=[]
    def reject(name,fn):
        try:fn()
        except (RuntimeError,PermissionError,FileExistsError):checks.append(name);return
        raise AssertionError('Accepted '+name)
    first='metrics/'+metrics[0]['case_id']+'_E9.json'
    reject('real-IO-rejects-E9-copy-before-current-all30',lambda:io.open_bounded(out/first,'xb'))
    context=SimpleNamespace(io=io,protocol=dict(completed_generation_origin=dict(family='FAKE_SOURCE_ONLY',generation_packet=packet,
        completed_root_calls=24000,risk_root_calls=0,captures=captures)))
    def save(relative,value):
        path=out/relative;path.parent.mkdir(exist_ok=True,parents=True)
        with io.open_bounded(path,'x') as f:f.write(json.dumps(value))
    backend=SimpleNamespace(out=out,context=context,model_calls=0,generation_model_calls=0,training_model_calls=0,
        _phase=lambda *a:None,_check=lambda:io.inventory(),_save_json=save,saved_endpoints={})
    material=dict(baseline=dict(metrics=metrics))
    rs,unused=reuse_current_all30(backend,material)
    assert len(rs)==30 and io.generation_unlocked and backend.fresh_generation_root_calls==0
    checks.append('actual-IO-opaque30-copy-and-source-SHA-unlock-no-sampler')
    b=metrics[0]['binding'];copied=N._copy_binding(backend,b,first)
    assert copied['sha256']==b['sha256'] and (out/first).read_bytes()==metric_raw[first]
    checks.append('actual-failing-E9-metric-copy-path-now-succeeds-byte-exact')
    reject('published-E9-overwrite-or-retry-still-denied',lambda:N._copy_binding(backend,b,first))
    new_metric=out/'metrics'/(C.cases()[0]['id']+'_A_nine.json')
    reject('worker-cannot-write-any-new-candidate-metric',lambda:io.open_bounded(new_metric,'xb'))
    reject('unknown-E9-case-denied',lambda:io.open_bounded(out/'metrics/unknown_E9.json','xb'))
    reject('checkpoint-still-forbidden',lambda:io.open_bounded(out/'A_nine/model/e014.tar','xb'))
    second='metrics/'+metrics[1]['case_id']+'_E9.json'
    def wrong_bytes():
        with io.open_bounded(out/second,'xb') as f:f.write(b'NOT_THE_CERTIFIED_METRIC')
    reject('wrong-E9-output-bytes-rejected-at-seal',wrong_bytes)
    assert evaluation_port() and 'torch' not in sys.modules and 'numpy' not in sys.modules
    checks.append('only-generation-dispatch-AST-seam-no-neural-import')
    print(json.dumps(dict(status='PASS_REAL_RUNTIME_IO_WITH_FAKE_BYTES_NOT_QUALITY',identity=identity,checks=checks,
        source_payloads='SYNTHETIC_OPAQUE_BYTES_NOT_ARRAYS',new_model_calls=0,new_sampling_calls=0,new_metric_producers=0,
        new_quality_decisions=0,real_runtime_install=True,fixture_self_owned_attestation=True,research_contract_issued=False)),flush=True)


def main():
    import psutil
    began=time.monotonic();PREP.mkdir(exist_ok=True)
    claim=PREP/'io_control_claim.json'
    with claim.open('x',encoding='utf-8') as f:json.dump(dict(only_fake_stdlib_IO_actor=True,automatic_retry=False),f)
    child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--actor'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    launcher=dict(pid=child.pid,create_time=psutil.Process(child.pid).create_time())
    stdout,stderr=child.communicate(timeout=30)
    (PREP/'io_actor.stdout.bin').write_bytes(stdout);(PREP/'io_actor.stderr.bin').write_bytes(stderr)
    assert child.returncode==0,stderr.decode('utf-8','replace')
    result=json.loads(stdout);assert result['status']=='PASS_REAL_RUNTIME_IO_WITH_FAKE_BYTES_NOT_QUALITY'
    exits=[]
    for identity in [launcher,result['identity']]:
        try:p=psutil.Process(identity['pid']);exited=abs(p.create_time()-identity['create_time'])>.0001
        except psutil.NoSuchProcess:exited=True
        exits.append(dict(identity=identity,original_exited=exited))
    assert all(x['original_exited'] for x in exits)
    result.update(native_exit=child.returncode,launcher_identity=launcher,exit_readbacks=exits,elapsed_seconds=time.monotonic()-began)
    with (PREP/'io_control_result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(status=result['status'],checks=len(result['checks']),native_exit=0,elapsed_seconds=result['elapsed_seconds'])),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--actor']:actor()
    else:main()
