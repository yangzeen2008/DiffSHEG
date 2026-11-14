"""Issue only this turn's contextual confirmation; no training is launched.

Preserves the literal reply and the immediately preceding explicit start
question. The effective instruction records both, not an invented user quote.
"""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_c7_one_shot_admission_v1 as A
EVIDENCE=ROOT/'logs/c010_C7_one_shot_start_request_20261107_v1/evidence_v1.json'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(path,value):
    raw=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode()
    A.require(len(raw)<=1 << 20,'Bounded startup metadata')
    with path.open('xb') as stream:stream.write(raw)


def main():
    evidence=A.read_json(EVIDENCE)
    A.require(evidence['thread_id']=='01a121a3-b835-7471-9e1f-47ac6988fe66'
        and evidence['user_reply']['message_id']=='01a1b205-3bc5-77c3-95e2-35b1aa9b7651'
        and evidence['assistant_question']['message_id']=='msg_090c37822bd407ee016aee15d033a487d0bbdd2ed771eec816',
        'Only the current direct question/reply pair')
    A.require(evidence['user_reply']['text'].strip()=='继续推进'
        and all(word in evidence['assistant_question']['text'] for word in ('撤销','暂不追加训练','C7','755','6000'))
        and evidence['run_id']==A.RUN_ID,'Preserve and scope the contextual confirmation')
    prepared=A.read_json(A.PREP/'completion_v1.json')
    for row in prepared['source_bindings']+prepared['output_bindings']:
        A.require(bind(Path(row['path']))==row,'Prepared source/contract unchanged')
    contract=A.read_json(A.CONTRACT)
    template=A.read_json(A.PREP/'disabled_plan_v1.json')
    for row in template['runtime_source_bindings']:
        A.require(bind(Path(row['path']))==row,'Current execution source binding')
    A.require(not A.ACTIVATION.exists() and not A.OUTPUT.exists(),'Exclusive new activation and output')
    # A pre-issuance observation is not the later owner resource admission.
    import psutil
    query=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
        capture_output=True,text=True,check=True,timeout=3,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
    observation=dict(GPU_free_MiB=int(query.stdout.strip()),host_available_bytes=psutil.virtual_memory().available,
        disk_free_bytes=psutil.disk_usage(str(ROOT)).free)
    A.require(observation['GPU_free_MiB']>=10240 and observation['host_available_bytes']>=16 << 30
        and observation['disk_free_bytes']>=40 << 30,'Original pre-issuance resource floors')
    active=copy.deepcopy(template)
    active.update({key:True for key in A.ACTIVE_FLAGS})
    active.update(status=A.ACTIVE_STATUS,activation_id=A.RUN_ID,activation_identity=A.RUN_ID,output_root=str(A.OUTPUT))
    A.validate_projection(active,template)
    permit=dict(explicit_current_plan_start=True,single_attempt=True,activation_id=A.RUN_ID,
        protocol_sha256=A.digest(active),output_root=str(A.OUTPUT),automatic_retry=False)
    A.ACTIVATION.mkdir(exist_ok=False)
    save(A.ACTIVATION/'contextual_confirmation_evidence_v1.json',evidence)
    save(A.ACTIVE_PLAN,active);save(A.PERMIT,permit)
    now=time.time()
    context_instruction=('紧邻的明确启动询问（助手原文）：\n'+evidence['assistant_question']['text']+
                         '\n用户对该询问的回复原文：\n'+evidence['user_reply']['text'])
    authorization=dict(schema='c010_C7_explicit_start_authorization_v1',run_id=A.RUN_ID,
        issued_at_unix=now,expires_at_unix=now+1800,
        approval=dict(explicit_current_scope_start=True,
            user_message_id=evidence['user_reply']['message_id'],user_instruction=context_instruction,
            user_instruction_encoding='Labeled question-and-reply context, not a verbatim user-only quotation',
            user_reply_verbatim=evidence['user_reply']['text'],
            assistant_question_id=evidence['assistant_question']['message_id'],
            confirmation_basis='Direct reply to explicit question to lift the prior no-training restriction and start this C7 scope',
            acknowledge_unverified_full_production_chain=True,
            previous_no_training_restriction_lifted_for_this_attempt_only=True),
        evidence_binding=bind(A.ACTIVATION/'contextual_confirmation_evidence_v1.json'),
        contract_binding=bind(A.CONTRACT),active_plan_binding=bind(A.ACTIVE_PLAN),permit_binding=bind(A.PERMIT),
        automatic_retry=False,automatic_resume=False)
    # Publish authorization last; incomplete issuance never passes load_activation.
    save(A.AUTHORIZATION,authorization)
    A.load_activation(starting=True)
    A.require(not A.CLAIM.exists() and not A.OUTPUT.exists(),'No owner or run started during issuance')
    save(A.ACTIVATION/'issuance_receipt_v1.json',dict(status='CURRENT_C7_CONTEXTUAL_START_ISSUED_NOT_LAUNCHED',
        authorization_binding=bind(A.AUTHORIZATION),issuer_source=bind(Path(__file__)),
        evidence_source_binding=bind(EVIDENCE),pre_issuance_resource_observation=observation,
        model_calls=0,updates=0,claims_created=0,owners_launched=0))
    print(json.dumps(dict(status='C7_CURRENT_SINGLE_ATTEMPT_AUTHORIZATION_ISSUED',
        expected_updates=755,expected_model_calls=9761,owner_total_seconds=6000,owners_launched=0)))


if __name__=='__main__':main()
