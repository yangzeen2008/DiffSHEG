"""Rebind the unchanged zero-update evaluation to a fresh named attempt.

Previous claim stays consumed; no execution, checkpoint reads or new tests here.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OLD_ID='20261106_eval_v1'
ID='20261106_eval_v2'
OLD=ROOT/('logs/c010_saved_endpoint_evaluation_launch_'+OLD_ID)
PREP=ROOT/('logs/c010_saved_endpoint_evaluation_launch_'+ID)
OUT=ROOT/('logs/c010_saved_endpoint_evaluation_real_'+ID)


def read(path):return json.loads(Path(path).read_text('utf-8'))
def bind(path):
    path=Path(path).resolve();raw=path.read_bytes()
    assert len(raw)<=1<<20
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def main():
    assert not PREP.exists() and not OUT.exists(),'Exclusive new evaluation'
    consumed=read(OLD/'activation_consumption_v1.json')
    assert consumed['status']=='SINGLE_EVALUATION_ATTEMPT_CONSUMED_GPU_ADMISSION_STOP'
    assert consumed['actual_research_worker_launches']==0 and consumed['all_recorded_owned_identities_exited']
    original=read(OLD/'active_plan_v1.json')
    for row in original['runtime_source_bindings']:assert bind(row['path'])==row
    paths=[];replacements={}
    for stem in ('c010_saved_endpoint_evaluation_runtime_','run_c010_saved_endpoint_evaluation_'):
        old=ROOT/'assets'/(stem+OLD_ID+'.py');new=ROOT/'assets'/(stem+ID+'.py')
        source=old.read_text('utf-8');candidate=source.replace(OLD_ID,ID)
        assert candidate!=source and not new.exists()
        assert ast.dump(ast.parse(candidate.replace(ID,OLD_ID)))==ast.dump(ast.parse(source))
        compile(candidate,str(new),'exec')
        with new.open('x',encoding='utf-8',newline='\n') as stream:stream.write(candidate)
        replacements[str(old)]=bind(new);paths.append(new)
    plan=copy.deepcopy(original)
    plan.update(status='ZERO_UPDATE_EVALUATION_V2_READY_NOT_YET_LAUNCHED',
        activation_id='c010_saved_endpoint_evaluation_'+ID,output=str(OUT),output_root=str(OUT),
        entry_source=bind(paths[0]),launcher=bind(paths[1]),launcher_source=bind(paths[1]),
        previous_evaluation_consumption_binding=bind(OLD/'activation_consumption_v1.json'),
        authorization_interpretation='Standing bounded zero-update evaluation continuation; current resource status now satisfies original gate; one fresh attempt only')
    plan['backend_spec']['output']=str(OUT)
    plan['runtime_source_bindings']=[replacements.get(row['path'],row) for row in original['runtime_source_bindings']]+[bind(Path(__file__))]
    assert plan['training_authorized'] is False and plan['backend_spec']['training_authorized'] is False
    assert plan['proposed_counts']==original['proposed_counts'] and plan['evaluation_backend_budget']==original['evaluation_backend_budget']
    assert {k:v for k,v in plan['backend_spec'].items() if k!='output'}=={k:v for k,v in original['backend_spec'].items() if k!='output'}
    for row in plan['runtime_source_bindings']:assert bind(row['path'])==row
    PREP.mkdir()
    def save(name,value):
        with (PREP/name).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False)
    save('active_plan_v1.json',plan)
    save('single_attempt_permit_v1.json',dict(explicit_current_evaluation_start=True,single_attempt=True,
        protocol_sha256=digest(plan),output_root=str(OUT),training_authorized=False,
        named_scope='saved E9/A/B only; zero updates;24768 calls;4800seconds;no automatic retry'))
    save('authorization_context_v1.json',dict(latest_user_message='\u73b0\u5728\u5462',
        prior_user_direction='\u7ee7\u7eed\u63a8\u8fdb',interpretation=plan['authorization_interpretation'],
        new_training_authorized=False,resource_sample_GPU_free_MiB=10454,required_GPU_free_MiB=10240,
        resource_sample_RAM_available_GiB=21.003421783447266,resource_sample_is_not_live_owner_admission=True))
    save('source_admission_readback_v1.json',dict(status='PASS_NAMED_REBIND_ONLY',
        scope_only_AST_changes=True,backend_source_and_numerical_spec_unchanged=True,
        original_limits_unchanged=True,old_claim_not_reused=True,
        source_bindings=plan['runtime_source_bindings'],actual_owner_launches=0,
        model_calls=0,optimizer_updates=0,quality_scores=0))
    print(json.dumps(dict(status='PREPARED_NEW_ZERO_UPDATE_EVALUATION_V2',launcher=str(paths[1]),output=str(OUT))))


if __name__=='__main__':main()
