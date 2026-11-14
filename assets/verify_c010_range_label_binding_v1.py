"""Regression for the observed metadata-only gate error; no GPU/model/labels."""
import copy
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import file_binding,bounded_json,require
from utils.c010_forearm_range_label_contract_v1 import checked_training_binding
OUT=ROOT/'logs/c010_forearm_range_label_repair_20261026'
FAILED=ROOT/'logs/c010_forearm_range_parameter_real_20261025T203944Z'


def main():
    OUT.mkdir(exist_ok=False)
    read=lambda f:json.loads(Path(f).read_text(encoding='utf-8'))
    p=read(FAILED/'enabled_protocol_v2.json');s=p['source'];b=p['label_binding'];w=read(FAILED/'actual_run/worker_failure_v1.json')
    require(w['attempted_fields']==1600 and w['model_VJP_attempts']==w['label_payload_reads']==w['updates']==0
        and w['failure']['message']=='Exact opened training loss label after generation','Exact observed stopped attempt')
    checks=[]
    actual={k:s[k] for k in ('clip','source_speaker_id','window_indices')};actual['seed']=s['noise_seed']
    require(file_binding(b['path'])!=b and file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Reproduce solely whole-row/file-ID mismatch');checks.append('reproduce_valid_four_key_metadata_vs_three_key_file_binding_mismatch')
    require(checked_training_binding(b,s,actual_identity=actual,verify_file=True)==file_binding(b['path']),'Real archived label binding accepted with identity checked separately');checks.append('actual_frozen_source_binding_pass')
    def reject(binding,source,identity):
        try:checked_training_binding(binding,source,actual_identity=identity,verify_file=True)
        except (ValueError,KeyError):return
        raise AssertionError('Malformed source/binding accepted')
    x=copy.deepcopy(b);x['sha256']='0'*64;reject(x,s,actual);checks.append('reject_wrong_file_hash')
    x=copy.deepcopy(actual);x['seed']+=1;reject(b,s,x);checks.append('reject_wrong_actual_noise_seed')
    x=copy.deepcopy(s);x['window_indices'][0]+=1;reject(b,x,actual);checks.append('reject_other_source_window')
    x=copy.deepcopy(b);del x['identity'];reject(x,s,actual);checks.append('reject_missing_identity')
    x=copy.deepcopy(b);x['payload']='not_allowed';reject(x,s,actual);checks.append('reject_extra_payload_field')
    result=dict(status='NEW_TRAIN_LABEL_BINDING_REGRESSION_CPU7_PASS_NOT_MODEL_RETRY',checks=checks,check_count=len(checks),
        original_failure_binding=file_binding(FAILED/'actual_run/worker_failure_v1.json'),original_protocol_binding=file_binding(FAILED/'enabled_protocol_v2.json'),
        source_binding=file_binding(ROOT/'utils/c010_forearm_range_label_contract_v1.py'),label_file_bytes_hashed=True,label_payloads_parsed=0,
        original_generated_fields=1600,original_model_VJPs=0,new_model_calls=0,new_sampling=0,AD=0,updates=0,
        retrospective_metadata_pass_not_original_attempt_success=True,queued_actions=[])
    bounded_json(OUT/'CPU_result_v1.json',result);print(dict(status=result['status'],checks=len(checks),new_model_calls=0,label_payloads_parsed=0))


if __name__=='__main__':main()
