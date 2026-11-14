"""Post-run CPU audit: ignore only keyed cost-row order, never scalar values.

Preserves the v4 CLI publication failure. No model, label reader or new run.
"""
import argparse
import copy
import ctypes
from ctypes import wintypes
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_cache_completion_contract_v4 as C
from utils import c010_x2_quality_contract_v1 as Q
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def canonical(value):
    result=copy.deepcopy(value)
    for section in ('W_vs_U','W_vs_cached_C32_descriptive_only'):
        for name in ('regressions','all_cost_differences'):
            rows=result[section][name]
            keys=[(r['clip'],r['seed'],r['metric']) for r in rows]
            require(len(keys)==len(set(keys)),'Duplicate keyed cost rows are not an order difference')
            rows.sort(key=lambda r:(r['clip'],r['seed'],r['metric']))
    # All scalars and all other lists retain their exact JSON representations.
    return json.dumps(result,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('utf-8')


def audit(root):
    root=Path(root).resolve();actual=root/'actual_run';p=C.load(root/'enabled_protocol_v4.json');t=C.read(actual/'owner_token_v1.json')
    C.sources(p);C.label_barrier(p,t,actual)
    life=C.read(actual/'lifecycle_v4.json');status=C.read(actual/'scorer_status_v1.json');m=C.read(actual/'paired_metrics_v1.json');d=C.read(actual/'quality_decision_v1.json')
    require(life['failure'] is None and life['new_case_completed'] and life['new_attempted_fields_exact']==1600 and life['reused_fields']==49600
        and life['resources_closed'] and not life['remaining_job_PIDs'] and life['scorer_started'] and life['development_label_payload_reads']==16,'Exact generation, scoring and cleanup lifecycle')
    require(status['failure'] is None and status['development_label_read_attempts']==status['completed_label_payload_reads']==status['development_label_payload_reads']==16
        and m['unique_opened_label_reads']==16 and len(m['cases'])==32 and m['actual_model_calls']==m['AD']==m['updates']==0,'Exactly original32 metrics and16 unique payload reads')
    require(all(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==t['nonce'] for x in (life,status,m,d)),'Exact actual result identities')
    receipts=[C.read(actual/'control_31/worker_owner_receipt_v1.json'),C.read(actual/'scorer_owner_receipt_v1.json')]
    require(all(x['failure'] is None and x['return_code']==0 and not x['kernel_job_remaining'] and not Identity(**x['child']).alive() for x in receipts)
        and not Identity(**t['owner']).alive(),'Worker, scorer and original owner ended')
    traces=[C.read(actual/f'label_read_{i:02d}.json') for i in range(1,17)]
    expected={(x['clip'],s) for x in p['data']['development'] for s in x['noise_seeds']}
    require({(x['identity']['clip'],x['identity']['seed']) for x in traces}==expected
        and all(x['ordinal']==i and x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==t['nonce'] for i,x in enumerate(traces,1)),'Exact original16 identity traces, no additional payload reads')
    old={(x['clip'],x['seed']):x['candidate'] for x in C.read(p['cached_C32_metrics_binding']['path'])['cases']}
    recomputed=Q.evaluate(m['cases'],p['data']['development'],old,origin='prospective_quality');recomputed.update(protocol_sha256=C.digest(p),attempt_nonce=t['nonce'])
    left,right=canonical(d),canonical(recomputed);require(left==right,'Every scalar and every keyed row must agree exactly; no epsilon or threshold change')
    tests=[]
    changed=copy.deepcopy(d)
    for s in ('W_vs_U','W_vs_cached_C32_descriptive_only'):
        for n in ('regressions','all_cost_differences'):changed[s][n].reverse()
    require(canonical(changed)==left,'Reordering only is equivalent');tests.append('four_keyed_lists_reordered_only')
    changed=copy.deepcopy(d);changed['W_vs_U']['all_cost_differences'][0]['delta']+=1e-12
    require(canonical(changed)!=left,'Tiny scalar change is rejected');tests.append('scalar_change_rejected_without_epsilon')
    changed=copy.deepcopy(d);changed['decision']='W_DEVELOPMENT_SUPPORT_ONLY';require(canonical(changed)!=left,'Decision cannot change');tests.append('decision_change_rejected')
    changed=copy.deepcopy(d);changed['W_vs_U']['regressions'].append(changed['W_vs_U']['regressions'][0])
    try:canonical(changed)
    except ValueError:tests.append('duplicate_key_rejected')
    else:raise ValueError('Duplicate regression accepted')
    api=ctypes.WinDLL('kernel32',use_last_error=True);api.OpenJobObjectW.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.LPCWSTR];api.OpenJobObjectW.restype=wintypes.HANDLE;api.CloseHandle.argtypes=[wintypes.HANDLE]
    h=api.OpenJobObjectW(0x4,False,t['job_name']);error=ctypes.get_last_error()
    if h:api.CloseHandle(h)
    require(not h and error==2,'Original Job absent after cleanup')
    require(not (actual/'completion_v4.json').exists() and 'torch' not in sys.modules,'Preserve v4 publication failure; audit is model-free')
    files=[root/'enabled_protocol_v4.json',root/'single_scope_v4.json',root/'single_scope_v4.json.used.json']+[actual/n for n in ('owner_token_v1.json','capture_index_v1.json','worker_result_v1.json','paired_metrics_v1.json','quality_decision_v1.json','scorer_status_v1.json','lifecycle_v4.json','control_31/worker_owner_receipt_v1.json','scorer_owner_receipt_v1.json','watchdog_receipt_v1.json')]
    failure=dict(schema='c010_v4_publication_failure_record_v1',original_CLI_exit_code=1,stage='post_cleanup_decision_list_equality',message='Unchanged original quality decision independently recomputed',
        cause='Q.evaluate iterates a set of clip/seed identities; keyed W comparison detail lists differ in process-specific hash order',
        numerical_change=False,original_completion_absent=True,original_source_unchanged=True,automatic_retry=False,bindings=[file_binding(actual/'quality_decision_v1.json')])
    bounded_json(root/'publication_failure_v4.json',failure)
    report=dict(schema='c010_original32_CPU_result_audit_v5',status='COMPLETE32_ORIGINAL_QUALITY_EXACT_CPU_REVIEWED_STOP',decision=d['decision'],
        original_CLI_exit_code=1,original_attempt_publication_failed=True,original_completion_still_absent=True,quality_metrics_complete=True,
        normalized_only=['W_vs_U/regressions','W_vs_U/all_cost_differences','W_vs_cached_C32_descriptive_only/regressions','W_vs_cached_C32_descriptive_only/all_cost_differences'],
        canonical_result_sha256=hashlib.sha256(left).hexdigest(),every_scalar_exact=True,no_numeric_tolerance=True,original_decision_function_binding=file_binding(ROOT/'utils/c010_x2_quality_contract_v1.py'),
        audit_source_binding=file_binding(__file__),new_cases=1,reused_cases=31,new_fields=1600,reused_fields=49600,combined_evidence_fields=51200,new_AD=0,new_updates=0,
        original_scoring_payload_reads=16,additional_audit_payload_reads=0,new_audit_model_calls=0,resources_closed=True,job_object_absent=True,worker_and_scorer_exit_codes=[0,0],
        numerical_gates={s:v['numerical_gate'] for s,v in d['individual'].items()},core_checks={s:v['benefit_checks'] for s,v in d['individual'].items()},
        regression_counts={s:len(v['regressions']) for s,v in d['individual'].items()},W_vs_U_dominates=d['W_vs_U']['dominates'],W_vs_U_regression_count=len(d['W_vs_U']['regressions']),
        independent_confirmation=False,naturalness='NOT_MEASURED',default_promotion=False,automatic_training_extension=False,checks=tests,bindings=[file_binding(x) for x in files],queued_actions=[])
    bounded_json(root/'CPU_result_audit_v5.json',report)
    bounded_json(root/'final_handoff_v5.json',dict(schema='c010_cache_completion_reviewed_handoff_v5',status=report['status'],decision=d['decision'],new_fields=1600,reused_fields=49600,AD=0,updates=0,
        quality_metrics_complete=True,original_CLI_publication_failed=True,original_completion_absent=True,resources_closed=True,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/'CPU_result_audit_v5.json'),file_binding(root/'publication_failure_v4.json')]))
    print(dict(status=report['status'],decision=d['decision'],exact_scalars=True,resources_closed=True))


if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--root',type=Path,required=True);a=q.parse_args();audit(a.root)
