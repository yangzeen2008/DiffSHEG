"""Only new cross-origin barriers; no model, labels, GPU or process fixtures."""
import argparse
import copy
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_cache_completion_contract_v4 as C
from assets import run_c010_cache_completion_v4 as R
from utils.c010_es_owned_process import bounded_json,file_binding,make_token,require


def checks(out):
    started=time.monotonic();out=Path(out).resolve();out.mkdir(exist_ok=False);p=C.load();results=[]
    def reject(name,fn):
        require(time.monotonic()-started<30,'New CPU-only test budget')
        try:fn()
        except (ValueError,FileNotFoundError,KeyError):results.append(dict(name=name,rejected=True));return
        raise ValueError('Unexpected acceptance: '+name)
    reject('disabled_before_any_scope_or_labels',lambda:C.admit(p,None))
    rows,proofs,old=C.cached(p)
    require(len(rows)==31 and all(x['index']==i for i,x in enumerate(rows)),'Fixed actual cached evidence verified')
    results.append(dict(name='actual31_import_in_place_no_rewrite',passed=True))
    require(p['new_case_indices']==[31] and p['field_cap']==1600 and p['limits']['worker_seconds']==480
        and p['limits']['CPU_scoring_seconds']==120 and p['case_worker_seconds']==330,'Only one case and original score time')
    results.append(dict(name='one_case_and_score_budget',passed=True))
    for name,key,value in [('changed_endpoint','endpoints',{}),('changed_cases','cases',p['cases'][:-1]),('whole_batch_field_cap','field_cap',51200),('extended_limit','limits',dict(p['limits'],worker_seconds=481))]:
        altered=copy.deepcopy(p);path=out/(name+'.json');altered.update(protocol_file=str(path));altered[key]=value;bounded_json(path,altered)
        reject(name,lambda path=path:C.load(path))
    changed=copy.deepcopy(p);changed['reuse_audit_binding']=dict(changed['reuse_audit_binding'],sha256='0'*64)
    reject('altered_old_audit_bytes',lambda:C.cached(changed))
    enabled=copy.deepcopy(p);enabled.update(execution_enabled=True,execution_ready=True)
    reject('old_consumed_scope_cannot_start_new_run',lambda:C.admit(enabled,old['launch_scope']))
    root=out/'synthetic_merge';root.mkdir();scope=out/'fixture_scope.json';bounded_json(scope,dict(origin='synthetic_fixture',quality=False))
    t=make_token(root,dict(protocol_sha256=C.digest(p),limits=p['limits']));t.update(protocol_file=p['protocol_file'],launch_scope=file_binding(scope));bounded_json(root/'owner_token_v1.json',t)
    ct=C.case_token(p,t,31,'a'*48,time.monotonic());C.check_case_token(p,ct,t)
    results.append(dict(name='missing31_token_retains_shared_deadline',passed=True))
    reject('no_regeneration_of_cached_case',lambda:C.case_token(p,t,30,'b'*48,time.monotonic()))
    bad=copy.deepcopy(ct);bad['worker_deadline']+=1;reject('no_deadline_extension',lambda:C.check_case_token(p,bad,t))
    bad=copy.deepcopy(ct);bad['case_index']=30;reject('new_worker_cannot_switch_case',lambda:C.check_case_token(p,bad,t))
    # Synthetic metadata only, explicitly injected; production evidence has no
    # injectable reader and always validates real immutable case-exit bytes.
    new_row=dict(index=31,origin='synthetic_fixture')
    new_proof=dict(index=31,case_nonce='f'*48,child=dict(pid=1,created=1),bindings=[])
    def fake_exit(*a):return copy.deepcopy(new_row),copy.deepcopy(new_proof),dict(fields=1600)
    with patch.object(C,'admit',lambda *a:None),patch.object(C,'cached',lambda p:(copy.deepcopy(rows),copy.deepcopy(proofs),old)),patch.object(C,'check_case_exit',fake_exit):
        index,generation=C.evidence(p,t,root)
        require(index['schema']=='c010_multi_origin_capture_index_v4' and generation['new_fields']==1600 and generation['reused_fields']==49600
            and all(x['arrays_binding']['path']==rows[i]['arrays_binding']['path'] for i,x in enumerate(index['cases'][:31])),'Old paths and separate field counts')
        C.index_check(p,index,generation,root,t['nonce']);results.append(dict(name='explicit31_plus1_multi_origin_gate',passed=True))
        for name,change in [
            ('missing_new_case',lambda x:x['cases'].pop()),
            ('swapped_cached_case',lambda x:x['cases'].__setitem__(0,x['cases'][1])),
            ('substituted_old_origin',lambda x:x['origins'][0].__setitem__('attempt_nonce',t['nonce'])),
            ('single_attempt_fabrication',lambda x:x.__setitem__('schema','c010_split_quality_index_v1')),
            ('changed_cached_array_path',lambda x:x['cases'][0]['arrays_binding'].__setitem__('path',str(root/'foreign.npz'))),
        ]:
            altered=copy.deepcopy(index);change(altered);reject(name,lambda altered=altered:C.index_check(p,altered,generation,root,t['nonce']))
        bad=copy.deepcopy(generation);bad['new_fields']=51200;reject('reused_fields_not_new_work',lambda:C.index_check(p,index,bad,root,t['nonce']))
        dup=copy.deepcopy(new_proof);dup['case_nonce']=proofs[0]['case_nonce']
        with patch.object(C,'check_case_exit',lambda *a:(new_row,dup,dict(fields=1600))):reject('new_nonce_not_old_nonce',lambda:C.evidence(p,t,root))
        dup=copy.deepcopy(new_proof);dup['child']=proofs[0]['child']
        with patch.object(C,'check_case_exit',lambda *a:(new_row,dup,dict(fields=1600))):reject('new_process_not_old_process',lambda:C.evidence(p,t,root))
        with patch.object(C,'check_case_exit',side_effect=ValueError('Synthetic missing final normal exit')):reject('missing_normal_exit_blocks_label_gate',lambda:C.evidence(p,t,root))
    original_check=R.Q.index_check;original_score=__import__('assets.run_c010_x2_quality_v1',fromlist=['score']).score;original_evaluate=R.Q.evaluate
    try:
        with R.runtime_binding():
            require(R.Q.index_check is C.index_check and R.R.C is C,'Dedicated provenance dispatch')
            require(__import__('assets.run_c010_x2_quality_v1',fromlist=['score']).score is original_score and R.Q.evaluate is original_evaluate,'Unchanged actual metric and decision functions')
            raise RuntimeError('Synthetic restoration test')
    except RuntimeError:pass
    require(R.Q.index_check is original_check and R.R.C is not C,'Bindings restore even on failure')
    results.append(dict(name='original_scoring_body_and_exception_restoration',passed=True))
    require(R.field_accounting(root)==dict(new_attempted_fields_exact=None,new_attempted_fields_lower_bound=0,new_attempted_fields_upper_bound=1600),'Unknown new work stays interval')
    c=root/'control_31';c.mkdir();bounded_json(c/'worker_result_v1.json',dict(attempted_fields=37));require(R.field_accounting(root)['new_attempted_fields_exact']==37,'Durable new partial count')
    results.append(dict(name='new_work_not_confused_with_reused49600',passed=True))
    C.sources(p);require('torch' not in sys.modules and not p['execution_enabled'],'CPU-only and still disabled')
    result=dict(schema='c010_cache_completion_CPU_check_v4',status='NEW_MULTI_ORIGIN_RULES_PASS_NOT_GPU_QUALITY',checks=results,check_count=len(results),seconds=time.monotonic()-started,
        actual_new_model_calls=0,AD=0,updates=0,label_payload_reads=0,child_processes=0,protocol_binding=file_binding(C.DEFAULT),source_bindings=[file_binding(x) for x in (__file__,ROOT/'assets/run_c010_cache_completion_v4.py',ROOT/'utils/c010_cache_completion_contract_v4.py')],queued_actions=[])
    bounded_json(out/'CPU_check_v4.json',result);print(dict(status=result['status'],checks=len(results),seconds=result['seconds']))


if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args();checks(a.out)
