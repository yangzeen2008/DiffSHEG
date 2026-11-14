"""Preserve the stopped attempt; repair only its per-case field join, CPU-only.

Archived real receipts are replayed through the new exit join. No child, model,
label, AD or sampling work is launched, and the stopped attempt is not resumed.
"""
import copy
import ctypes
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_branch_intervention_contract_v2 as OLD
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity,WindowsJob

ATTEMPT=ROOT/'logs/c010_branch_intervention_real_20261025T192034Z'
OUT=ROOT/'logs/c010_branch_intervention_field_repair_20261026'


def main():
    OUT.mkdir(exist_ok=False)
    root=ATTEMPT/'actual_run';p=OLD.load(ATTEMPT/'enabled_protocol_v2.json')
    parent=OLD.read(root/'owner_token_v1.json');life=OLD.read(root/'lifecycle_v1.json')
    worker=OLD.read(root/'control_00/worker_result_v1.json')
    require(life['failure']['message']=='Complete immutable label-free case'
        and life['completed_cases']==0 and life['attempted_fields_exact']==1600
        and not life['scorer_started'] and life['resources_closed'],'Exact stopped attempt')
    require(worker['failure'] is None and worker['fields']==1600 and worker['updates']==worker['AD']==worker['optimizer_instances']==worker['label_payload_reads']==0,'One label-free capture, no updates')
    try:OLD.check_case_exit(p,parent,0)
    except ValueError as exc:require(str(exc)=='Complete immutable label-free case','Reproduce exact exit-join defect')
    else:raise AssertionError('Original rejection must reproduce')
    identities={'owner':parent['owner'], 'worker':OLD.read(root/'control_00/worker_owner_receipt_v1.json')['child']}
    watch=OLD.read(root/'watchdog_receipt_v1.json')
    require(watch['reason'] is None and watch['used_original_absolute_deadline'] is True,'Original watchdog completed')
    alive={k:Identity(**v).alive() for k,v in identities.items()}
    require(not any(alive.values()),'Original owner and GPU worker gone')
    try:
        job=WindowsJob(parent['job_name'],open_existing=True)
    except ValueError:
        error=ctypes.get_last_error();require(error==2,'Only not-found proves destroyed Job')
    else:
        try:raise AssertionError('Original Job still exists: '+str(job.members()))
        finally:job.close()
    before={b['path']:file_binding(b['path']) for b in p['source_bindings']}
    pairs=[('utils/c010_branch_intervention_'+k+'_v2.py','utils/c010_branch_intervention_'+k+'_v3.py') for k in ('contract','capture','score')]
    pairs.append(('assets/run_c010_branch_intervention_v2.py','assets/run_c010_branch_intervention_v3.py'))
    diffs=[]
    for src,dst in pairs:
        old=(ROOT/src).read_text(encoding='utf-8');new=old
        # Replace only module references and bound filenames. Preserve raw schema.
        for a,b in pairs:
            new=new.replace(a,b)
            mod_a=Path(a).stem;mod_b=Path(b).stem
            new=new.replace('import '+mod_a+' as ','import '+mod_b+' as ')
            new=new.replace('.'+mod_a+' import ','.'+mod_b+' import ')
        if 'contract_v2.py' in src:
            require(old.count("w['fields']==3200")==1,'Single erroneous case-field constant')
            new=new.replace("w['fields']==3200","w['fields']==1600")
            new=new.replace('c010_branch_intervention_runtime_v2_20261026/disabled_protocol_v2.json',
                'c010_branch_intervention_runtime_v3_20261026/disabled_protocol_v3.json')
        require(new!=old,'Explicit successor wiring')
        with (ROOT/dst).open('x',encoding='utf-8',newline='\n') as f:f.write(new)
        compile(new,dst,'exec')
        diffs.append(dict(old=file_binding(ROOT/src),new=file_binding(ROOT/dst)))
    from utils import c010_branch_intervention_contract_v3 as C
    from utils import c010_branch_intervention_capture_v3 as CAP
    from utils import c010_branch_intervention_score_v3 as SCORE
    from assets import run_c010_branch_intervention_v3 as RUN
    require(CAP.C is SCORE.C is RUN.C is RUN.Q is C,'All successor routes use repaired contract')
    checks=['original_exit_rejection_reproduced','successor_routes_bound_to_v3','new_sources_compile']
    capture,proof,_=C.check_case_exit(p,parent,0)
    require(capture==worker['capture'] and proof['index']==0,'Real archived case accepted without mutation or native mocks')
    checks.append('archived_real_1600_case_full_native_exit_join_pass')
    read=C.read
    for name,value in [('fields',1599),('fields',1601),('fields',3200),('AD',1),('updates',1),('optimizer_instances',1),('label_payload_reads',1)]:
        bad=copy.deepcopy(worker);bad[name]=value
        def altered(path):
            if Path(path).resolve()==(root/'control_00/worker_result_v1.json').resolve():return bad
            return read(path)
        with patch.object(C,'read',altered):
            try:C.check_case_exit(p,parent,0)
            except ValueError as exc:require(str(exc)=='Complete immutable label-free case','Exact early gate rejects malformed result')
            else:raise AssertionError('Malformed field/counter accepted')
        checks.append('reject_'+name+'_'+str(value))
    C.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(C.DEFAULT,C.build(C.DEFAULT));q=C.load()
    require(all(q[k] is False for k in ('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')),'Successor remains disabled')
    require(q['field_cap']==51200 and q['limits']==p['limits'] and q['cases']==p['cases'] and q['variants']==p['variants'],'No scope/quality/resource changes')
    checks.append('disabled_successor_exact_scope_and_resource_caps')
    require('torch' not in sys.modules,'CPU-only receipt repair imports no torch')
    for path,b in before.items():require(file_binding(path)==b,'Original bound sources unchanged')
    receipt=dict(schema='c010_branch_case_field_repair_v1',status='CASE_FIELD_JOIN_REPAIRED_ARCHIVED_REAL_RECEIPT_PASS_NOT_NEW_RUN',
        root_cause='Exit join expected 3200 fields while every fixed case produces 1600; global 32-case cap remains 51200.',
        CPU_checks=checks,CPU_check_count=len(checks),archived_actual_generated_cases=1,original_accepted_cases=0,
        original_actual_fields=1600,original_quality_metric_cases=0,new_model_calls=0,new_sampling_fields=0,AD=0,updates=0,label_payload_reads=0,
        retrospective_receipt_validation_not_attempt_completion=True,original_process_identities_alive=alive,kernel_job_open_error=error,
        original_lifecycle_binding=file_binding(root/'lifecycle_v1.json'),original_worker_binding=file_binding(root/'control_00/worker_result_v1.json'),
        original_source_bindings_preserved=len(before),source_successors=diffs,disabled_protocol_binding=file_binding(C.DEFAULT),
        automatic_retry=False,training_authorized=False,queued_actions=[])
    bounded_json(OUT/'repair_receipt_v1.json',receipt)
    bounded_json(ATTEMPT/'final_handoff_v1.json',dict(schema='c010_branch_intervention_stopped_handoff_v1',status='STOPPED_AFTER_ONE_CAPTURE_NO_QUALITY_NO_RETRY',
        failure=life['failure'],accepted_cases=0,actual_generated_cases=1,actual_fields=1600,AD=0,updates=0,optimizer_instances=0,label_payload_reads=0,
        owner_seconds=life['owner_seconds'],resources_closed=True,original_process_identities_alive=alive,kernel_job_open_error=error,
        completion_published=False,repair_binding=file_binding(OUT/'repair_receipt_v1.json'),
        bindings=[file_binding(root/x) for x in ('lifecycle_v1.json','control_00/worker_result_v1.json','control_00/worker_owner_receipt_v1.json','control_00/decoder_graph_receipt_v1.json','watchdog_receipt_v1.json')],
        automatic_retry=False,queued_actions=[]))
    print(dict(status=receipt['status'],CPU_checks=len(checks),new_model_calls=0,updates=0,successor_enabled=False))


if __name__=='__main__':main()
