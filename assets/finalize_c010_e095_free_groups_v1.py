"""Immutable closure for the one9600 frozen forward factorial."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_free_groups_20261102'
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def main():
    assert not (OUT/'final_handoff_v1.json').exists()
    p=read(OUT/'protocol_v1.json');w=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    result=read(OUT/'group_readout_result_v1.json');audit=read(OUT/'independent_readback_v1.json')
    assert w['model_calls']==audit['ledger_calls_checked']==p['new_model_calls_cap']==9600
    assert owner['status']=='COMPLETE_FREE_GROUP_ZERO_UPDATE' and owner['worker_tree_exited']
    assert audit['status']=='PASS_FULL_FREE_GROUP_QUATERNION_AND_LEDGER_READBACK' and not audit['process_identities_still_running']
    assert result['summary_rows']==480 and result['new_readout_metric_scalars']==537600
    assert w['parameter_updates']==w['backward_calls']==w['labels_read']==w['new_sampling']==0
    assert result['old_quality_STOP'] and audit['old_quality_STOP'] and p['queued_actions']==[]
    allbindings=p['input_bindings']+read(OUT/'analysis_plan_v1.json')['inputs']+read(OUT/'analysis_plan_v2.json')['inputs']+read(OUT/'audit_plan_v1.json')['inputs']
    for b in allbindings:assert bind(b['path'])==b
    original=read(SOURCE/'final_handoff_v1.json')
    ledger=next(b for b in original['artifacts'] if Path(b['path']).name=='model_calls_v1.jsonl')
    assert bind(ledger['path'])==ledger
    for c in w['captures']:assert bind(c['output']['path'])==c['output']
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-free-state-group-factorial.md',ROOT/'paper-workbench/C010_CURRENT.md',
        ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    scripts=[ROOT/'assets'/name for name in ('measure_c010_e095_free_groups_v1.py','analyze_c010_e095_free_groups_v1.py',
        'analyze_c010_e095_free_groups_v2.py','audit_c010_e095_free_groups_v1.py',Path(__file__).name)]
    links=re.findall(r'\]\(([^)]+)\)',docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link and not link.endswith('final_handoff_v1.json'):assert (docs[0].parent/link.split('#')[0]).resolve().exists(),link
    h=dict(status='COMPLETE_SAME_E14_FREE_GROUP_DIAGNOSIS_NOT_REPAIR_OR_TRAINING_ADMISSION',client_date='2026-11-02',
        case=p['case'],source_boundary=p['source_boundary'],models=w['states'],groups=p['groups'],
        actual=dict(new_neural_calls=9600,reused_endpoint_fields=3200,new_RK4_paths=0,new_motion_outputs=0,
                    backward_calls=0,parameter_updates=0,label_payload_reads=0,new_quality_producer_calls=0,automatic_retries=0),
        worker=w,owner=owner,independent_audit=audit,
        primary_fixed_own=[r for r in result['primary'] if r['readout']=='fixed_own_carry' and r['bin'].startswith('steps_')],
        old_neural_ledger_unchanged=ledger,inputs_rechecked=allbindings,
        CPU_summary_recovery='v1 int.bit_count compatibility failure retained; v2 CPU-only recomputation, zero neural retry',
        limitations=read(OUT/'analysis_plan_v2.json')['limits']+[
            'Other gesture117 bundles torso/neck and fingers; individual pathways remain unidentified',
            'Historical recovered feature byte identity remains uncertified; current feature source bound and unchanged'],
        artifacts=[bind(f) for f in sorted(OUT.iterdir()) if f.is_file()],scripts=[bind(f) for f in scripts],
        documentation=[bind(f) for f in docs],resources_closed=True,default_changed=False,
        old_quality_STOP=True,training_authorized_by_this_handoff=False,queued_actions=[])
    with (OUT/'final_handoff_v1.json').open('x',encoding='utf8') as f:json.dump(h,f,ensure_ascii=False,indent=2,allow_nan=False)
    assert sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<p['output_bytes_cap']
    print(json.dumps(dict(status=h['status'],calls=9600,updates=0,links=len(links),
        bytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()),handoff=str(OUT/'final_handoff_v1.json')),ensure_ascii=False))


if __name__=='__main__':main()
