"""Final immutable receipt for completed path queries with CPU closure recovery."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_own_path_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def main():
    p=read(OUT/'protocol_v1.json');w=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    recovery=read(OUT/'CPU_closure_recovery_v1.json');audit=read(OUT/'independent_audit_v1.json');result=read(OUT/'own_path_result_v1.json')
    assert w['model_calls']==audit['model_call_ledger']==4000 and audit['status']=='PASS'
    assert owner['status']=='STOP_NO_AUTO_RETRY' and owner['exit_code']==0 and recovery['owner_STOP_preserved']
    assert recovery['resources_closed_now'] and not audit['process_identities_still_running']
    assert recovery['owner_binding']==binding(OUT/'owner_result_v1.json') and recovery['worker_binding']==binding(OUT/'worker_result_v1.json')
    for b in p['input_bindings']:assert binding(b['path'])==b
    for cap in w['captures']:assert binding(cap['output']['path'])==cap['output']
    scripts=[ROOT/'assets'/name for name in ('measure_c010_e095_own_path_v1.py','analyze_c010_e095_own_path_v1.py',
        'audit_c010_e095_own_path_v1.py','recover_c010_e095_own_path_closure_v1.py',Path(__file__).name)]
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-own-path-state-history.md',ROOT/'paper-workbench/C010_CURRENT.md',
        ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    artifacts=[binding(f) for f in sorted(OUT.iterdir()) if f.is_file()]
    total=sum(b['bytes'] for b in artifacts);assert total<p['output_bytes_cap']
    handoff=dict(status='COMPLETE_E14_OWN_PATH_DIAGNOSIS_WITH_CPU_CLOSURE_RECOVERY_NOT_QUALITY',client_date='2026-11-02',
        case=p['case'],source_boundary=p['source_boundary'],
        actual=dict(model_calls=4000,actual_path_fields=1600,cross_fields=2400,reused_RR_fields=1600,new_models=2,
            new_RK4_paths=2,new_RK4_windows=8,labels_read=0,backward_calls=0,parameter_updates=0,model_retries=0,new_full_quality_scores=0),
        actual_output_arms=[r for r in result['actual_output_pooled'] if r['region']=='arms'],
        corner_arms=[r for r in result['corner_pooled'] if r['region']=='arms'],
        interpretation='Original-LR actual interior energy increases in this same case, dominated by right arm/last window; fixed-model positive state energy contrast, window-dependent history and negative interaction do not support history-only cause. Low-LR actual energy decreases, not a joint quality pass.',
        numerical_audit=audit,model_states=w['models'],original_owner_receipt=owner,CPU_closure_recovery=recovery,
        original_owner_succeeded=False,worker_succeeded=True,resources_closed=True,original_STOP_preserved=True,
        source_and_outputs_rechecked=True,input_bindings=p['input_bindings'],artifacts=artifacts,
        scripts=[binding(f) for f in scripts],documentation=[binding(f) for f in docs],output_bytes_before_handoff=total,
        limitations=['Single exposed TRAIN source and seed, not independent confirmation or5-source validation causal attribution',
            'Mixed state/history corners are queries, not candidate trajectories',
            'Whole192 free-state/history packages include face and gesture; no isolated arm-only causal claim',
            'Jerk energy alone does not certify target error, pose, amplitude, world motion or naturalness',
            'Raw-field projections and energy contrasts are not universal causal responsibility shares',
            'Historical recovered feature byte identity remains uncertified'],
        next_information='Reuse saved original-LR right-arm last-window net updates and dynamic-energy accumulation to judge a concrete state-feedback intervention; do not rerun shared-input or teacher/rolling diagnostics.',
        old_quality_STOP=True,training_authorized_by_this_handoff=False,default_changed=False,queued_actions=[])
    target=OUT/'final_handoff_v1.json'
    with target.open('x',encoding='utf8') as f:json.dump(handoff,f,ensure_ascii=False,indent=2,allow_nan=False)
    links=re.findall(r'\]\(([^)]+)\)',docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link:assert (docs[0].parent/link.split('#')[0]).resolve().exists(),link
    print(json.dumps(dict(status=handoff['status'],model_calls=4000,updates=0,report_links_checked=len(links),
        output_bytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()),handoff=str(target)),ensure_ascii=False))


if __name__=='__main__':main()
