"""Bind completed common-actual-state diagnostic; no execution dispatch."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_common_state_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def main():
    p=read(OUT/'protocol_v1.json');worker=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    audit=read(OUT/'independent_audit_v1.json');result=read(OUT/'common_state_result_v1.json')
    assert audit['status']=='PASS' and owner['worker_tree_exited'] and owner['exit_code']==0
    assert worker['model_calls']==audit['model_call_ledger']==2400 and not audit['process_identities_still_running']
    for b in p['input_bindings']:assert binding(b['path'])==b
    for cap in worker['captures']:assert binding(cap['output']['path'])==cap['output']
    scripts=[ROOT/'assets'/name for name in ('measure_c010_e095_common_state_v1.py','analyze_c010_e095_common_state_v1.py',
        'audit_c010_e095_common_state_v1.py',Path(__file__).name)]
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-common-actual-state.md',ROOT/'paper-workbench/C010_CURRENT.md',
        ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    artifacts=[binding(f) for f in sorted(OUT.iterdir()) if f.is_file()]
    total=sum(r['bytes'] for r in artifacts);assert total<p['output_bytes_cap']
    handoff=dict(status='COMPLETE_COMMON_ACTUAL_E9_STATE_CROSS_CHECKPOINT_DIAGNOSIS_NOT_QUALITY',client_date='2026-11-02',
        case=p['case'],source_boundary=p['source_boundary'],
        actual=dict(model_calls=2400,stage_inputs=800,checkpoints=3,E9_replay_max_absolute=0,
            physical_checks=12600,summary_checks=708,labels_read=0,backward_calls=0,parameter_updates=0,
            RK4_calls=0,new_motion_outputs=0,automatic_retries=0),
        result=[r for r in result['pooled'] if r['region']=='arms'],
        retained_exceptions='Original-LR conditioned interior window2 +3.09 percent energy; flow-time[.25,.5) +4.33. All42 window and72 time-bin comparisons preserved.',
        interpretation='On this fixed actual E9 path, E14 does not uniformly increase predicted-x0 jerk energy; no E14 own-path trajectory or causal history attribution measured.',
        limitations=['Single exposed TRAIN source/seed, not the5 E095 validation sources',
            'Common E9 actual inputs are off-own-path queries for E14',
            'Predicted-x0 energy is not actual integrated output or target reconstruction error',
            'No amplitude/pose/naturalness admission or convergence conclusion',
            'Old recovered feature field historical byte identity remains uncertified'],
        model_states=worker['states'],owner_receipt=owner,independent_audit=audit,
        input_bindings_rechecked=p['input_bindings'],artifacts=artifacts,scripts=[binding(f) for f in scripts],
        documentation=[binding(f) for f in docs],output_bytes_before_handoff=total,
        next_information_gap='Same-case E14 own-path complete192 stage states/history are missing; final windows cannot reconstruct them, E32 candidate is not E14.',
        next_action_boundary='Define minimal missing-path capture and falsifiable fixed-model state/history contrast first; no next run scope, automatic second batch, training, GT switch or default change.',
        old_quality_STOP=True,training_authorized_by_this_handoff=False,queued_actions=[])
    target=OUT/'final_handoff_v1.json'
    with target.open('x',encoding='utf8') as f:json.dump(handoff,f,ensure_ascii=False,indent=2,allow_nan=False)
    links=re.findall(r'\]\(([^)]+)\)',docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link:assert (docs[0].parent/link.split('#')[0]).resolve().exists(),link
    print(json.dumps(dict(status=handoff['status'],model_calls=2400,parameter_updates=0,report_links_checked=len(links),
        output_bytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()),handoff=str(target)),ensure_ascii=False))


if __name__=='__main__':main()
