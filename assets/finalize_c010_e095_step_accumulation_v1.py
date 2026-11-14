"""Bind audited saved-step localization and its documentation; no dispatch."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_step_accumulation_CPU_20261102'
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def main():
    plan=read(OUT/'plan_v1.json');result=read(OUT/'step_accumulation_result_v1.json');audit=read(OUT/'independent_readback_v1.json')
    assert audit['status']=='PASS' and audit['node_byte_equality'] and result['model_calls']==result['new_sampling']==0
    for b in plan['inputs']:assert binding(b['path'])==b
    source_handoff=read(SOURCE/'final_handoff_v1.json')
    ledger=next(b for b in source_handoff['artifacts'] if Path(b['path']).name=='model_calls_v1.jsonl')
    assert binding(ledger['path'])==ledger
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-actual-step-accumulation.md',ROOT/'paper-workbench/C010_CURRENT.md',
        ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    scripts=[ROOT/'assets'/name for name in ('analyze_c010_e095_step_accumulation_v1.py','audit_c010_e095_step_accumulation_v1.py',
        'plot_c010_e095_step_accumulation_v1.py',Path(__file__).name)]
    primary=lambda r:r['model']=='control' and r['window']==3 and r['phase']=='conditioned_interior' and r['region']=='right_arm'
    joint=lambda r:r['model']=='control' and r['window']==3 and r['phase']=='conditioned_interior' and r['region'] in ('RShoulder','RArm','RArm1','RHand')
    artifacts=[binding(f) for f in sorted(OUT.iterdir()) if f.is_file()];total=sum(b['bytes'] for b in artifacts);assert total<64<<20
    handoff=dict(status='COMPLETE_SAVED_ACTUAL_STEP_LOCALIZATION_NOT_REPAIR',client_date='2026-11-02',case=plan['case'],
        actual=dict(new_model_calls=0,new_sampling=0,labels_read=0,features_read=0,checkpoints_read=0,parameter_updates=0,
            actual_nodes=612,node_energy_rows=11781,step_energy_rows=11550,comparison_series=154,ten_step_blocks=770,raw_step_rows=1200),
        primary=[r for r in result['series'] if primary(r)],primary_blocks=[r for r in result['blocks'] if primary(r)],
        joint_exceptions=[r for r in result['series'] if joint(r)],
        interpretation='Right-arm final-window overall excess exists after first10 actual steps and decreases later; all50 overall-energy steps decrease in all3 models. Squared jerk-increment difference is negative in all5 blocks; early alignment difference is positive. Wrist is a separate late positive-excess exception.',
        preserved_limits=['Single exposed TRAIN case/seed and prior-selected problem region, not independent confirmation',
            'Intermediate actual states contain sampling noise, not clean animations',
            'Increment identity and joint additivity are exact accounts, not universal causal shares',
            'Raw field components cannot be equated to SO3 jerk contributions',
            'No target error, amplitude, pose, world-motion or naturalness admission',
            'No training convergence, unique objective cause or intrinsic FM-jitter proof'],
        independent_audit=audit,source_model_call_ledger_unchanged=ledger,source_owner_STOP_and_CPU_recovery_preserved=True,
        scientific_inputs_rechecked=plan['inputs'],scripts=[binding(f) for f in scripts],artifacts=artifacts,
        documentation=[binding(f) for f in docs],figure_visual_inspection='PNG inspected; four panels legible, units/support/lowLR and side context retained',
        output_bytes_before_handoff=total,
        next_information='Explain early upper/forearm versus late wrist state-update alignment using saved actual updates/cross fields before defining a pose/amplitude-protected intervention. No repeat endpoint interpolation, full sampling, uniform smoothing/time weights or history-only repair.',
        old_quality_STOP=True,default_changed=False,training_authorized_by_this_handoff=False,queued_actions=[])
    with (OUT/'final_handoff_v1.json').open('x',encoding='utf8') as f:json.dump(handoff,f,ensure_ascii=False,indent=2,allow_nan=False)
    links=re.findall(r'\]\(([^)]+)\)',docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link:assert (docs[0].parent/link.split('#')[0]).resolve().exists(),link
    print(json.dumps(dict(status=handoff['status'],model_calls=0,new_sampling=0,updates=0,report_links_checked=len(links),
        output_bytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()),handoff=str(OUT/'final_handoff_v1.json')),ensure_ascii=False))


if __name__=='__main__':main()
