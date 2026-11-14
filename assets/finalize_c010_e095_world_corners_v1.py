"""Close the saved four-corner spatial readout, preserving all old STOPs."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
OUT=ROOT/'logs/c010_e095_world_corners_CPU_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    assert not (OUT/'final_handoff_v1.json').exists()
    plan=read(OUT/'plan_v1.json');result=read(OUT/'world_corner_result_v1.json');audit=read(OUT/'independent_readback_v1.json')
    assert audit['status']=='PASS_COMPLETE_QUATERNION_WORLD_CORNERS_AND_WEIGHTED_READBACK'
    assert audit['total_scalar_checks']==769440 and result['summary_rows']==240
    for r in (result,audit):
        assert all(r[k]==0 for k in ('new_model_calls','new_sampling','parameter_updates','new_metric_producer_calls','label_payload_reads'))
        assert r['old_quality_STOP'] and r['queued_actions']==[]
    for b in plan['inputs']+read(OUT/'audit_plan_v1.json')['inputs']:assert binding(b['path'])==b
    oldprotocol=read(SOURCE/'protocol_v1.json');worker=read(SOURCE/'worker_result_v1.json')
    original_bindings=[oldprotocol['trace']]+[x['output'] for x in oldprotocol['old_fields']]+[x['output'] for x in worker['captures']]
    for b in original_bindings:assert binding(b['path'])==b
    prior=read(SOURCE/'final_handoff_v1.json')
    ledger=next(b for b in prior['artifacts'] if Path(b['path']).name=='model_calls_v1.jsonl')
    assert binding(ledger['path'])==ledger
    late=next(r for r in result['primary'] if r['bin']=='steps_41_50')
    whole=next(r for r in result['primary'] if r['bin']=='all')
    key='amplitude_absolute_GT_error_cm'
    assert late['corners']['RR'][key]<late['baseline'][key]
    assert late['corners']['CR'][key]>late['corners']['RR'][key]
    assert late['contrasts']['H'][key]<0 and late['contrasts']['I'][key]>0
    assert whole['corners']['RR'][key]>whole['baseline'][key]
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-world-state-history.md',ROOT/'paper-workbench/C010_CURRENT.md',
          ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    scripts=[ROOT/'assets'/n for n in ('analyze_c010_e095_world_corners_v1.py','audit_c010_e095_world_corners_v1.py',Path(__file__).name)]
    artifacts=[binding(p) for p in sorted(OUT.iterdir()) if p.is_file()]
    h=dict(status='COMPLETE_WORLD_FIXED_INPUT_AND_STATE_HISTORY_READOUT_NO_REPAIR_OR_TRAINING_ADMISSION',
        client_date='2026-11-02',case=plan['case'],primary_late=late,primary_whole=whole,
        actual=dict(new_model_calls=0,new_sampling=0,parameter_updates=0,AD=0,new_metric_producer_calls=0,
                    label_payload_reads=0,new_label_sources=0,candidate_stage_metric_scalars=96000,reference_stage_metric_scalars=12000),
        interpretation='Late primary spatial amplitude cost is nearly unchanged/slightly improved at common E9 inputs but increases strongly for own free-state contrasts; own history-only contrast improves here. Early same-input costs and other-span sign reversals remain.',
        limitations=['Four-corner finite scalar contrasts, not unique causal fractions or independent causes',
                     'No mixed-corner trajectory integration or predicted repair effect',
                     'Full192 free-state block not yet separated into input groups',
                     'Noisy-stage clean predictions and quadrature means are not final trajectory scores',
                     'One exposed TRAIN clip/seed and a paired GT, no generalization or training-sufficiency conclusion'],
        independent_audit=audit,source_neural_call_ledger_unchanged=ledger,
        original_source_bindings_rechecked=original_bindings,inputs_rechecked=plan['inputs'],artifacts=artifacts,
        scripts=[binding(p) for p in scripts],documentation=[binding(p) for p in docs],
        next_information='Deduplicate evidence for internal free-state channel grouping at this fixed checkpoint/actual support before selecting any arm, expression or torso intervention; do not repeat existing four-corner or interface studies.',
        old_quality_STOP=True,default_changed=False,training_authorized_by_this_handoff=False,queued_actions=[])
    with (OUT/'final_handoff_v1.json').open('x',encoding='utf8') as f:json.dump(h,f,ensure_ascii=False,indent=2,allow_nan=False)
    links=re.findall(r'\]\(([^)]+)\)',docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link:assert (docs[0].parent/link.split('#')[0]).resolve().exists(),link
    assert sum(p.stat().st_size for p in OUT.iterdir())<24<<20
    print(json.dumps(dict(status=h['status'],model_calls=0,updates=0,label_reads=0,
                         links_checked=len(links),bytes=sum(p.stat().st_size for p in OUT.iterdir()),
                         handoff=str(OUT/'final_handoff_v1.json')),ensure_ascii=False))


if __name__=='__main__':main()
