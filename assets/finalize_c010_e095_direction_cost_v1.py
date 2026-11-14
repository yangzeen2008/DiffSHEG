"""Bind completed direction normalization and two saved-output metric profiles."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_direction_cost_CPU_20261102'
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def main():
    plan=read(OUT/'plan_v1.json');result=read(OUT/'direction_cost_result_v1.json');audit=read(OUT/'independent_readback_v1.json')
    directions=read(OUT/'direction_result_v1.json');profiles=read(OUT/'saved_output_profiles_v1.json')
    assert audit['status']=='PASS' and result['model_calls']==result['new_sampling']==result['parameter_updates']==0
    assert result['indicator5percent_counts']=={'control':1,'low_lr':5} and not result['full_quality_gate_evaluated']
    for b in plan['inputs']:assert binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')}
    prior=read(SOURCE/'final_handoff_v1.json');ledger=next(b for b in prior['artifacts'] if Path(b['path']).name=='model_calls_v1.jsonl')
    assert binding(ledger['path'])==ledger
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-direction-and-cost.md',ROOT/'paper-workbench/C010_CURRENT.md',
        ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    scripts=[ROOT/'assets'/name for name in ('analyze_c010_e095_direction_cost_v1.py','audit_c010_e095_direction_cost_v1.py',Path(__file__).name)]
    artifacts=[binding(f) for f in sorted(OUT.iterdir()) if f.is_file()];total=sum(b['bytes'] for b in artifacts);assert total<32<<20
    selected=lambda r:r['window']==3 and r['phase']=='conditioned_interior' and ((r['region'] in ('RArm','RArm1') and r['start_step']==1) or (r['region']=='RHand' and r['start_step'] in (31,41)))
    handoff=dict(status='COMPLETE_SAVED_DIRECTION_AND_LABEL_BOUND_COST_READOUT_NOT_QUALITY_ADMISSION',client_date='2026-11-02',case=plan['case'],
        actual=dict(new_model_calls=0,new_sampling=0,parameter_updates=0,new_metric_producer_calls=2,old_E9_metric_producer_calls=0,
            independent_audit_metric_producer_calls=0,unique_previously_open_label_sources=1,structured_label_payload_parses=2,
            label_byte_hash_reads_counted_separately=True,normalized_steps=11550,normalized_blocks=1155,comparisons=770,original_cost_comparisons=578),
        selected_direction_comparisons=[r for r in directions['comparisons'] if selected(r)],core=result['core'],
        strict_cost_increases=result['strict_cost_increases'],single_case_5percent_indicator_counts=result['indicator5percent_counts'],
        interpretation='Original-LR response differences are not uniformly weaker relative jerk increments: direction changes matter. Low-LR improves all5 original aggregate indicators in this exposed case and remains above GT full amplitude, but53 local/world cost increases prevent quality admission.',
        limitations=['One exposed TRAIN source/seed, no full8-source/16-case gate or generalization conclusion',
            'Jerk-space cosine is not semantic or parameter-gradient direction and should not be optimized toward minus1 without quality constraints',
            'Intermediate denoising states contain noise; direction/strength normalization is not unique endpoint causal attribution',
            'Old fixed-root diagnostic FK, no real-root/contact quality guarantee',
            'Historical recovered feature field byte identity remains uncertified'],
        independent_audit=audit,old_E9_profile_reused=True,old_E9_source_binding=profiles['old_baseline_binding'],
        source_neural_call_ledger_unchanged=ledger,inputs_rechecked=plan['inputs'],scripts=[binding(f) for f in scripts],
        artifacts=artifacts,documentation=[binding(f) for f in docs],output_bytes_before_handoff=total,
        next_information='Reuse53 local/world regressions and saved geometry to relate them to beneficial dynamics, deduplicating old wrist-position/reference studies; no E9 hard anchor, GT switch, new training or default change.',
        full_quality_gate_evaluated=False,old_quality_STOP=True,default_changed=False,training_authorized_by_this_handoff=False,queued_actions=[])
    with (OUT/'final_handoff_v1.json').open('x',encoding='utf8') as f:json.dump(handoff,f,ensure_ascii=False,indent=2,allow_nan=False)
    links=re.findall(r'\]\(([^)]+)\)',docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link:assert (docs[0].parent/link.split('#')[0]).resolve().exists(),link
    print(json.dumps(dict(status=handoff['status'],new_model_calls=0,new_sampling=0,updates=0,report_links_checked=len(links),
        output_bytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()),handoff=str(OUT/'final_handoff_v1.json')),ensure_ascii=False))


if __name__=='__main__':main()
