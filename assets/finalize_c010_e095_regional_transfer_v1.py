"""Bind completed regional diagnosis and documentation; never dispatch work."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_regional_jerk_20261102'


def read(p):return json.loads(p.read_text('utf8'))


def binding(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def main():
    p=read(OUT/'protocol_v1.json');w=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    a=read(OUT/'independent_aggregation_and_closure_v1.json')
    physical=read(OUT/'independent_physical_readback_v1.json')
    phase=read(OUT/'phase_result_v1.json')
    assert a['status']==physical['status']=='PASS' and phase['status']=='COMPLETE_SAVED_PHASE_SPLIT'
    assert w['model_calls']==a['model_calls']==192 and owner['worker_tree_exited'] and owner['exit_code']==0
    inputs=[]
    for b in p['input_bindings']:
        actual=binding(Path(b['path']));assert actual==b;inputs.append(actual)
    for cap in w['captures']:assert binding(Path(cap['output']['path']))==cap['output']
    scripts=[ROOT/'assets'/name for name in ('measure_c010_e095_regional_jerk_v1.py',
        'summarize_c010_e095_regional_jerk_v1.py','audit_c010_e095_regional_jerk_v1.py',
        'analyze_c010_e095_regional_phase_v1.py','verify_c010_e095_regional_results_v1.py',Path(__file__).name)]
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-regional-transfer.md',ROOT/'paper-workbench/C010_CURRENT.md',
          ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    artifacts=[binding(f) for f in sorted(OUT.iterdir()) if f.is_file() and f.suffix in ('.json','.jsonl','.txt')]
    total=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())
    assert total<256<<20
    handoff=dict(status='COMPLETE_ZERO_UPDATE_REGIONAL_TRANSFER_DIAGNOSIS_NOT_REPAIR',client_date='2026-11-02',
        primary_result='Both E14 improve same-arm GT-bridge reconstruction error and self jerk energy; fingers do not alone hide arm regression',
        same_support_result='GT-prefix sampled conditioned interior improves; own-history conditioned interior control error/self +14.60/+15.72 percent energy, low_lr +1.95/+0.91; source and side exceptions retained',
        historical_dedup='E9/E14 teacher/rolling interaction was already studied September26; current novelty is same-arm original reconstruction energy decomposition and matched saved support, not rediscovery of history effect',
        not_identified=['training convergence','unique objective cause','unique history cause','FM inherent jitter','new full quality improvement'],
        scope=dict(sources=5,windows_per_source=4,models=3,flow_times=8,bridge_noise_seeds=2,prefix_strata=2,
            model_calls=192,predictions=1920,regional_rows=11520,new_RK4=0,backward_calls=0,parameter_updates=0,
            new_label_sources=0,new_label_bank_reads_after_capture=0,new_full_quality_scores=0,automatic_model_retries=0),
        model_states=w['models'],measurement_owner=owner,
        audits=dict(physical_scalars=physical['compared_scalars'],Decimal_scalars=a['Decimal_scalar_comparisons'],
                    phase_recomposition=phase['recomposition_checks'],remaining_process_identities=a['process_identities_still_running']),
        output_bytes_before_handoff=total,input_bindings_rechecked=inputs,scripts=[binding(f) for f in scripts],
        artifacts=artifacts,documentation=[binding(f) for f in docs],
        preserved='All old data and scores; new capture protocol and saved-path/phase plans independently frozen; no default inference change',
        next_information_question='Cross-checkpoint response on the same saved own-history input package at identical free state/noise; first check existing full-state captures, no new run scope or queue',
        limitations=['reused exposed5-source development support, overlapping first4 windows',
            'GT bridge includes future targets and .02 prefix noise, sampled teacher does not',
            'old sampler and bridge seeds differ; own history and states differ by model',
            'same-region frame-jerk energy does not certify pose, amplitude, world motion or naturalness',
            'historical recovered feature field byte identity uncertified'],
        training_authorized_by_this_handoff=False,old_quality_STOP=True,queued_actions=[])
    dest=OUT/'final_handoff_v1.json'
    with dest.open('x',encoding='utf8') as f:json.dump(handoff,f,ensure_ascii=False,indent=2,allow_nan=False)
    # Verify links on the new report, including the just-created handoff.
    report=docs[0];links=re.findall(r'\]\(([^)]+)\)',report.read_text('utf8'))
    for link in links:
        if '://' not in link:assert (report.parent/link.split('#')[0]).resolve().exists(),link
    print(json.dumps(dict(status=handoff['status'],model_calls=192,parameter_updates=0,
        report_links_checked=len(links),output_bytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()),
        handoff=str(dest)),ensure_ascii=False))


if __name__=='__main__':main()
