"""Bind saved-only world-path localization; no inference or quality admission."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_world_path_CPU_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    assert not (OUT/'final_handoff_v1.json').exists()
    plan=read(OUT/'plan_v1.json');result=read(OUT/'world_path_result_v1.json');audit=read(OUT/'independent_readback_v1.json')
    assert audit['status']=='PASS_ALL_SAVED_NODES_WORLD_GEOMETRY_NOT_MODEL_OR_QUALITY_EVIDENCE'
    assert audit['total_scalar_and_arithmetic_checks']==1247484
    for r in (result,audit):
        assert all(r[k]==0 for k in ('new_model_calls','new_sampling','parameter_updates','new_metric_producer_calls'))
        assert r['old_quality_STOP'] and r['queued_actions']==[]
    assert result['node_rows']==1836 and result['comparisons']==24 and result['original_endpoint_Gram_checks']==36
    for b in plan['inputs']+read(OUT/'audit_plan_v1.json')['inputs']:
        assert binding(b['path'])==b
    ledger=next(b for b in read(ROOT/'logs/c010_e095_own_path_20261102/final_handoff_v1.json')['artifacts']
                if Path(b['path']).name=='model_calls_v1.jsonl')
    assert binding(ledger['path'])==ledger
    primary=result['primary'];chunks=primary['all_five_step_chunks']
    assert primary['first_persistent_endpoint_sign_node']==1
    assert chunks[2]['delta_total_cm2']<0 and chunks[-1]['delta_cross_cm2']>22
    old=next(r for r in read(ROOT/'logs/c010_e095_local_regressions_CPU_20261102/local_cells_v1.json')['records']
             if r['model']=='low_lr' and r['hand']=='RightHand' and r['start']==40 and r['stop']==50)
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-world-path-coordination.md',
          ROOT/'paper-workbench/C010_CURRENT.md',ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    scripts=[ROOT/'assets'/n for n in ('analyze_c010_e095_world_path_v1.py','audit_c010_e095_world_path_v1.py',Path(__file__).name)]
    artifacts=[binding(p) for p in sorted(OUT.iterdir()) if p.is_file()]
    h=dict(status='COMPLETE_WORLD_PATH_COORDINATION_TIMING_NO_NEW_REPAIR_OR_TRAINING_ADMISSION',client_date='2026-11-02',
        case=plan['case'],primary=primary,old_primary_endpoint_costs=old,
        first10_percent_of_final_net_energy_gap=100*chunks[0]['delta_total_cm2']/primary['final_energy_gap_cm2'],
        last10_percent_of_final_net_energy_gap=100*chunks[-1]['delta_total_cm2']/primary['final_energy_gap_cm2'],
        actual=dict(new_model_calls=0,new_sampling=0,parameter_updates=0,new_metric_producer_calls=0,AD=0,
                    old_label_structured_parses=2,new_label_sources=0,audit_label_payload_reads=0),
        independent_audit=audit,old_source_neural_call_ledger_unchanged=ledger,
        interpretation='World energy gap is present after first complete RK4 step and grows further late; late primary change is chiefly cross-bone cancellation, with contrary signs in other fixed cells. Not a joint-causal allocation or time-weight recommendation.',
        auxiliary_scoring_route=dict(JEGAL_still_unavailable=True,cache_search_found_weights=False,
            local_search_scope='Workspace filenames and direct Downloads/HF cache entries matching jegal/gestsync/model_rgb; no arbitrary weight deserialization',
            required_for_this_primary_diagnostic=False,new_network_attempts_this_turn=0),
        limitations=['One exposed TRAIN clip/seed; correlated windows/nodes',
            'Noisy intermediate states are not valid human-motion quality references',
            'No artificial60-frame intermediate global path',
            'No unique parameter/history/goal causality or training sufficiency conclusion',
            'Fixed-root diagnostic geometry, not real root/contact quality'],
        inputs_rechecked=plan['inputs'],scripts=[binding(p) for p in scripts],artifacts=artifacts,
        documentation=[binding(p) for p in docs],old_quality_STOP=True,default_changed=False,
        training_authorized_by_this_handoff=False,queued_actions=[])
    with (OUT/'final_handoff_v1.json').open('x',encoding='utf8') as f:
        json.dump(h,f,ensure_ascii=False,indent=2,allow_nan=False)
    assert sum(p.stat().st_size for p in OUT.iterdir())<16<<20
    links=re.findall(r'\]\(([^)]+)\)',docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link:
            assert (docs[0].parent/link.split('#')[0]).resolve().exists(),link
    print(json.dumps(dict(status=h['status'],model_calls=0,new_sampling=0,updates=0,
                         report_links_checked=len(links),output_bytes=sum(p.stat().st_size for p in OUT.iterdir()),
                         handoff=str(OUT/'final_handoff_v1.json')),ensure_ascii=False))


if __name__=='__main__':
    main()
