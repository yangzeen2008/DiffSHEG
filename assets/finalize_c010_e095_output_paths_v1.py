"""Close saved-only output routing with unchanged source neural ledger."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_e095_free_groups_20261102'
OUT=ROOT/'logs/c010_e095_output_paths_CPU_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def main():
    assert not (OUT/'final_handoff_v1.json').exists()
    plan=read(OUT/'plan_v1.json');result=read(OUT/'output_route_result_v1.json');audit=read(OUT/'independent_readback_v1.json')
    assert result['summary_rows']==960 and result['new_diagnostic_metric_scalars']==403200
    assert audit['status']=='PASS_INDEPENDENT_OUTPUT_ROUTE_READBACK' and audit['numerical_scalar_checks']==2495040
    assert result['rest_metric_max_abs']==result['rest_world_point_max_m']==result['shared_only_local_metric_max_abs']==0
    for r in (result,audit):
        assert all(r[k]==0 for k in ('new_model_calls','new_sampling','parameter_updates','label_payload_reads','new_metric_producer_calls'))
        assert r['old_quality_STOP'] and r['queued_actions']==[]
    inputs=plan['inputs']+read(OUT/'audit_plan_v1.json')['inputs']
    for b in inputs:assert bind(b['path'])==b
    prior=read(SOURCE/'final_handoff_v1.json')
    ledger=next(b for b in prior['artifacts'] if Path(b['path']).name=='model_calls_v1.jsonl')
    assert bind(ledger['path'])==ledger
    protocol=read(SOURCE/'protocol_v1.json');worker=read(SOURCE/'worker_result_v1.json')
    original=[protocol['trace']]+[c['output'] for c in protocol['own_captures']+worker['captures']]
    original += [c['output'] for c in protocol['old_fields'] if c['model'] in ('control','low_lr')]
    for b in original:assert bind(b['path'])==b
    f='amplitude_absolute_GT_error_cm'
    primary=result['primary'];mid=[r for r in primary if r['bin']=='steps_21_30']
    assert len(mid)==4 and all(r['contrasts']['arm'][f]>0 and r['contrasts']['shared'][f]<0 for r in mid)
    assert all(r['contrasts']['arm_given_shared'][f]>0 for r in primary if r['bin'] in ('steps_21_30','steps_31_40','steps_41_50'))
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-arm-output-route.md',ROOT/'paper-workbench/C010_CURRENT.md',
        ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    scripts=[ROOT/'assets'/name for name in ('analyze_c010_e095_output_paths_v1.py','audit_c010_e095_output_paths_v1.py',Path(__file__).name)]
    links=re.findall(r'\]\(([^)]+)\)',docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link and not link.endswith('final_handoff_v1.json'):assert (docs[0].parent/link.split('#')[0]).resolve().exists(),link
    h=dict(status='COMPLETE_SAVED_ARM_INPUT_TO_ARM_OUTPUT_ROUTE_NO_REPAIR_OR_TRAINING',client_date='2026-11-02',case=plan['case'],
        actual=dict(new_model_calls=0,new_sampling=0,backward_calls=0,parameter_updates=0,label_payload_reads=0,new_metric_producer_calls=0),
        primary_mid=mid,interpretation='In exposed primary middle stages, the measured arm-input effect on spatial costs travels mainly through arm output fields rather than changed shared Spine output; early and other-cell reversals remain.',
        limitations=plan['limits'],source_neural_ledger_unchanged=ledger,original_source_bindings_rechecked=original,
        independent_audit=audit,inputs_rechecked=inputs,
        artifacts=[bind(f) for f in sorted(OUT.iterdir()) if f.is_file()],scripts=[bind(f) for f in scripts],documentation=[bind(f) for f in docs],
        next_information='Route localization is complete. Deduplicate existing arm temporal/coordination objectives and reference-feedback failures before naming any new inference-available correction target; no automatic finer-joint sweep, projection or neural query.',
        old_quality_STOP=True,default_changed=False,training_authorized_by_this_handoff=False,queued_actions=[])
    with (OUT/'final_handoff_v1.json').open('x',encoding='utf8') as f:json.dump(h,f,ensure_ascii=False,indent=2,allow_nan=False)
    assert sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<48<<20
    print(json.dumps(dict(status=h['status'],new_models=0,updates=0,links_checked=len(links),
        bytes=sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()),handoff=str(OUT/'final_handoff_v1.json')),ensure_ascii=False))


if __name__=='__main__':main()
