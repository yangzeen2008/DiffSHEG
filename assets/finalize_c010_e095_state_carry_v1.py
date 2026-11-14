"""Bind the saved carry/response diagnosis without changing prior receipts."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
OLD=ROOT/'logs/c010_e095_world_corners_CPU_20261102'
OUT=ROOT/'logs/c010_e095_state_carry_CPU_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    assert not (OUT/'final_handoff_v1.json').exists()
    plan=read(OUT/'plan_v1.json');result=read(OUT/'carry_response_result_v1.json');audit=read(OUT/'independent_readback_v1.json')
    assert audit['status']=='PASS_INDEPENDENT_CARRY_RESPONSE_READBACK'
    assert audit['total_scalar_checks']==4956240 and result['summary_rows']==240 and result['new_stage_metric_scalars']==48000
    for r in (result,audit):
        assert all(r[k]==0 for k in ('new_model_calls','new_sampling','parameter_updates','new_metric_producer_calls','label_payload_reads'))
        assert r['old_quality_STOP'] and r['queued_actions']==[]
    for b in plan['inputs']+read(OUT/'audit_plan_v1.json')['inputs']:assert binding(b['path'])==b
    oldprotocol=read(SOURCE/'protocol_v1.json');worker=read(SOURCE/'worker_result_v1.json')
    original=[oldprotocol['trace']]+[x['output'] for x in oldprotocol['old_fields']]+[x['output'] for x in worker['captures']]
    for b in original:assert binding(b['path'])==b
    prior=read(SOURCE/'final_handoff_v1.json');ledger=next(b for b in prior['artifacts'] if Path(b['path']).name=='model_calls_v1.jsonl')
    assert binding(ledger['path'])==ledger
    previous=read(OLD/'all240_world_corner_summaries_v1.json')['records']
    rows=read(OUT/'all240_carry_response_summaries_v1.json')['records'];source_checks=0
    for r,o in zip(rows,previous):
        assert all(r[k]==o[k] for k in ('model','hand','global_start','global_stop','window','bin','weight_mass'))
        for name in ('RR','CR'):
            assert r['values'][name]==o['corners'][name];source_checks+=5
        assert r['contrasts']['total_S']==o['contrasts']['S'];source_checks+=5
    f='amplitude_absolute_GT_error_cm'
    late=next(r for r in result['primary'] if r['bin']=='steps_41_50')
    assert late['contrasts']['carry'][f]>2 and late['contrasts']['response_on_carried'][f]<0
    assert late['contrasts']['response_on_carried']['position_MSE_cm2']>0
    for label in ('steps_21_30','steps_31_40'):
        assert next(r for r in result['primary'] if r['bin']==label)['contrasts']['response_on_carried'][f]>0
    docs=[ROOT/'paper-workbench/records/2026-11-02-c010-e095-state-carry-response.md',ROOT/'paper-workbench/C010_CURRENT.md',
          ROOT/'paper-workbench/tasks.md',ROOT/'paper-workbench/README.md',ROOT/'PAPER_WORKBENCH.md']
    scripts=[ROOT/'assets'/n for n in ('analyze_c010_e095_state_carry_v1.py','audit_c010_e095_state_carry_v1.py',Path(__file__).name)]
    links=re.findall(r'\]\(([^)]+)\)',docs[0].read_text('utf8'))
    for link in links:
        if '://' not in link and not link.endswith('final_handoff_v1.json'):assert (docs[0].parent/link.split('#')[0]).resolve().exists(),link
    h=dict(status='COMPLETE_SAVED_CARRY_RESPONSE_DIAGNOSIS_NO_REPAIR_OR_TRAINING',client_date='2026-11-02',
        case=plan['case'],primary_late=late,source_scalar_values_reused_exactly=source_checks,
        actual=dict(new_model_calls=0,new_sampling=0,parameter_updates=0,AD=0,new_metric_producer_calls=0,
                    label_payload_reads=0,new_label_sources=0,new_world_metric_scalars=48000),
        interpretation='Late primary amplitude cost is already present in carried state displacement; saved field change slightly compensates amplitude but worsens position. Midstage combination reverses this amplitude effect.',
        limitations=plan['limits'],independent_audit=audit,source_neural_call_ledger_unchanged=ledger,
        original_source_bindings_rechecked=original,inputs_rechecked=plan['inputs'],
        artifacts=[binding(p) for p in sorted(OUT.iterdir()) if p.is_file()],scripts=[binding(p) for p in scripts],
        documentation=[binding(p) for p in docs],
        next_information='Same-checkpoint internal input-group field responses on actual fixed supports remain unmeasured; four corners cannot recover them. Preserve interaction and amplitude/position costs, do not repeat endpoint/interface studies or infer a repair.',
        old_quality_STOP=True,default_changed=False,training_authorized_by_this_handoff=False,queued_actions=[])
    with (OUT/'final_handoff_v1.json').open('x',encoding='utf8') as file:json.dump(h,file,ensure_ascii=False,indent=2,allow_nan=False)
    assert sum(p.stat().st_size for p in OUT.iterdir())<16<<20
    print(json.dumps(dict(status=h['status'],source_scalar_values_exact=source_checks,links_checked=len(links),
        bytes=sum(p.stat().st_size for p in OUT.iterdir()),handoff=str(OUT/'final_handoff_v1.json')),ensure_ascii=False))


if __name__=='__main__':main()
