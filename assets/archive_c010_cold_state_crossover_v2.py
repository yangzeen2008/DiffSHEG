"""Local delivery/archive only: reconstruct completed JSON, never evaluates Q."""
import csv
import hashlib
import json
import math
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from utils import c010_auxiliary_bundle_prepare_v1 as C
P=ROOT/'logs/c010_cold_state_crossover_CPU_20261109_v2'
REMOTE=ROOT/'logs/c010_cold_state_crossover_real_LAN_20261109_once_v2'


def main():
    started=time.monotonic();dest=P/'analysis';dest.mkdir(exist_ok=False)
    readback=json.loads((P/'readback_manifest.json').read_text('utf-8'))
    for row in readback:
        raw=Path(row['local']).read_bytes();assert len(raw)==row['remote']['bytes'] and hashlib.sha256(raw).hexdigest()==row['remote']['sha256']
    index=json.loads((P/'evidence/quality_decision/index.json').read_text('utf-8'))
    parts=0
    def unpack(value):
        nonlocal parts
        if isinstance(value,dict) and value.get('storage')=='bounded_lossless_JSON_shards_v1':
            rows=[]
            for binding in value['parts']:
                rel=Path(binding['path']).relative_to(REMOTE);assert '..' not in rel.parts
                path=P/'evidence'/rel;raw=path.read_bytes()
                assert len(raw)==binding['bytes'] and hashlib.sha256(raw).hexdigest()==binding['sha256']
                rows.extend(json.loads(raw));parts+=1
            assert len(rows)==value['length'] and C.digest(rows)==value['canonical_sha256']
            return rows
        if isinstance(value,dict):return {k:unpack(v) for k,v in value.items()}
        if isinstance(value,list):return [unpack(v) for v in value]
        return value
    full=unpack(index);comparisons=full['comparisons']
    assert len(comparisons)==6
    def save(name,obj):
        with (dest/name).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)
    def table(name,rows,fields):
        with (dest/name).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    costs=[];regressions=[];cores=[];summary=[]
    for label,panel in comparisons.items():
        context=dict(comparison=label,baseline_track=panel['baseline_track'],candidate_track=panel['candidate_track'])
        costs.extend(dict(context,**x) for x in panel['all_cost_differences'])
        regressions.extend(dict(context,**x) for x in panel['regressions'])
        cores.extend(dict(context,**x) for x in panel['benefit_checks'])
        checks=panel['benefit_checks'];assert len(checks)==5 and len(panel['all_cost_differences'])==2890
        summary.append(dict(context,gate=panel['numerical_gate'],regressions=len(panel['regressions']),
            improvements=sum(x['candidate']<x['baseline'] for x in panel['all_cost_differences']),
            equal=sum(x['candidate']==x['baseline'] for x in panel['all_cost_differences']),
            core_reduction_percent=[100*x['reduction'] for x in checks],
            core_baselines=[x['baseline'] for x in checks],core_candidates=[x['candidate'] for x in checks]))
    assert len(costs)==17340 and len(cores)==30
    fields=['comparison','baseline_track','candidate_track','clip','seed','metric','baseline','candidate','delta']
    table('all_17340_costs.csv',costs,fields);table('all_regressions.csv',regressions,fields)
    save('all_30_core_checks.json',cores);save('six_pair_summary.json',summary)
    causal=json.loads((P/'evidence/quality_decision/causal_contrasts.json').read_text('utf-8'))
    assert causal['metric_fields']==json.loads((P/'plan.json').read_text('utf-8'))['cold_metric_fields']
    primary=[dict(track=track,alias=causal['aliases'][track],**row) for track,rows in causal['values'].items() for row in rows]
    assert len(primary)==40
    table('all_40_cold_primary_values.csv',primary,['track','alias','case_id','source','seed','value'])
    source_rows=[dict(source=k,**{alias:v['means'][track] for track,alias in causal['aliases'].items()},
        G=v['G'],E=v['E'],interaction=v['interaction'],total=v['total']) for k,v in causal['sources'].items()]
    table('all_five_source_causal_contrasts.csv',source_rows,['source','C00','C11','C10','C01','G','E','interaction','total'])
    means={track:math.fsum(x['value'] for x in rows)/len(rows) for track,rows in causal['values'].items()}
    fact=dict(H_G=causal['H_G'],positive_G_sources=sum(x['G']>0 for x in causal['sources'].values()),
        source_count=5,means=means,panel_contrasts={k:math.fsum(x[k] for x in causal['sources'].values())/5 for k in ('G','E','interaction','total')},
        all_six_regression_stop=all(x['gate']=='REGRESSION_STOP' for x in summary),quality_summary=summary)
    save('scientific_summary.json',fact)
    owner=json.loads((P/'remote_owner_result.json').read_text('utf-8'))
    obs=json.loads((P/'neural_terminal_observation.json').read_text('utf-8'))
    exitproof=json.loads((P/'independent_current_exit_proof.json').read_text('utf-8'))
    assert len(owner['role_exits'])==32 and all(x['native_exit']==0 and x['natural_exit'] for x in owner['role_exits'])
    assert obs['neural_completion']['native_root_module_hooks']==dict(E=23000,A=1000)
    receipt=dict(status='ARCHIVED_COMPLETED_JSON_NOT_NEW_MEASUREMENT',raw_readback_files=len(readback),lossless_shards=parts,
        canonical_cost_lists_verified=12,rows=len(costs),core_checks=len(cores),source_contrasts=len(source_rows),
        new_model_or_array_or_Q_calls=0,coordinate_archive_wall_seconds=time.monotonic()-started,
        independent_exit_status=exitproof['status'],CUDA_allocated_after_neural_scope=obs['neural_completion']['CUDA_allocated_after_cleanup'],
        zero_allocator_at_scope_exit_certified=False,full_runtime_admission='NOT_CERTIFIED',historical_unknowns='PRESERVED')
    save('archive_result.json',receipt)
    files=[dict(path=str(x),bytes=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in dest.iterdir() if x.is_file()]
    save('archive_manifest.json',dict(files=files,scientific_measurements_recomputed=False))
    print(json.dumps(dict(fact=fact,archive=receipt)))

if __name__=='__main__':main()
