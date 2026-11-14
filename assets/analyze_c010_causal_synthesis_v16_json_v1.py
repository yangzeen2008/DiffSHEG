"""Coordinate completed JSON/hash/scalar evidence; no model, motion array or Q."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
CURRENT=ROOT/'logs/c010_clean_E_edge_CPU_20261109_v1'
OUT=ROOT/'logs/c010_causal_synthesis_v16_JSON_20261109_v1'


def main():
    OUT.mkdir(exist_ok=False)
    bindings=[]
    def read(path,expected=None):
        path=Path(path);raw=path.read_bytes();b=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        if expected is not None:
            assert b['bytes']==expected['bytes'] and b['sha256']==expected['sha256']
        bindings.append(b);return raw
    def save(name,value):
        with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
    def table(name,rows):
        with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    manifest=json.loads(read(CURRENT/'final_delivery_manifest.json'))
    delivered={Path(b['path']).resolve():b for b in manifest['files']}
    readback=json.loads(read(CURRENT/'readback_manifest.json'))
    expected={Path(b['local']).resolve():b['remote'] for b in readback}
    audio=[];stage_audio={}
    paths=sorted((CURRENT/'evidence/edge_controls').glob('*.json'))
    for path in paths:
        if path.name.endswith('_full_E.json'):continue
        j=json.loads(read(path,expected[path.resolve()]))
        r=j['recipient_stage_witnesses'];assert set(r)=={'EE','AA','AE','EA'} and all(len(x)==100 for x in r.values())
        own=all(r['EE'][i]['audio']==r['EA'][i]['audio'] and r['AA'][i]['audio']==r['AE'][i]['audio'] for i in range(100))
        time=all(len({r[k][i]['time'] for k in r})==1 for i in range(100))
        assert own and time
        equal=sum(r['EE'][i]['audio']==r['AA'][i]['audio'] for i in range(100))
        audio.append(dict(case_id=j['case_id'],matched_stages=100,R_A_audio_equal=equal,R_A_audio_different=100-equal,
            same_recipient_across_mediator_sources=own,all_four_stage_time_hashes_match=time))
        stage_audio[j['case_id']]={k:[x['audio'] for x in r[t]] for k,t in [('R','EE'),('A','AA')]}
    assert len(audio)==10
    seed_equal={key:0 for key in ('R','A')}
    for start in (0,1000,2000,3000,4000):
        a=stage_audio['val_chain_%05d_seed_1234'%start];b=stage_audio['val_chain_%05d_seed_4321'%start]
        for key in seed_equal:seed_equal[key]+=sum(x==y for x,y in zip(a[key],b[key]))
    table('all_ten_current_audio_stage_identity_comparisons.csv',audio)
    cost_path=CURRENT/'analysis/all_17340_costs.csv'
    raw=read(cost_path,delivered[cost_path.resolve()])
    costs=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()));assert len(costs)==17340
    rows=[x for x in costs if x['metric'].startswith('native173/amplitude_absolute_error/')
          and any(x['metric'].endswith('/'+arm) for arm in ('left_arm','right_arm'))]
    assert len(rows)==840
    sources=sorted({x['clip'] for x in rows});assert len(sources)==5
    panels=[];source_rows=[]
    pairs=sorted({x['comparison'] for x in rows});assert len(pairs)==6
    spans=('0:10','10:20','20:30','30:40','40:50','50:60','0:60')
    for pair in pairs:
        for arm in ('left_arm','right_arm'):
            for span in spans:
                field='native173/amplitude_absolute_error/'+('full' if span=='0:60' else 'block')+'/'+span+'/gesture_pairwise_rms_radians/'+arm
                selected=[r for r in rows if r['comparison']==pair and r['metric']==field];assert len(selected)==10
                def mean(items,key):
                    values=[float(r[key]) for r in items];assert all(math.isfinite(v) for v in values)
                    return math.fsum(values)/len(values)
                panels.append(dict(comparison=pair,arm=arm,span=span,cases=10,
                    baseline_mean=mean(selected,'baseline'),candidate_mean=mean(selected,'candidate'),delta_mean=mean(selected,'delta')))
                for source in sources:
                    case=[r for r in selected if r['clip']==source];assert len(case)==2
                    source_rows.append(dict(comparison=pair,source=source,arm=arm,span=span,seeds=2,
                        baseline_mean=mean(case,'baseline'),candidate_mean=mean(case,'candidate'),delta_mean=mean(case,'delta')))
    table('all_six_pairs_two_arms_seven_support_means.csv',panels)
    table('all_source_seed_means_same_supports.csv',source_rows)
    plan=json.loads(read(CURRENT/'plan.json'))
    source_evidence=[]
    for name in ('utils/rollout_objectives.py','assets/experimental_rollout_pair_quality_v1.py','utils/c010_arm_screen_metrics.py'):
        source=read(ROOT/name);assert hashlib.sha256(source).hexdigest()==plan['source_bindings'][name]
        ast.parse(source);source_evidence.append(dict(path=name,sha256=hashlib.sha256(source).hexdigest()))
    # Describe distinct original supports; do not create a new score or gate.
    focused={arm:{x['span']:x['delta_mean'] for x in panels if x['comparison']=='EA_vs_EE' and x['arm']==arm}
             for arm in ('left_arm','right_arm')}
    summary=dict(status='COMPLETE_CURRENT_JSON_CAUSAL_SYNTHESIS_INPUT_ANALYSIS_NOT_NEW_QUALITY_MEASUREMENT',
        current_stage_hash_comparisons=sum(x['matched_stages'] for x in audio),
        R_A_nonmediator_audio_equal=sum(x['R_A_audio_equal'] for x in audio),
        R_A_nonmediator_audio_different=sum(x['R_A_audio_different'] for x in audio),
        within_recipient_audio_invariant_to_mediator=True,matched_stage_time_hashes=True,
        cross_seed_audio_equal_stage_pairs_per_endpoint=seed_equal,cross_seed_stage_pairs_per_endpoint=500,
        hash_interpretation='Actual G-entry nonmediator audio byte identity differs; no distance, sensitivity or causal effect of this path has been measured',
        amplitude_scalar_rows_reorganized=840,panel_support_means=84,source_support_means=420,
        B01_vs_B00_original_support_deltas=focused,
        geometry=dict(original_pairs='All ordered pairs including self',full_T=60,blocks=6,block_n=10,
            full_ordered_pairs=3600,within_block_ordered_pairs=600,cross_block_ordered_pairs=3000,
            exact_squared_amplitude_identity='A_full^2 = sum_b A_b^2/36 + sum_cross d_SO3^2/(3600*J)',
            limitation='5/6 is only a pair-count fraction, not an energy, error or causal contribution. abs(sqrt(P)-sqrt(T)) does not commute with block averaging; absolute errors cannot recover signed amplitudes or cross-block energies.'),
        source_formula_bindings=source_evidence,original_H_Q_or_quality_gates_changed=False,
        new_model_motion_array_GT_or_metric_or_Q_calls=0,remote_actions=0,
        primary_universal_refutation='PRESERVED_04000_COUNTEREXAMPLE',
        current_runtime_scope='NOT_CERTIFIED_32MiB_ALLOCATED_RESERVED_PRESERVED',
        naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED')
    assert not any(k in sys.modules for k in ('torch','numpy','scipy'))
    save('current_evidence_analysis.json',summary)
    save('input_bindings.json',dict(kind='CURRENT_COMPLETED_JSON_SCALARS_AND_FROZEN_SOURCE_ONLY',files=bindings))
    print(json.dumps(dict(status=summary['status'],audio_diff_stages=summary['R_A_nonmediator_audio_different'],
        seed_audio_equal=seed_equal,B01_left_original_supports=focused['left_arm'],new_measurements=0)))

if __name__=='__main__':main()
