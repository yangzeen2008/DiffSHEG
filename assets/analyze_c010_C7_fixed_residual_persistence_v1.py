"""Join already published scalar costs on pre-C7 counterexamples.

No model, array loading, trajectory measurement, evaluator or runtime import.
This is descriptive finite-panel analysis, not causal or independent evidence.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2'
NEW=ROOT/'logs/c010_C7_real_20261107_single_v1'
ATLAS=ROOT/'logs/c010_A_residual_atlas_CPU_20261107_v1'
OUT=ROOT/'logs/c010_C7_fixed_residual_persistence_CPU_20261107_v1'
INPUTS={}


def binding(p):
    p=Path(p).resolve();b=p.read_bytes()
    return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def read(p,expected=None):
    p=Path(p).resolve();b=binding(p)
    assert b['bytes']<=4*1024*1024,'JSON-only bounded input'
    if expected is not None:assert b==expected
    INPUTS[str(p)]=b
    return json.loads(p.read_text(encoding='utf-8'))


def key(row):return row['clip'],row['seed'],row['metric']


def costs(index,name):
    ref=index['comparisons'][name]['all_cost_differences']
    assert ref['storage']=='bounded_lossless_JSON_shards_v1' and ref['length']==2890
    rows=[]
    for part in ref['parts']:rows.extend(read(part['path'],part))
    assert len(rows)==2890 and len({key(r) for r in rows})==2890
    assert all(math.isfinite(r[k]) for r in rows for k in ('baseline','candidate','delta'))
    assert all(r['candidate']-r['baseline']==r['delta'] for r in rows)
    return {key(r):r for r in rows}


def family(m):
    if m.startswith('native173/amplitude_absolute_error'):return 'local_amplitude'
    if m.startswith('native173/component_mse/gesture_pose'):return 'local_pose'
    if m.startswith('world_hand_errors/position_RMS_error_cm'):return 'world_position'
    if m.startswith(('world_hand_errors/pairwise_RMS','world_hand_errors/max_pairwise')):return 'world_amplitude'
    if m.startswith('world_hand_errors/jerk_RMS'):return 'world_jerk_GT_error'
    return 'other_retained_costs'


def summarize(rows):
    masks=Counter(''.join(t for t in ('A','B','C7') if r['deltas'][t]>0) or 'none' for r in rows)
    a={i for i,r in enumerate(rows) if r['deltas']['A']>0}
    c={i for i,r in enumerate(rows) if r['deltas']['C7']>0}
    return dict(coordinates=len(rows),regressions={t:sum(r['deltas'][t]>0 for r in rows) for t in ('A','B','C7')},
        exact_regressing_track_sets=dict(masks),all_three_regress=masks['ABC7'],
        A_and_C7_regress=len(a&c),A_regress_C7_no_worse=len(a-c),A_no_worse_C7_regress=len(c-a))


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    assert not OUT.exists(),'No overwrite or automatic rerun'
    old=read(OLD/'quality_decision/index.json');new=read(NEW/'quality_decision/index.json')
    consumer=read(NEW/'quality_decision/consumer_status.json')
    assert consumer['status']=='JSON_DECISION_CONSUMER_COMPLETED' and consumer['error'] is None
    prior_completion=read(ATLAS/'completion_v1.json')
    prior_examples=next(b for b in prior_completion['artifact_bindings'] if Path(b['path']).name=='fixed_counterexamples_v1.json')
    examples=read(prior_examples['path'],prior_examples)
    prior_atlas=next(b for b in prior_completion['artifact_bindings'] if Path(b['path']).name=='all_sources_atlas_v1.json')
    atlas=read(prior_atlas['path'],prior_atlas)
    assert len(examples['examples'])==6 and len(atlas['sources'])==5
    maps={'A':costs(old,'A_vs_E9'),'B':costs(old,'B_vs_E9'),'C7':costs(new,'C7_vs_E9')}
    assert maps['A'].keys()==maps['B'].keys()==maps['C7'].keys()
    joined=[]
    for k in sorted(maps['A']):
        rr={t:maps[t][k] for t in maps}
        assert rr['A']['baseline']==rr['B']['baseline']==rr['C7']['baseline']
        joined.append(dict(clip=k[0],seed=k[1],metric=k[2],family=family(k[2]),baseline=rr['A']['baseline'],
            candidates={t:rr[t]['candidate'] for t in maps},deltas={t:rr[t]['delta'] for t in maps}))
    total=summarize(joined)
    assert total['regressions']==dict(A=1047,B=1081,C7=1056)
    bykey={key(r):r for r in joined}
    fixed=[]
    for ex in examples['examples']:
        values=[bykey[(ex['source_key'],seed,ex['metric'])] for seed in (1234,4321)]
        assert all(v['deltas']['A']==next(r['delta'] for r in ex['values'] if r['seed']==v['seed']) for v in values)
        fixed.append(dict(source_key=ex['source_key'],recording_clip=ex['recording_clip'],metric=ex['metric'],
            category=ex['category'],values=values,
            both_seeds_regress={t:all(v['deltas'][t]>0 for v in values) for t in maps}))
    # Only display C7 energies for the same five sources, two seeds and arm fields
    # already recorded by the old atlas. Do not measure motion again.
    manifest=read(NEW/'metric_only_result.json');assert len(manifest['cases'])==10
    packets={}
    for entry in manifest['cases']:
        assert entry['track']=='C7_group'
        b=binding(entry['path']);assert b['sha256']==entry['sha256']
        packets[entry['case_id']]=read(entry['path'],b)['metrics']
    jerk=[]
    for src in atlas['sources']:
        for case in src['cases']:
            p=packets[f"{src['source_key']}_seed_{case['seed']}"]
            arms={}
            for side in ('left_arm','right_arm'):
                field='gesture_jerk/interior/'+side
                prior=case['stored_motion_RMS'][field]
                energy=p['self_motion'][field]
                e9=prior['E9_RMS'];c7=math.sqrt(energy['prediction_energy'])
                assert math.sqrt(energy['target_energy'])==prior['GT_RMS']
                arms[side]=dict(E9_RMS=e9,A_RMS=prior['A_RMS'],C7_RMS=c7,
                    A_change_percent=prior['change_percent'],C7_change_percent=100*(c7/e9-1))
            jerk.append(dict(clip=src['source_key'],recording_clip=src['recording_clip'],seed=case['seed'],arms=arms))
    result=dict(schema='c010_C7_fixed_residual_persistence_v1',status='COMPLETE_POSTHOC_EXISTING_SCALAR_JOIN',
        question='Do pre-C7 named cold/late/amplitude/position counterexamples persist across A, B and C7?',
        scope='No new atlas, selector search, trajectory measurement or quality evaluation',
        total=total,
        by_family={f:summarize([r for r in joined if r['family']==f]) for f in sorted({r['family'] for r in joined})},
        by_source={s:summarize([r for r in joined if r['clip']==s]) for s in sorted({r['clip'] for r in joined})},
        fixed_prior_examples=fixed,source_arm_jerk_display=jerk,
        limits=['Correlated costs; not independent observations or significance',
            'Common deterioration is not proof of a common causal mechanism',
            'Absolute amplitude error has no over/under-amplitude correction sign',
            'No causal time-of-formation or inference-available correction signal identified',
            'No factorial interaction identified; no D arm queued',
            'Inherited fixed-zero-root diagnostic FK; no naturalness measurement'],
        numerical_gates_changed=False,default_promotion=False,automatic_retry=False,queue=[])
    assert not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules)
    assert all(binding(b['path'])==b for b in INPUTS.values())
    OUT.mkdir()
    save('result_v1.json',result)
    save('all_2890_joined_coordinates_v1.json',dict(rows=joined,no_rows_dropped=True))
    save('completion_v1.json',dict(status=result['status'],input_bindings=list(INPUTS.values()),
        source_binding=binding(Path(__file__)),inputs_unchanged=True,existing_cost_rows_read=8670,
        joined_coordinates=2890,prior_fixed_examples=6,C7_existing_metric_packets_read=10,
        model_calls=0,optimizer_updates=0,VJPs=0,new_generation=0,new_motion_measurements=0,
        quality_evaluator_calls=0,array_or_weight_loads=0,queue=[],
        artifact_bindings=[binding(OUT/n) for n in ('result_v1.json','all_2890_joined_coordinates_v1.json')]))
    print(json.dumps(dict(total=total,by_family=result['by_family'],by_source=result['by_source'],
        fixed=[dict(metric=x['metric'],both=x['both_seeds_regress'],
            deltas=[v['deltas'] for v in x['values']]) for x in fixed],
        lawrence_jerk=[j for j in jerk if j['clip']=='val_chain_04000']),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
