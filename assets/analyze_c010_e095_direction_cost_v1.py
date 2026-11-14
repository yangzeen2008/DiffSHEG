"""Normalize saved jerk-update direction/strength, then score two fixed outputs.

No neural calls, fitting, altered motion, target-based selection, or old E9
profile recomputation. One already-open label source is read after scope freeze.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
STEP=ROOT/'logs/c010_e095_step_accumulation_CPU_20261102'
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
OUT=ROOT/'logs/c010_e095_direction_cost_CPU_20261102'
OLD_METRICS=ROOT/'logs/c010_E32_authorized_single_20261026T060759Z/quality_actual/paired_metrics_v1.json'
OLD_PROTOCOL=ROOT/'logs/c010_E32_state_history_20261026/enabled_protocol_v1.json'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Exclusive one saved-direction/cost readout'
    began=time.monotonic()
    import numpy as np
    import psutil
    assert read(STEP/'independent_readback_v1.json')['status']=='PASS'
    source=read(SOURCE/'protocol_v1.json');q=read(OLD_PROTOCOL)
    label_binding=next(b for b in q['data']['development'][0]['label_bindings_copied_from_manifest'] if b['identity']==source['case'])
    from utils import c010_arm_screen_metrics as metric
    paths=[Path(__file__),STEP/'node_energies_v1.json',STEP/'step_energy_identity_v1.json',STEP/'actual_nodes_v1.npz',
        STEP/'final_handoff_v1.json',SOURCE/'final_handoff_v1.json',OLD_METRICS,OLD_PROTOCOL,
        ROOT/'utils/c010_arm_screen_metrics.py',ROOT/'utils/c010_arm_screen_gate.py']+[ROOT/x for x in metric.FROZEN_MATH]
    bindings=[binding(p) for p in paths]+[label_binding]
    for b in bindings:assert binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')}
    old=read(OLD_METRICS)['cases'][0];assert {k:old[k] for k in source['case']}==source['case']
    OUT.mkdir()
    save('plan_v1.json',dict(status='FROZEN_BEFORE_DIRECTION_NORMALIZATION_AND_LABEL_PAYLOAD',inputs=bindings,case=source['case'],label_binding=label_binding,
        step_scope='All3 models x4 windows x50 actual steps, all11 previous regions and existing phases; all5 ten-step blocks',
        definition='A=sum E_before,S=sum||deltaJ||^2,T=sum dot(J_before,deltaJ); r=sqrt(S/A),cos=T/sqrt(A*S); normalized net energy change = r^2+2*r*cos',
        interpretation='Stacked actual time steps in one block, not cosine of a parameter gradient or SO3 angular step and not a causal split of endpoint cost',
        primaries=[dict(window=3,region='RArm',block='1:10'),dict(window=3,region='RArm1',block='1:10'),dict(window=3,region='RHand',block='31:40'),dict(window=3,region='RHand',block='41:50')],
        selection='Regions/phases exposed in preceding analysis; all other windows/sides/blocks retained, no gain/time search',
        cost_scope='Exactly2 already-completed E14 committed60 outputs, original frozen native173/segment64/world52 producer. Reuse original E9 baseline profile, never compute it again.',
        label_scope='One already-open Wayne111 seed1234 label JSON; load once in analysis, independent audit may reread the same source. No new label sources or future data.',
        label_order='All three fixed actual final outputs decoded and hashed before this label payload is opened; no modified motion or candidate selection',
        output_checks='Old E9 capture hash, target/stat/skeleton hash and conditions/noise fingerprints; compare all289 original costs without changing thresholds',
        quality_boundary='Single exposed TRAIN case only; five old5percent indicators descriptive, never full8-source/16-case gate or protected-coordinate claim',
        model_calls=0,new_sampling=0,parameter_updates=0,CPU_seconds=120,RSS_cap_bytes=2<<30,output_bytes_cap=32<<20,queued_actions=[]))
    def budget():assert time.monotonic()-began<120 and psutil.Process().memory_info().rss<2<<30
    n=read(STEP/'node_energies_v1.json')['records'];s=read(STEP/'step_energy_identity_v1.json')['records']
    nodes={tuple(r[k] for k in ('model','window','phase','region','node')):r['energy'] for r in n}
    grouped={};normalized=[]
    for r in s:
        key=tuple(r[k] for k in ('model','window','phase','region'));a=nodes[key+(r['step']-1,)];b=nodes[key+(r['step'],)]
        squared=r['jerk_increment_self'];dot=r['jerk_increment_alignment']/2
        radius=math.sqrt(squared/a) if a>0 else None
        cosine=dot/math.sqrt(a*squared) if a>0 and squared>0 else None
        assert cosine is None or -1-1e-10<=cosine<=1+1e-10
        ratio=(b-a)/a if a>0 else None
        if radius is not None and cosine is not None:assert math.isclose(ratio,radius*radius+2*radius*cosine,rel_tol=1e-9,abs_tol=1e-11)
        normalized.append(dict(**{k:r[k] for k in ('model','window','phase','region','step')},energy_before=a,energy_after=b,
            increment_energy=squared,dot=dot,relative_increment=radius,cosine=cosine,normalized_energy_change=ratio))
        grouped.setdefault(key,[]).append(normalized[-1])
    blocks=[];lookup={}
    for key,values in grouped.items():
        for start in (0,10,20,30,40):
            selected=[r for r in values if start<r['step']<=start+10]
            a=math.fsum(r['energy_before'] for r in selected);ss=math.fsum(r['increment_energy'] for r in selected);t=math.fsum(r['dot'] for r in selected)
            r=math.sqrt(ss/a);c=t/math.sqrt(a*ss);change=math.fsum(r['energy_after']-r['energy_before'] for r in selected)/a
            assert math.isclose(change,r*r+2*r*c,rel_tol=1e-9,abs_tol=1e-11)
            row=dict(zip(('model','window','phase','region'),key));row.update(start_step=start+1,stop_step=start+10,
                before_energy_sum=a,increment_energy_sum=ss,dot_sum=t,relative_increment=r,cosine=c,normalized_energy_change=change)
            blocks.append(row);lookup[key+(start,)]=row
    comparisons=[]
    for model in ('control','low_lr'):
        for key,b in lookup.items():
            if key[0]!='e9':continue
            c=lookup[(model,)+key[1:]]
            comparisons.append(dict(model=model,window=key[1],phase=key[2],region=key[3],start_step=key[4]+1,stop_step=key[4]+10,
                baseline_relative_increment=b['relative_increment'],candidate_relative_increment=c['relative_increment'],relative_increment_delta=c['relative_increment']-b['relative_increment'],
                baseline_cosine=b['cosine'],candidate_cosine=c['cosine'],cosine_delta=c['cosine']-b['cosine'],
                baseline_normalized_energy_change=b['normalized_energy_change'],candidate_normalized_energy_change=c['normalized_energy_change']))
    assert len(normalized)==11550 and len(blocks)==1155 and len(comparisons)==770
    save('normalized_step_rows_v1.json',dict(records=normalized));save('normalized_blocks_v1.json',dict(records=blocks))
    save('direction_result_v1.json',dict(status='SAVED_JERK_UPDATE_DIRECTION_AND_RELATIVE_STRENGTH_COMPLETE',comparisons=comparisons,
        model_calls=0,parameter_updates=0,labels_read=0,queued_actions=[]))
    budget()
    # Fixed genuine committed outputs are decoded before opening label payload.
    with np.load(STEP/'actual_nodes_v1.npz',allow_pickle=False) as z:
        committed={m:np.concatenate((z[m][0,50,:30],*[z[m][w,50,20:30] for w in (1,2,3)]),axis=0) for m in ('e9','control','low_lr')}
    assert metric._array_sha(committed['e9'].astype(np.float64))==old['baseline']['capture_sha256']
    capture_hashes={m:metric._array_sha(v.astype(np.float64)) for m,v in committed.items()}
    label=read(label_binding['path'])
    assert label['schema']=='c010_arm_zero_update_labels_v1' and label['origin']=='prospective_capture' and label['identity']==source['case']
    metrics={'e9':old['baseline']};outputs=[]
    for m in ('control','low_lr'):
        budget();r=metric.produce(committed[m],np.asarray(label['target']),{k:np.asarray(v) for k,v in label['statistics'].items()},label['source'],
            conditions_sha256=old['baseline']['conditions_sha256'],noise_sha256=old['baseline']['noise_sha256'])
        assert r['capture_sha256']==capture_hashes[m] and r['target_sha256']==old['baseline']['target_sha256']
        assert r['measurement_definition']==old['baseline']['measurement_definition'];metrics[m]=r
    save('saved_output_profiles_v1.json',dict(status='TWO_NEW_FIXED_OUTPUT_PROFILES_ONE_OLD_BASELINE_NOT_FULL_GATE',identity=source['case'],
        profiles=metrics,old_baseline_binding=binding(OLD_METRICS),analysis_label_payload_reads=1,unique_existing_label_sources=1,
        new_metric_producer_calls=2,new_model_calls=0,parameter_updates=0))
    costs=[];core=[];counts={}
    for m in ('control','low_lr'):
        rows=[]
        for family in ('native173','segment_errors','world_hand_errors'):
            b=metrics['e9'][family];c=metrics[m][family];assert set(b)==set(c)
            for k in sorted(b):rows.append(dict(model=m,family=family,metric=k,baseline=b[k],candidate=c[k],delta=c[k]-b[k],increased=c[k]>b[k]))
        assert len(rows)==289;costs+=rows;counts[m]={family:sum(r['increased'] and r['family']==family for r in rows) for family in ('native173','segment_errors','world_hand_errors')}
        for side in ('left_arm','right_arm'):
            jerk=lambda x:math.sqrt(metrics[x]['self_motion']['gesture_jerk/interior/'+side]['prediction_energy'])
            amp=lambda x:metrics[x]['native173']['amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/'+side]
            for tag,get,unit in [('jerk_RMS_'+side,jerk,'rad/s^3'),('amplitude_absolute_GT_error_'+side,amp,'rad')]:
                a,b=get('e9'),get(m);core.append(dict(model=m,metric=tag,unit=unit,baseline=a,candidate=b,percent_change=100*(b/a-1) if a else None,
                    old5percent_benefit=a>0 and b<=.95*a))
        pose=lambda x:math.sqrt(math.fsum(metrics[x]['native173']['component_mse/gesture_pose/full/'+side] for side in ('left_arm','right_arm'))/2)
        a,b=pose('e9'),pose(m);core.append(dict(model=m,metric='combined_arm_pose_RMS',unit='rad',baseline=a,candidate=b,percent_change=100*(b/a-1),old5percent_benefit=b<=.95*a))
    save('all_original_cost_comparisons_v1.json',dict(records=costs))
    import torch
    assert not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules)
    for b in bindings:assert binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')}
    result=dict(status='COMPLETE_SAVED_DIRECTION_AND_FIXED_OUTPUT_COSTS_NOT_REPAIR',core=core,strict_cost_increases=counts,
        indicator5percent_counts={m:sum(r['model']==m and r['old5percent_benefit'] for r in core) for m in ('control','low_lr')},
        all289_costs_per_candidate_preserved=True,full_quality_gate_evaluated=False,old_quality_STOP=True,
        seconds=time.monotonic()-began,model_calls=0,new_sampling=0,parameter_updates=0,analysis_label_payload_reads=1,unique_existing_label_sources=1,queued_actions=[])
    save('direction_cost_result_v1.json',result)
    assert sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<32<<20
    print(json.dumps(dict(core=core,cost_increases=counts,seconds=result['seconds'],direction_primaries=[r for r in comparisons if r['model']=='control' and r['window']==3 and r['phase']=='conditioned_interior' and
        ((r['region'] in ('RArm','RArm1') and r['start_step']==1) or (r['region']=='RHand' and r['start_step'] in (31,41)))]),ensure_ascii=False))


if __name__=='__main__':main()
