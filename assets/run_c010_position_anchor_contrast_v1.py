"""All16 fixed orientation-only controls versus saved both-anchor K.

Separate narrower protocol after stopped two-factor panel. Reuses available O
arrays, constructs remaining O analytically, never retries position optimization.
All controls close before any new label parse. Partial protection never promoted.
"""
import argparse
import io
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,OUT as FINITE,context,read,binding,verified
OLD=ROOT/'logs/c010_hand_factor_panel_CPU_20261031'
FIRST=ROOT/'logs/c010_hand_constraint_factors_Kstart_CPU_20261031'
OUT=ROOT/'logs/c010_position_anchor_contrast_CPU_20261031'


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def generate():
    assert not OUT.exists(),'Exclusive analytic conditional-position contrast'
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    started=time.monotonic()
    def budget():assert time.monotonic()-started<60 and psutil.Process().memory_info().rss<512<<20
    gen,sources,headers,names,stats,mean,std,fk,C=context();assert len(gen['cases'])==16
    stopped=read(OLD/'generation_failure_v1.json');assert not (OLD/'generation_result_v1.json').exists()
    assert not list(OLD.glob('case_*/scoring_result_v1.json'))
    reused={0:read(FIRST/'generation_result_v1.json')['outputs']['orientation_only']['binding']}
    for i in range(1,16):
        p=OLD/f'case_{i:02d}/generation_result_v1.json'
        if p.exists():reused[i]=read(p)['outputs']['orientation_only']['binding']
    assert set(reused)==set(range(8)),'Expected stopped-panel prefix, no quality-based source choice'
    paths=[Path(__file__),OLD/'plan_v1.json',OLD/'generation_failure_v1.json',
        ROOT/'assets/probe_c010_hand_constraint_factors_Kstart_v1.py',
        ROOT/'assets/repair_c010_reference_hand_pose_finite_v1.py',
        ROOT/'utils/c010_arm_screen_metrics.py',ROOT/'utils/c010_es_control_evaluation.py',
        RUN/'enabled_protocol_v1.json',RUN/'actual_run/generation_result_v1.json',FINITE/'generation_result_v1.json',
        FIRST/'scoring_result_v1.json']
    paths += [RUN/f'actual_run/case_{i:02d}_metrics_v1.json' for i in range(16)]
    paths += [FINITE/f'case_{i:02d}_metrics_v1.json' for i in range(16)]
    inputs=[binding(p) for p in paths]+list(stats.values())+[c['arrays_binding'] for c in gen['cases']]+list(reused.values())
    for b in inputs:budget();verified(b)
    OUT.mkdir()
    save('plan_v1.json',dict(status='ALL16_CONDITIONAL_POSITION_ANCHOR_DIAGNOSTIC',inputs=inputs,
        identities=[c['identity'] for c in gen['cases']],old_two_factor_panel='STOP retained, not resumed or relabeled complete',
        question='With hand orientation held at R, does adding R hand position improve or worsen GT local arm pose?',
        comparator='saved K(both anchors) versus fixed analytic O(orientation only); no S-only inference or full interaction claim',
        reused_O_indices=list(range(8)),new_analytic_O_indices=list(range(8,16)),
        formula='same exact four-factor equal-error orientation correction as completed case0; no optimizer/weights/seed choice',
        all16_required_before_scoring=True,discovery_source='1_wayne_0_111_111; already-exposed development support, not independent confirmation',
        scoring='reuse case0 O score; one old opened label each for cases1..15,15 new O metric records; K/A/R scores reused',
        generation_CPU_seconds=60,generation_RSS_bytes=512<<20,scoring_CPU_seconds=180,scoring_RSS_bytes=1<<30,
        output_bytes=16<<20,position_optimizer_calls=0,never_promote_partial_protection=True,
        no_new_reference_selected=True,new_models=0,new_samples=0,AD=0,model_parameter_updates=0,queued_actions=[]))
    cases=[];checks=[]
    active=[3*names.index(s+n)+k for s in ('L','R') for n in ('Shoulder','Arm','Arm1','Hand') for k in range(3)]
    protected=np.setdiff1d(np.arange(192),active)
    def qworld(aa,source):
        local=[Rotation.identity(60) for n in source['nodes']]
        for j,n in enumerate(source['joint_nodes']):local[n]=Rotation.from_rotvec(aa[:,j])
        w=[]
        for i,n in enumerate(source['nodes']):w.append(local[i] if n['parent']<0 else w[n['parent']]*local[i])
        return w
    try:
        for i,case in enumerate(gen['cases']):
            budget();source=sources[case['identity']['clip']]
            with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:R,A=(z[t+'_committed'][0] for t in ('reference','composite'))
            ar,aa=[(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3) for x in (R,A)]
            lr,wr,pr=fk(ar,source);la,wa,pa=fk(aa,source)
            if i in reused:
                with np.load(io.BytesIO(verified(reused[i])),allow_pickle=False) as z:O=z['offline_committed']
                ob=reused[i]
            else:
                ao=aa.copy()
                for side in ('L','R'):
                    ids=[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')];nodes=[source['joint_nodes'][j] for j in ids]
                    desired=C@la[:,nodes]@C.T;prefix=[];rot=np.tile(np.eye(3),(60,1,1))
                    for j in range(4):rot=rot@desired[:,j];prefix.append(rot)
                    parent=wr[:,source['nodes'][nodes[0]]['parent']]
                    target=parent.transpose(0,2,1)@wr[:,nodes[-1]]
                    d=Rotation.from_matrix(target@prefix[-1].transpose(0,2,1)).as_rotvec()
                    corrected=[Rotation.from_rotvec((j+1)*d/4).as_matrix()@prefix[j] for j in range(4)]
                    full=np.stack([corrected[0]]+[corrected[j-1].transpose(0,2,1)@corrected[j] for j in range(1,4)],axis=1)
                    ao[:,ids]=Rotation.from_matrix((C.T@full@C).reshape(-1,3,3)).as_rotvec().reshape(60,4,3)
                O=A.astype(np.float64);O[:,active]=((ao.reshape(60,141)-mean)/std)[:,active]
                p=OUT/f'case_{i:02d}_orientation_only_v1.npz';np.savez_compressed(p,offline_committed=O);ob=binding(p)
            assert O.shape==(60,192) and np.isfinite(O).all() and np.array_equal(O[:,protected],R[:,protected])
            ao=(O[:,:141]*std+mean).reshape(60,47,3);wo=qworld(ao,source)
            for side in ('L','R'):
                ids=[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')];nodes=[source['joint_nodes'][j] for j in ids]
                worldO=C@wo[nodes[-1]].as_matrix()@C.T
                ori=Rotation.from_matrix(wr[:,nodes[-1]].transpose(0,2,1)@worldO).magnitude()
                assert ori.max()<=1e-9
                desired=C@la[:,nodes]@C.T;product=np.tile(np.eye(3),(60,1,1))
                for j in range(4):product=product@desired[:,j]
                parent=wr[:,source['nodes'][nodes[0]]['parent']];target=parent.transpose(0,2,1)@wr[:,nodes[-1]]
                lower=Rotation.from_matrix(target@product.transpose(0,2,1)).magnitude()**2/4
                errors=(Rotation.from_rotvec(aa[:,ids].reshape(-1,3)).inv()*Rotation.from_rotvec(ao[:,ids].reshape(-1,3))).magnitude().reshape(60,4)
                assert np.max(np.abs(np.sum(errors**2,axis=1)-lower))<1e-10
                checks.append(dict(index=i,side=side,max_orientation_to_R_rad=float(ori.max()),max_objective_lower_bound_gap=float(np.max(np.abs(np.sum(errors**2,axis=1)-lower)))))
            cases.append(dict(index=i,identity=case['identity'],reused=(i in reused),output=ob))
        for b in inputs:budget();verified(b)
        assert len(cases)==16 and len(checks)==32 and 'torch' not in sys.modules
        save('generation_result_v1.json',dict(status='ALL16_ANALYTIC_ORIENTATION_CONTROLS_COMPLETE',cases=cases,checks=checks,
            new_arrays=8,reused_arrays=8,labels=0,optimizer_calls=0,new_models=0,AD=0,
            protected_values_checked=16*60*168,orientation_frame_checks=1920,
            seconds=time.monotonic()-started,queued_actions=[]))
        print(json.dumps(dict(status='ALL16_ANALYTIC_CONTROLS_COMPLETE',seconds=time.monotonic()-started)))
    except Exception as exc:
        save('generation_failure_v1.json',dict(status='ANALYTIC_CONTRAST_STOP',error=repr(exc),completed_cases=cases,labels=0,queued_actions=[]));raise


def score():
    import numpy as np
    import psutil
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_screen_metrics import produce
    assert not (OUT/'generation_failure_v1.json').exists() and not (OUT/'scoring_result_v1.json').exists()
    g=read(OUT/'generation_result_v1.json');p=read(OUT/'plan_v1.json')
    assert g['status']=='ALL16_ANALYTIC_ORIENTATION_CONTROLS_COMPLETE' and len(g['cases'])==16
    for b in p['inputs']:verified(b)
    for c in g['cases']:verified(c['output'])
    started=time.monotonic()
    def budget():assert time.monotonic()-started<180 and psutil.Process().memory_info().rss<1<<30
    receipts=[];reader=BoundInputs(read(RUN/'enabled_protocol_v1.json'),check_budget=budget,read_receipt=receipts.append)
    basegen=read(RUN/'actual_run/generation_result_v1.json');metrics=[]
    first=read(FIRST/'scoring_result_v1.json');assert first['identity']==g['cases'][0]['identity']
    metrics.append(dict(index=0,identity=first['identity'],reused=True,metrics=first['metrics']['orientation_only']))
    try:
        for i in range(1,16):
            budget();case=g['cases'][i];base=basegen['cases'][i];assert case['identity']==base['identity']
            with np.load(io.BytesIO(verified(case['output'])),allow_pickle=False) as z:O=z['offline_committed']
            label=reader.development_label(case['identity'])
            m=produce(O,label['target'],label['statistics'],label['source'],conditions_sha256=base['conditions_sha256'],noise_sha256=base['noise_sha256'])
            old=read(RUN/f'actual_run/case_{i:02d}_metrics_v1.json')['tracks']['reference'];assert m['target_sha256']==old['target_sha256']
            row=dict(index=i,identity=case['identity'],reused=False,metrics=m);metrics.append(row)
            save(f'case_{i:02d}_metrics_v1.json',row)
            print(json.dumps(dict(scored=i,labels=reader.payload_reads)),flush=True)
        for b in p['inputs']:budget();verified(b)
        save('scoring_result_v1.json',dict(status='ALL16_ORIENTATION_CONTROL_SCORES_COMPLETE_NO_REPAIR_ADMISSION',cases=metrics,
            labels=reader.payload_reads,new_metrics=15,reused_metrics=1,label_receipts=receipts,old_full_rescores=0,
            new_models=0,model_parameter_updates=0,seconds=time.monotonic()-started,queued_actions=[]))
    except Exception as exc:
        save('scoring_failure_v1.json',dict(status='ANALYTIC_CONTROL_SCORING_STOP',error=repr(exc),completed_records=len(metrics),
            labels_read=reader.payload_reads,queued_actions=[]));raise


def aggregate():
    from utils.c010_es_control_evaluation import _core,_costs
    score=read(OUT/'scoring_result_v1.json');rows=[];clips=[];seeds={};comparison={}
    E=lambda m:math.fsum(m['native173']['component_mse/gesture_pose/full/'+s] for s in ('left_arm','right_arm'))/2
    for case in score['cases']:
        i=case['index'];identity=case['identity'];o=case['metrics'];old=read(RUN/f'actual_run/case_{i:02d}_metrics_v1.json')['tracks']
        k=read(FINITE/f'case_{i:02d}_metrics_v1.json')['metrics'];assert o['target_sha256']==k['target_sha256']==old['reference']['target_sha256']
        er,ea,ek,eo=map(E,(old['reference'],old['composite'],k,o))
        rows.append(dict(index=i,identity=identity,discovery=(i==0),pose_MSE=dict(R=er,A=ea,K=ek,O=eo),
            adding_position_given_orientation_MSE=ek-eo,
            orientation_control_relative_K_pose_RMS_change=math.sqrt(eo/ek)-1))
        clip,seed=identity['clip'],identity['seed']
        if clip not in clips:clips.append(clip);seeds[clip]=[]
        seeds[clip].append(seed);comparison[clip,seed]=dict(baseline=old['reference'],candidate=o,protected_values_equal=True)
    assert len(rows)==16 and len(clips)==8 and all(len(v)==2 for v in seeds.values())
    sources=[]
    for clip in clips:
        rr=[r for r in rows if r['identity']['clip']==clip]
        avg=lambda key:math.fsum(r['pose_MSE'][key] for r in rr)/2
        sources.append(dict(clip=clip,speaker_id=rr[0]['identity']['source_speaker_id'],discovery_source=(clip==clips[0]),
            pose_MSE={key:avg(key) for key in ('R','A','K','O')},
            adding_position_MSE=math.fsum(r['adding_position_given_orientation_MSE'] for r in rr)/2,
            position_hurts_both_seeds=all(r['adding_position_given_orientation_MSE']>0 for r in rr),
            position_helps_both_seeds=all(r['adding_position_given_orientation_MSE']<0 for r in rr),
            opposite_signs=rr[0]['adding_position_given_orientation_MSE']*rr[1]['adding_position_given_orientation_MSE']<0))
    regressions,differences=_costs(comparison,'baseline','candidate');assert len(differences)==4624
    save('all_original_R_cost_differences_v1.json',dict(regressions=regressions,all_cost_differences=differences))
    summary=dict(source_count=8,case_count=16,position_hurts_cases=sum(r['adding_position_given_orientation_MSE']>0 for r in rows),
        position_helps_cases=sum(r['adding_position_given_orientation_MSE']<0 for r in rows),
        position_hurts_both_seed_sources=sum(s['position_hurts_both_seeds'] for s in sources),
        position_helps_both_seed_sources=sum(s['position_helps_both_seeds'] for s in sources),
        seed_sign_disagreement_sources=sum(s['opposite_signs'] for s in sources),
        non_discovery_position_hurts_both_seed_sources=sum(s['position_hurts_both_seeds'] for s in sources if not s['discovery_source']),
        mean_pose_MSE={key:math.fsum(s['pose_MSE'][key] for s in sources)/8 for key in ('R','A','K','O')})
    save('result_v1.json',dict(status='ALL16_CONDITIONAL_POSITION_CONTRAST_COMPLETE_NOT_FULL_FACTORIAL_OR_REPAIR',
        summary=summary,cases=rows,sources=sources,orientation_control_R_quality_readout=dict(core=_core(comparison,clips,seeds),
            regressions=len(regressions),by_profile={p:sum(d['delta']>0 for d in differences if d['metric'].startswith(p+'/')) for p in ('native173','segment_errors','world_hand_errors')}),
        old_two_factor_panel_status='STOP',independent_confirmation=False,never_promote_partial_protection=True,
        labels_new=15,new_metric_records=15,reused_metric_records=1,new_models=0,model_parameter_updates=0,queued_actions=[]))
    assert sum(p.stat().st_size for p in OUT.iterdir())<16<<20
    print(json.dumps(dict(summary=summary,sources=sources),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['generate','score','aggregate'],required=True)
    dict(generate=generate,score=score,aggregate=aggregate)[p.parse_args().mode]()
