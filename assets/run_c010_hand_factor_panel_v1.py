"""Fixed remaining15 opened-case projection-factor panel, no training or choice.

Case0 is reused, not regenerated/rescored. All new captures and quaternion audits
must finish before the separate score mode may parse any development label.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,OUT as FINITE,read,binding,verified
OUT=ROOT/'logs/c010_hand_factor_panel_CPU_20261031'
DISCOVERY=ROOT/'logs/c010_hand_constraint_factors_Kstart_CPU_20261031'
WORKER=ROOT/'assets/c010_hand_factor_panel_worker_v1.py'
AUDITOR=ROOT/'assets/c010_hand_factor_panel_audit_v1.py'


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def child(script,args,*,deadline,logname):
    remaining=deadline-time.monotonic();assert remaining>0,'Fixed panel deadline'
    p=subprocess.run([sys.executable,'-B','-X','utf8',str(script),*args],cwd=ROOT,
        capture_output=True,text=True,encoding='utf8',timeout=remaining,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    assert len(p.stdout)+len(p.stderr)<1<<20
    save(logname,dict(script=binding(script),args=args,exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
    assert p.returncode==0,dict(script=str(script),args=args,exit_code=p.returncode,last_stderr=p.stderr[-1500:])


def generate():
    assert not OUT.exists(),'Exclusive fixed remaining-case panel; no automatic retry'
    gen=read(RUN/'actual_run/generation_result_v1.json');kg=read(FINITE/'generation_result_v1.json')
    assert len(gen['cases'])==len(kg['cases'])==16
    paths=[Path(__file__),WORKER,AUDITOR,ROOT/'assets/probe_c010_hand_constraint_factors_Kstart_v1.py',
        ROOT/'assets/audit_c010_hand_constraint_factors_Kstart_v1.py',
        ROOT/'assets/repair_c010_reference_hand_pose_finite_v1.py',ROOT/'assets/localize_c010_reported_motion_v1.py',
        ROOT/'utils/c010_arm_screen_metrics.py',ROOT/'utils/c010_es_control_evaluation.py',
        RUN/'enabled_protocol_v1.json',RUN/'actual_run/generation_result_v1.json',FINITE/'generation_result_v1.json',
        DISCOVERY/'plan_v1.json',DISCOVERY/'generation_result_v1.json',DISCOVERY/'independent_readback_v1.json',
        DISCOVERY/'scoring_result_v1.json',DISCOVERY/'final_handoff_v1.json']
    paths += [RUN/f'actual_run/case_{i:02d}_metrics_v1.json' for i in range(16)]
    paths += [FINITE/f'case_{i:02d}_metrics_v1.json' for i in range(16)]
    inputs=[binding(p) for p in paths]+[c['arrays_binding'] for c in gen['cases']]+[c['output'] for c in kg['cases']]
    discovery=read(DISCOVERY/'generation_result_v1.json')
    inputs += [o['binding'] for o in discovery['outputs'].values()]
    for b in inputs:verified(b)
    OUT.mkdir()
    save('plan_v1.json',dict(status='FIXED_PARTIAL_HAND_CONSTRAINT_OPENED_PANEL',inputs=inputs,
        identities=[c['identity'] for c in gen['cases']],discovery_case_reused=0,new_case_indices=list(range(1,16)),
        projection='exact frozen K-start position-only and analytic orientation-only; same A objective,48 iteration limit,1e-9m/1e-9rad acceptance',
        changes='case-index routing and supervised process boundary only; no new objective/weights/threshold/initialization search',
        questions=['Does the higher pose cost of reference position anchoring recur across sources/seeds?',
                   'Are signs consistent outside the discovery source, or is a uniform relaxation unsupported?'],
        analysis='all four MSEs A,S,O,K; adding-position K-O, adding-orientation K-S and interaction; all cases/source-pairs retained',
        scope='same previously opened8 sources,2 seeds; method discovery used case0, not independent confirmation',
        generation_deadline_seconds=180,scoring_deadline_seconds=180,
        worker_limits='unchangedCPU120s/RSS512MiB, additionally bounded by remaining panel deadline',
        output_bytes=32<<20,new_output_arrays=30,new_metric_records=30,new_label_reads_max=15,
        label_boundary='no new label parse until all15 new cases generated and independently audited; discovery score reused',
        stop='first failed worker/audit/score stops; no retry, no skipping cases or extending budget',
        never_promote_partial_protection=True,new_models=0,new_samples=0,AD=0,model_parameter_updates=0,
        default_change=False,queued_actions=[]))
    started=time.monotonic();deadline=started+180
    cases=[dict(index=0,identity=gen['cases'][0]['identity'],reused=True,
        generation=binding(DISCOVERY/'generation_result_v1.json'),audit=binding(DISCOVERY/'independent_readback_v1.json'),
        scoring=binding(DISCOVERY/'scoring_result_v1.json'))]
    try:
        for i in range(1,16):
            child(WORKER,['--mode','generate','--case-index',str(i)],deadline=deadline,logname=f'case_{i:02d}_generation_process_v1.json')
            child(AUDITOR,['--case-index',str(i)],deadline=deadline,logname=f'case_{i:02d}_audit_process_v1.json')
            folder=OUT/f'case_{i:02d}';g=read(folder/'generation_result_v1.json');a=read(folder/'independent_readback_v1.json')
            assert g['identity']==gen['cases'][i]['identity'] and g['labels']==0
            assert a['status']=='PARTIAL_FACTOR_OUTPUTS_QUATERNION_READBACK_PASS'
            cases.append(dict(index=i,identity=g['identity'],reused=False,generation=binding(folder/'generation_result_v1.json'),
                              audit=binding(folder/'independent_readback_v1.json')))
            print(json.dumps(dict(generated_and_audited=i,new_cases_complete=len(cases)-1,seconds=round(time.monotonic()-started,2))),flush=True)
        for b in inputs:verified(b)
        assert len(cases)==16 and time.monotonic()<deadline
        save('generation_result_v1.json',dict(status='ALL_FIXED_FACTOR_PANEL_CAPTURES_COMPLETE',cases=cases,
            new_generation_labels=0,new_cases=15,reused_cases=1,new_arrays=30,new_models=0,
            model_parameter_updates=0,seconds=time.monotonic()-started,queued_actions=[]))
    except Exception as exc:
        save('generation_failure_v1.json',dict(status='FACTOR_PANEL_GENERATION_STOP',error=repr(exc),completed_cases=cases,
            new_label_reads=0,retries=0,queued_actions=[]));raise


def score():
    assert not (OUT/'generation_failure_v1.json').exists() and not (OUT/'scoring_result_v1.json').exists()
    generation=read(OUT/'generation_result_v1.json');plan=read(OUT/'plan_v1.json')
    assert generation['status']=='ALL_FIXED_FACTOR_PANEL_CAPTURES_COMPLETE' and len(generation['cases'])==16
    for b in plan['inputs']:verified(b)
    for c in generation['cases']:
        verified(c['generation']);verified(c['audit'])
        g=json.loads(verified(c['generation']))
        for o in g['outputs'].values():verified(o['binding'])
    started=time.monotonic();deadline=started+180;scores=[generation['cases'][0]['scoring']]
    try:
        for i in range(1,16):
            child(WORKER,['--mode','score','--case-index',str(i)],deadline=deadline,logname=f'case_{i:02d}_score_process_v1.json')
            path=OUT/f'case_{i:02d}/scoring_result_v1.json';s=read(path)
            assert s['identity']==generation['cases'][i]['identity'] and s['labels']==1 and s['new_metric_records']==2
            scores.append(binding(path))
            print(json.dumps(dict(scored=i,new_label_reads_complete=i,seconds=round(time.monotonic()-started,2))),flush=True)
        save('scoring_result_v1.json',dict(status='FIXED_FACTOR_PANEL_SCORES_COMPLETE_NO_PARTIAL_REPAIR_ADMISSION',
            score_bindings=scores,new_label_reads=15,new_metric_records=30,reused_metric_records=2,
            old_full_rescores=0,new_models=0,model_parameter_updates=0,seconds=time.monotonic()-started,queued_actions=[]))
    except Exception as exc:
        save('scoring_failure_v1.json',dict(status='FACTOR_PANEL_SCORING_STOP',error=repr(exc),completed_score_bindings=scores,
            completed_new_label_reads=len(scores)-1,failed_child_label_reads='unknown,0_or1',retries=0,queued_actions=[]));raise


def aggregate():
    from utils.c010_es_control_evaluation import _core,_costs
    score=read(OUT/'scoring_result_v1.json');generation=read(OUT/'generation_result_v1.json')
    gen=read(RUN/'actual_run/generation_result_v1.json');rows=[];comparison={t:{} for t in ('position_only','orientation_only')}
    clips=[];seeds={}
    energy=lambda m:math.fsum(m['native173']['component_mse/gesture_pose/full/'+s] for s in ('left_arm','right_arm'))/2
    for i,b in enumerate(score['score_bindings']):
        s=json.loads(verified(b));identity=gen['cases'][i]['identity'];assert identity==s['identity']
        old=read(RUN/f'actual_run/case_{i:02d}_metrics_v1.json')['tracks'];k=read(FINITE/f'case_{i:02d}_metrics_v1.json')['metrics']
        E=dict(A=energy(old['composite']),K=energy(k));E.update({t:energy(m) for t,m in s['metrics'].items()})
        rows.append(dict(index=i,identity=identity,discovery=(i==0),pose_MSE=E,
            adding_position_given_orientation=E['K']-E['orientation_only'],
            adding_orientation_given_position=E['K']-E['position_only'],
            position_only_minus_orientation_only=E['position_only']-E['orientation_only'],
            interaction=E['K']-E['position_only']-E['orientation_only']+E['A']))
        clip,seed=identity['clip'],identity['seed']
        if clip not in clips:clips.append(clip);seeds[clip]=[]
        seeds[clip].append(seed)
        for t,m in s['metrics'].items():
            assert m['target_sha256']==old['reference']['target_sha256']==k['target_sha256']
            comparison[t][clip,seed]=dict(baseline=old['reference'],candidate=m,protected_values_equal=True)
    assert len(rows)==16 and len(clips)==8 and all(len(v)==2 for v in seeds.values())
    sources=[]
    for clip in clips:
        rs=[r for r in rows if r['identity']['clip']==clip]
        avg=lambda field:math.fsum(r[field] for r in rs)/2
        sources.append(dict(clip=clip,speaker_id=rs[0]['identity']['source_speaker_id'],discovery_source=(clip==clips[0]),
            pose_MSE={k:math.fsum(r['pose_MSE'][k] for r in rs)/2 for k in ('A','K','position_only','orientation_only')},
            position_cost_larger_both_seeds=all(r['position_only_minus_orientation_only']>0 for r in rs),
            position_cost_smaller_both_seeds=all(r['position_only_minus_orientation_only']<0 for r in rs),
            position_hurts_with_orientation_both_seeds=all(r['adding_position_given_orientation']>0 for r in rs),
            orientation_hurts_with_position_both_seeds=all(r['adding_orientation_given_position']>0 for r in rs),
            mean_position_only_minus_orientation_only=avg('position_only_minus_orientation_only'),
            mean_adding_position_given_orientation=avg('adding_position_given_orientation'),
            mean_adding_orientation_given_position=avg('adding_orientation_given_position'),mean_interaction=avg('interaction')))
    quality={}
    for t,rr in comparison.items():
        reg,diff=_costs(rr,'baseline','candidate');assert len(diff)==4624
        quality[t]=dict(core_readout=_core(rr,clips,seeds),regressions=len(reg),
            by_profile={p:sum(d['delta']>0 for d in diff if d['metric'].startswith(p+'/')) for p in ('native173','segment_errors','world_hand_errors')},
            partial_protection_never_admitted=True)
    summary=dict(cases=16,new_cases=15,sources=8,non_discovery_sources=7,
        position_cost_larger_cases=sum(r['position_only_minus_orientation_only']>0 for r in rows),
        position_cost_smaller_cases=sum(r['position_only_minus_orientation_only']<0 for r in rows),
        position_cost_larger_both_seed_sources=sum(s['position_cost_larger_both_seeds'] for s in sources),
        position_cost_smaller_both_seed_sources=sum(s['position_cost_smaller_both_seeds'] for s in sources),
        non_discovery_position_larger_both_seed_sources=sum(s['position_cost_larger_both_seeds'] for s in sources if not s['discovery_source']),
        mean_pose_MSE={k:math.fsum(s['pose_MSE'][k] for s in sources)/8 for k in ('A','K','position_only','orientation_only')})
    save('panel_result_v1.json',dict(status='FIXED_FACTOR_PANEL_DIAGNOSTIC_COMPLETE_NO_REPAIR_ADMISSION',summary=summary,
        cases=rows,sources=sources,original_R_quality_readout=quality,independent_confirmation=False,
        new_models=0,model_parameter_updates=0,labels_new_this_panel=15,new_metric_records=30,queued_actions=[]))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<32<<20
    print(json.dumps(dict(summary=summary,quality=quality),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['generate','score','aggregate'],required=True)
    dict(generate=generate,score=score,aggregate=aggregate)[p.parse_args().mode]()
