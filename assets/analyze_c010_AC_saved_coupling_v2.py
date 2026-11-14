"""Locate finite AC-swap jerk/amplitude coupling from saved four corners only.

Reuse old W32/W544 SO(3) geometry and already recovered target amplitudes.
Reuse mixed geometry from the stopped CPU analysis. No models or labels.
Joint/segment amplitude allocations are contributions to arm aggregate error,
not joint-specific or segment-specific ground-truth errors.
"""
import ast
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
NEW=ROOT/'logs/c010_branch_intervention_v3_real_20261025T192733Z'
OLD=ROOT/'logs/c010_W544_amplitude_origin_20261026'
OUT=ROOT/'logs/c010_AC_saved_coupling_v2_20261026'
PRIOR=ROOT/'logs/c010_AC_saved_coupling_20261026'
SEGMENTS=((0,30),(30,40),(40,50),(50,60))
EDGES={'DC32':('M00','M01'),'DC544':('M10','M11')}
TRACKS=('M00','M10','M01','M11')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def verify(bindings):
    for b in bindings:require(file_binding(b['path'])==b,'Frozen saved input changed')


def main():
    started=time.monotonic()
    import numpy as np
    import psutil
    proc=psutil.Process();peak=0
    def check():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        require(time.monotonic()-started<180 and peak<2<<30,'Bounded saved-output CPU analysis')
    h=read(NEW/'final_handoff_v1.json')
    require(h['status']=='SAVED32_METRICS_DECISION_RECOVERED_ORIGINAL_OWNER_FAILURE_PRESERVED'
        and h['actual_generated_cases']==h['original_metric_cases']==32 and h['updates']==0,'Complete saved32 science evidence, failed owner preserved')
    verify(h['original_evidence_bindings']+h['decision_part_bindings']+[h['source_binding'],h['report_binding'],h['decision_manifest_binding']])
    p=read(NEW/'enabled_protocol_v3.json');idx=read(NEW/'actual_run/capture_index_v1.json')['cases']
    mixed=read(NEW/'actual_run/paired_metrics_v1.json')['cases'];report=read(h['report_binding']['path'])
    failed=read(PRIOR/'failure_v1.json');verify([failed['source_binding'],failed['plan_binding'],failed['geometry_binding']])
    old=read(OLD/'analysis_result_v1.json');op=read(OLD/'frozen_plan_v1.json')
    verify([old['plan_binding'],old['derived_binding']]+op['inputs'])
    require(old['unique_target_amplitudes_recovered']==224 and old['ambiguous_target_amplitudes']==0,'Reuse existing unambiguous target scalars only')
    old32={(x['clip'],x['seed']):x for x in read(p['saved_W32_metrics_binding']['path'])['cases'] if x['scheme']=='fresh_symmetric_whitened'}
    old544=read(p['saved_W544_metrics_binding']['path'])['cases'];cases=[];bindings=[]
    for i in range(16):
        a,b=idx[i],idx[16+i];identity=a['identity']
        require(a['index']==i and b['index']==16+i and a['case_index']==b['case_index']==i
            and a['variant']=='DC544_AC32' and b['variant']=='DC32_AC544'
            and identity==b['identity']==old['cases'][i]['identity'],'Fixed ordered support')
        # Historical metric rows put identity fields at their top level.
        require(identity=={k:old544[i][k] for k in identity}==old['cases'][i]['identity']
            and all(identity=={k:mixed[j][k] for k in identity} for j in (i,16+i)),'All four corners share clip/windows/noise support')
        for m,variant in ((a,'DC544_AC32'),(b,'DC32_AC544')):
            require(m['component_identity']['parameter_sha256']==p['variants'][variant]['parameter_sha256'],'Exact finite component substitution')
            bindings.extend((m['arrays_binding'],m['manifest_binding']))
        w=p['historical_cases'][i]['W'];bindings.append(w['arrays_binding'])
        cases.append(dict(identity=identity,mixed={'M10':a['arrays_binding'],'M01':b['arrays_binding']},reference_raw=w['arrays_binding']))
    paths=[__file__,PRIOR/'failure_v1.json',failed['geometry_binding']['path'],NEW/'final_handoff_v1.json',NEW/'enabled_protocol_v3.json',NEW/'actual_run/capture_index_v1.json',NEW/'actual_run/paired_metrics_v1.json',
        h['report_binding']['path'],OLD/'analysis_result_v1.json',OLD/'frozen_plan_v1.json',old['derived_binding']['path'],
        p['saved_W32_metrics_binding']['path'],p['saved_W544_metrics_binding']['path'],ROOT/'datasets/beat_bvh_layout.py']
    bindings=list({b['path']:b for b in bindings+[file_binding(x) for x in paths]+list(p['stats'].values())}.values());verify(bindings)
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_AC_saved_coupling_plan_v1',inputs=bindings,cases=cases,
        edges=EDGES,segments=SEGMENTS,tracks=TRACKS,fps=15,whole_support=16,
        geometry_reuse='M00/W32 and M11/W544 reuse old geometry. M10/M01 reuse stopped CPU analysis geometry. No geometry recomputation.',
        targets_reused=224,target_payload_reads=0,parameter_or_motion_candidates_created=False,
        amplitude_partition='Original ordered SO3 frame pairs including self. Per joint/segment contributions to arm absolute-error delta via exact secant; no individual joint GT error.',
        jerk_partition='Original SO3 finite-difference jerk, excluding seam-crossing stencils at30/40/50. Exact joint/segment contributions to arm jerk RMS delta.',
        descriptive_sign_counts='Strict mathematical signs; no new quality gate, significance or deployment selector.',
        CPU_seconds=180,RSS_bytes=2<<30,output_bytes=32<<20,new_models=0,new_sampling=0,AD=0,updates=0,label_payload_reads=0,queued_actions=[]))
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text(encoding='utf-8'))
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    joints=[j//3 for j in p['historical_arm_coordinates'][::3]]
    groups={s:[k for k,j in enumerate(joints) if names[j].startswith(prefix)] for s,prefix in (('left_arm','L'),('right_arm','R'))}
    require(all(len(ids)==4 for ids in groups.values()),'Four canonical arm joints each side')
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64)
    std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    interior=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    times=np.arange(3,60)[interior];require(len(times)==48,'Original48 interior jerk stencils')
    rows=[];amp_checks=jerk_checks=0;max_amp_error=0.;max_jerk_relative_error=0.
    for i,c in enumerate(cases):
        check();pair={};jerk={}
        with np.load(old['derived_binding']['path'],allow_pickle=False) as z:
            for tag,source in (('M00','W32'),('M11','W544')):
                pair[tag]=z[f'c{i}_{source}_pair2'].copy();jerk[tag]=z[f'c{i}_{source}_jerk'].copy()
        with np.load(c['reference_raw']['path'],allow_pickle=False) as z:reference=z['reference_committed'][0].copy()
        for tag,binding in c['mixed'].items():
            with np.load(binding['path'],allow_pickle=False) as z:
                x=z['candidate_committed'][0].copy();ref=z['reference_committed'][0]
                require(np.array_equal(reference,ref) and x.shape==(60,192) and x.dtype==np.float32 and np.isfinite(x).all(),'Finite new raw with exact independent E9 reference')
            other=[j for j in range(192) if j not in p['historical_arm_coordinates']]
            require(np.array_equal(x[:,other],reference[:,other]),'Nonarm raw protection maintained')
            with np.load(failed['geometry_binding']['path'],allow_pickle=False) as z:
                pair[tag]=z[f'c{i}_{tag}_pair2'].copy();jerk[tag]=z[f'c{i}_{tag}_jerk'].copy()
        identity=c['identity'];metric={'M00':old32[(identity['clip'],identity['seed'])]['candidate'],'M10':mixed[i]['candidate'],'M01':mixed[16+i]['candidate'],'M11':old544[i]['candidate']}
        require(all(all(m[k]==metric['M00'][k] for k in ('target_sha256','conditions_sha256','noise_sha256')) for m in metric.values()),'Identical original label/condition/noise digests')
        for side,ids in groups.items():
            prior=old['cases'][i]['arms'][side]
            target=prior['full']['target_amplitude_from_archived_errors'];amp={};energy={};error={}
            for tag in TRACKS:
                amp[tag]=float(np.sqrt(pair[tag][:,:,ids].mean()));error[tag]=metric[tag]['native173']['amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/'+side]
                energy[tag]=float(np.mean(np.sum(jerk[tag][interior][:,ids]**2,axis=-1)))
                e=abs(energy[tag]-metric[tag]['self_motion']['gesture_jerk/interior/'+side]['prediction_energy']);max_jerk_relative_error=max(max_jerk_relative_error,e/max(1.,energy[tag]));jerk_checks+=1
                require(e<1e-7+1e-9*abs(energy[tag]),'Archived original physical jerk parity')
                for span in [prior['full']]+prior['blocks']:
                    a,b=span['span'];A=float(np.sqrt(pair[tag][a:b,a:b][:,:,ids].mean()));T=span['target_amplitude_from_archived_errors']
                    prefix=('full' if (a,b)==(0,60) else 'block')+f'/{a}:{b}/gesture_pairwise_rms_radians/{side}'
                    E=metric[tag]['native173']['amplitude_absolute_error/'+prefix];d=abs(abs(A-T)-E)
                    require(d<1e-8+1e-9*max(1.,A,T,E),'Reuse original target amplitudes without GT read');amp_checks+=1;max_amp_error=max(max_amp_error,d)
            for condition,(a,b) in EDGES.items():
                dA=amp[b]-amp[a];dError=error[b]-error[a];dJ=math.sqrt(energy[b])-math.sqrt(energy[a])
                require(abs(dError)<=abs(dA)+2e-8,'Absolute-error one-Lipschitz relation')
                factor=0. if abs(dA)<1e-15 and abs(dError)<1e-12 else dError/dA
                denom=amp[a]+amp[b];require(denom>0,'Nondegenerate observed amplitude')
                cells=np.zeros((4,4,4));jcells=np.zeros((4,4))
                for k,j in enumerate(ids):
                    for s,(x,y) in enumerate(SEGMENTS):
                        for t,(u,v) in enumerate(SEGMENTS):
                            cells[k,s,t]=factor*float((pair[b][x:y,u:v,j]-pair[a][x:y,u:v,j]).sum())/(3600*4*denom)
                        mask=(times>=x)&(times<y)
                        ja=jerk[a][interior][mask,j];jb=jerk[b][interior][mask,j]
                        jcells[k,s]=float((np.sum(jb*jb,axis=-1)-np.sum(ja*ja,axis=-1)).sum())/(48*4*(math.sqrt(energy[b])+math.sqrt(energy[a])))
                amp_segments=.5*(cells.sum(axis=2)+cells.sum(axis=1))
                require(abs(cells.sum()-dError)<1e-11 and abs(jcells.sum()-dJ)<1e-8,'Exact joint/cell sum to original full-arm metric delta')
                within=sum(float(cells[:,s,s].sum()) for s in range(4));cross=float(cells.sum())-within
                joint_rows=[]
                for k,j in enumerate(ids):
                    joint_rows.append(dict(joint=names[joints[j]],arm_error_contribution=float(cells[k].sum()),jerk_RMS_contribution=float(jcells[k].sum()),
                        pair_error_contributions=cells[k].tolist(),segment_error_contributions=amp_segments[k].tolist(),segment_jerk_RMS_contributions=jcells[k].tolist()))
                rows.append(dict(case_index=i,identity=identity,condition=condition,side=side,before=a,after=b,
                    target_amplitude_reused=target,amplitudes_before_after=[amp[a],amp[b]],signed_amplitude_errors=[amp[a]-target,amp[b]-target],
                    amplitude_delta=dA,arm_absolute_error_delta=dError,jerk_RMS_delta=dJ,jerk_energies_before_after=[energy[a],energy[b]],
                    error_secant_factor=factor,within_error_contribution=within,cross_error_contribution=cross,
                    joint_contributions=joint_rows))
    derived=Path(failed['geometry_binding']['path'])
    summary={}
    for condition in EDGES:
        summary[condition]={}
        for side in groups:
            rr=[r for r in rows if r['condition']==condition and r['side']==side];require(len(rr)==16,'Whole16 support per condition/arm')
            clips={r['identity']['clip'] for r in rr}
            require(len(clips)==8 and all(sum(r['identity']['clip']==c for r in rr)==2 for c in clips),'Original equal eight-clip/two-seed weights')
            avg=lambda key:math.fsum(x[key] for x in rr)/16
            pooled_energy=[math.fsum(r['jerk_energies_before_after'][k] for r in rr)/16 for k in (0,1)]
            pooled_denom=sum(math.sqrt(x) for x in pooled_energy)
            scales=[sum(math.sqrt(x) for x in r['jerk_energies_before_after'])/pooled_denom for r in rr]
            def quadrant(j,a):return ('jerk_down' if j<0 else 'jerk_not_down')+'__'+('amplitude_error_up' if a>0 else 'amplitude_error_not_up')
            counts={};joint_counts={};cell_counts={}
            for r in rr:
                q=quadrant(r['jerk_RMS_delta'],r['arm_absolute_error_delta']);counts[q]=counts.get(q,0)+1
                for j in r['joint_contributions']:
                    q=quadrant(j['jerk_RMS_contribution'],j['arm_error_contribution']);joint_counts[q]=joint_counts.get(q,0)+1
                    for a,b in zip(j['segment_jerk_RMS_contributions'],j['segment_error_contributions']):
                        q=quadrant(a,b);cell_counts[q]=cell_counts.get(q,0)+1
            jr=[]
            for k in range(4):
                jj=[r['joint_contributions'][k] for r in rr]
                jr.append(dict(joint=jj[0]['joint'],mean_arm_error_contribution=math.fsum(x['arm_error_contribution'] for x in jj)/16,
                    mean_case_jerk_RMS_contribution=math.fsum(x['jerk_RMS_contribution'] for x in jj)/16,
                    pooled_jerk_RMS_contribution=math.fsum(x['jerk_RMS_contribution']*scale for x,scale in zip(jj,scales))/16,
                    segment_error_contributions=np.mean([x['segment_error_contributions'] for x in jj],axis=0).tolist(),
                    segment_mean_case_jerk_RMS_contributions=np.mean([x['segment_jerk_RMS_contributions'] for x in jj],axis=0).tolist(),
                    segment_pooled_jerk_RMS_contributions=[math.fsum(x['segment_jerk_RMS_contributions'][s]*scale for x,scale in zip(jj,scales))/16 for s in range(4)]))
            x=dict(mean_case_jerk_RMS_delta=avg('jerk_RMS_delta'),pooled_jerk_energies_before_after=pooled_energy,
                pooled_jerk_RMS_delta=math.sqrt(pooled_energy[1])-math.sqrt(pooled_energy[0]),
                mean_amplitude_delta=avg('amplitude_delta'),mean_arm_absolute_error_delta=avg('arm_absolute_error_delta'),
                mean_within_error_contribution=avg('within_error_contribution'),mean_cross_error_contribution=avg('cross_error_contribution'),
                case_quadrants=counts,joint_quadrants=joint_counts,joint_segment_quadrants=cell_counts,joints=jr,
                full_error_worse=sum(r['arm_absolute_error_delta']>0 for r in rr),amplitude_shrinks=sum(r['amplitude_delta']<0 for r in rr),
                error_worse_from_under_and_shrinking=sum(r['arm_absolute_error_delta']>0 and r['signed_amplitude_errors'][0]<0 and r['amplitude_delta']<0 for r in rr),
                error_worse_from_other=sum(r['arm_absolute_error_delta']>0 and not (r['signed_amplitude_errors'][0]<0 and r['amplitude_delta']<0) for r in rr),
                case_identities_by_quadrant={q:[dict(case_index=r['case_index'],identity=r['identity']) for r in rr if quadrant(r['jerk_RMS_delta'],r['arm_absolute_error_delta'])==q] for q in counts})
            x['signed_cross_share_of_net_error']=x['mean_cross_error_contribution']/x['mean_arm_absolute_error_delta']
            # Existing four-corner core scalars independently fix both AC edges.
            effect_key='AC_at_DC32' if condition=='DC32' else 'AC_at_DC544'
            for metric,key in (('gesture_jerk/interior/'+side,'pooled_jerk_RMS_delta'),('amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/'+side,'mean_arm_absolute_error_delta')):
                expected=next(v[effect_key] for v in report['core_interactions'] if v['metric']==metric)
                require(abs(x[key]-expected)<1e-9+1e-10*abs(expected),'Same frozen four-corner aggregate effect')
            summary[condition][side]=x
    check();verify(bindings);require('torch' not in sys.modules,'No model/AD imports')
    result=dict(schema='c010_AC_saved_coupling_result_v1',status='SAVED_FOUR_CORNER_AC_LOCALIZATION_COMPLETE_NOT_REPAIR',
        cases=rows,summaries=summary,joint_order={s:[names[joints[j]] for j in ids] for s,ids in groups.items()},
        original_amplitude_parity_checks=amp_checks,maximum_amplitude_parity_error=max_amp_error,original_jerk_parity_checks=jerk_checks,maximum_jerk_relative_error=max_jerk_relative_error,
        new_geometry_tracks=0,new_mixed_geometry_tracks_reused=32,old_geometry_tracks_recomputed=0,target_scalars_reused=224,per_joint_GT_error_available=False,
        CPU_seconds=time.monotonic()-started,peak_RSS_bytes=peak,plan_binding=file_binding(OUT/'frozen_plan_v1.json'),derived_binding=file_binding(derived),
        new_model_calls=0,new_sampling=0,AD=0,updates=0,label_payload_reads=0,new_candidates=0,quality_STOP_unchanged=True,queued_actions=[])
    bounded_json(OUT/'analysis_result_v1.json',result)
    # Independent scalar reductions of the new geometry and reported allocations.
    read_started=time.monotonic();ncheck=0;maxerr=0.
    def eq(a,b):
        nonlocal ncheck,maxerr
        ncheck+=1;maxerr=max(maxerr,abs(a-b)/max(1.,abs(b)))
        require(abs(a-b)<1e-9+1e-10*abs(b),'Independent scalar allocation readback')
    with np.load(old['derived_binding']['path'],allow_pickle=False) as oz,np.load(derived,allow_pickle=False) as nz:
        for row in read(OUT/'analysis_result_v1.json')['cases']:
            i=row['case_index'];ids=groups[row['side']];a,b=row['before'],row['after'];geo={}
            for tag in (a,b):
                source={'M00':'W32','M11':'W544'}.get(tag,tag);z=oz if tag in ('M00','M11') else nz
                P=z[f'c{i}_{source}_pair2'];J=z[f'c{i}_{source}_jerk'][interior];geo[tag]=(P,J)
                A=math.sqrt(math.fsum(float(P[t,u,j]) for t in range(60) for u in range(60) for j in ids)/(3600*4))
                E=math.fsum(float(v*v) for t in range(48) for j in ids for v in J[t,j])/(48*4)
                eq(A,row['amplitudes_before_after'][0 if tag==a else 1]);eq(E,row['jerk_energies_before_after'][0 if tag==a else 1])
            denom=sum(row['amplitudes_before_after']);jdenom=sum(math.sqrt(x) for x in row['jerk_energies_before_after'])
            for k,j in enumerate(ids):
                q=row['joint_contributions'][k]
                for s,(x,y) in enumerate(SEGMENTS):
                    for t,(u,v) in enumerate(SEGMENTS):
                        d=math.fsum(float(geo[b][0][f,g,j])-float(geo[a][0][f,g,j]) for f in range(x,y) for g in range(u,v))
                        eq(row['error_secant_factor']*d/(3600*4*denom),q['pair_error_contributions'][s][t])
                    ts=[z for z,time_index in enumerate(times) if x<=time_index<y]
                    d=math.fsum(float(geo[b][1][f,j,c])**2-float(geo[a][1][f,j,c])**2 for f in ts for c in range(3))
                    eq(d/(48*4*jdenom),q['segment_jerk_RMS_contributions'][s])
                eq(math.fsum(v for rr in q['pair_error_contributions'] for v in rr),q['arm_error_contribution'])
                eq(math.fsum(q['segment_error_contributions']),q['arm_error_contribution'])
            eq(math.fsum(j['arm_error_contribution'] for j in row['joint_contributions']),row['arm_absolute_error_delta'])
            eq(math.fsum(j['jerk_RMS_contribution'] for j in row['joint_contributions']),row['jerk_RMS_delta'])
    for condition in EDGES:
        for side in groups:
            x=summary[condition][side]
            eq(math.fsum(j['pooled_jerk_RMS_contribution'] for j in x['joints']),x['pooled_jerk_RMS_delta'])
            eq(math.fsum(v for j in x['joints'] for v in j['segment_pooled_jerk_RMS_contributions']),x['pooled_jerk_RMS_delta'])
            eq(math.fsum(j['mean_arm_error_contribution'] for j in x['joints']),x['mean_arm_absolute_error_delta'])
    verify(bindings);check();require(time.monotonic()-read_started<90,'Bounded scalar readback')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='AC_LOCALIZATION_SCALAR_READBACK_PASS',checks=ncheck,maximum_relative_or_unit_absolute_error=maxerr,
        geometry_independently_recomputed=False,analysis_binding=file_binding(OUT/'analysis_result_v1.json'),CPU_seconds=time.monotonic()-read_started,new_model_calls=0,updates=0,label_payload_reads=0))
    require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<32<<20,'Bounded diagnostic output')
    bounded_json(OUT/'final_handoff_v1.json',dict(schema='c010_AC_saved_coupling_handoff_v1',status=result['status'],source_binding=file_binding(__file__),
        bindings=[file_binding(OUT/f) for f in ('frozen_plan_v1.json','analysis_result_v1.json','scalar_readback_v1.json')]+[file_binding(derived)],
        original_runtime_failure_preserved=True,quality_STOP_unchanged=True,new_model_calls=0,new_sampling=0,AD=0,updates=0,label_payload_reads=0,new_candidates=0,queued_actions=[]))
    print(dict(status=result['status'],CPU_seconds=result['CPU_seconds'],amplitude_checks=amp_checks,jerk_checks=jerk_checks,scalar_checks=ncheck,maximum_scalar_error=maxerr))


if __name__=='__main__':main()
