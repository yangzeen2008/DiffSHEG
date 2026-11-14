"""Freeze one range-statistic design; check saved data without training.

Four-corner development geometry is target-free and never selects a weight.
One already-opened TRAINING label exercises the new twelve-feature statistic.
No old ES gradients, model VJP, endpoint perturbations or candidate generation.
"""
import ast
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from assets.analyze_c010_AC_saved_coupling_v2 import read,verify
from utils import c010_forearm_cross_range_numpy_v1 as F
OUT=ROOT/'logs/c010_forearm_cross_range_design_20261026'
LOCAL=ROOT/'logs/c010_AC_saved_coupling_v2_20261026'
PAIR=ROOT/'logs/c010_conditional_endpoint_real_pair_20261025'
TRAIN=ROOT/'logs/c010_W32_plus512_pinned_real_20261025T175845Z'


def main():
    import numpy as np
    import psutil
    start=time.monotonic();proc=psutil.Process()
    lp=read(LOCAL/'frozen_plan_v1.json');lh=read(LOCAL/'final_handoff_v1.json');loc=read(LOCAL/'analysis_result_v1.json')
    verify(lp['inputs']+lh['bindings']+[lh['source_binding']])
    original=read(ROOT/'logs/c010_W544_amplitude_origin_20261026/analysis_result_v1.json')
    verify([original['derived_binding']])
    tp=read(TRAIN/'enabled_protocol_v6.json');candidate=read(tp['original_candidate_binding']['path']);verify([tp['original_candidate_binding']])
    joined=read(TRAIN/'actual_run/original_training_join_v2.json')
    require(joined['status']=='ORIGINAL_TRAINING_ENDPOINT_JOIN_PASS_NOT_MODEL_VALIDATION' and joined['selected_cache_indices']==[i for row in candidate['training_source_metadata'] for i in row['window_indices']]
        and joined['bank_binding']==candidate['original_training_bank_binding_copied_without_payload_read'],'Reuse completed four-source training join; do not rerun it')
    oldp=read(PAIR/'frozen_protocol_v1.json');oldh=read(PAIR/'final_handoff_v1.json')
    require(oldp['source_identity']['clip']==candidate['training_source_metadata'][0]['clip'],'Saved numerical probe belongs to original TRAIN source')
    endpoint=next(x for x in oldh['artifacts'] if Path(x['path']).name=='pair_endpoints_v1.npz')
    label=oldp['label_binding']
    require(label in candidate['training_source_metadata'][0]['label_bindings_copied_from_manifest'] or any(
        all(b.get(k)==label.get(k) for k in ('path','bytes','sha256')) for b in candidate['training_source_metadata'][0]['label_bindings_copied_from_manifest']),
        'Only the previously opened matching train-loss label, never a development label')
    paths=[__file__,ROOT/'utils/c010_forearm_cross_range_numpy_v1.py',LOCAL/'final_handoff_v1.json',LOCAL/'analysis_result_v1.json',
        LOCAL/'frozen_plan_v1.json',original['derived_binding']['path'],ROOT/'datasets/beat_bvh_layout.py',
        TRAIN/'enabled_protocol_v6.json',TRAIN/'actual_run/original_training_join_v2.json',tp['original_candidate_binding']['path'],
        PAIR/'frozen_protocol_v1.json',PAIR/'final_handoff_v1.json',ROOT/'utils/c010_whitened_original_objective_v2.py',
        ROOT/'utils/c010_whitened_arm_executor_v3.py',ROOT/'utils/c010_original_source_adapter.py',
        ROOT/'paper-workbench/records/2026-10-25-c010-distribution-admission-scope-correction.md']
    inputs=list({b['path']:b for b in [file_binding(x) for x in paths]+[endpoint,label]+lh['bindings']}.values());verify(inputs)
    OUT.mkdir(exist_ok=False)
    plan=dict(schema='c010_forearm_cross_range_design_v1',status='FROZEN_RAW_AUXILIARY_STATISTIC_NOT_TRAINING',input_bindings=inputs,
        forearms=F.FOREARMS,segments=F.SEGMENTS,cells=F.CELLS,ordered_cross_pair_count=2400,cell_weights=F.WEIGHTS.tolist(),
        candidate='Half sum over two forearms and six cross cells of original-pair-weighted squared difference of SO3 distance energies.',
        predicted_support='Own-history60 unique commits; no GT prefix substitution. Existing graph_session contract reused, not retested.',
        target_role='Paired original TRAIN target60 derived from four34-frame windows with commits30+10+10+10; labels only at loss side.',
        original_bridge_incompatible='Original nine-term bridge consumes one34-frame GT/noisy-GT window; not the new60-frame rollout loss.',
        target_label_payload_reads=1,development_label_payload_reads=0,sealed_label_payload_reads=0,
        four_corner_use='Target-free feature displacement description only. No target extraction, weight selection or pass threshold from development cases.',
        loss_coefficient=None,combined_objective_implemented=False,live_differentiable_loss_implemented=False,
        training_enabled=False,inference_changed=False,new_model_calls=0,new_sampling=0,model_VJPs=0,AD=0,updates=0,
        CPU_seconds=120,RSS_bytes=2<<30,output_bytes=8<<20,queued_actions=[])
    bounded_json(OUT/'frozen_design_v1.json',plan)
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text(encoding='utf-8'))
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    arm_names=loc['joint_order']['left_arm']+loc['joint_order']['right_arm'];counts=0;maxerr=0.;corners=[]
    def eq(a,b):
        nonlocal counts,maxerr
        counts+=1;maxerr=max(maxerr,abs(a-b)/max(1.,abs(b)))
        require(abs(a-b)<1e-11+1e-10*abs(b),'Independent physical cell-energy readback')
    with np.load(original['derived_binding']['path'],allow_pickle=False) as oz,np.load(LOCAL.parent/'c010_AC_saved_coupling_20261026/new_mixed_geometry_v1.npz',allow_pickle=False) as nz:
        for i in range(16):
            vectors={}
            for tag,oldtag in (('M00','W32'),('M10',None),('M01',None),('M11','W544')):
                P=oz[f'c{i}_{oldtag}_pair2'] if oldtag else nz[f'c{i}_{tag}_pair2'];v=F.features(P,arm_names);vectors[tag]=v
                for j,joint in enumerate(F.FOREARMS):
                    k=arm_names.index(joint)
                    for c,(s,t) in enumerate(F.CELLS):
                        a,b=F.SEGMENTS[s];u,w=F.SEGMENTS[t]
                        eq(v[j,c],math.fsum(float(P[x,y,k]) for x in range(a,b) for y in range(u,w))/((b-a)*(w-u)))
                    eq(float(F.WEIGHTS@v[j]),math.fsum(float(P[x,y,k]) for s,(a,b) in enumerate(F.SEGMENTS) for t,(u,w) in enumerate(F.SEGMENTS) if s!=t for x in range(a,b) for y in range(u,w))/2400)
            corners.append(dict(case_index=i,identity=lp['cases'][i]['identity'],features={k:v.tolist() for k,v in vectors.items()},
                AC_delta_at_DC32=(vectors['M01']-vectors['M00']).tolist(),AC_delta_at_DC544=(vectors['M11']-vectors['M10']).tolist()))
    # One old training target payload is read here, after the support/role plan.
    lab=read(label['path']);require(lab['identity']==oldp['label_identity'] and lab['identity']['clip']==candidate['training_source_metadata'][0]['clip'],'Exact original train target identity')
    target_pair=F.training_pair2(lab['target'],lab['statistics']['aa_mean'],lab['statistics']['aa_std'],names)
    target=F.features(target_pair,F.FOREARMS);training=[]
    with np.load(endpoint['path'],allow_pickle=False) as z:
        for draw in (1,2):
            P=F.training_pair2(z['candidate_'+str(draw)],lab['statistics']['aa_mean'],lab['statistics']['aa_std'],names)
            feature=F.features(P,F.FOREARMS);value=F.paired_training_discrepancy(feature,target)
            expected=.5*math.fsum(float(F.WEIGHTS[c])*(float(feature[j,c])-float(target[j,c]))**2 for j in range(2) for c in range(6));eq(value['loss'],expected)
            training.append(dict(draw=draw,saved_checkpoint_role='zero_head_E9_training_source_probe_not_W544',feature=feature.tolist(),target_feature=target.tolist(),
                raw_auxiliary_loss=value['loss'],feature_cotangent=value['feature_cotangent'].tolist()))
    zero=F.paired_training_discrepancy(target,target);require(zero['loss']==0 and not np.any(zero['feature_cotangent']),'Paired exact target has zero raw discrepancy')
    summaries={}
    for condition,key in (('DC32','AC_delta_at_DC32'),('DC544','AC_delta_at_DC544')):
        a=np.asarray([x[key] for x in corners]);summaries[condition]={}
        for j,joint in enumerate(F.FOREARMS):
            summary=dict(cross_cell_energy_decreases=int((a[:,j]<0).sum()),cross_cell_energy_increases=int((a[:,j]>0).sum()),total_correlated_cells=96,
                mean_cell_energy_changes=a[:,j].mean(axis=0).tolist(),mean_cross_energy_change=float(np.mean(a[:,j]@F.WEIGHTS)))
            summaries[condition][joint]=summary
    require('torch' not in sys.modules and time.monotonic()-start<120 and proc.memory_info().rss<2<<30,'Bounded no-framework statistic assessment')
    verify(inputs)
    result=dict(schema='c010_forearm_cross_range_assessment_v1',status='RAW_RANGE_STATISTIC_DEFINED_NUMERICALLY_SUPPORTED_NOT_LEARNING_FEASIBILITY',
        plan_binding=file_binding(OUT/'frozen_design_v1.json'),corner_features=corners,target_free_development_summaries=summaries,
        training_probe=training,readback_checks=counts,maximum_relative_or_unit_absolute_error=maxerr,
        direct_right_hand_output_dependence=False,shared_parameter_or_history_effect_on_right_hand='UNKNOWN_NOT_TESTED',
        preservation_of_jerk_gain='NOT_ESTABLISHED',original_objective_direction_conflict='NOT_MEASURED',
        paired_GT_auxiliary_not_proper_distribution_score=True,old_quality_STOP_unchanged=True,
        target_label_payload_reads=1,development_label_payload_reads=0,sealed_label_payload_reads=0,
        original_training_bank_materialized=False,old_join_reexecuted=False,live_differentiable_loss_implemented=False,
        new_model_calls=0,new_sampling=0,model_VJPs=0,AD=0,updates=0,new_motion_or_parameter_candidates=0,
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=proc.memory_info().peak_wset,queued_actions=[])
    bounded_json(OUT/'assessment_result_v1.json',result)
    require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<8<<20,'Small assessment output')
    bounded_json(OUT/'final_handoff_v1.json',dict(schema='c010_forearm_cross_range_handoff_v1',status=result['status'],
        bindings=[file_binding(x) for x in (Path(__file__),ROOT/'utils/c010_forearm_cross_range_numpy_v1.py',OUT/'frozen_design_v1.json',OUT/'assessment_result_v1.json')],
        training_enabled=False,loss_coefficient=None,original_quality_STOP_unchanged=True,queued_actions=[]))
    print(dict(status=result['status'],readback_checks=counts,maximum_error=maxerr,training_probe_losses=[x['raw_auxiliary_loss'] for x in training],
        training_label_payload_reads=1,development_label_payload_reads=0,new_model_calls=0,updates=0,seconds=result['CPU_seconds']))


if __name__=='__main__':main()
