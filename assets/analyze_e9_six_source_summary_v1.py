"""CPU-only aggregation of two audited, already completed E9 JSON comparisons.

No prediction array, checkpoint, framework or GPU is opened here. The default
validates its JSON-only input contract. --execute reconstructs pooled RMS/PCK
from sufficient counts inside each identical physical stage, retains every
source exception and keeps batch2/batch4 timing in separate original strata.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from assets.analyze_official_pair_quality_regions import Budget

SCHEMA="e9_six_source_cpu_summary_report_v1"
OUT_REL="bvh_output/official_diffsheg/e9_six_source_cpu_summary_v1"
SUMMARY_REL=OUT_REL+"/summary_cpu_v1"
REPORT_NAME="six_source_summary.json"
SEAL_NAME="summary_completion.json"
MAX_BYTES=32<<20
SEEDS=(144123,244123)
STEPS=(50,25)
STAGES={"full":(0,180),"first30":(0,30),"later150":(30,180)}
CLIPS=("1_wayne_0_22_22","2_scott_0_101_101","3_solomon_0_57_57","4_lawrence_0_6_6",
       "2_scott_0_26_26","4_lawrence_0_108_108")
COHORTS={"E169":CLIPS[4:],"E172":CLIPS[:4]}
SPEAKERS=(0,1,2,3,1,3)
POSE_COUNTS={"all":47,"arm":8,"finger":36,"left_finger":18,"right_finger":18}
FACE_COUNTS={"all":51,"upper_face":24,"mouth_jaw":27,"jawOpen":1,"brow":5}
METRICS=("speed","jerk","amplitude","seam_jerk","interior_jerk")
PAIR_NAMES=({"pose/"+group+"/"+metric for group in POSE_COUNTS for metric in
            ("pck_strict","pose_rms_deg","pose_angle_p95_deg","pose_angle_max_deg",
             "physical_angle_step_p95_deg","physical_angle_step_max_deg")}
            | {"face/"+group+"/rmse" for group in FACE_COUNTS}
            | {"dynamics/"+kind+"/"+group+"/"+metric+"/"+stat
               for kind,groups in (("pose",POSE_COUNTS),("face",FACE_COUNTS)) for group in groups
               for metric in METRICS for stat in ("prediction_rms","matched_error_rms","ratio_to_gt")})
assert len(PAIR_NAMES)==185


class SummaryError(ValueError):
    pass


def require(value,message):
    if not value:
        raise SummaryError(message)


def exact_int(value,expected,label):
    require(type(value) is int and value==expected,"Exact integer "+label)


def finite(value,label,*,nonnegative=False,nullable=False):
    if nullable and value is None:
        return None
    require(type(value) in (int,float) and math.isfinite(value) and (not nonnegative or value>=0),"Finite scalar "+label)
    return float(value)


def finite_tree(value):
    if type(value) is float:
        require(math.isfinite(value),"Nonfinite nested input scalar")
    elif isinstance(value,dict):
        for item in value.values():
            finite_tree(item)
    elif isinstance(value,list):
        for item in value:
            finite_tree(item)


def same_scalar(a,b,label):
    require(a is None and b is None or a is not None and b is not None and
            math.isclose(finite(a,label),finite(b,label),rel_tol=1e-12,abs_tol=1e-12),"Contradictory scalar "+label)


def safe_ratio(a,b):
    return None if abs(b)<=1e-12 else a/b


def stage_support(stage):
    start,end=STAGES[stage]
    frames=end-start
    seam={"full":45,"first30":0,"later150":42}[stage]
    return {"frames":frames,"speed":frames-1,"jerk":frames-3,"amplitude":frames,
            "seam_jerk":seam,"interior_jerk":frames-3-seam}


def dynamic_count(stage,kind,group,metric,chains=1):
    groups=POSE_COUNTS if kind=="pose" else FACE_COUNTS
    components=3 if kind=="pose" and metric!="amplitude" else 1
    return chains*stage_support(stage)[metric]*groups[group]*components


def validate_dynamic(row,count,label):
    exact_int(row.get("sample_count"),count,label+" sample_count")
    keys=("prediction_rms","gt_rms","matched_error_rms","ratio_to_gt")
    if count==0:
        require(all(row.get(key) is None for key in keys),"Zero support must retain null: "+label)
        return
    for key in keys[:3]:
        finite(row.get(key),label+" "+key,nonnegative=True)
    same_scalar(row.get("ratio_to_gt"),safe_ratio(row["prediction_rms"],row["gt_rms"]),label+" ratio recomputation")


def validate_panel(row,stage,chains):
    require(row.get("frame_range")==list(STAGES[stage]),"Physical stage frame range changed")
    support=stage_support(stage); frames=support["frames"]
    exact_int(row.get("clip_seed_chain_count"),chains,"panel chain_count")
    unique_sources=1 if row["scope"] in ("clip_seed","clip_pooled_seeds") else chains//(2 if row["scope"]=="pooled" else 1)
    exact_int(row.get("unique_gt_frames"),unique_sources*frames,"panel unique_gt_frames")
    stats,dynamics=row["statistics"],row["dynamics"]
    exact_int(stats.get("sequence_slots"),chains,"sequence slots")
    exact_int(stats.get("frame_slots"),chains*frames,"frame slots")
    exact_int(stats.get("adjacent_frame_pairs"),chains*(frames-1),"adjacent frame pairs")
    exact_int(dynamics.get("cross_chain_stencils"),0,"cross-chain stencils")
    require(set(stats["pose"])==set(POSE_COUNTS) and set(stats["face"])==set(FACE_COUNTS),"All pose and facial groups required")
    for group,joints in POSE_COUNTS.items():
        item=stats["pose"][group]; count=chains*frames*joints
        exact_int(item.get("angle_sample_count"),count,"pose angle samples")
        matches=item.get("pck_matched_count")
        require(type(matches) is int and 0<=matches<=count,"PCK matched count")
        exact_int(item.get("pck_unmatched_count"),count-matches,"PCK unmatched count")
        same_scalar(item.get("pck_strict"),matches/count,"PCK fraction")
        require(item.get("pck_threshold_rad")==.5 and item.get("pck_comparison")=="strict_less_than","Frozen PCK threshold")
        finite(item.get("pose_rms_deg"),"pose RMS",nonnegative=True)
        for key in ("pose_angle_p95_deg","pose_angle_max_deg","physical_angle_step_p95_deg","physical_angle_step_max_deg"):
            finite(item.get(key),key,nonnegative=True)
        exact_int(item.get("joint_count"),joints,"joint count")
        exact_int(item.get("frame_slots"),chains*frames,"pose frame slots")
        exact_int(item.get("adjacent_frame_pairs"),chains*(frames-1),"pose adjacent pairs")
        exact_int(item.get("step_angle_sample_count"),chains*(frames-1)*joints,"pose step samples")
        exact_int(item.get("cross_sequence_pairs"),0,"pose cross-sequence pairs")
    for group,channels in FACE_COUNTS.items():
        item=stats["face"][group]
        exact_int(item.get("coefficient_count"),chains*frames*channels,"face coefficient count")
        exact_int(item.get("channel_count"),channels,"face channel count")
        exact_int(item.get("frame_slots"),chains*frames,"face frame slots")
        finite(item.get("rmse"),"face RMSE",nonnegative=True)
    require(set(dynamics["pose"])==set(POSE_COUNTS) and set(dynamics["face"])==set(FACE_COUNTS),"All dynamic groups required")
    for kind,groups in (("pose",POSE_COUNTS),("face",FACE_COUNTS)):
        for group in groups:
            require(set(dynamics[kind][group])==set(METRICS),"All five dynamic metrics required")
            for metric in METRICS:
                validate_dynamic(dynamics[kind][group][metric],dynamic_count(stage,kind,group,metric,chains),kind+"/"+group+"/"+metric)


def pair_scalar(a,b):
    return {"step25":a,"step50":b,"difference":None if a is None or b is None else a-b,
            "ratio_25_over_50":None if a is None or b is None else safe_ratio(a,b)}


def metric_value(panel,name):
    pieces=name.split("/")
    if pieces[0]=="dynamics":
        _,kind,group,metric,stat=pieces
        return panel["dynamics"][kind][group][metric][stat]
    kind,group,metric=pieces
    return panel["statistics"][kind][group][metric]


def report_index(reports,budget):
    require(set(reports)=={"E169","E172"},"Exactly both completed original reports required")
    index={};retained_pairs=[];controls=[];responses=[];definitions=None;groups=None
    for experiment in ("E172","E169"):
        budget.check(); report=reports[experiment];finite_tree(report)
        require(report.get("status")=="COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW","Completed audited CPU report required")
        for key in ("scientific_admission","formal_main_table_admitted","default_changed","training_authorized"):
            require(report.get(key) is False,"Original descriptive admission flag "+key)
        for key in ("optimizer_updates","model_calls_by_analyzer","gpu_calls_by_analyzer"):
            exact_int(report.get(key),0,"original "+key)
        quality=report["quality"]; cohort=COHORTS[experiment]
        expected=(42,21,6,18) if experiment=="E169" else (90,45,12,30)
        require(tuple(len(quality[key]) for key in ("condition_panels","paired_changes","gt_identity_controls","two_seed_responses"))==expected,"Original complete report support")
        require(quality.get("postprocessing")=={"release_blend":0,"angular_speed_limit":0,"smoothing":0},"Raw no-postprocessing reports")
        own_groups={"pose":quality["pose_groups"],"face":quality["face_groups"]}
        require(set(own_groups["pose"])==set(POSE_COUNTS) and set(own_groups["face"])==set(FACE_COUNTS),"Canonical region names")
        for kind,counts,maximum in (("pose",POSE_COUNTS,47),("face",FACE_COUNTS,51)):
            for group,count in counts.items():
                ids=own_groups[kind][group]
                require(type(ids) is list and len(ids)==count and len(set(ids))==count and all(type(i) is int and 0<=i<maximum for i in ids),"Canonical group indices")
        require(groups is None or groups==own_groups,"Both reports share exact physical groups")
        groups=own_groups
        cohort_index={}
        for row in quality["condition_panels"]:
            steps,stage,scope=row.get("steps"),row.get("stage"),row.get("scope")
            require(type(steps) is int and steps in STEPS and stage in STAGES,"Fixed stage and solver identity")
            clip,seed=row.get("clip"),row.get("seed")
            if scope=="clip_seed":
                require(clip in cohort and type(seed) is int and seed in SEEDS,"Original source/seed identity")
                chains=1
            elif scope=="clip_pooled_seeds":
                require(clip in cohort and seed is None,"Original per-source pooled identity");chains=2
            elif scope=="pooled":
                require(clip is None and seed is None,"Original pooled identity");chains=len(cohort)*2
            elif scope=="seed_pooled_clips" and experiment=="E172":
                require(clip is None and type(seed) is int and seed in SEEDS,"Original pooled seed identity");chains=len(cohort)
            else:
                raise SummaryError("Unrecognized original panel scope")
            key=(steps,stage,scope,clip,seed)
            require(key not in cohort_index,"Duplicate original condition panel")
            validate_panel(row,stage,chains)
            cohort_index[key]=row
            if scope=="clip_seed":
                require(key not in index,"Source belongs to multiple original batches")
                index[key]=row
            own_def={key:value for key,value in row["dynamics"].items() if key not in ("pose","face")}
            own_def["stage_boundary_note"]=quality["stage_boundary_note"]
            require(definitions is None or definitions==own_def,"Both reports share exact derivative and amplitude definitions")
            definitions=own_def
        wanted={(steps,stage,"clip_seed",clip,seed) for steps in STEPS for stage in STAGES for clip in cohort for seed in SEEDS}
        wanted|={(steps,stage,"clip_pooled_seeds",clip,None) for steps in STEPS for stage in STAGES for clip in cohort}
        wanted|={(steps,stage,"pooled",None,None) for steps in STEPS for stage in STAGES}
        if experiment=="E172":
            wanted|={(steps,stage,"seed_pooled_clips",None,seed) for steps in STEPS for stage in STAGES for seed in SEEDS}
        require(set(cohort_index)==wanted,"Missing or extra original panel identity")
        # Old source pools are retained as evidence. Their recoverable values
        # must agree with the underlying source/seed rows before reuse.
        for key,row in cohort_index.items():
            steps,stage,scope,clip,seed=key
            if scope=="clip_seed":
                continue
            selected_clips=(clip,) if clip is not None else cohort
            selected_seeds=(seed,) if seed is not None else SEEDS
            basis=[cohort_index[(steps,stage,"clip_seed",source,nested_seed)]
                   for source in selected_clips for nested_seed in selected_seeds]
            for kind,count_key,value_key,counts in (("pose","angle_sample_count","pose_rms_deg",POSE_COUNTS),
                                                   ("face","coefficient_count","rmse",FACE_COUNTS)):
                for group in counts:
                    values=[item["statistics"][kind][group] for item in basis]
                    same_scalar(row["statistics"][kind][group][value_key],weighted_rms(values,count_key,value_key)[2],"Original pool RMS")
                    if kind=="pose":
                        exact_int(row["statistics"][kind][group]["pck_matched_count"],sum(item["pck_matched_count"] for item in values),"Original pooled PCK")
            for kind,counts in (("pose",POSE_COUNTS),("face",FACE_COUNTS)):
                for group in counts:
                    for metric in METRICS:
                        values=[item["dynamics"][kind][group][metric] for item in basis]
                        for field in ("prediction_rms","gt_rms","matched_error_rms"):
                            same_scalar(row["dynamics"][kind][group][metric][field],weighted_rms(values,"sample_count",field)[2],"Original dynamic pool "+field)
        pair_seen=set()
        for row in quality["paired_changes"]:
            key=(row["stage"],row["scope"],row.get("clip"),row.get("seed"))
            require(key not in pair_seen,"Duplicate original paired-change identity");pair_seen.add(key)
            require((25,)+key in cohort_index and (50,)+key in cohort_index,"Pair has no full matching original panels")
            require(set(row["metrics"])==PAIR_NAMES and row.get("noninferiority_or_acceptance_gate") is False,"Complete185 paired metrics and descriptive scope")
            a,b=cohort_index[(25,)+key],cohort_index[(50,)+key]
            for name,metric in row["metrics"].items():
                expected_value=pair_scalar(metric_value(a,name),metric_value(b,name))
                require(set(metric)==set(expected_value),"Paired metric fields")
                for field,value in expected_value.items():
                    same_scalar(metric[field],value,"paired "+name+"/"+field)
            if row["scope"] in ("clip_seed","clip_pooled_seeds"):
                retained_pairs.append({**copy.deepcopy(row),"original_experiment":experiment,
                                       "original_batch_size":len(cohort)})
        require(len(pair_seen)==len(wanted)//2,"Complete original pairs")
        gt_seen=set()
        for row in quality["gt_identity_controls"]:
            key=(row["stage"],row["clip"])
            require(key not in gt_seen and row["stage"] in STAGES and row["clip"] in cohort,"GT controls original support")
            gt_seen.add(key)
            validate_panel({**row,"frame_range":list(STAGES[row["stage"]]),"scope":"clip_seed",
                            "clip_seed_chain_count":1,"unique_gt_frames":stage_support(row["stage"])["frames"]},row["stage"],1)
            for group in POSE_COUNTS:
                require(abs(row["statistics"]["pose"][group]["pose_rms_deg"])<=1e-10 and row["statistics"]["pose"][group]["pck_strict"]==1,"GT pose identity control")
            for group in FACE_COUNTS:
                require(row["statistics"]["face"][group]["rmse"]==0,"GT face identity control")
            for kind,counts in (("pose",POSE_COUNTS),("face",FACE_COUNTS)):
                for group in counts:
                    for metric in METRICS:
                        control=row["dynamics"][kind][group][metric]
                        same_scalar(control["prediction_rms"],control["gt_rms"],"GT identity dynamic energy")
                        if control["sample_count"]:
                            require(control["matched_error_rms"]==0,"GT dynamic matched identity")
                        for steps in STEPS:
                            for seed in SEEDS:
                                same_scalar(cohort_index[(steps,row["stage"],"clip_seed",row["clip"],seed)]["dynamics"][kind][group][metric]["gt_rms"],
                                            control["gt_rms"],"Source GT energy bound to identity control")
            controls.append({**copy.deepcopy(row),"original_experiment":experiment})
        require(gt_seen=={(stage,clip) for stage in STAGES for clip in cohort},"Complete original GT controls")
        response_seen=set()
        for row in quality["two_seed_responses"]:
            key=(row["steps"],row["stage"],row["scope"],row.get("clip"))
            require(key not in response_seen and row["steps"] in STEPS and row["stage"] in STAGES,"Duplicate or invalid seed response identity")
            require(row["scope"]=="clip" and row.get("clip") in cohort or row["scope"]=="pooled" and row.get("clip") is None,"Seed response original support")
            response_seen.add(key)
            require(type(row.get("pair_count")) is int and row.get("pair_count")==1 and row.get("descriptive_only") is True and row.get("population_diversity_claim") is False,"One descriptive two-seed distance")
            require(set(row["pose_distance_rms_deg"])==set(POSE_COUNTS) and set(row["face_distance_rmse"])==set(FACE_COUNTS),"Seed distance regions")
            for value in list(row["pose_distance_rms_deg"].values())+list(row["face_distance_rmse"].values()):
                finite(value,"seed distance",nonnegative=True)
            if row["scope"]=="clip":
                responses.append({**copy.deepcopy(row),"original_experiment":experiment,"original_batch_size":len(cohort)})
        require(len(response_seen)==2*3*(len(cohort)+1),"Complete original seed responses")
    require(len(index)==72 and len(retained_pairs)==54 and len(controls)==18 and len(responses)==36,"Complete unique six-source support")
    # Each raw GT reference is reused for both seeds and both solvers. Its
    # scalar energy must be identical; source identity is never duplicated.
    for clip in CLIPS:
        for stage in STAGES:
            for kind,group_counts in (("pose",POSE_COUNTS),("face",FACE_COUNTS)):
                for group in group_counts:
                    for metric in METRICS:
                        values=[index[(steps,stage,"clip_seed",clip,seed)]["dynamics"][kind][group][metric]["gt_rms"] for steps in STEPS for seed in SEEDS]
                        for value in values[1:]:
                            same_scalar(value,values[0],"GT invariance "+clip+"/"+stage+"/"+kind+"/"+group+"/"+metric)
    return index,retained_pairs,controls,responses,definitions,groups


def weighted_rms(rows,count_key,value_key):
    count=sum(row[count_key] for row in rows)
    if count==0:
        return count,0.,None
    squared=math.fsum(row[count_key]*row[value_key]**2 for row in rows if row[count_key])
    require(math.isfinite(squared) and squared>=0,"Finite reconstructed squared energy")
    return count,squared,math.sqrt(squared/count)


def aggregate_panel(rows,steps,stage,scope,seed=None):
    frames=stage_support(stage)["frames"]
    result={"steps":steps,"stage":stage,"frame_range":list(STAGES[stage]),"scope":scope,
            **({"seed":seed} if seed is not None else {}),"clip_seed_chain_count":len(rows),
            "unique_gt_frames":6*frames,"generated_frame_slots":len(rows)*frames,
            "source_clips":list(CLIPS),"source_count":6,"speaker_count":4,
            "seed_values":[seed] if seed is not None else list(SEEDS),
            "statistics":{"pose":{},"face":{}},"dynamics":{"pose":{},"face":{},"cross_chain_stencils":0},
            "aggregation":"Only identical-stage clip_seed sufficient counts; no derivative recomputation or cross-chain adjacency"}
    for group in POSE_COUNTS:
        values=[row["statistics"]["pose"][group] for row in rows]
        count,squared,rms=weighted_rms(values,"angle_sample_count","pose_rms_deg")
        matches=sum(row["pck_matched_count"] for row in values)
        result["statistics"]["pose"][group]={"angle_sample_count":count,"pose_error_sum_squares_deg2":squared,
            "pose_rms_deg":rms,"pck_matched_count":matches,"pck_unmatched_count":count-matches,
            "pck_strict":matches/count,"pck_threshold_rad":.5,"pck_comparison":"strict_less_than",
            "pose_angle_max_deg":max(row["pose_angle_max_deg"] for row in values),
            "physical_angle_step_max_deg":max(row["physical_angle_step_max_deg"] for row in values),
            "pose_angle_p95_deg":None,"physical_angle_step_p95_deg":None,
            "p95_availability":"UNAVAILABLE_FROM_JSON_AGGREGATES",
            "max_aggregation":"exact maximum of within-source maxima; no averaging"}
    for group in FACE_COUNTS:
        values=[row["statistics"]["face"][group] for row in rows]
        count,squared,rms=weighted_rms(values,"coefficient_count","rmse")
        result["statistics"]["face"][group]={"coefficient_count":count,"error_sum_squares":squared,"rmse":rms,
            "channel_count":FACE_COUNTS[group],"frame_slots":len(rows)*frames,
            "nonlinear_bias_or_range_summary_pooled":False}
    for kind,groups in (("pose",POSE_COUNTS),("face",FACE_COUNTS)):
        for group in groups:
            result["dynamics"][kind][group]={}
            for metric in METRICS:
                values=[row["dynamics"][kind][group][metric] for row in rows]
                count,squared,p=weighted_rms(values,"sample_count","prediction_rms")
                _,gs,g=weighted_rms(values,"sample_count","gt_rms")
                _,es,e=weighted_rms(values,"sample_count","matched_error_rms")
                unique_gt_count=count//(2 if scope=="pooled" else 1)
                result["dynamics"][kind][group][metric]={"sample_count":count,"prediction_rms":p,"gt_rms":g,
                    "matched_error_rms":e,"ratio_to_gt":None if count==0 else safe_ratio(p,g),
                    "prediction_sum_squares":squared,"gt_sum_squares":gs,"matched_error_sum_squares":es,
                    "unique_gt_sample_count":unique_gt_count,"gt_reference_reuse_per_source":2 if scope=="pooled" else 1,
                    "null_reason":"NO_WITHIN_STAGE_SEAM_STENCILS" if count==0 else None}
    return result


def pair_aggregates(panels):
    index={(row["steps"],row["stage"],row["scope"],row.get("seed")):row for row in panels}
    pairs=[]
    for row in panels:
        if row["steps"]!=25:
            continue
        baseline=index[(50,row["stage"],row["scope"],row.get("seed"))]
        names={"pose/"+group+"/"+metric for group in POSE_COUNTS for metric in ("pck_strict","pose_rms_deg")}
        names|={"face/"+group+"/rmse" for group in FACE_COUNTS}
        names|={name for name in PAIR_NAMES if name.startswith("dynamics/")}
        pairs.append({"stage":row["stage"],"scope":row["scope"],**({"seed":row["seed"]} if "seed" in row else {}),
                      "metrics":{name:pair_scalar(metric_value(row,name),metric_value(baseline,name)) for name in sorted(names)},
                      "noninferiority_or_acceptance_gate":False,"ratios_recomputed_after_pooling":True})
    return pairs


def direction_summary(pairs):
    summaries=[]
    for stage in STAGES:
        for scope in ("clip_pooled_seeds","clip_seed"):
            source=[row for row in pairs if row["stage"]==stage and row["scope"]==scope]
            require(len(source)==(6 if scope=="clip_pooled_seeds" else 12),"Direction summary complete source support")
            source=sorted(source,key=lambda row:(CLIPS.index(row["clip"]),SEEDS.index(row["seed"]) if "seed" in row else -1))
            for name in sorted(PAIR_NAMES):
                values=[{**{key:row[key] for key in ("clip","seed") if key in row},**row["metrics"][name]} for row in source]
                defined=[row for row in values if row["difference"] is not None]
                ratios=[row for row in values if row["ratio_25_over_50"] is not None]
                summaries.append({"stage":stage,"scope":scope,"metric":name,"source_count":6,
                    "nested_clip_seed_slots":len(source),"increased_count":sum(row["difference"]>0 for row in defined),
                    "decreased_count":sum(row["difference"]<0 for row in defined),"unchanged_count":sum(row["difference"]==0 for row in defined),
                    "undefined_count":len(values)-len(defined),
                    "minimum_difference_case":min(defined,key=lambda row:row["difference"]) if defined else None,
                    "maximum_difference_case":max(defined,key=lambda row:row["difference"]) if defined else None,
                    "minimum_ratio_case":min(ratios,key=lambda row:row["ratio_25_over_50"]) if ratios else None,
                    "maximum_ratio_case":max(ratios,key=lambda row:row["ratio_25_over_50"]) if ratios else None,
                    "interpretation":"Sign of25-minus50 scalar change; not a universal improvement/regression decision"})
    return summaries


def timing_strata(reports):
    strata=[]
    for experiment in ("E169","E172"):
        timing=reports[experiment]["timing"];cohort=COHORTS[experiment]
        require(timing.get("end_to_end_latency_claim") is False and timing.get("repeated_timing_consistency_evaluated") is False
            and timing.get("steady_state_timing_claim") is False,"Descriptive single-repetition timing scope")
        exact_int(timing.get("actual_field_calls_including_warmup"),9900,"historical timing calls")
        rows=timing["all_repetitions"]
        require(len(rows)==4 and [(r["steps"],r["seed"],r["repetition"]) for r in rows]==[(steps,seed,0) for steps in STEPS for seed in SEEDS],"Original timing order")
        require(all(type(row[key]) is int for row in rows for key in ("steps","seed","repetition")),"Exact timing identities")
        totals=[];total_calls=0
        for steps in STEPS:
            values=[r for r in rows if r["steps"]==steps]
            for row in values:
                require(len(row["window_seconds"])==16 and all(finite(v,"window seconds")>0 for v in row["window_seconds"]),"16 positive timings")
                require(row["window_field_calls"]==[steps*4]*16 and all(type(v) is int for v in row["window_field_calls"]),"Batched NFE timing counts")
                same_scalar(row["sampling_seconds"],sum(row["window_seconds"]),"sampling total")
                same_scalar(row["first_window_seconds"],row["window_seconds"][0],"cold timing")
                same_scalar(row["later_windows_seconds"],sum(row["window_seconds"][1:]),"own-history timing")
                total_calls+=sum(row["window_field_calls"])
            totals.append({"steps":steps,"sum_sampling_seconds_two_seed_chains":math.fsum(r["sampling_seconds"] for r in values),
                           "per_seed_sampling_seconds":[{"seed":r["seed"],"seconds":r["sampling_seconds"]} for r in values],
                           "batched_field_calls_excluding_warmup":steps*4*16*2})
        warmups=timing["warmups_excluded_from_sampling_comparison"]
        require(len(warmups)==2 and [row["steps"] for row in warmups]==[50,25],"Separate ordered warmups")
        for row in warmups:
            require(type(row["steps"]) is int,"Exact warmup solver identity")
            exact_int(row["seed"],SEEDS[0],"warmup seed");exact_int(row["window_index"],0,"warmup window")
            exact_int(row["field_calls"],row["steps"]*4,"warmup NFE")
            require(finite(row["sampling_seconds"],"warmup seconds")>0,"Warmup sampling timing")
            total_calls+=row["field_calls"]
        exact_int(total_calls,9900,"whole historical timing sum")
        strata.append({"original_experiment":experiment,"original_batch_size":len(cohort),"clips":list(cohort),
            "scope":timing["scope"],"single_ordered_repetition":True,"per_seed_measurements":copy.deepcopy(rows),
            "warmups_separate":copy.deepcopy(warmups),"solver_totals":totals,
            "sum_sampling_seconds_25_over_50":totals[1]["sum_sampling_seconds_two_seed_chains"]/totals[0]["sum_sampling_seconds_two_seed_chains"],
            "sum_sampling_seconds_50_over_25":totals[0]["sum_sampling_seconds_two_seed_chains"]/totals[1]["sum_sampling_seconds_two_seed_chains"],
            "combined_across_batch_sizes":False,"per_clip_latency_claim":False,"confidence_intervals":False})
    return strata


def build_summary(reports,inputs=None,budget=None):
    budget=Budget({"wall_seconds":60,"rss_bytes":1<<30}) if budget is None else budget
    started=time.monotonic();budget.check()
    index,pairs,controls,responses,definitions,groups=report_index(reports,budget)
    panels=[]
    for steps in STEPS:
        for stage in STAGES:
            for scope,selected in (("pooled",SEEDS),("seed_pooled_clips",(SEEDS[0],)),("seed_pooled_clips",(SEEDS[1],))):
                budget.check()
                rows=[index[(steps,stage,"clip_seed",clip,seed)] for clip in CLIPS for seed in selected]
                panels.append(aggregate_panel(rows,steps,stage,scope,selected[0] if len(selected)==1 else None))
    directions=direction_summary(pairs);budget.check()
    result={"schema":SCHEMA,"experiment":"E-173","status":"COMPLETE_CPU_JSON_SUMMARY_REQUIRES_INDEPENDENT_REVIEW",
            "input_bindings":copy.deepcopy(inputs or {}),"aggregate_panels":panels,"pooled_paired_changes":pair_aggregates(panels),
            "source_paired_changes":pairs,"metric_direction_summary":directions,"two_seed_responses":responses,
            "gt_identity_controls":controls,"pose_groups":groups["pose"],"face_groups":groups["face"],
            "definitions":definitions,"timing_by_original_batch":timing_strata(reports),
            "support":{"clips":list(CLIPS),"speaker_indices":list(SPEAKERS),"source_clips":6,"distinct_speakers":4,
                       "seeds":list(SEEDS),"source_seed_chains_per_solver":12,"unique_gt_frames_full":1080,
                       "generated_frame_slots_full_per_solver":2160,"source_paired_rows":18,"clip_seed_paired_rows":36,
                       "retained_metrics_per_paired_row":185,"retained_two_seed_source_responses":36,"aggregate_panels":18,
                       "gt_identity_source_stage_controls":18,"windows_are_independent_samples":False,
                       "seeds_nested_within_source":True,"sources_nested_within_speaker":True,"population_inference":False},
            "reconstruction":{"rms":"sqrt(sum(sample_count_i * rms_i^2) / sum(sample_count_i)); sufficient-count reconstruction from serialized float64 scalars",
                              "pck":"sum matched count / sum angle samples; strict theta<0.5rad",
                              "dynamic_ratio":"ratio of reconstructed prediction RMS to reconstructed GT RMS",
                              "p95":"Unavailable from JSON scalar aggregates; original per-source185 paired metrics retained",
                              "maxima":"Exact maximum of original maxima, never their mean",
                              "gt":"Reference reused once per seed; unique and duplicated dynamic counts explicit",
                              "stages":"full is computed from its own original rows; never sum first30 and later150",
                              "diversity":"36 original source-specific two-seed distances retained; no pooled population diversity"},
            "scientific_admission":False,"formal_main_table_admitted":False,"default_changed":False,"training_authorized":False,
            "optimizer_updates":0,"model_calls":0,"cuda_calls":0,"prediction_arrays_loaded":False,
            "new_six_clip_gpu_experiment_run":False,"naturalness_claim":False,"noninferiority_claim":False,
            "population_claim":False,"cross_batch_combined_speedup":None,"per_clip_latency_claim":False,
            "postprocessing":{"release_blend":0,"angular_speed_limit":0,"smoothing":0},
            "resources":{"analysis_seconds":time.monotonic()-started,"peak_rss_bytes":budget.peak_rss,
                         "control":"Shared60-second/1GiB cooperative CPU observations; no hard OS stop"}}
    budget.check()
    return result


def publish_report(output,report,budget,final_check=None):
    output=Path(output)
    require(output.absolute()==(ROOT/SUMMARY_REL).absolute() and output.resolve().is_relative_to(ROOT.resolve())
        and not output.exists() and not any(path.is_symlink() for path in output.parents),"Fresh confined CPU summary output")
    budget.check()
    encoded=(json.dumps(report,allow_nan=False,separators=(",",":"))+"\n").encode("utf-8")
    require(len(encoded)<=MAX_BYTES,"CPU summary encoded byte cap")
    output.mkdir(exist_ok=False)
    pending=output/(REPORT_NAME+".pending");target=output/REPORT_NAME
    seal_pending=output/(SEAL_NAME+".pending");seal=output/SEAL_NAME
    published=[]
    def remember(path):
        info=path.stat()
        published.append((path,info.st_dev,info.st_ino))
    try:
        with pending.open("xb") as stream:
            stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        budget.check();os.link(pending,target);remember(target);budget.check()
        receipt={"schema":SCHEMA,"status":report["status"],"summary_path":REPORT_NAME,
            "summary_sha256":hashlib.sha256(encoded).hexdigest(),"summary_bytes":len(encoded),
            "protocol_sha256":report["bindings"]["protocol_sha256"],"input_bindings":report["input_bindings"],
            "model_calls":0,"cuda_calls":0,"prediction_arrays_loaded":False,
            "cpu_seconds_before_completion":budget.clock()-budget.started,"peak_rss_bytes":budget.peak_rss,
            "scientific_admission":False,"formal_main_table_admitted":False}
        raw=(json.dumps(receipt,allow_nan=False,separators=(",",":"))+"\n").encode("utf-8")
        require(len(encoded)+len(raw)<=MAX_BYTES,"Shared summary+completion byte cap")
        with seal_pending.open("xb") as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        budget.check();os.link(seal_pending,seal);remember(seal);budget.check()
        pending.unlink();seal_pending.unlink()
        if final_check is not None:
            final_check()
        budget.check()
        return receipt
    except BaseException:
        for path,dev,inode in reversed(published):
            try:
                info=path.lstat()
                if path.parent==output and info.st_dev==dev and info.st_ino==inode and not path.is_symlink():
                    path.unlink()
            except FileNotFoundError:
                pass
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",required=True,type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args(argv)
    from assets import e9_six_source_summary_contract_v1 as contract
    budget=Budget({"wall_seconds":60,"rss_bytes":1<<30})
    original_sha=hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    protocol=contract.validate_protocol(args.protocol,root=ROOT,verify_files=True)
    require(hashlib.sha256(args.protocol.read_bytes()).hexdigest()==original_sha,"Protocol changed during initial admission")
    budget.check()
    if not args.execute:
        print(json.dumps({"status":"VALIDATED_ONLY_NO_SUMMARY_EXECUTION","model_calls":0,"cuda_calls":0,
                          "torch_imported":"torch" in sys.modules,"prediction_arrays_loaded":False,"output_written":False}))
        return 0
    require(args.output is not None and args.output.absolute()==(ROOT/SUMMARY_REL).absolute(),"Fixed fresh CPU summary output required")
    reports=contract.load_reports(protocol,root=ROOT);budget.check()
    report=build_summary(reports,protocol["inputs"],budget)
    report["bindings"]={"protocol_sha256":original_sha,"producer_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    def unchanged_inputs():
        current=contract.validate_protocol(args.protocol,root=ROOT,verify_files=True)
        require(current==protocol and hashlib.sha256(args.protocol.read_bytes()).hexdigest()==original_sha,"CPU input/protocol identities changed during analysis/publication")
    unchanged_inputs()
    budget.check()
    receipt=publish_report(args.output,report,budget,final_check=unchanged_inputs)
    print(json.dumps(receipt))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
