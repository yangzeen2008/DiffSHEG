"""Meaningful synthetic CPU controls; no historical prediction array is read."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from assets import analyze_e9_six_source_summary_v1 as producer
from assets import e9_six_source_summary_contract_v1 as contract
from assets.analyze_official_pair_quality_regions import Budget,ResourceStop

# The fixture is sufficient-count JSON, built without a scorer or predictions.
P={"all":47,"arm":8,"finger":36,"left_finger":18,"right_finger":18}
F={"all":51,"upper_face":24,"mouth_jaw":27,"jawOpen":1,"brow":5}
SUPPORT={"full":(180,179,177,45,132),"first30":(30,29,27,0,27),"later150":(150,149,147,42,105)}
RANGES={"full":[0,180],"first30":[0,30],"later150":[30,180]}
M=("speed","jerk","amplitude","seam_jerk","interior_jerk")
NAMES=(["pose/"+g+"/"+m for g in P for m in ("pck_strict","pose_rms_deg","pose_angle_p95_deg","pose_angle_max_deg","physical_angle_step_p95_deg","physical_angle_step_max_deg")]
       +["face/"+g+"/rmse" for g in F]
       +["dynamics/"+k+"/"+g+"/"+m+"/"+s for k,groups in (("pose",P),("face",F)) for g in groups for m in M for s in ("prediction_rms","matched_error_rms","ratio_to_gt")])


def ratio(a,b):
    return None if a is None or b is None or abs(b)<=1e-12 else a/b


def value(row,name):
    parts=name.split("/")
    return row["dynamics"][parts[1]][parts[2]][parts[3]][parts[4]] if parts[0]=="dynamics" else row["statistics"][parts[0]][parts[1]][parts[2]]


def paired(a,b):
    return {"step25":a,"step50":b,"difference":None if a is None or b is None else a-b,"ratio_25_over_50":ratio(a,b)}


def fixture_panel(clip,seed,steps,stage,gt=False):
    ci=producer.CLIPS.index(clip);si=producer.SEEDS.index(seed)
    frames,edges,stencils,seams,interior=SUPPORT[stage]
    factor=1 if steps==50 else 1.03+.01*ci
    scalar=(1+ci+2*si)*factor
    row={"steps":steps,"stage":stage,"frame_range":RANGES[stage][:],"scope":"clip_seed","clip":clip,"seed":seed,
         "clip_seed_chain_count":1,"unique_gt_frames":frames,
         "statistics":{"sequence_slots":1,"frame_slots":frames,"adjacent_frame_pairs":edges,"pose":{},"face":{}},
         "dynamics":{"pose":{},"face":{},"cross_chain_stencils":0,"velocity_definition":"synthetic principal-increment components",
                     "jerk_definition":"synthetic within-chain proxy","amplitude_definition":"synthetic fixed anchor"}}
    for g,n in P.items():
        count=frames*n;matches=count if gt else count//(2+ci+si)
        row["statistics"]["pose"][g]={"angle_sample_count":count,"pck_matched_count":matches,"pck_unmatched_count":count-matches,"pck_strict":matches/count,
            "pck_threshold_rad":.5,"pck_comparison":"strict_less_than","pose_rms_deg":0. if gt else scalar,
            "pose_angle_p95_deg":0. if gt else scalar+1,"pose_angle_max_deg":0. if gt else scalar+2,
            "physical_angle_step_p95_deg":scalar+3,"physical_angle_step_max_deg":scalar+4,
            "joint_count":n,"frame_slots":frames,"adjacent_frame_pairs":edges,"step_angle_sample_count":edges*n,"cross_sequence_pairs":0}
    for g,n in F.items():
        row["statistics"]["face"][g]={"coefficient_count":frames*n,"channel_count":n,"frame_slots":frames,"rmse":0. if gt else scalar/10}
    for kind,groups in (("pose",P),("face",F)):
        for g,n in groups.items():
            row["dynamics"][kind][g]={}
            for mi,m in enumerate(M):
                slots={"speed":edges,"jerk":stencils,"amplitude":frames,"seam_jerk":seams,"interior_jerk":interior}[m]
                count=slots*n*(3 if kind=="pose" and m!="amplitude" else 1)
                # This legitimate zero-GT channel tests undefined ratios with
                # positive support, independently of zero seam support.
                ground=0. if kind=="face" and g=="jawOpen" and m=="amplitude" else (2+ci)*(mi+1)
                pred=ground if gt else scalar*(mi+1)
                item={"sample_count":count,"prediction_rms":pred,"gt_rms":ground,"matched_error_rms":0. if gt else abs(pred-ground)+.25,"ratio_to_gt":ratio(pred,ground)}
                if not count:
                    item={"sample_count":0,"prediction_rms":None,"gt_rms":None,"matched_error_rms":None,"ratio_to_gt":None}
                row["dynamics"][kind][g][m]=item
    return row


def fixture_pool(rows,scope,clip=None,seed=None):
    row=copy.deepcopy(rows[0]);row["scope"]=scope
    for key in ("clip","seed"):
        row.pop(key,None)
    if clip is not None:row["clip"]=clip
    if seed is not None:row["seed"]=seed
    chains=len(rows);frames=SUPPORT[row["stage"]][0]
    row["clip_seed_chain_count"]=chains;row["unique_gt_frames"]=frames*len({r["clip"] for r in rows})
    row["statistics"].update(sequence_slots=chains,frame_slots=chains*frames,adjacent_frame_pairs=chains*(frames-1))
    for kind,groups in (("pose",P),("face",F)):
        for group in groups:
            items=[r["statistics"][kind][group] for r in rows];out=row["statistics"][kind][group]
            countkey,rmskey=("angle_sample_count","pose_rms_deg") if kind=="pose" else ("coefficient_count","rmse")
            denominator=sum(i[countkey] for i in items)
            out[countkey]=denominator;out[rmskey]=math.sqrt(sum(i[countkey]*i[rmskey]*i[rmskey] for i in items)/denominator)
            out["frame_slots"]=chains*frames
            if kind=="pose":
                out["pck_matched_count"]=sum(i["pck_matched_count"] for i in items);out["pck_unmatched_count"]=denominator-out["pck_matched_count"]
                out["pck_strict"]=out["pck_matched_count"]/denominator;out["adjacent_frame_pairs"]=chains*(frames-1);out["step_angle_sample_count"]=chains*(frames-1)*groups[group]
                for key in ("pose_angle_p95_deg","pose_angle_max_deg","physical_angle_step_p95_deg","physical_angle_step_max_deg"):
                    out[key]=max(i[key] for i in items)
            for metric in M:
                values=[r["dynamics"][kind][group][metric] for r in rows];item=row["dynamics"][kind][group][metric]
                count=sum(v["sample_count"] for v in values);item["sample_count"]=count
                for key in ("prediction_rms","gt_rms","matched_error_rms"):
                    item[key]=math.sqrt(sum(v["sample_count"]*v[key]*v[key] for v in values)/count) if count else None
                item["ratio_to_gt"]=ratio(item["prediction_rms"],item["gt_rms"])
    return row


def fixtures():
    reports={}
    for experiment,cohort in producer.COHORTS.items():
        panels=[];controls=[];responses=[]
        for steps in (50,25):
            for stage in SUPPORT:
                own=[fixture_panel(c,s,steps,stage) for c in cohort for s in producer.SEEDS]
                panels.extend(own)
                panels.extend(fixture_pool([r for r in own if r["clip"]==c],"clip_pooled_seeds",clip=c) for c in cohort)
                if experiment=="E172":
                    panels.extend(fixture_pool([r for r in own if r["seed"]==s],"seed_pooled_clips",seed=s) for s in producer.SEEDS)
                panels.append(fixture_pool(own,"pooled"))
                for clip in (*cohort,None):
                    responses.append({"steps":steps,"stage":stage,"scope":"clip" if clip else "pooled",**({"clip":clip} if clip else {}),
                        "pair_count":1,"descriptive_only":True,"population_diversity_claim":False,
                        "pose_distance_rms_deg":{g:1. for g in P},"face_distance_rmse":{g:.1 for g in F}})
        for stage in SUPPORT:
            for clip in cohort:
                control=fixture_panel(clip,producer.SEEDS[0],50,stage,True)
                controls.append({k:control[k] for k in ("stage","clip","statistics","dynamics")})
        pairs=[];index={(r["steps"],r["stage"],r["scope"],r.get("clip"),r.get("seed")):r for r in panels}
        for a in panels:
            if a["steps"]!=25:continue
            b=index[(50,a["stage"],a["scope"],a.get("clip"),a.get("seed"))]
            pairs.append({k:a[k] for k in ("stage","scope","clip","seed") if k in a}|
                {"metrics":{name:paired(value(a,name),value(b,name)) for name in NAMES},"noninferiority_or_acceptance_gate":False})
        timingrows=[]
        for steps in (50,25):
            for si,seed in enumerate(producer.SEEDS):
                windows=[float(steps/25+si+.5)]*16
                timingrows.append({"steps":steps,"seed":seed,"repetition":0,"window_seconds":windows,"window_field_calls":[4*steps]*16,
                    "sampling_seconds":sum(windows),"first_window_seconds":windows[0],"later_windows_seconds":sum(windows[1:])})
        reports[experiment]={"status":"COMPLETE_CPU_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW","scientific_admission":False,"formal_main_table_admitted":False,
            "default_changed":False,"training_authorized":False,"optimizer_updates":0,"model_calls_by_analyzer":0,"gpu_calls_by_analyzer":0,
            "quality":{"condition_panels":panels,"paired_changes":pairs,"gt_identity_controls":controls,"two_seed_responses":responses,
                "pose_groups":{g:list(range(n)) for g,n in P.items()},"face_groups":{g:list(range(n)) for g,n in F.items()},
                "postprocessing":{"release_blend":0,"angular_speed_limit":0,"smoothing":0},"stage_boundary_note":"synthetic within physical stage only"},
            "timing":{"scope":"synthetic synchronized batch sampling","end_to_end_latency_claim":False,"repeated_timing_consistency_evaluated":False,
                "steady_state_timing_claim":False,"actual_field_calls_including_warmup":9900,"all_repetitions":timingrows,
                "warmups_excluded_from_sampling_comparison":[{"steps":s,"seed":producer.SEEDS[0],"window_index":0,"field_calls":s*4,"sampling_seconds":1.} for s in (50,25)]}}
    return reports


class SixSourceSummaryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=fixtures();cls.summary=producer.build_summary(cls.source)

    def reject(self,mutate):
        reports=copy.deepcopy(self.source);mutate(reports)
        with self.assertRaises((producer.SummaryError,KeyError)):
            producer.build_summary(reports)

    def test_weighted_rms_uses_energy_not_arithmetic_mean(self):
        n,ss,rms=producer.weighted_rms([{"n":1,"r":1.},{"n":3,"r":3.}],"n","r")
        self.assertEqual((n,ss),(4,28.));self.assertAlmostEqual(rms,math.sqrt(7))
        pooled=self.summary["aggregate_panels"][0]["statistics"]["pose"]["all"]
        self.assertAlmostEqual(pooled["pose_rms_deg"],math.sqrt(sum((1+ci+2*si)**2 for ci in range(6) for si in range(2))/12))
        self.assertEqual(pooled["angle_sample_count"],12*180*47)

    def test_pck_counts_pool_before_division(self):
        pooled=self.summary["aggregate_panels"][0]["statistics"]["pose"]["all"]
        matched=sum((180*47)//(2+ci+si) for ci in range(6) for si in range(2))
        self.assertEqual(pooled["pck_matched_count"],matched);self.assertEqual(pooled["pck_strict"],matched/(12*180*47))

    def test_dynamic_ratio_reconstructed_after_both_energy_pools(self):
        row=self.summary["aggregate_panels"][0]["dynamics"]["pose"]["arm"]["speed"]
        expected=math.sqrt(sum((1+ci+2*si)**2 for ci in range(6) for si in range(2))/sum((2+ci)**2 for ci in range(6) for _ in range(2)))
        self.assertAlmostEqual(row["ratio_to_gt"],expected)
        self.assertNotAlmostEqual(row["ratio_to_gt"],sum((1+ci+2*si)/(2+ci) for ci in range(6) for si in range(2))/12)

    def test_physical_stage_support_not_first_plus_later(self):
        panels={(r["stage"],r["scope"],r.get("seed")):r for r in self.summary["aggregate_panels"] if r["steps"]==50}
        whole=panels[("full","pooled",None)]["dynamics"]["pose"]["finger"]
        early=panels[("first30","pooled",None)]["dynamics"]["pose"]["finger"]
        late=panels[("later150","pooled",None)]["dynamics"]["pose"]["finger"]
        self.assertEqual(whole["speed"]["sample_count"],12*179*36*3)
        self.assertNotEqual(whole["speed"]["sample_count"],early["speed"]["sample_count"]+late["speed"]["sample_count"])
        self.assertEqual((whole["seam_jerk"]["sample_count"],late["seam_jerk"]["sample_count"]),(12*45*36*3,12*42*36*3))
        self.assertEqual(whole["amplitude"]["sample_count"],12*180*36)

    def test_zero_support_and_zero_gt_are_different_nulls(self):
        early=next(r for r in self.summary["aggregate_panels"] if r["steps"]==50 and r["stage"]=="first30" and r["scope"]=="pooled")
        seam=early["dynamics"]["pose"]["arm"]["seam_jerk"]
        self.assertEqual(seam["sample_count"],0);self.assertIsNone(seam["prediction_rms"]);self.assertIsNone(seam["ratio_to_gt"])
        jaw=early["dynamics"]["face"]["jawOpen"]["amplitude"]
        self.assertEqual(jaw["sample_count"],360);self.assertEqual(jaw["gt_rms"],0.);self.assertGreater(jaw["prediction_rms"],0.);self.assertIsNone(jaw["ratio_to_gt"])

    def test_unique_gt_counts_and_nested_support(self):
        pooled,seedpool=self.summary["aggregate_panels"][:2]
        d=pooled["dynamics"]["pose"]["arm"]["speed"]
        self.assertEqual((d["sample_count"],d["unique_gt_sample_count"]),(12*179*8*3,6*179*8*3))
        self.assertEqual(seedpool["dynamics"]["pose"]["arm"]["speed"]["unique_gt_sample_count"],6*179*8*3)
        self.assertEqual((self.summary["support"]["source_clips"],self.summary["support"]["distinct_speakers"]),(6,4))
        self.assertEqual((len(self.summary["source_paired_changes"]),len(self.summary["two_seed_responses"])),(54,36))

    def test_original185_metrics_retained_p95_unavailable_for_new_pool(self):
        self.assertTrue(all(len(r["metrics"])==185 for r in self.summary["source_paired_changes"]))
        self.assertEqual(self.summary["source_paired_changes"][0]["metrics"],self.source["E172"]["quality"]["paired_changes"][0]["metrics"])
        item=self.summary["aggregate_panels"][0]["statistics"]["pose"]["all"]
        self.assertIsNone(item["pose_angle_p95_deg"]);self.assertEqual(item["p95_availability"],"UNAVAILABLE_FROM_JSON_AGGREGATES")
        self.assertEqual(item["pose_angle_max_deg"],10.)

    def test_direction_support_extrema_and_deterministic_ties(self):
        rows=self.summary["metric_direction_summary"];self.assertEqual(len(rows),1110)
        row=next(r for r in rows if r["stage"]=="full" and r["scope"]=="clip_pooled_seeds" and r["metric"]=="pose/all/pose_rms_deg")
        self.assertEqual((row["source_count"],row["nested_clip_seed_slots"],row["increased_count"]),(6,6,6))
        self.assertEqual(row["minimum_difference_case"]["clip"],producer.CLIPS[0]);self.assertEqual(row["maximum_difference_case"]["clip"],producer.CLIPS[-1])
        tie=next(r for r in rows if r["stage"]=="full" and r["scope"]=="clip_seed" and r["metric"]=="pose/all/pck_strict")
        self.assertEqual((tie["minimum_difference_case"]["clip"],tie["minimum_difference_case"]["seed"]),(producer.CLIPS[0],producer.SEEDS[0]))

    def test_batch_timing_strata_warmups_and_batched_nfe(self):
        a,b=self.summary["timing_by_original_batch"]
        self.assertEqual((a["original_batch_size"],b["original_batch_size"]),(2,4))
        self.assertEqual([r["batched_field_calls_excluding_warmup"] for r in a["solver_totals"]],[6400,3200])
        self.assertEqual(a["warmups_separate"],self.source["E169"]["timing"]["warmups_excluded_from_sampling_comparison"])
        self.assertIsNone(self.summary["cross_batch_combined_speedup"]);self.assertFalse(self.summary["new_six_clip_gpu_experiment_run"])

    def test_duplicate_and_missing_source_panels_rejected(self):
        def duplicate(r):r["E172"]["quality"]["condition_panels"][1]=copy.deepcopy(r["E172"]["quality"]["condition_panels"][0])
        self.reject(duplicate)
        self.reject(lambda r:r["E169"]["quality"]["condition_panels"].pop())

    def test_counts_and_pose_amplitude_component_multiplier_rejected(self):
        for field in ("coefficient_count","angle_sample_count","amplitude"):
            with self.subTest(field=field):
                def wrong(r):
                    p=r["E172"]["quality"]["condition_panels"][0]
                    if field=="coefficient_count":p["statistics"]["face"]["mouth_jaw"][field]+=1
                    elif field=="angle_sample_count":p["statistics"]["pose"]["arm"][field]+=1
                    else:p["dynamics"]["pose"]["finger"][field]["sample_count"]*=3
                self.reject(wrong)

    def test_wrong_physical_stage_and_cross_chain_stencils_rejected(self):
        self.reject(lambda r:r["E172"]["quality"]["condition_panels"][0].update(frame_range=[30,180]))
        self.reject(lambda r:r["E172"]["quality"]["condition_panels"][0]["dynamics"].update(cross_chain_stencils=1))

    def test_unsupported_null_and_nonfinite_rejected(self):
        self.reject(lambda r:r["E172"]["quality"]["condition_panels"][0]["dynamics"]["pose"]["all"]["speed"].update(prediction_rms=None))
        self.reject(lambda r:r["E172"]["quality"]["condition_panels"][0]["statistics"]["pose"]["all"].update(pose_rms_deg=float("nan")))
        self.reject(lambda r:r["E172"]["quality"]["condition_panels"][0].update(clip_seed_chain_count=True))

    def test_zero_seam_cannot_be_fabricated_as_zero_rms(self):
        def wrong(r):
            row=next(p for p in r["E172"]["quality"]["condition_panels"] if p["stage"]=="first30")
            row["dynamics"]["pose"]["all"]["seam_jerk"]["prediction_rms"]=0.
        self.reject(wrong)

    def test_original_source_pool_contradiction_rejected(self):
        def wrong(r):
            row=next(p for p in r["E172"]["quality"]["condition_panels"] if p["scope"]=="clip_pooled_seeds")
            row["statistics"]["pose"]["arm"]["pose_rms_deg"]+=1.
        self.reject(wrong)

    def test_gt_energy_must_match_identity_control(self):
        def wrong(r):
            item=r["E172"]["quality"]["gt_identity_controls"][0]["dynamics"]["pose"]["arm"]["speed"]
            item["prediction_rms"]+=1;item["gt_rms"]+=1
        self.reject(wrong)

    def test_original_paired_scalar_contradiction_rejected(self):
        self.reject(lambda r:r["E172"]["quality"]["paired_changes"][0]["metrics"]["pose/arm/pose_rms_deg"].update(difference=999.))

    def test_descriptive_admission_and_postprocessing_required(self):
        self.reject(lambda r:r["E169"].update(status="PARTIAL"))
        self.reject(lambda r:r["E172"].update(training_authorized=True))
        self.reject(lambda r:r["E172"]["quality"]["postprocessing"].update(smoothing=1))

    def test_seed_response_is_source_only_and_one_descriptive_pair(self):
        self.assertTrue(all(r["scope"]=="clip" and r["pair_count"]==1 for r in self.summary["two_seed_responses"]))
        self.reject(lambda r:r["E172"]["quality"]["two_seed_responses"][0].update(population_diversity_claim=True))

    def test_timing_cannot_scale_calls_by_clip_or_hide_warmup(self):
        self.reject(lambda r:r["E172"]["timing"]["all_repetitions"][0].update(window_field_calls=[800]*16))
        self.reject(lambda r:r["E169"]["timing"]["warmups_excluded_from_sampling_comparison"][0].update(field_calls=0))
        self.reject(lambda r:r["E172"]["timing"]["all_repetitions"][0].update(sampling_seconds=1.))

    def test_default_validates_without_loading_reports_or_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol=Path(tmp)/"protocol.json";protocol.write_text("{}",encoding="utf-8")
            with patch.object(contract,"validate_protocol",return_value={}),patch.object(contract,"load_reports",side_effect=AssertionError("default decoded reports")),contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(producer.main(["--protocol",str(protocol)]),0)
            self.assertIn("VALIDATED_ONLY_NO_SUMMARY_EXECUTION",stdout.getvalue());self.assertEqual([p.name for p in Path(tmp).iterdir()],["protocol.json"])
            self.assertNotIn("torch",sys.modules);self.assertNotIn("numpy",sys.modules)

    def test_publish_exclusive_bound_hash_and_success_cleans_pending(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(producer,"ROOT",Path(tmp)),patch.object(producer,"SUMMARY_REL","new_summary"):
            output=Path(tmp)/"new_summary";report=copy.deepcopy(self.summary);report["bindings"]={"protocol_sha256":"0"*64}
            receipt=producer.publish_report(output,report,Budget({"wall_seconds":60,"rss_bytes":1<<30}))
            raw=(output/producer.REPORT_NAME).read_bytes()
            self.assertEqual(receipt["summary_sha256"],hashlib.sha256(raw).hexdigest());self.assertEqual(receipt["summary_bytes"],len(raw))
            self.assertEqual({p.name for p in output.iterdir()},{producer.REPORT_NAME,producer.SEAL_NAME})
            with self.assertRaises(producer.SummaryError):producer.publish_report(output,report,Budget({"wall_seconds":60,"rss_bytes":1<<30}))

    def test_last_cleanup_deadline_revokes_both_owned_completions(self):
        elapsed=[0.];clock=lambda:elapsed[0]
        original_unlink=Path.unlink
        def slow_last(path,*args,**kwargs):
            result=original_unlink(path,*args,**kwargs)
            if path.name==producer.SEAL_NAME+".pending":elapsed[0]=60.
            return result
        with tempfile.TemporaryDirectory() as tmp,patch.object(producer,"ROOT",Path(tmp)),patch.object(producer,"SUMMARY_REL","new_summary"):
            output=Path(tmp)/"new_summary";report=copy.deepcopy(self.summary);report["bindings"]={"protocol_sha256":"0"*64}
            budget=Budget({"wall_seconds":60,"rss_bytes":1<<30},clock=clock,rss=lambda:1)
            with patch.object(Path,"unlink",slow_last),self.assertRaises(ResourceStop):producer.publish_report(output,report,budget)
            self.assertFalse((output/producer.REPORT_NAME).exists());self.assertFalse((output/producer.SEAL_NAME).exists())

    def test_encoded_byte_cap_precedes_any_publication(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(producer,"ROOT",Path(tmp)),patch.object(producer,"SUMMARY_REL","new_summary"),patch.object(producer,"MAX_BYTES",1):
            with self.assertRaises(producer.SummaryError):producer.publish_report(Path(tmp)/"new_summary",self.summary,Budget({"wall_seconds":60,"rss_bytes":1<<30}))
            self.assertFalse((Path(tmp)/"new_summary").exists())

    def test_changed_input_at_end_of_publication_revokes_completion(self):
        def changed():raise producer.SummaryError("synthetic changed audit SHA")
        with tempfile.TemporaryDirectory() as tmp,patch.object(producer,"ROOT",Path(tmp)),patch.object(producer,"SUMMARY_REL","new_summary"):
            output=Path(tmp)/"new_summary";report=copy.deepcopy(self.summary);report["bindings"]={"protocol_sha256":"0"*64}
            with self.assertRaisesRegex(producer.SummaryError,"changed audit SHA"):
                producer.publish_report(output,report,Budget({"wall_seconds":60,"rss_bytes":1<<30}),final_check=changed)
            self.assertFalse((output/producer.REPORT_NAME).exists());self.assertFalse((output/producer.SEAL_NAME).exists())


if __name__=="__main__":
    unittest.main(verbosity=2)
