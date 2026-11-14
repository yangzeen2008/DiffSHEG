"""Read a frozen development decision, without scoring, generation or training.

This is an evidence navigation entry point, not a new quality evaluator or an
execution guard around other programs. Changed upstream evidence requires a new
reviewed version; it must not silently resurrect a stopped experiment.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = {
    "self_motion": ("c010_automatic_self_motion_report_20261024", "e049b7b4cd9a9be5c7366f646abd08b8099d445844e843e26ef3a5bc46ca6c08"),
    "known_expression": ("c010_known_expression_pair_inference_20261024", "77d7eaebc07b64ad2c2b874b6c8f133cc290aea8d9285a69300aac61f808d7b9"),
    "retrieval": ("c010_reference_retrieval_baseline_20261024_r3", "6606be097ae5169cd22f540d56abf22d61b2a8a1912da34abce38588d58f123d"),
    "assignment": ("c010_frozen_audio_assignment_20261024", "939bea92a7afc846dfb1ae6104a7c015f321e2c93f4923246cc364733acbee70"),
}


def read_evidence(root=ROOT):
    evidence, bindings = {}, []
    for name, (folder, expected) in SNAPSHOTS.items():
        path = root / "logs" / folder / "current_handoff_and_result_v1.json"
        payload = path.read_bytes()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(f"Evidence changed; review required: {path}")
        evidence[name] = json.loads(payload)
        bindings.append(dict(path=path.relative_to(root).as_posix(), bytes=len(payload), sha256=actual))
    return evidence, bindings


def decision(root=ROOT):
    e, bindings = read_evidence(root)
    motion, ablation, retrieval, assignment = (e[k] for k in SNAPSHOTS)
    # Pin substantive stopping conclusions as well as byte identities.
    if not (ablation["status"] == "COMPLETE_FIXED_PAIR_CANDIDATE_CLOSED_REGRESSION_STOP"
            and retrieval["status"] == "COMPLETE_REFERENCE_BASELINE_REGRESSION_STOP"
            and assignment["joint_condition_gain_established"] is False
            and assignment["only_face_replacement_leaves_old_body_regressions"] == 85
            and motion["causal_root"] == "NOT_IDENTIFIED"):
        raise ValueError("Evidence does not support this frozen continuation decision")
    return dict(
        schema_version=1,
        status="NO_ADMISSIBLE_NEW_NO_TRAINING_REPAIR_QUEUED",
        evidence_status="FOUR_PINNED_HANDOFF_JSON_FILES_VERIFIED",
        evidence_scope="Reuse recorded independent verification; no raw arrays or scores recomputed, no model/caches loaded, no live job inspection.",
        main_unresolved_problem=dict(
            id="P0",
            description_zh="完整滚动动作的段内高阶变化过大，同时存在局部活动幅度不足或过大；尚无保住姿态、幅度和表情的联合修复。",
            self_jerk_RMS_over_GT=motion["interior_self_jerk_RMS_ratio_ranges"],
            interpretation="Development diagnostics, not a naturalness threshold or causal attribution.",
            causal_root=motion["causal_root"],
        ),
        stopped_routes=[
            dict(route="known_region_expression_suppression", evidence="known_expression", decision="REGRESSION_STOP"),
            dict(route="fixed_mean_HuBERT_nearest_trajectory_retrieval", evidence="retrieval", decision="REGRESSION_STOP"),
            dict(route="face_only_replacement_with_unchanged_retrieved_body", evidence="assignment", decision="NECESSARY_BODY_GATE_FAILED_NO_HYBRID_RUN"),
        ],
        conditioning_conclusion=dict(
            correct_vs_wrong_pose_change=assignment["pose_identity_relative_to_wrong"],
            correct_vs_wrong_face_change=assignment["face_identity_relative_to_wrong"],
            source_clips=8, speaker_pair_groups=4, reference_assignments=16,
            formal_randomization_claim=False,
            joint_gain_established=False,
            description="Local pose matching signal; does not establish joint audio conditioning benefit, perceived coordination or failure of every audio representation.",
        ),
        automatic_evaluation=dict(
            existing_report="logs/c010_automatic_self_motion_report_20261024/report.html",
            evaluator_entry="assets/report_c010_automatic_evaluation_v2.py",
            preserve=["original173_target_errors", "pose_and_face_errors", "local_amplitude", "self_motion_full_seam_interior"],
            human_response_required=False,
            subjective_naturalness="NOT_MEASURED",
            quality_promotion=False,
            no_new_threshold_or_composite=True,
        ),
        next_action=dict(
            kind="METHOD_DESIGN_ONLY",
            description_zh="新候选先说明改变了哪项已失败条件；目前没有已获证据支持、可直接启动的免训练修复。",
            required_before_any_new_validation=[
                "Concrete intervention and different failed condition; a name change is insufficient.",
                "Inference-visible audio/history/motion-library information and its timing; no query GT selection.",
                "Source units, development versus confirmation role, and speaker grouping fixed before new outcomes.",
                "Same-information baseline plus query-independent and mismatched-condition controls where relevant.",
                "Full committed rollout, pose, local amplitude and face costs; interior jitter remains separate.",
                "A falsifying outcome and finite stopping budget, fixed before outcomes; no posthoc gate relaxation.",
            ],
            excludes="Reopening the stopped retrieval, choosing a GT-informed assignment, unchanged-body face swaps, old curve/gain/seed/history searches, or training.",
            concrete_candidate_ready=False,
            queued_actions=[],
        ),
        this_entry=dict(model_calls=0, GPU_calls=0, optimizer_updates=0,
                        new_trajectories=0, new_scores=0, default_changes=0,
                        executable_experiment_interface=False),
        evidence_bindings=bindings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional fresh JSON file inside repository logs")
    args = parser.parse_args()
    result = decision()
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        target = args.out.resolve()
        if not target.is_relative_to((ROOT / "logs").resolve()) or target.suffix != ".json":
            raise ValueError("Output must be a fresh JSON file in repository logs")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    print(payload)


if __name__ == "__main__":
    main()
