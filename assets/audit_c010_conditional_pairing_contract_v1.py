"""Exact synthetic counterexample for condition-blind minibatch noise matching.

No models, real motion/audio data, learned parameters or quality scores. This
checks an endpoint-distribution premise, not a proposed jitter improvement.
"""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise AssertionError(message)


def finite_counterexample():
    # Both rows have one speaker; C denotes two different audio/history inputs.
    conditions = (-1, 1)
    targets = (-1, 1)
    joint = {(c, z): Fraction(0) for c in conditions for z in (-1, 1)}
    base_joint = dict(joint)
    batches = []
    for noises in itertools.product((-1, 1), repeat=2):
        permutations = list(itertools.permutations(range(2)))
        costs = [sum((targets[i] - noises[p[i]]) ** 2 for i in range(2)) for p in permutations]
        chosen = permutations[costs.index(min(costs))]
        assigned = tuple(noises[chosen[i]] for i in range(2))
        require(sorted(assigned) == sorted(noises), "Noise multiset must be preserved")
        require(assigned[0] <= assigned[1], "Minimum-distance pairing must be sorted")
        for i, c in enumerate(conditions):
            joint[c, assigned[i]] += Fraction(1, 8)
            base_joint[c, noises[i]] += Fraction(1, 8)
        batches.append(dict(base_noise=list(noises), assigned_noise=list(assigned),
                           all_assignment_costs=costs, chosen_permutation=list(chosen)))
    pooled = {z: sum(joint[c, z] for c in conditions) for z in (-1, 1)}
    require(all(v == Fraction(1, 2) for v in pooled.values()), "Pooled noise marginal changed")
    require(all(v == Fraction(1, 4) for v in base_joint.values()), "Original independence failed")
    positive = {c: joint[c, 1] / Fraction(1, 2) for c in conditions}
    require(positive[-1] == Fraction(1, 4) and positive[1] == Fraction(3, 4),
            "Conditional source mismatch not reproduced")
    tv = sum(abs(joint[k] - base_joint[k]) for k in joint) / 2
    require(tv == Fraction(1, 4), "Joint total variation mismatch")
    # Matching among identical complete conditions with identical target rows
    # changes no total pairing cost; it is not a nontrivial conditional repair.
    for noises in itertools.product((-1, 1), repeat=2):
        costs = [sum((1 - noises[p[i]]) ** 2 for i in range(2))
                 for p in itertools.permutations(range(2))]
        require(len(set(costs)) == 1, "Identical-target permutation should tie")
    return dict(
        enumerated_noise_batches=4, assignment_permutations_per_batch=2,
        real_data_used=False, noise_support=[-1, 1], same_speaker_for_both_conditions=True,
        pooled_probability_positive=str(pooled[1]),
        original_probability_positive_given_each_condition="1/2",
        matched_probability_positive_given_negative_condition=str(positive[-1]),
        matched_probability_positive_given_positive_condition=str(positive[1]),
        joint_total_variation=str(tv), identical_condition_and_target_costs_all_tie=True,
        batches=batches,
    )


def gaussian_counterexample():
    # For targets -a,+a (a>0), swapping an out-of-order z pair saves
    # 4*a*abs(z1-z2). Thus the negative-condition row gets min(Z1,Z2),
    # and the positive-condition row gets max(Z1,Z2).
    rows = []
    for threshold in (-3., -2., -1., -.5, 0., .5, 1., 2., 3.):
        phi = (1 + math.erf(threshold / math.sqrt(2))) / 2
        low_cdf = 2 * phi - phi * phi
        high_cdf = phi * phi
        require(abs((low_cdf + high_cdf) / 2 - phi) < 1e-15,
                "Pooled Gaussian CDF must remain unchanged")
        rows.append(dict(threshold=threshold, standard_normal_CDF=phi,
                         negative_condition_CDF=low_cdf, positive_condition_CDF=high_cdf))
    middle = next(row for row in rows if row['threshold'] == 0)
    require(middle['negative_condition_CDF'] == .75
            and middle['positive_condition_CDF'] == .25, "Gaussian sign-event mismatch")
    return dict(
        derivation="F_min(u)=2*Phi(u)-Phi(u)^2; F_max(u)=Phi(u)^2; their equal mixture is Phi(u).",
        source_noise="Z1,Z2 independently N(0,1) before matching",
        row_conditions="C=-1,+1; target X=-a,+a for any a>0; same speaker",
        original_probability_Z_positive_given_each_condition=.5,
        matched_probability_Z_positive_given_negative_condition=.25,
        matched_probability_Z_positive_given_positive_condition=.75,
        conditional_mean_negative=-1 / math.sqrt(math.pi),
        conditional_mean_positive=1 / math.sqrt(math.pi),
        mean_derivation="E[max]=E[abs(Z1-Z2)]/2=1/sqrt(pi); E[min]=-E[max].",
        proof_scope="Exact two-row counterexample to a universal marginal-preservation claim; not a measurement of the real dataset.",
        CDF_identity_checks=rows,
    )


def build():
    evidence = ["models/flow_matching.py", "models/transformer.py",
                "paper-workbench/records/2026-09-25-method-chapter-source-contract.md",
                "paper-workbench/records/2026-09-25-v5-free-state-noise-fingerprint.md",
                "assets/read_c010_current_research_decision_v1.py",
                "assets/audit_c010_conditional_pairing_contract_v1.py"]
    bindings = []
    for relative in evidence:
        payload = (ROOT / relative).read_bytes()
        bindings.append(dict(path=relative, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
    return dict(
        status="REJECT_CONDITION_BLIND_MINIBATCH_MATCHING_BEFORE_MODEL_EXPERIMENT",
        candidate="Keep each motion and its audio/history condition together; minimize whole-trajectory data-noise distance by permuting sampled Gaussian noise across the batch, optionally within speaker.",
        proposed_difference="Changes data-noise coupling, not initial-noise temporal covariance, output smoothing, gains or the expression mask.",
        required_source_contract="At deployment t=1, each inference condition C must have the same source distribution as in training: p(Z|C)=N(0,I) on free dimensions, with the existing prefix rule held fixed.",
        finite_counterexample=finite_counterexample(),
        Gaussian_counterexample=gaussian_counterexample(),
        conclusion="Preserving the pooled noise multiset and Gaussian marginal does not preserve the conditional source. Speaker restriction alone is insufficient when audio/history differ.",
        not_concluded=["This mismatch caused current observed jitter.",
                       "All optimal transport or all conditional couplings are invalid.",
                       "Matching necessarily worsens real motion quality.",
                       "A shorter flow-time path is a smoother motion-time sequence."],
        continuation="Close this condition-blind proposal. No parameter, metric, group-width or output search. A materially different proposal must establish both conditional endpoints and deployment feasibility before any quality experiment.",
        conditional_alternative_boundary="Matching inside identical full conditions with multiple legitimate target trajectories could preserve conditional marginals, but that data premise is not established here. Duplicating one target under a fixed condition only gives tied total assignment costs in this toy; no such new dataset or prior is commissioned.",
        quality="NOT_EVALUATED", model_calls=0, GPU_calls=0, optimizer_updates=0,
        real_motion_or_audio_reads=0, new_trajectories=0, new_quality_scores=0,
        production_source_changes=0, scientific_novelty_claim=False,
        evidence_bindings=bindings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    target = args.out.resolve()
    if not target.is_relative_to((ROOT / "logs").resolve()) or target.suffix != ".json":
        raise ValueError("Fresh JSON inside repository logs required")
    result = build()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(dict(status=result['status'], finite_batches=4,
                          Gaussian_CDF_checks=9, quality=result['quality'],
                          model_calls=0, optimizer_updates=0)))


if __name__ == "__main__":
    main()
