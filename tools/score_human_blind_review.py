"""Score exported human blind-review JSON ballots and generate a thesis-ready summary table.

Usage:
    python tools/score_human_blind_review.py \
        --ballots_dir bvh_output/latent_fm_phase3_best/human_blind_review_pack/collected_ballots \
        --key bvh_output/latent_fm_phase3_best/human_blind_review_pack/private_answer_key.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


DIMS = [
    ("smoothness", "手势流畅度与无抖动"),
    ("naturalness", "动作与表情自然度"),
    ("lipsync", "音唇同步与节奏匹配"),
]


def exact_binomial_two_sided_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test p-value excluding ties (H0: p = 0.5)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ballots_dir",
        type=Path,
        default=Path("bvh_output/latent_fm_phase3_best/human_blind_review_pack/collected_ballots"),
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=Path("bvh_output/latent_fm_phase3_best/human_blind_review_pack/private_answer_key.json"),
    )
    parser.add_argument("--out_json", type=Path, default=None)
    args = parser.parse_args()

    key_data = json.loads(args.key.read_text(encoding="utf-8"))
    pair_map = {p["pair_id"]: p for p in key_data["pairs"]}

    ballot_files = sorted(args.ballots_dir.glob("*.json")) if args.ballots_dir.exists() else []
    if not ballot_files:
        print(f"No reviewer ballot JSON files found in {args.ballots_dir}")
        print("Place exported reviewer JSON files into that folder and re-run.")
        return

    # Groupings: overall Ours vs FM_E9, Ours vs Official, Speech vs OOD Conversation, and per-pair
    groups = defaultdict(lambda: {d: {"ours_win": 0, "tie": 0, "base_win": 0, "scores": []} for d, _ in DIMS})
    reviewers = []

    for bf in ballot_files:
        b = json.loads(bf.read_text(encoding="utf-8"))
        reviewers.append(b.get("reviewer_id", bf.stem))
        ratings = b.get("ratings", {})
        for pid, pinfo in pair_map.items():
            if pid not in ratings:
                continue
            r = ratings[pid]
            # Raw score in [-2, -1, 0, +1, +2]: negative prefers Model A, positive prefers Model B
            # Convert to signed preference for OURS (+2 = strongly prefer Ours, -2 = strongly prefer Baseline)
            ours_side = pinfo["ours_side"]  # "A" or "B"
            sign = 1.0 if ours_side == "B" else -1.0
            base_group = f"Ours vs {pinfo['baseline_family']}"
            scene_group = f"{pinfo['scene']} ({base_group})"
            pair_group = f"{pid}: {pinfo['clip']} ({pinfo['ours_model']} vs {pinfo['baseline_model']})"

            for dim_key, _ in DIMS:
                if dim_key not in r:
                    continue
                val = float(r[dim_key]) * sign
                for gname in (base_group, scene_group, pair_group):
                    st = groups[gname][dim_key]
                    st["scores"].append(val)
                    if val > 0:
                        st["ours_win"] += 1
                    elif val < 0:
                        st["base_win"] += 1
                    else:
                        st["tie"] += 1

    print(f"Loaded {len(ballot_files)} independent reviewer ballots: {reviewers}\n")
    print("| 对照组 | 评价维度 | 偏好我方 (胜/平/负) | 胜率 (含平/去平) | 平均偏好分 [-2,+2] | 符号检验 p 值 |")
    print("|---|---|---:|---:|---:|---:|")

    summary = {"n_reviewers": len(ballot_files), "reviewers": reviewers, "groups": {}}
    for gname in sorted(groups.keys()):
        summary["groups"][gname] = {}
        for dim_key, dim_zh in DIMS:
            st = groups[gname][dim_key]
            w, t, l = st["ours_win"], st["tie"], st["base_win"]
            tot = w + t + l
            if tot == 0:
                continue
            mean_sc = sum(st["scores"]) / tot
            wr_all = 100.0 * w / tot
            wr_dec = 100.0 * w / max(w + l, 1)
            pval = exact_binomial_two_sided_p(w, l)
            summary["groups"][gname][dim_key] = {
                "ours_win": w, "tie": t, "base_win": l,
                "win_rate_all_pct": round(wr_all, 1),
                "win_rate_decisive_pct": round(wr_dec, 1),
                "mean_score": round(mean_sc, 3),
                "p_value_two_sided": round(pval, 6),
            }
            print(
                f"| {gname} | {dim_zh} | {w} / {t} / {l} | {wr_all:.1f}% / {wr_dec:.1f}% | {mean_sc:+.2f} | {pval:.4g} |"
            )

    out_p = args.out_json or (args.ballots_dir.parent / "blind_review_scored_summary.json")
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved scored blind-review JSON to {out_p}")


if __name__ == "__main__":
    main()
