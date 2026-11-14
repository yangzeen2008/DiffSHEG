"""Create deterministic, label-free A/B review videos from rendered panels."""

from __future__ import annotations

import json
import pathlib
import random


ROOT = pathlib.Path(__file__).resolve().parents[1]
REVIEW_ROOT = ROOT / "bvh_output" / "final_boundary_review"
SEED = 1234


def main() -> None:
    rng = random.Random(SEED)
    answers = {"seed": SEED, "cases": []}
    public_cases = []
    for case_dir in sorted(path for path in REVIEW_ROOT.glob("window_*") if path.is_dir()):
        window_index = int(case_dir.name.split("_")[-1])
        swap = bool(rng.getrandbits(1))
        candidate_a = "blend7" if swap else "blend5"
        candidate_b = "blend5" if swap else "blend7"
        full_output = case_dir / "blind_gt_a_b_fullspeed.mp4"
        slow_output = case_dir / "blind_gt_a_b_boundary_slow4x.mp4"
        answers["cases"].append({
            "window_index": window_index,
            "candidate_a": candidate_a,
            "candidate_b": candidate_b,
        })
        public_cases.append({
            "window_index": window_index,
            "fullspeed": str(full_output),
            "slow4x": str(slow_output),
        })

    (REVIEW_ROOT / "blind_review_manifest.json").write_text(
        json.dumps({"cases": public_cases}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (REVIEW_ROOT / "blind_review_answers.json").write_text(
        json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"cases": public_cases}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
