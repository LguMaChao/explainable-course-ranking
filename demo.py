"""Run the ranking pipeline offline and verify the aggregate popularity baseline."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean

import ranking as model
from preprocess import clean_rows, build_user_profiles, build_course_stats

STUDY = json.loads((Path(__file__).parent / "data/study.json").read_text())


def popularity_replay(counts):
    # Removing any one vote for the same item produces the same baseline rank.
    ranks = []
    for target, count in enumerate(counts):
        held_out = counts.copy()
        held_out[target] -= 1
        order = sorted(range(len(counts)), key=lambda i: (-held_out[i], i))
        ranks.extend([order.index(target) + 1] * count)
    return {
        **{f"hit_at_{k}": round(mean(r <= k for r in ranks), 4) for k in (1, 3, 5)},
        "mrr": round(mean(1 / r for r in ranks), 4),
        "mean_rank": round(mean(ranks), 4),
    }


def synthetic(seed=42):
    rng = random.Random(seed)
    courses = ["Algorithms", "Databases", "Networks", "Optimization", "Graphics",
               "Probability", "Robotics", "Compilers", "Security", "Visualization"]
    mapping = {str(i): c for i, c in enumerate(courses, 1)}
    rows = []
    for _ in range(80):
        grade, major = rng.randint(1, 4), rng.randint(1, 6)
        prefs = [rng.randint(1, 5) for _ in range(4)]
        choice = rng.choice([grade, major + 3, rng.randint(1, 10)])
        tags = [int(rng.random() < (1 + (choice + i) % 4) / 5) for i in range(4)]
        values = [rng.randint(1, 2), grade, major, *prefs, choice, *tags]
        rows.append(dict(zip("HIJKLMNOPQRS", map(str, values))))
    return clean_rows(rows, mapping), courses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sweep", action="store_true", help="tune on synthetic rows only")
    args = parser.parse_args()
    baseline = popularity_replay(STUDY["counts_in_catalog_order"])
    if baseline != STUDY["baseline"]:
        raise ValueError("Aggregate baseline mismatch")
    print("Survey baseline verified from counts", baseline)
    rows, courses = synthetic(args.seed)
    context = model.build_context(rows, courses)
    weights = STUDY["weights"]
    if args.sweep:
        weights, _ = model.select_weights(rows, context)
    metrics, _ = model.evaluate_model(rows, context, weights)
    print("Synthetic run", len(rows), "rows,", len(build_course_stats(rows, courses)), "courses")
    print("Weights", weights)
    print(json.dumps(metrics, indent=2))
    profile = build_user_profiles(rows)[0]
    base_ranks = model.build_baseline_rank_map(context)
    ranked, _ = model.rank_courses(profile, context, weights)
    print("Synthetic shortlist for", profile["grade"], profile["major"])
    for i, row in enumerate(ranked[:5], 1):
        code = row["course_code"]
        rank = base_ranks[code]
        reason = model.build_explanation(profile, row, context, rank)
        print(f"{i}. {code} (popularity rank {rank}) — {reason}")


if __name__ == "__main__":
    main()
