"""Additive ranking, leave-one-out evaluation and explanations."""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

BASELINE_WEIGHT = 1.0
WEIGHT_GRID = {
    "major_peer": [0.1, 0.2, 0.3, 0.4, 0.5],
    "grade_peer": [0.1, 0.2, 0.3, 0.4, 0.5],
    "preference_alignment": [0.1, 0.2, 0.5, 1.0],
}

TAG_DIMS = ["richness", "workload", "difficulty", "planning"]


def build_context(
    responses: list[dict[str, str]], course_codes: list[str]
) -> dict[str, object]:
    global_counts = Counter()
    grade_totals = Counter()
    major_totals = Counter()
    grade_course_counts: dict[str, Counter[str]] = defaultdict(Counter)
    major_course_counts: dict[str, Counter[str]] = defaultdict(Counter)
    tag_sums: dict[str, Counter[str]] = defaultdict(Counter)

    for row in responses:
        course_code = row["selected_course_code"]
        grade = row["grade"]
        major = row["major"]
        global_counts[course_code] += 1
        grade_totals[grade] += 1
        major_totals[major] += 1
        grade_course_counts[grade][course_code] += 1
        major_course_counts[major][course_code] += 1
        for dim in TAG_DIMS:
            tag_sums[course_code][dim] += int(row[f"tag_{dim}"])

    return {
        "course_codes": course_codes,
        "course_order": {course: index for index, course in enumerate(course_codes)},
        "global_counts": global_counts,
        "grade_totals": grade_totals,
        "major_totals": major_totals,
        "grade_course_counts": grade_course_counts,
        "major_course_counts": major_course_counts,
        "tag_sums": tag_sums,
        "response_count": len(responses),
    }


def preference_alignment(profile: dict[str, object], tag_rates: dict[str, float]) -> float:
    scores = []
    for dim in TAG_DIMS:
        pref_value = int(profile[f"pref_{dim}"])
        pref_norm = (pref_value - 1) / 4.0
        scores.append(1.0 - abs(pref_norm - tag_rates[dim]))
    return round(sum(scores) / len(scores), 6)


def compute_course_components(
    profile: dict[str, object],
    course_code: str,
    context: dict[str, object],
    exclude_response: dict[str, str] | None = None,
) -> dict[str, float]:
    global_count = context["global_counts"][course_code]
    grade_count = context["grade_course_counts"][profile["grade"]][course_code]
    major_count = context["major_course_counts"][profile["major"]][course_code]
    mention_count = global_count

    if exclude_response is not None and exclude_response["selected_course_code"] == course_code:
        global_count -= 1
        mention_count -= 1
        if exclude_response["grade"] == profile["grade"]:
            grade_count -= 1
        if exclude_response["major"] == profile["major"]:
            major_count -= 1

    tag_rates = {}
    if mention_count > 0:
        for dim in TAG_DIMS:
            tag_sum = context["tag_sums"][course_code][dim]
            if exclude_response is not None and exclude_response["selected_course_code"] == course_code:
                tag_sum -= int(exclude_response[f"tag_{dim}"])
            tag_rates[dim] = tag_sum / mention_count
    else:
        for dim in TAG_DIMS:
            tag_rates[dim] = 0.0

    return {
        "global_count": max(global_count, 0),
        "grade_count": max(grade_count, 0),
        "major_count": max(major_count, 0),
        "preference_score": preference_alignment(profile, tag_rates),
        "tag_rates": tag_rates,
    }


def rank_courses(
    profile: dict[str, object],
    context: dict[str, object],
    weights: dict[str, float],
    exclude_response: dict[str, str] | None = None,
) -> tuple[list[dict[str, object]], list[tuple[int, str]]]:
    rows = []
    for course_code in context["course_codes"]:
        components = compute_course_components(profile, course_code, context, exclude_response)
        row = {"course_code": course_code, **components}
        rows.append(row)

    for row in rows:
        row["baseline_score"] = row["global_count"]
        row["group_score"] = (
            weights["major_peer"] * row["major_count"]
            + weights["grade_peer"] * row["grade_count"]
        )
        row["score"] = (
            BASELINE_WEIGHT * row["baseline_score"]
            + row["group_score"]
            + weights["preference_alignment"] * row["preference_score"]
        )

    order = context["course_order"]
    ranked_main = sorted(rows, key=lambda row: (-row["score"], order[row["course_code"]]))
    ranked_baseline = sorted(
        ((row["global_count"], row["course_code"]) for row in rows),
        key=lambda item: (-item[0], order[item[1]]),
    )
    return ranked_main, ranked_baseline


def find_rank(ranked_courses: list[str], target: str) -> int:
    return ranked_courses.index(target) + 1


def evaluate_model(
    responses: list[dict[str, str]], context: dict[str, object], weights: dict[str, float]
) -> tuple[dict[str, float], list[dict[str, object]]]:
    baseline_ranks = []
    main_ranks = []
    case_rows = []

    for index, response in enumerate(responses, start=1):
        profile = {
            "grade": response["grade"],
            "major": response["major"],
            "pref_richness": response["pref_richness"],
            "pref_workload": response["pref_workload"],
            "pref_difficulty": response["pref_difficulty"],
            "pref_planning": response["pref_planning"],
        }
        ranked_main, ranked_baseline = rank_courses(
            profile, context, weights, exclude_response=response
        )
        ranked_main_codes = [row["course_code"] for row in ranked_main]
        ranked_baseline_codes = [course_code for _, course_code in ranked_baseline]
        main_rank = find_rank(ranked_main_codes, response["selected_course_code"])
        baseline_rank = find_rank(ranked_baseline_codes, response["selected_course_code"])
        baseline_ranks.append(baseline_rank)
        main_ranks.append(main_rank)
        case_rows.append(
            {
                "response_index": index,
                "grade": response["grade"],
                "major": response["major"],
                "selected_course_code": response["selected_course_code"],
                "baseline_rank": baseline_rank,
                "main_rank": main_rank,
                "rank_improvement": baseline_rank - main_rank,
            }
        )

    def metric_payload(ranks: list[int]) -> dict[str, float]:
        return {
            "hit_at_1": round(mean(rank <= 1 for rank in ranks), 4),
            "hit_at_3": round(mean(rank <= 3 for rank in ranks), 4),
            "hit_at_5": round(mean(rank <= 5 for rank in ranks), 4),
            "mrr": round(mean(1.0 / rank for rank in ranks), 4),
            "mean_rank": round(mean(ranks), 4),
        }

    baseline_metrics = metric_payload(baseline_ranks)
    main_metrics = metric_payload(main_ranks)
    return {
        "baseline": baseline_metrics,
        "main": main_metrics,
        "improvement": {
            "hit_at_1": round(main_metrics["hit_at_1"] - baseline_metrics["hit_at_1"], 4),
            "hit_at_3": round(main_metrics["hit_at_3"] - baseline_metrics["hit_at_3"], 4),
            "hit_at_5": round(main_metrics["hit_at_5"] - baseline_metrics["hit_at_5"], 4),
            "mrr": round(main_metrics["mrr"] - baseline_metrics["mrr"], 4),
            "mean_rank": round(main_metrics["mean_rank"] - baseline_metrics["mean_rank"], 4),
        },
    }, case_rows


def select_weights(
    responses: list[dict[str, str]], context: dict[str, object]
) -> tuple[dict[str, float], dict[str, object]]:
    best_weights = {
        "major_peer": WEIGHT_GRID["major_peer"][0],
        "grade_peer": WEIGHT_GRID["grade_peer"][0],
        "preference_alignment": WEIGHT_GRID["preference_alignment"][0],
    }
    best_metrics = None

    for major_peer in WEIGHT_GRID["major_peer"]:
        for grade_peer in WEIGHT_GRID["grade_peer"]:
            for preference_alignment in WEIGHT_GRID["preference_alignment"]:
                weights = {
                    "major_peer": major_peer,
                    "grade_peer": grade_peer,
                    "preference_alignment": preference_alignment,
                }
                metrics, _ = evaluate_model(responses, context, weights)
                candidate = metrics["main"]
                if best_metrics is None:
                    best_metrics = metrics
                    best_weights = weights
                    continue

                best_main = best_metrics["main"]
                candidate_key = (
                    candidate["hit_at_5"],
                    candidate["hit_at_3"],
                    candidate["mrr"],
                    candidate["hit_at_1"],
                )
                best_key = (
                    best_main["hit_at_5"],
                    best_main["hit_at_3"],
                    best_main["mrr"],
                    best_main["hit_at_1"],
                )
                if candidate_key > best_key:
                    best_metrics = metrics
                    best_weights = weights

    return best_weights, best_metrics


def build_baseline_rank_map(context: dict[str, object]) -> dict[str, int]:
    ranked = sorted(
        context["course_codes"],
        key=lambda course_code: (
            -context["global_counts"][course_code],
            context["course_order"][course_code],
        ),
    )
    return {course_code: index for index, course_code in enumerate(ranked, start=1)}


def build_explanation(
    profile: dict[str, object],
    row: dict[str, object],
    context: dict[str, object],
    baseline_rank: int,
) -> str:
    reasons = []
    if row["major_count"] >= 2:
        reasons.append("frequently chosen by students in your major")
    if row["grade_count"] >= 2:
        reasons.append("popular among students in your year")

    pref_pairs = sorted(
        (
            (int(profile[f"pref_{dim}"]), dim)
            for dim in TAG_DIMS
        ),
        reverse=True,
    )
    for pref_value, dim in pref_pairs[:2]:
        if pref_value >= 4 and row["tag_rates"][dim] >= 0.55:
            reasons.append(f"matches your emphasis on {dim}")

    if baseline_rank <= 5:
        reasons.append("strong overall survey popularity")
    if not reasons:
        reasons.append("balanced match across popularity, peer fit, and survey tags")

    return "; ".join(reasons[:2])
