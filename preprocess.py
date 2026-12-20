"""Clean encoded survey rows and aggregate course and profile statistics."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

GENDER_MAP = {"1": "Male", "2": "Female"}
GRADE_MAP = {"1": "Year 1", "2": "Year 2", "3": "Year 3", "4": "Year 4"}
MAJOR_MAP = {
    "1": "Data Science and Big Data Technology",
    "2": "Computer Science and Technology",
    "3": "Statistics",
    "4": "Applied Mathematics",
    "5": "Financial Engineering",
    "6": "Other",
}

GRADE_ORDER = ["Year 1", "Year 2", "Year 3", "Year 4"]
MAJOR_ORDER = [
    "Data Science and Big Data Technology",
    "Computer Science and Technology",
    "Statistics",
    "Applied Mathematics",
    "Financial Engineering",
    "Other",
]
TAG_FIELDS = ["tag_richness", "tag_workload", "tag_difficulty", "tag_planning"]


def normalize_course_selection(raw_value: str, course_map: dict[str, str]) -> str:
    value = raw_value.strip()
    if value in course_map:
        return course_map[value]

    compressed = re.sub(r"\s+", "", value).upper()
    for code in course_map.values():
        if compressed == code + "80分":
            return code

    match = re.search(r"(CSC|DDA|MAT|STA)(\d{4}[A-Z]?)", compressed, re.IGNORECASE)
    if match:
        return f"{match.group(1).upper()}{match.group(2).upper()}"

    raise ValueError(f"Unable to map course selection value: {raw_value!r}")


def clean_rows(raw_rows: list[dict[str, str]], course_map: dict[str, str]) -> list[dict[str, object]]:
    cleaned = []
    for row in raw_rows:
        missing = [column for column in "HIJKLMNOPQRS" if row.get(column, "") == ""]
        if missing:
            raise ValueError(f"Missing required values in row: columns {missing}")

        tag_values = {}
        for column, field in zip(["P", "Q", "R", "S"], TAG_FIELDS):
            raw_value = row[column]
            if raw_value not in {"0", "1"}:
                raise ValueError(f"Question 9 value must be 0 or 1, found {raw_value!r}")
            tag_values[field] = int(raw_value)

        cleaned.append(
            {
                "gender": GENDER_MAP[row["H"]],
                "grade": GRADE_MAP[row["I"]],
                "major": MAJOR_MAP[row["J"]],
                "pref_richness": int(row["K"]),
                "pref_workload": int(row["L"]),
                "pref_difficulty": int(row["M"]),
                "pref_planning": int(row["N"]),
                "selected_course_code": normalize_course_selection(row["O"], course_map),
                **tag_values,
            }
        )
    return cleaned


def build_course_stats(
    responses: list[dict[str, object]], course_codes: list[str]
) -> list[dict[str, object]]:
    by_course: dict[str, list[dict[str, object]]] = defaultdict(list)
    for response in responses:
        by_course[response["selected_course_code"]].append(response)

    total_responses = len(responses)
    rows = []
    for course_code in course_codes:
        items = by_course.get(course_code, [])
        grade_counts = Counter(item["grade"] for item in items)
        major_counts = Counter(item["major"] for item in items)
        mention_count = len(items)
        if mention_count:
            tag_rates = {
                "richness": round(sum(item["tag_richness"] for item in items) / mention_count, 4),
                "workload": round(sum(item["tag_workload"] for item in items) / mention_count, 4),
                "difficulty": round(sum(item["tag_difficulty"] for item in items) / mention_count, 4),
                "planning": round(sum(item["tag_planning"] for item in items) / mention_count, 4),
            }
        else:
            tag_rates = {
                "richness": 0.0,
                "workload": 0.0,
                "difficulty": 0.0,
                "planning": 0.0,
            }

        rows.append(
            {
                "course_code": course_code,
                "mention_count": mention_count,
                "mention_rate": round(mention_count / total_responses, 4),
                "by_grade_counts": json.dumps(
                    {grade: grade_counts.get(grade, 0) for grade in GRADE_ORDER}
                ),
                "by_major_counts": json.dumps(
                    {major: major_counts.get(major, 0) for major in MAJOR_ORDER}
                ),
                "tag_selection_rates": json.dumps(tag_rates),
            }
        )
    return rows


def build_user_profiles(responses: list[dict[str, object]]) -> list[dict[str, object]]:
    profile_counts = Counter(
        (
            response["grade"],
            response["major"],
            response["pref_richness"],
            response["pref_workload"],
            response["pref_difficulty"],
            response["pref_planning"],
        )
        for response in responses
    )
    grade_rank = {grade: index for index, grade in enumerate(GRADE_ORDER)}
    major_rank = {major: index for index, major in enumerate(MAJOR_ORDER)}
    ordered_profiles = sorted(
        profile_counts.items(),
        key=lambda item: (
            -item[1],
            grade_rank[item[0][0]],
            major_rank[item[0][1]],
            item[0][2],
            item[0][3],
            item[0][4],
            item[0][5],
        ),
    )

    rows = []
    for index, (profile, count) in enumerate(ordered_profiles, start=1):
        rows.append(
            {
                "profile_id": f"P{index:03d}",
                "grade": profile[0],
                "major": profile[1],
                "pref_richness": profile[2],
                "pref_workload": profile[3],
                "pref_difficulty": profile[4],
                "pref_planning": profile[5],
                "profile_count": count,
            }
        )
    return rows
