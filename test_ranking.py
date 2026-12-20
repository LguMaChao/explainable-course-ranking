import unittest

from demo import STUDY, popularity_replay, synthetic
from preprocess import clean_rows, normalize_course_selection
from ranking import build_context, rank_courses, select_weights, evaluate_model


class RankingTests(unittest.TestCase):
    def test_published_baseline(self):
        counts = STUDY["counts_in_catalog_order"]
        self.assertEqual(len(counts), 46)
        self.assertEqual(sum(counts), 304)
        self.assertEqual(popularity_replay(counts), STUDY["baseline"])

    def test_exclusion_matches_rebuilding_every_fold(self):
        rows, courses = synthetic()
        context = build_context(rows, courses)
        for index, row in enumerate(rows):
            fresh = build_context(rows[:index] + rows[index+1:], courses)
            self.assertEqual(rank_courses(row, context, STUDY["weights"], row),
                             rank_courses(row, fresh, STUDY["weights"]))

    def test_singleton_and_ties(self):
        rows, _ = synthetic()
        row = rows[0]
        courses = ["Other", row["selected_course_code"]]
        ranked, base = rank_courses(row, build_context([row], courses), STUDY["weights"], row)
        self.assertEqual([r["course_code"] for r in ranked], courses)
        self.assertEqual(base, [(0, c) for c in courses])
        self.assertFalse(any(ranked[1]["tag_rates"].values()))

    def test_grid_replay(self):
        rows, courses = synthetic()
        context = build_context(rows, courses)
        weights, metrics = select_weights(rows, context)
        self.assertEqual(evaluate_model(rows, context, weights)[0], metrics)

    def test_reject_nonbinary_tags(self):
        row = dict.fromkeys("HIJKLMNOPQRS", "1")
        row["P"] = "2"
        with self.assertRaises(ValueError):
            clean_rows([row], {"1": "Example"})

    def test_course_mapping(self):
        lookup = {"1": "MAT1234"}
        for value in ("1", "mat 1234", "mat1234 80分"):
            self.assertEqual(normalize_course_selection(value, lookup), "MAT1234")
