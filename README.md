# Explainable course ranking

**Five more choices reached the shortlist. Eight fewer ranked first.** In a survey of 304 people choosing among 46 courses, adding peer and preference signals to popularity helped recover more choices in the top five. Popularity alone was more reliable for the first result.

[Scoring logic](ranking.py#L100) · [Leave-one-out evaluation](ranking.py#L137) · [Aggregate results](data/study.json) · [Run the demo](#run-the-demo)

## What changed in the ranking?

Each person supplied just one selected course. We used that choice as a held-out item and asked where it would appear in the ranking. This measures how well the system recovers a recorded choice. It tells us little about satisfaction with the other courses.

| Metric | Popularity | Reranked |
| --- | ---: | ---: |
| Hit@1 | **4.61%** (14) | 1.97% (6) |
| Hit@3 | **13.16%** (40) | 10.53% (32) |
| Hit@5 | 17.11% (52) | **18.75%** (57) |
| Mean reciprocal rank | **0.1281** | 0.1092 |
| Mean rank, lower is better | **21.1645** | 21.4507 |

The gain at five came from ranks four and five. Subtracting the top-three counts from the top-five counts gives **12 choices** in those slots for popularity and **25** for reranking. These are net counts. We cannot identify individual movements from aggregates alone.

## How a course earns a place

The [preprocessing code](preprocess.py) maps encoded choices to catalog entries and checks four binary tags. Each recommendation combines counts with a preference match.

```text
score = total selections
      + 0.1 × selections in the same major
      + 0.5 × selections in the same year
      + 0.1 × preference match
```

For richness, workload, difficulty and planning, the model rescales a 1–5 preference to 0–1 and compares it with the fraction of responses tagging the course. The match is one minus the mean absolute gap. Its contribution is at most 0.1 points, so peer counts usually have more influence. Ties follow catalog order.

Each evaluation fold removes the held-out response from the popularity counts, peer counts and tag totals. A [100-setting grid search](ranking.py#L198) prioritizes Hit@5, breaking ties by Hit@3, reciprocal rank and Hit@1. The same survey was used for tuning and reporting. An independent sample would be needed to estimate generalization.

## Run the demo

Use Python 3.10+ and the standard library. No private files or services are needed.

```sh
python3 demo.py
python3 demo.py --seed 42 --sweep
python3 -m unittest -v
```

1. **Survey replay.** The program removes one vote at a time from the 46 anonymous course counts and checks all five popularity metrics. The reranked column comes from the original study. Recomputing it requires individual records, which are excluded from this repository.
2. **Synthetic experiment.** The program generates 80 fictional responses across ten courses, cleans them, evaluates both rankings and prints five recommendations with reasons. The optional sweep selects weights on this synthetic sample only.
3. **Verification.** The tests compare all 80 optimized leave-one-out rankings against rebuilding each fold from scratch. They also check unseen courses, ties, input validation, the weight search and the aggregate replay.

## Contributions

The survey and analysis were a team effort. I implemented the original Python pipeline, including data preparation, scoring, evaluation and result generation. This public edition extracts the core logic and adds a synthetic demonstration, an aggregate replay and regression tests.
