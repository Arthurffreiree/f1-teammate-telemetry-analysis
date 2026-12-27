"""Execute da raiz: python scripts/run_review_sensitivity.py --season 2026 [--only categories].

Sensibilidades pedidas pela banca. Lê data/processed e grava em data/sensitivity.
"""

import argparse
from pathlib import Path

import pandas as pd

from f1_analysis.config.settings import Settings
from f1_analysis.ml.sensitivity import analysis
from f1_analysis.ml.teammate_comparison.parameters import ComparisonParameters

PARTS = ("categories", "segments", "svm", "random_forest", "intervals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--only", choices=PARTS, action="append")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--project-root", type=Path)
    args = parser.parse_args()
    settings = Settings(args.project_root) if args.project_root else Settings()
    processed = settings.data_dir / "processed"
    output = settings.data_dir / "sensitivity" / f"season={args.season}"
    output.mkdir(parents=True, exist_ok=True)
    params = ComparisonParameters()
    folder = processed / f"teammate_comparison/season={args.season}/Q"
    observed = pd.read_parquet(folder / "teammate_observations.parquet")
    observed = observed[observed.Scope.eq("all")]

    def save(name, frame):
        frame.reset_index(drop=True).to_parquet(output / f"{name}.parquet", index=False)
        print(f"{name}: {len(frame)} linhas", flush=True)

    for part in args.only or PARTS:
        if part == "categories":
            _, categories = analysis.load_passages(processed, args.season)
            names = ("category_solutions", "category_tests", "category_medians", "category_dbscan")
            results = analysis.category_sensitivity(categories, observed, params)
        elif part == "segments":
            passages, _ = analysis.load_passages(processed, args.season)
            keys = observed[["PairId", "DriverA", "DriverB"]].drop_duplicates()
            pairs = list(keys.itertuples(index=False, name=None))
            names = ("segment_classifier", "segment_differences", "segment_composition")
            results = analysis.segment_sensitivity(passages, pairs, params, args.n_jobs)
        elif part == "intervals":
            names, results = ("t_intervals",), (analysis.interval_sensitivity(observed, params),)
        else:
            names = (f"classifier_{part}",)
            results = (analysis.classifier_sensitivity(observed, params, args.n_jobs, part),)
        for name, frame in zip(names, results, strict=True):
            save(name, frame)


if __name__ == "__main__":
    main()
