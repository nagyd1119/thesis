from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.data.loaders import DATASETS
from src.data.preprocess import split_stratified, make_sampling_preprocessor, sklearn_missing
from src.model.classifiers import make_adaboost
from src.sample.samplers import get_sampler
from src.evaluation.metrics import compute_metrics, best_f1_threshold

RESULTS_DIR = Path(__file__).resolve().parent / "reports" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def class_counts(y: np.ndarray) -> tuple[int, int]:
    y = np.asarray(y)
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    return n0, n1


def run_november_experiments(
    seeds: tuple[int, ...] = tuple(range(33, 43)),
    samplers: tuple[str, ...] = (
        "none", "random", "smote", "borderline", "adasyn", "smotenc"
    ),
) -> None:
    rows = []

    for dataset_name, loader in DATASETS.items():
        print(f"\nDataset: {dataset_name}")
        X, y = loader()
        X = sklearn_missing(X)

        for seed in seeds:
            X_train, X_test, y_train, y_test = split_stratified(X, y, random_state=seed)

            pre, cat_indices, num_cols, cat_cols = make_sampling_preprocessor(X_train)
            X_train_p = pre.fit_transform(X_train)
            X_test_p  = pre.transform(X_test)

            n0_before, n1_before = class_counts(y_train)

            for sampler_name in samplers:
                if sampler_name == "smotenc" and len(cat_cols) == 0:
                    continue

                strategy = 0.1 if dataset_name == "creditcard" else "auto"

                sampler = get_sampler(
                    sampler_name,
                    categorical_indices=cat_indices if sampler_name == "smotenc" else None,
                    random_state=seed,
                    sampling_strategy=strategy,
                )

                if sampler is None:
                    X_res, y_res = X_train_p, y_train
                else:
                    try:
                        X_res, y_res = sampler.fit_resample(X_train_p, y_train)
                    except ValueError as e:
                        msg = str(e)
                        if "No samples will be generated" in msg:
                            rows.append({
                                "dataset":    dataset_name,
                                "seed":       seed,
                                "sampler":    sampler_name,
                                "error":      msg,
                                "f1_minority":       np.nan,
                                "roc_auc":           np.nan,
                                "pr_auc":            np.nan,
                                "balanced_accuracy": np.nan,
                            })
                            print(f"{sampler_name:10s} seed={seed} SKIP ({msg})")
                            continue
                        raise

                n0_after, n1_after = class_counts(y_res)

                clf = make_adaboost(random_state=seed)
                clf.fit(X_res, y_res)

                y_pred  = clf.predict(X_test_p)
                y_proba = clf.predict_proba(X_test_p)[:, 1]

                best_f1, best_t = best_f1_threshold(y_test, y_proba)
                metrics = compute_metrics(y_test, y_pred, y_proba)
                metrics.update({
                    "best_f1":           best_f1,
                    "best_threshold":    best_t,
                    "dataset":           dataset_name,
                    "seed":              seed,
                    "sampler":           sampler_name,
                    "train_n0_before":   n0_before,
                    "train_n1_before":   n1_before,
                    "train_n0_after":    n0_after,
                    "train_n1_after":    n1_after,
                    "n_num_features":    len(num_cols),
                    "n_cat_features":    len(cat_cols),
                    "error":             "",
                })
                rows.append(metrics)

                print(
                    f"{sampler_name:10s} seed={seed} "
                    f"F1={metrics['f1_minority']:.3f} "
                    f"PR-AUC={metrics['pr_auc']:.3f}"
                )

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "november_results.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path.resolve()}")


if __name__ == "__main__":
    run_november_experiments()