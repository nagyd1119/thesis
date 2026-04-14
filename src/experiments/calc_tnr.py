from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data.loaders import DATASETS
from src.data.preprocess import (
    split_stratified,
    make_sampling_preprocessor,
    sklearn_missing,
)
from src.model.classifiers import make_adaboost
from src.sample.samplers import get_sampler


def compute_tnr_analysis(
        dataset_name: str = "creditcard",
        samplers: tuple = ("none", "adasyn"),  # CSAK a releváns kettő
        seeds: tuple = (33, 34, 35),  # CSAK 3 seed
):
    print(f"\n{'=' * 60}")
    print(f"TNR/TPR analysis - {dataset_name.upper()} adathalmaz")
    print(f"{'=' * 60}\n", flush=True)

    print("Loading datasets...", flush=True)
    X, y = DATASETS[dataset_name]()
    X = sklearn_missing(X)
    print(f"  Size: {X.shape}, minority: {(y == 1).sum()}, majority: {(y == 0).sum()}\n", flush=True)

    rows = []

    for seed in seeds:
        print(f"--- Seed {seed} ---", flush=True)

        t_start = time.time()
        X_train, X_test, y_train, y_test = split_stratified(X, y, random_state=seed)
        pre, cat_indices, num_cols, cat_cols = make_sampling_preprocessor(X_train)
        X_train_p = pre.fit_transform(X_train)
        X_test_p = pre.transform(X_test)
        print(f"  Preprocess: {time.time() - t_start:.1f}s", flush=True)

        for sampler_name in samplers:
            print(f"  [{sampler_name}] ", end="", flush=True)
            t0 = time.time()

            strategy = 0.1 if dataset_name == "creditcard" else "auto"
            sampler = get_sampler(sampler_name, random_state=seed, sampling_strategy=strategy)

            if sampler is None:
                X_res, y_res = X_train_p, y_train
            else:
                try:
                    X_res, y_res = sampler.fit_resample(X_train_p, y_train)
                except ValueError as e:
                    print(f"ERROR: {e}", flush=True)
                    continue

            t_sample = time.time() - t0
            t1 = time.time()

            clf = make_adaboost(random_state=seed)
            clf.fit(X_res, y_res)

            t_train = time.time() - t1
            t2 = time.time()

            y_pred = clf.predict(X_test_p)

            t_pred = time.time() - t2
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

            print(f"prediction: {t_pred:.1f}s | TPR={tpr:.4f}, TNR={tnr:.4f}", flush=True)

            rows.append({
                "seed": seed, "sampler": sampler_name,
                "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
                "TPR": tpr, "TNR": tnr,
            })
        print()

    df = pd.DataFrame(rows)
    print(f"\n{'=' * 60}\nSummary (3 seeds):\n{'=' * 60}")
    summary = df.groupby("sampler")[["TPR", "TNR"]].agg(["mean", "std"]).round(4)
    print(summary)

    out_path = Path(__file__).resolve().parent / "reports" / "tables" / "tnr_analysis.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    compute_tnr_analysis()