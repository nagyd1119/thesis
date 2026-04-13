import pandas as pd
from pathlib import Path

from src.data.loaders import DATASETS
from src.data.preprocess import split_stratified, make_sampling_preprocessor, sklearn_missing
from src.model.classifiers import make_adaboost
from src.evaluation.metrics import compute_metrics

RESULTS_DIR = Path(__file__).resolve().parent / "reports" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_baselines():

    rows = []

    for name, loader in DATASETS.items():
        print(f"Running baseline on {name}...")
        X, y = loader()
        X = sklearn_missing(X)

        X_train, X_test, y_train, y_test = split_stratified(X, y)

        pre, _, _, _ = make_sampling_preprocessor(X_train)
        X_train_p = pre.fit_transform(X_train)
        X_test_p = pre.transform(X_test)

        clf = make_adaboost()
        clf.fit(X_train_p, y_train)

        y_pred = clf.predict(X_test_p)
        y_proba = clf.predict_proba(X_test_p)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        metrics["dataset"] = name
        rows.append(metrics)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "baseline_results.csv", index=False)
    print(f"Baseline results saved to {(RESULTS_DIR / 'baseline_results.csv').resolve()}")


if __name__ == "__main__":
    run_baselines()