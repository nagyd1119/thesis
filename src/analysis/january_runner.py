from __future__ import annotations

from pathlib import Path
import time
import pandas as pd

from src.data.loaders import DATASETS as DATASET_LOADERS
from src.data.preprocess import sklearn_missing, make_sampling_preprocessor
from src.sample.samplers import get_sampler
from src.analysis.overlap import knn_overlap_index
from src.analysis.noise import minority_variance



OUT_DIR = Path(__file__).resolve().parent / "reports" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH     = OUT_DIR / "january_negative_effects.csv"
PARTIAL_PATH = OUT_DIR / "january_negative_effects_partial.csv"

SAMPLERS = {
    "none":       None,
    "random":     "random",
    "smote":      "smote",
    "smotenc":    "smotenc",
    "borderline": "borderline",
    "adasyn":     "adasyn",
}

DATASET_NAMES = [
    "adult",
    "bank",
    "creditcard",
    "heart",
    "wine_red",
    "wine_white",
]


def _save_partial(rows: list[dict]) -> None:
    if not rows:
        return
    pd.DataFrame(rows).to_csv(PARTIAL_PATH, index=False)


def run_january(
    seeds: tuple[int, ...] = tuple(range(33, 43)),
    k_neighbors: int = 5,
    checkpoint_every: int = 1,
) -> None:
    rows: list[dict] = []

    done: set[tuple[str, str, int]] = set()
    if PARTIAL_PATH.exists():
        try:
            prev = pd.read_csv(PARTIAL_PATH)
            for r in prev[["dataset", "sampler", "seed"]].itertuples(index=False):
                done.add((r.dataset, r.sampler, int(r.seed)))
            rows = prev.to_dict(orient="records")
            print(f"[resume] loaded partial with {len(rows)} rows from {PARTIAL_PATH}")
        except Exception:
            print("[resume] partial exists but could not be read, starting fresh.")

    t_all = time.time()
    print(f"[start] january_runner seeds={list(seeds)} k={k_neighbors}")

    for dataset in DATASET_NAMES:
        t_dataset = time.time()
        print(f"\n[{dataset}] loading + preprocessing...")

        X_df, y_ser = DATASET_LOADERS[dataset]()
        X_df = sklearn_missing(X_df)

        pre, cat_indices, *_ = make_sampling_preprocessor(X_df)
        X_base = pre.fit_transform(X_df)
        y_base = y_ser.to_numpy()

        print(
            f"[{dataset}] preprocessing done "
            f"(n={X_base.shape[0]}, features={X_base.shape[1]}, "
            f"cats={len(cat_indices)})"
        )

        base_overlap = knn_overlap_index(X_base, y_base, minority_label=1, k=k_neighbors)
        base_var     = minority_variance(X_base, y_base, minority_label=1)
        print(f"[{dataset}] baseline overlap={base_overlap:.4f} var={base_var:.4f}")

        for seed in seeds:
            t_seed = time.time()
            print(f"[{dataset}][seed={seed}] start")

            for sampler_name, sampler_id in SAMPLERS.items():
                if (dataset, sampler_name, seed) in done:
                    continue

                t_sampler = time.time()

                if sampler_id is None:
                    X_s, y_s = X_base, y_base
                    elapsed_fit = 0.0
                else:
                    if sampler_id == "smotenc" and not cat_indices:
                        print(f"[{dataset}][seed={seed}][smotenc] skipped (no categorical features)")
                        done.add((dataset, sampler_name, seed))
                        continue

                    sampler = get_sampler(
                        sampler_id,
                        categorical_indices=cat_indices if sampler_id == "smotenc" else None,
                        random_state=seed,
                    )

                    t_fit = time.time()
                    try:
                        X_s, y_s = sampler.fit_resample(X_base, y_base)
                    except ValueError as e:
                        msg = str(e)
                        if "No samples will be generated" in msg and sampler_id == "adasyn":
                            print(f"[{dataset}][seed={seed}][adasyn] skipped: {msg}")
                            done.add((dataset, sampler_name, seed))
                            rows.append({
                                "dataset":              dataset,
                                "sampler":              sampler_name,
                                "seed":                 seed,
                                "k_neighbors":          k_neighbors,
                                "n_samples":            int(X_base.shape[0]),
                                "overlap":              None,
                                "overlap_ratio":        None,
                                "variance":             None,
                                "variance_ratio":       None,
                                "resample_seconds":     None,
                                "total_step_seconds":   float(time.time() - t_sampler),
                                "status":               "skipped",
                                "reason":               msg,
                            })
                            _save_partial(rows)
                            continue
                        raise
                    elapsed_fit = time.time() - t_fit

                overlap = knn_overlap_index(X_s, y_s, minority_label=1, k=k_neighbors)
                var     = minority_variance(X_s, y_s, minority_label=1)

                row = {
                    "dataset":            dataset,
                    "sampler":            sampler_name,
                    "seed":               seed,
                    "k_neighbors":        k_neighbors,
                    "n_samples":          int(X_s.shape[0]),
                    "overlap":            overlap,
                    "overlap_ratio":      (overlap / base_overlap)
                                          if (base_overlap and base_overlap > 0) else None,
                    "variance":           var,
                    "variance_ratio":     (var / base_var)
                                          if (base_var and base_var > 0) else None,
                    "resample_seconds":   float(elapsed_fit),
                    "total_step_seconds": float(time.time() - t_sampler),
                    "status":             "ok",
                    "reason":             "",
                }
                rows.append(row)
                done.add((dataset, sampler_name, seed))

                print(
                    f"[{dataset}][seed={seed}][{sampler_name}] done "
                    f"| resample={elapsed_fit:.1f}s "
                    f"| overlap_ratio={row['overlap_ratio'] or 'NA'} "
                    f"| var_ratio={row['variance_ratio'] or 'NA'}"
                )

                if checkpoint_every and (len(rows) % checkpoint_every == 0):
                    _save_partial(rows)

            print(f"[{dataset}][seed={seed}] finished in {time.time() - t_seed:.1f}s")

        print(f"[{dataset}] finished in {time.time() - t_dataset:.1f}s")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)
    print(f"\n[done] Saved final:   {OUT_PATH.resolve()}")
    print(f"[done] Saved partial: {PARTIAL_PATH.resolve()}")
    print(f"[done] Total time:    {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    run_january(seeds=tuple(range(33, 43)))  # 10 seed a statisztikai stabilitáshoz