from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy.stats import wilcoxon
except Exception as e:
    raise ImportError(
        "december_runner requires the scipy package to be installed. "
        "Install: pip install scipy"
    ) from e


SRC_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = SRC_DIR / "experiments" / "reports" / "tables"
FIG_DIR = SRC_DIR / "experiments" / "reports" / "figures" / "december"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

METRICS = [
    "f1_minority",
    "roc_auc",
    "pr_auc",
    "balanced_accuracy",
    "best_f1",
]


def _clean_results(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    if "error" in df.columns:
        df["error"] = df["error"].fillna("").astype(str)
        df = df[df["error"].str.strip() == ""]

    keep_cols = [c for c in ["dataset", "seed", "sampler"] + METRICS if c in df.columns]
    df = df[keep_cols].copy()

    for m in METRICS:
        if m in df.columns:
            df = df[~df[m].isna()]

    return df


def _holm_bonferroni(pvals: np.ndarray) -> np.ndarray:

    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals

    order = np.argsort(pvals)
    ranked = pvals[order]

    adj_ranked = np.empty_like(ranked)
    for i, p in enumerate(ranked):
        adj_ranked[i] = (n - i) * p

    for i in range(1, n):
        adj_ranked[i] = max(adj_ranked[i], adj_ranked[i - 1])

    adj_ranked = np.clip(adj_ranked, 0.0, 1.0)

    out = np.empty_like(adj_ranked)
    out[order] = adj_ranked
    return out


def wilcoxon_vs_baseline(
    df: pd.DataFrame,
    baseline_sampler: str = "none",
) -> pd.DataFrame:

    rows = []

    for dataset in sorted(df["dataset"].unique()):
        df_d = df[df["dataset"] == dataset]

        for metric in METRICS:
            if metric not in df_d.columns:
                continue

            base = df_d[df_d["sampler"] == baseline_sampler][["seed", metric]].dropna()
            if base.empty:
                continue

            for sampler in sorted(df_d["sampler"].unique()):
                if sampler == baseline_sampler:
                    continue

                other = df_d[df_d["sampler"] == sampler][["seed", metric]].dropna()
                if other.empty:
                    continue

                # Seed alapu parositas
                paired = base.merge(other, on="seed", suffixes=("_base", "_other"))
                if len(paired) < 2:
                    continue

                x = paired[f"{metric}_base"].to_numpy(dtype=float)
                y = paired[f"{metric}_other"].to_numpy(dtype=float)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    stat, p = wilcoxon(x, y)

                diffs = y - x
                rows.append({
                    "dataset":      dataset,
                    "metric":       metric,
                    "sampler":      sampler,
                    "n_pairs":      int(len(paired)),
                    "wilcoxon_stat": float(stat),
                    "p_value":      float(p),
                    "mean_diff":    float(np.mean(diffs)),
                    "median_diff":  float(np.median(diffs)),
                    "baseline_mean": float(np.mean(x)),
                    "sampler_mean": float(np.mean(y)),
                })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["p_value_holm"] = np.nan
    for (dataset, metric), idx in out.groupby(["dataset", "metric"]).groups.items():
        pvals = out.loc[idx, "p_value"].to_numpy(dtype=float)
        out.loc[idx, "p_value_holm"] = _holm_bonferroni(pvals)

    return out.sort_values(
        ["dataset", "metric", "p_value_holm", "p_value"]
    ).reset_index(drop=True)


def summary_mean_std(df: pd.DataFrame) -> pd.DataFrame:

    agg = (
        df.groupby(["dataset", "sampler"], as_index=False)[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )

    agg.columns = [
        c[0] if c[1] == "" else f"{c[0]}_{c[1]}"
        for c in agg.columns.to_flat_index()
    ]
    return agg


def plot_boxplots_per_dataset(df: pd.DataFrame) -> None:

    samplers = sorted(df["sampler"].unique())
    for dataset in sorted(df["dataset"].unique()):
        df_d = df[df["dataset"] == dataset]

        for metric in METRICS:
            if metric not in df_d.columns:
                continue

            data, labels = [], []
            for s in samplers:
                vals = df_d[df_d["sampler"] == s][metric].dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    continue
                data.append(vals)
                labels.append(s)

            if len(data) == 0:
                continue

            plt.figure(figsize=(10, 5))
            plt.boxplot(data, tick_labels=labels, showfliers=True)
            plt.title(f"{dataset} -- {metric} (boxplot sampler szerint)")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()

            out_path = FIG_DIR / f"box_{dataset}_{metric}.png"
            plt.savefig(out_path, dpi=160)
            plt.close()


def plot_heatmaps(df: pd.DataFrame) -> None:

    for metric in METRICS:
        if metric not in df.columns:
            continue

        pivot = df.pivot_table(
            values=metric, index="sampler", columns="dataset", aggfunc="mean"
        )
        if pivot.empty:
            continue

        plt.figure(figsize=(10, 6))
        im = plt.imshow(pivot.to_numpy(dtype=float), aspect="auto")
        plt.colorbar(im, fraction=0.046, pad=0.04)

        plt.yticks(range(len(pivot.index)), pivot.index)
        plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
        plt.title(f"Mean {metric} -- sampler x dataset")
        plt.tight_layout()

        out_path = FIG_DIR / f"heatmap_mean_{metric}.png"
        plt.savefig(out_path, dpi=160)
        plt.close()


def main():

    in_path = RESULTS_DIR / "november_results.csv"
    if not in_path.exists():
        raise FileNotFoundError(
            f"Hiányzik: {in_path.resolve()} (elobb futtasd a november_runner.py-t)"
        )

    df_raw = pd.read_csv(in_path)
    df = _clean_results(df_raw)

    dec_summary = summary_mean_std(df)
    out_summary = RESULTS_DIR / "december_summary_mean_std.csv"
    dec_summary.to_csv(out_summary, index=False)

    dec_stats = wilcoxon_vs_baseline(df, baseline_sampler="none")
    out_stats = RESULTS_DIR / "december_wilcoxon_vs_none.csv"
    dec_stats.to_csv(out_stats, index=False)

    plot_boxplots_per_dataset(df)
    plot_heatmaps(df)

    print(f"Saved: {out_summary.resolve()}")
    print(f"Saved: {out_stats.resolve()}")
    print(f"Figures: {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()