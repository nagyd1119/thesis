from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt



IN_DIR       = Path(__file__).resolve().parent / "reports" / "tables"
OUT_TABLE_DIR = IN_DIR
OUT_FIG_DIR  = Path(__file__).resolve().parent / "reports" / "figures" / "january"
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)


def mean_std_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["overlap", "overlap_ratio", "variance", "variance_ratio"] if c in df.columns]
    agg = (
        df.groupby(["dataset", "sampler"], as_index=False)[cols]
        .agg(["mean", "std"])
        .reset_index()
    )

    agg.columns = [
        c[0] if c[1] == "" else f"{c[0]}_{c[1]}"
        for c in agg.columns.to_flat_index()
    ]
    return agg


def heatmap(pivot: pd.DataFrame, title: str, out_path: Path) -> None:

    plt.figure(figsize=(10, 6))
    arr = pivot.to_numpy(dtype=float)

    im = plt.imshow(arr, aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04)

    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
    plt.title(title)
    plt.tight_layout()

    plt.savefig(out_path, dpi=160)
    plt.close()


def boxplot_per_dataset(df: pd.DataFrame, metric: str, out_dir: Path) -> None:

    if metric not in df.columns:
        return

    samplers = sorted(df["sampler"].unique())

    for dataset in sorted(df["dataset"].unique()):
        d = df[df["dataset"] == dataset]

        data, labels = [], []
        for s in samplers:
            vals = d[d["sampler"] == s][metric].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            data.append(vals)
            labels.append(s)

        if len(data) == 0:
            continue

        plt.figure(figsize=(10, 5))
        plt.boxplot(data, tick_labels=labels, showfliers=True)
        plt.xticks(rotation=30, ha="right")
        plt.title(f"{dataset} -- {metric} (boxplot sampler szerint)")
        plt.tight_layout()

        out_path = out_dir / f"box_{dataset}_{metric}.png"
        plt.savefig(out_path, dpi=160)
        plt.close()


def main() -> None:

    in_path = IN_DIR / "january_negative_effects.csv"
    if not in_path.exists():
        raise FileNotFoundError(
            f"Missing: {in_path.resolve()} (run january_runner.py before running this)"
        )

    df = pd.read_csv(in_path)

    summary = mean_std_table(df)
    out_summary = OUT_TABLE_DIR / "january_summary_mean_std.csv"
    summary.to_csv(out_summary, index=False)

    for metric in ["overlap_ratio", "variance_ratio"]:
        if metric not in df.columns:
            continue
        pivot = df.pivot_table(values=metric, index="sampler", columns="dataset", aggfunc="mean")
        if pivot.empty:
            continue
        heatmap(
            pivot,
            title=f"Mean {metric} (oversampled / baseline)",
            out_path=OUT_FIG_DIR / f"heatmap_mean_{metric}.png",
        )

    for metric in ["overlap_ratio", "variance_ratio"]:
        boxplot_per_dataset(df, metric=metric, out_dir=OUT_FIG_DIR)

    ranks = []
    for metric in ["overlap_ratio", "variance_ratio"]:
        if metric not in df.columns:
            continue
        mean_by_sampler = df.groupby("sampler")[metric].mean().sort_values(ascending=True)
        for i, (sampler, val) in enumerate(mean_by_sampler.items(), start=1):
            ranks.append(
                {"metric": metric, "rank": i, "sampler": sampler, "mean_ratio": float(val)}
            )

    rank_df = pd.DataFrame(ranks)
    out_ranks = OUT_TABLE_DIR / "january_negative_effects_ranking.csv"
    rank_df.to_csv(out_ranks, index=False)

    print(f"Saved: {out_summary.resolve()}")
    print(f"Saved: {out_ranks.resolve()}")
    print(f"Figures: {OUT_FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()