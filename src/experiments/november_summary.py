from pathlib import Path
import pandas as pd

IN_PATH = Path(__file__).resolve().parent / "reports" / "tables" / "november_results.csv"
OUT_DIR = Path(__file__).resolve().parent / "reports" / "tables"
OUT_DIR.mkdir(exist_ok=True, parents=True)


def main():
    df = pd.read_csv(IN_PATH)

    df = df[df["error"].isna() | (df["error"] == "")]

    metrics = ["f1_minority", "pr_auc", "roc_auc", "balanced_accuracy", "best_f1"]

    summary = (
        df.groupby(["dataset", "sampler"])[metrics]
        .agg(["mean", "std"])
    )

    summary.columns = [f"{m}_{stat}" for m, stat in summary.columns]
    summary = summary.reset_index()

    summary.to_csv(OUT_DIR / "november_summary_mean_std.csv", index=False)

    best = (
        df
        .groupby(["dataset", "sampler"])["best_f1"]
        .mean()
        .reset_index()
        .sort_values(["dataset", "best_f1"], ascending=[True, False])
        .groupby("dataset")
        .head(1)
    )

    best.to_csv(OUT_DIR / "november_best_sampler.csv", index=False)

    print("Saved:")
    print(" - november_summary_mean_std.csv")
    print(" - november_best_sampler.csv")


if __name__ == "__main__":
    main()