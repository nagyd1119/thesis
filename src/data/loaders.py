from __future__ import annotations

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def _read_csv_auto_sep(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception:
        return pd.read_csv(path)


def load_creditcard(path: Path | None = None):
    if path is None:
        path = RAW_DIR / "creditcard.csv"
    df = pd.read_csv(path)
    y = df["Class"].astype(int)
    X = df.drop(columns=["Class"])
    return X, y


def load_heart(path: Path | None = None):
    if path is None:
        path = RAW_DIR / "heart.csv"
    df = pd.read_csv(path)
    target = "target" if "target" in df.columns else ("num" if "num" in df.columns else None)
    if target is None:
        raise ValueError(f"Target column cannot be found in heart.csv. Columns: {list(df.columns)}")
    y = df[target].astype(int)
    X = df.drop(columns=[target])
    return X, y


def load_adult(path: Path | None = None):
    if path is None:
        path = RAW_DIR / "adult.csv"
    df = pd.read_csv(path)

    for cand in ["income", "class", "salary", "label", "target"]:
        if cand in df.columns:
            target_col = cand
            break
    else:
        raise ValueError(f"Target column cannot be found in adult.csv. Columns: {list(df.columns)}")

    s = df[target_col].astype(str).str.strip().str.replace(".", "", regex=False)

    y = (s == ">50K").astype(int)

    X = df.drop(columns=[target_col]).replace("?", pd.NA)
    return X, y


def load_wine(which: str = "red", path: Path | None = None, threshold: int = 7):
    which = which.lower().strip()
    if path is None:
        path = RAW_DIR / (f"winequality-{which}.csv")
    df = _read_csv_auto_sep(path)

    if "quality" not in df.columns:
        raise ValueError(f"Nincs 'quality' oszlop a {path.name} fájlban. Oszlopok: {list(df.columns)}")

    y = (df["quality"] >= threshold).astype(int)
    X = df.drop(columns=["quality"])
    return X, y


def load_bank(path: Path | None = None):
    if path is None:
        path = RAW_DIR / "bank-full.csv"
    df = _read_csv_auto_sep(path)

    if "y" not in df.columns:
        raise ValueError(f"Nincs 'y' oszlop a bank-full.csv-ben. Oszlopok: {list(df.columns)}")

    y = (df["y"].astype(str).str.strip() == "yes").astype(int)
    X = df.drop(columns=["y"])
    return X, y


DATASETS = {
    "creditcard": load_creditcard,
    "heart": load_heart,
    "adult": load_adult,
    "wine_red": lambda: load_wine("red"),
    "wine_white": lambda: load_wine("white"),
    "bank": load_bank,
}
