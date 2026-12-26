import gzip
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler


LABEL_COLS = ["attack", "attack_P1", "attack_P2", "attack_P3"]
TIME_COL = "time"


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {TIME_COL, *LABEL_COLS, "Attack"}
    return [c for c in df.columns if c not in excluded]


def load_hai_split(
    zip_path: str | Path,
    version: str = "hai-21.03",
    max_train_files: int | None = None,
    max_test_files: int | None = None,
):
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset archive not found: {zip_path}")

    prefix = f"hai-master/{version}/"
    train_dfs = []
    test_dfs = []
    manifest_files = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = sorted(
            [n for n in zf.namelist() if n.startswith(prefix) and n.endswith(".csv.gz")]
        )
        train_members = [m for m in members if "/train" in m]
        test_members = [m for m in members if "/test" in m]

        if max_train_files is not None:
            train_members = train_members[:max_train_files]
        if max_test_files is not None:
            test_members = test_members[:max_test_files]

        for m in train_members + test_members:
            raw_bytes = zf.read(m)
            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            df = pd.read_csv(gzip.open(zf.open(m)))
            fname = m.split("/")[-1].replace(".gz", "")

            atk_col = "attack" if "attack" in df.columns else "Attack"
            atk_series = df[atk_col].fillna(0).astype(int).values
            diff = np.diff(np.concatenate(([0], atk_series, [0])))
            n_events = int(np.sum(diff == 1))

            info = {
                "file": fname,
                "rows": int(len(df)),
                "cols": int(df.shape[1]),
                "duration_hours": round(len(df) / 3600.0, 2),
                "attack_seconds": int(atk_series.sum()),
                "attack_ratio_pct": round(float(atk_series.mean() * 100.0), 3),
                "attack_events": n_events,
                "start_time": str(df[TIME_COL].iloc[0]),
                "end_time": str(df[TIME_COL].iloc[-1]),
                "sha256": sha256,
            }
            manifest_files.append(info)

            if "/train" in m:
                train_dfs.append((fname, df))
            else:
                test_dfs.append((fname, df))

    feature_cols = get_feature_columns(train_dfs[0][1])
    manifest = {
        "dataset": "HAI Security Dataset",
        "version": version,
        "license": "CC BY 4.0",
        "source_archive": str(zip_path),
        "num_features": len(feature_cols),
        "files": manifest_files,
    }
    return train_dfs, test_dfs, feature_cols, manifest


def extract_attack_events(test_dfs: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    records = []
    event_idx = 1

    for fname, df in test_dfs:
        y = df["attack"].fillna(0).astype(int).values
        diff = np.diff(np.concatenate(([0], y, [0])))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0] - 1

        for s, e in zip(starts, ends):
            sub_df = df.iloc[s : e + 1]
            p1 = int(sub_df["attack_P1"].max()) if "attack_P1" in sub_df else 0
            p2 = int(sub_df["attack_P2"].max()) if "attack_P2" in sub_df else 0
            p3 = int(sub_df["attack_P3"].max()) if "attack_P3" in sub_df else 0
            targets = [name for name, flag in [("P1", p1), ("P2", p2), ("P3", p3)] if flag > 0]

            records.append(
                {
                    "event_id": f"A{event_idx:02d}",
                    "file": fname,
                    "start_idx": int(s),
                    "end_idx": int(e),
                    "start_time": str(df[TIME_COL].iloc[s]),
                    "end_time": str(df[TIME_COL].iloc[e]),
                    "duration_sec": int(e - s + 1),
                    "target_subsystems": "+".join(targets) if targets else "General",
                    "attack_P1": p1,
                    "attack_P2": p2,
                    "attack_P3": p3,
                }
            )
            event_idx += 1

    return pd.DataFrame(records)


class TimeSeriesPreprocessor:
    """Fits scaling and zero-variance filtering strictly on training data."""

    def __init__(self, scaler_type: str = "standard"):
        self.scaler_type = scaler_type
        self.scaler = None
        self.active_features: list[str] = []
        self.dropped_features: list[str] = []

    def fit(self, train_arrays: list[np.ndarray], feature_cols: list[str]):
        combined_train = np.vstack(train_arrays)
        stds = np.std(combined_train, axis=0)
        keep_mask = stds > 1e-6

        self.active_features = [c for c, k in zip(feature_cols, keep_mask) if k]
        self.dropped_features = [c for c, k in zip(feature_cols, keep_mask) if not k]
        self._keep_mask = keep_mask

        filtered = combined_train[:, keep_mask]
        if self.scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()
        self.scaler.fit(filtered)
        return self

    def transform(self, array: np.ndarray) -> np.ndarray:
        clean_arr = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
        filtered = clean_arr[:, self._keep_mask]
        scaled = self.scaler.transform(filtered)
        return np.clip(scaled, -10.0, 10.0).astype(np.float32)


def split_train_val_chronological(
    train_dfs: list[tuple[str, pd.DataFrame]],
    feature_cols: list[str],
    val_ratio: float = 0.2,
):
    train_Arrays = []
    val_Arrays = []

    for fname, df in train_dfs:
        vals = df[feature_cols].values.astype(np.float32)
        split_idx = int(len(vals) * (1.0 - val_ratio))
        train_Arrays.append(vals[:split_idx])
        val_Arrays.append(vals[split_idx:])

    return train_Arrays, val_Arrays


class SlidingWindowDataset(Dataset):
    """Generates sliding windows within each continuous sequence without crossing file boundaries."""

    def __init__(self, sequences: list[np.ndarray], window_size: int = 90, stride: int = 10):
        self.sequences = [np.ascontiguousarray(seq, dtype=np.float32) for seq in sequences]
        self.window_size = window_size
        self.stride = stride

        self.index_map = []
        for seq_idx, seq in enumerate(self.sequences):
            n_rows = len(seq)
            if n_rows < window_size:
                continue
            starts = np.arange(0, n_rows - window_size + 1, stride, dtype=np.int32)
            for s in starts:
                self.index_map.append((seq_idx, int(s)))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int):
        seq_idx, start = self.index_map[idx]
        seq = self.sequences[seq_idx]
        window = seq[start : start + self.window_size]
        x = window[:-1:2]
        y = window[-1]
        return torch.from_numpy(x), torch.from_numpy(y)


def load_hai_local_split(
    folder_path: str | Path,
    version: str = "hai-20.07",
):
    """Load an unzipped HAI dataset version directory (e.g., hai-20.07 or hai-21.03)
    without requiring zip extraction, normalizing label columns cleanly to 'attack'.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"HAI local folder not found: {folder}")

    all_files = sorted(
        [p for p in folder.iterdir() if p.is_file() and (p.name.endswith(".csv.gz") or p.name.endswith(".csv"))]
    )
    train_files = [p for p in all_files if p.name.startswith("train")]
    test_files = [p for p in all_files if p.name.startswith("test")]
    if not train_files or not test_files:
        raise RuntimeError(f"Missing train/test CSV files in {folder}")

    train_dfs = []
    test_dfs = []
    manifest_files = []
    for p in train_files + test_files:
        # Auto-detect delimiter (HAI 20.07 uses ';', HAI 21.03 uses ',') while keeping fast C parser
        if p.name.endswith(".gz"):
            import gzip
            with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as gz_f:
                hdr_line = gz_f.readline()
        else:
            with open(p, "r", encoding="utf-8", errors="ignore") as txt_f:
                hdr_line = txt_f.readline()
        delim = ";" if hdr_line.count(";") > hdr_line.count(",") else ","
        df = pd.read_csv(p, sep=delim)
        fname = p.name.replace(".gz", "")
        atk_col = "attack" if "attack" in df.columns else ("Attack" if "Attack" in df.columns else None)
        if atk_col is not None:
            df["attack"] = df[atk_col].fillna(0).astype(int)
        else:
            df["attack"] = 0
        atk_series = df["attack"].values
        diff = np.diff(np.concatenate(([0], atk_series, [0])))
        n_events = int(np.sum(diff == 1))
        manifest_files.append(
            {
                "file": fname,
                "rows": int(len(df)),
                "cols": int(df.shape[1]),
                "attack_seconds": int(atk_series.sum()),
                "attack_ratio_pct": round(float(atk_series.mean() * 100.0), 3),
                "attack_events": n_events,
            }
        )
        if p in train_files:
            train_dfs.append((fname, df))
        else:
            test_dfs.append((fname, df))

    excluded = {TIME_COL, *LABEL_COLS, "Attack", "timestamp"}
    feature_cols = [c for c in train_dfs[0][1].columns if c not in excluded]
    manifest = {
        "dataset": "HAI Security Dataset",
        "version": version,
        "num_features": len(feature_cols),
        "files": manifest_files,
    }
    return train_dfs, test_dfs, feature_cols, manifest


def load_psm_split(psm_dir: str | Path, val_ratio: float = 0.2):
    """Load official eBay Pooled Server Metrics (PSM, KDD 2021) dataset with leakage-free
    train-only NaN imputation.
    """
    folder = Path(psm_dir)
    tr_path = folder / "train.csv"
    te_path = folder / "test.csv"
    lb_path = folder / "test_label.csv"
    for p in (tr_path, te_path, lb_path):
        if not p.exists():
            raise FileNotFoundError(f"PSM file not found: {p}")

    tr_df = pd.read_csv(tr_path)
    te_df = pd.read_csv(te_path)
    lb_df = pd.read_csv(lb_path)

    feature_cols = [c for c in tr_df.columns if c.startswith("feature_")]
    # Leakage-free NaN imputation using training column medians only
    cut = int(len(tr_df) * (1 - val_ratio))
    if not 0 < cut < len(tr_df):
        raise ValueError("Empty PSM train or validation partition")
    if not te_df.iloc[:, 0].equals(lb_df.iloc[:, 0]):
        raise ValueError("PSM test timestamps and labels do not match")
    tr_medians = tr_df.iloc[:cut][feature_cols].median().fillna(0)
    tr_df[feature_cols] = tr_df[feature_cols].ffill().fillna(tr_medians)
    te_df[feature_cols] = te_df[feature_cols].ffill().fillna(tr_medians)

    tr_df["attack"] = 0
    te_df["attack"] = lb_df.iloc[:, -1].fillna(0).astype(int).values

    atk_series = te_df["attack"].values
    diff = np.diff(np.concatenate(([0], atk_series, [0])))
    n_events = int(np.sum(diff == 1))

    manifest = {
        "dataset": "PSM (Pooled Server Metrics — eBay, KDD 2021)",
        "version": "PSM-2021",
        "num_features": len(feature_cols),
        "files": [
            {"file": "train.csv", "rows": int(len(tr_df)), "attack_events": 0, "attack_ratio_pct": 0.0},
            {
                "file": "test.csv",
                "rows": int(len(te_df)),
                "attack_events": n_events,
                "attack_ratio_pct": round(float(atk_series.mean() * 100.0), 3),
            },
        ],
    }
    return [("train.csv", tr_df)], [("test.csv", te_df)], feature_cols, manifest


