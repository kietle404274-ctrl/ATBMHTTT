"""Versioned, resumable DT049 runs. Never reads legacy result tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import yaml

from src.dataset import (load_hai_split, load_hai_local_split, load_psm_split,
                         split_train_val_chronological, TimeSeriesPreprocessor,
                         SlidingWindowDataset)
from src.factories import build_model_factories
from src.sota_models import train_model, BiMambaOnly
from src.protocol import evaluate, residuals

IDS = ["dnn", "anomaly", "tranad", "timesnet", "patch", "itrans", "hybrid", "mamba"]
ORDER = ["dnn", "hybrid", "itrans", "mamba", "anomaly", "tranad", "timesnet", "patch"]


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def prepare(cfg, key, root):
    spec = cfg["datasets"][key]
    path = root / spec["path"]
    ratio = cfg["val_ratio"]
    if key == "hai2103":
        train, test, cols, manifest = load_hai_split(path, version=cfg["version"])
    elif key == "hai2007":
        train, test, cols, manifest = load_hai_local_split(path, version="hai-20.07")
    else:
        train, test, cols, manifest = load_psm_split(path, ratio)
        if any(not np.allclose(np.diff(df["timestamp_(min)"]), 1) for _, df in train + test):
            raise ValueError("Unexpected PSM sampling interval")
    a, b = split_train_val_chronological(train, cols, ratio)
    pre = TimeSeriesPreprocessor().fit(a, cols)
    manifest.update(features=pre.active_features, mean=pre.scaler.mean_.tolist(),
                    scale=pre.scaler.scale_.tolist())
    transform = pre.transform
    return (SlidingWindowDataset(list(map(transform, a)), cfg["window_size"],
                                 spec.get("train_stride", cfg["train_stride"])),
            list(map(transform, b)), [transform(df[cols].values.astype("float32")) for _, df in test],
            [(name, df.drop(columns=cols)) for name, df in test], manifest)


@torch.inference_mode()
def latency(model, length, n):
    x = torch.zeros(1, length, n)
    model.eval()
    times = []
    for i in range(65):
        t = time.perf_counter()
        model(x)
        if i >= 15:
            times.append((time.perf_counter()-t)*1000)
    return np.percentile(times, [50, 95]).tolist()


def aggregate(folder):
    files = sorted(folder.glob("*/*/*/metrics.csv"))
    if not files:
        return
    data = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    keys = ["dataset", "model", "mode"]
    if data.duplicated(keys+["seed"]).any():
        raise ValueError("Duplicate model/seed")
    for name, table in [("runs", data), ("summary", data.groupby(keys).mean(numeric_only=True)
                                        .drop(columns="seed").join(data.groupby(keys).size().rename("seeds")).reset_index())]:
        tmp = folder / (name + ".tmp")
        table.to_csv(tmp, index=False)
        tmp.replace(folder / (name+".csv"))


def run_one(out, data, key, cfg, model_id, seed):
    train, val, test, labels, manifest = data
    spec, m = cfg["datasets"][key], cfg["model"]
    n = len(manifest["features"])
    w = cfg["window_size"]
    size = w // 2
    factories = build_model_factories(n, size, m)
    factories.append(("Bi-Mamba", lambda: BiMambaOnly(n, size, d_model=m["d_temporal"],
                      d_state=m["d_state"], dropout=m["dropout"]), 256, "static"))
    _, factory, batch, primary = factories[IDS.index(model_id)]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = factory()
    checkpoint = out / "validation.pt"
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    else:
        val_ds = SlidingWindowDataset(val, w, spec.get("val_stride", cfg["val_stride"]))
        if not len(train) or not len(val_ds):
            raise ValueError("Empty training or validation dataset")
        model, history = train_model(model, train, val_ds, device="cpu", seed=seed,
                                     epochs=spec.get("epochs", m["epochs"]), batch_size=m["batch_size"],
                                     lr=m["lr"], weight_decay=m["weight_decay"])
        write_json(out/"history.json", history)
        torch.save(model.state_dict(), out/"weights.tmp")
        (out/"weights.tmp").replace(checkpoint)
    print("  validation checkpoint ready", flush=True)
    median, p95 = latency(model, size, n)
    v = residuals(model, val, w, batch)
    t = residuals(model, test, w, batch)
    rows = []
    modes = ["static", "pot"] if model_id in ("dnn", "hybrid", "itrans") else [primary]
    for mode in modes:
        scores, detail, calibration = evaluate(labels, t, v, manifest["features"], mode,
            cfg["scoring"] | spec.get("scoring", {}), spec["seconds"], w-1)
        write_json(out/(mode+".json"), calibration)
        detail.to_csv(out/(mode+"_events.csv"), index=False)
        rows.append(dict(dataset=key, model=model_id, seed=seed, mode=mode,
                         benchmark=mode == primary and model_id != "mamba",
                         params=sum(p.numel() for p in model.parameters()),
                         cpu_ms=median, cpu_p95_ms=p95, **scores))
        print(f"  {mode}: F1={scores['event_f1']:.4f}, delay={scores['mean_delay_sec']:.2f}s", flush=True)
    pd.DataFrame(rows).to_csv(out/"metrics.tmp", index=False)
    (out/"metrics.tmp").replace(out/"metrics.csv")


def main(default_datasets=None, default_models=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    p.add_argument("--root", type=Path, default=os.getenv("DT049_DATA"))
    p.add_argument("--datasets", nargs="+", default=default_datasets)
    p.add_argument("--models", choices=IDS, nargs="+", default=default_models or ORDER)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(args.config.read_text("utf8"))
    if cfg["eval_stride"] != 1:
        p.error("The online protocol requires eval_stride=1")
    root = args.root or Path(cfg["dataset_zip"]).parent
    paths = [Path(__file__), *sorted(Path("src").glob("*.py"))]
    meta = dict(config=cfg, code={f.name:checksum(f) for f in paths}, device="cpu",
                threads=args.threads, python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, processor=platform.processor())
    for key, spec in cfg["datasets"].items():
        path = root / spec["path"]
        files = [path] if path.is_file() else sorted(path.glob("*.csv*"))
        meta[key] = {f.name:checksum(f) for f in files}
    run_id = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
    folder = Path("outputs/runs") / run_id
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder/"manifest.json").exists():
        write_json(folder/"manifest.json", dict(**meta, started=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
    print(folder, flush=True)
    for key in args.datasets or cfg["datasets"]:
        data = None
        for seed in args.seeds or cfg["seeds"]:
            for model_id in args.models:
                if model_id == "mamba" and key != "hai2103":
                    continue
                out = folder/key/model_id/str(seed)
                if (out/"metrics.csv").exists():
                    continue
                print(time.ctime(), key, model_id, seed, flush=True)
                out.mkdir(parents=True, exist_ok=True)
                if data is None:
                    data = prepare(cfg, key, root)
                    write_json(folder/key/"data.json", data[-1])
                run_one(out, data, key, cfg, model_id, seed)
                aggregate(folder)
    aggregate(folder)


if __name__ == "__main__":
    main()
