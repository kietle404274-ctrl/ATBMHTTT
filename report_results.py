"""Rebuild publication tables and figures from a single protocol run."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from src.metrics import compute_confidence_interval_95


def paired(rows, folder):
    tests = []
    for (dataset, model), group in rows.groupby(["dataset", "model"]):
        if set(group["mode"]) != {"static", "pot"}:
            continue
        for metric in ["event_f1", "event_f1_1to1", "mean_delay_sec", "fpr_events_per_hour"]:
            pair = group.pivot(index="seed", columns="mode", values=metric).dropna()
            if len(pair) < 2:
                continue
            delta = pair.pot - pair.static
            mean, low, high = compute_confidence_interval_95(delta)
            tests.append(dict(dataset=dataset, model=model, metric=metric, n=len(pair),
                              delta=mean, lower=low, upper=high,
                              p=ttest_rel(pair.pot, pair.static).pvalue if delta.std() else np.nan))
    pd.DataFrame(tests, columns=["dataset","model","metric","n","delta","lower","upper","p"]).to_csv(
        folder/"paired.csv", index=False)


def build(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = json.loads((folder/"manifest.json").read_text("utf8"))["config"]
    rows = pd.read_csv(folder/"runs.csv")
    keys = ["dataset", "model", "mode"]
    if rows.duplicated(keys+["seed"]).any():
        raise ValueError("Duplicate run")
    if not np.isfinite(rows[["event_f1", "event_f1_1to1", "roc_auc", "pr_auc"]]).all().all():
        raise ValueError("Missing metric")
    common = []
    for (ds, model, seed), group in rows.groupby(["dataset","model","seed"]):
        if len(group) != 2:
            continue
        base = folder/ds/model/str(seed)
        events = [pd.read_csv(base/(m+"_events.csv")) for m in ("static","pot")]
        both = events[0].merge(events[1], on=["file","start","end"], validate="one_to_one")
        both = both.dropna(subset=["alert_x","alert_y"])
        unit = cfg["datasets"][ds]["seconds"]
        common.append(dict(dataset=ds, model=model, seed=seed, shared=len(both),
                           static_sec=(both.alert_x-both.start).mean()*unit,
                           pot_sec=(both.alert_y-both.start).mean()*unit))
    pd.DataFrame(common).to_csv(folder/"shared_delay.csv", index=False)
    paired(rows, folder)
    metrics = ["event_f1", "event_f1_1to1", "mean_delay_sec", "fpr_events_per_hour",
               "fpr_sec_per_hour","detected_events","roc_auc","pr_auc","TaF1","pa_f1",
               "cpu_ms","cpu_p95_ms","online_top3","offline_top3"]
    table = rows.groupby(keys)[metrics].agg(["mean","std","count"])
    table.columns = ["_".join(pair) for pair in table.columns]
    table.to_csv(folder/"estimates.csv")
    main = rows[rows.benchmark & rows.seed.isin(cfg["seeds"])]
    expected = len(cfg["datasets"])*7*len(cfg["seeds"])
    print(f"{len(main)}/{expected} benchmark runs")
    figdir = folder/"figures"
    figdir.mkdir(exist_ok=True)
    hai = rows[rows.dataset=="hai2103"]
    if not hai.empty:
        g = hai.groupby(["model","mode"])[metrics].mean()
        counts = hai.groupby(["model","mode"]).size()
        labels = [f"{a} · {b} (n={n})" for (a,b),n in counts.items()]
        fig, axes = plt.subplots(1,3,figsize=(12, max(3, len(g)*.45+1.2)), sharey=True, layout="constrained")
        for ax, key, title in zip(axes,metrics[:1]+metrics[2:4],
                                  ["Event F1","Trễ trung bình (giây)","Báo giả mỗi giờ"]):
            rects = ax.barh(labels, g[key], color=["#00796b" if b=="pot" else "#32567d" for a,b in g.index])
            ax.bar_label(rects,fmt="%.3f",padding=3)
            ax.set_xlim(0,max(.1,g[key].max()*1.32))
            ax.set_title(title)
            ax.spines[["top","right","left"]].set_visible(False)
        fig.suptitle("HAI 21.03   /   Kết quả theo kiến trúc và cách chấm điểm")
        fig.savefig(figdir/"fig8_sota_benchmark.png",dpi=160)
        plt.close(fig)
    if not main.empty:
        g = main.groupby(["model","dataset"]).event_f1
        wide = g.mean().unstack().reindex(columns=list(cfg["datasets"]))
        count = g.size().unstack().reindex(columns=wide.columns)
        fig, ax = plt.subplots(figsize=(8, max(2.6,len(wide)*.65+1.4)),layout="constrained")
        ax.imshow(wide.values,cmap="GnBu",vmin=0,vmax=1,aspect="auto")
        ax.set_xticks(range(len(wide.columns)),wide.columns)
        ax.set_yticks(range(len(wide)),wide.index)
        for (i,j),val in np.ndenumerate(wide.values):
            ax.text(j,i,"Chưa có" if np.isnan(val) else f"{val:.3f} (n={count.iloc[i,j]:.0f})",
                    ha="center",va="center",color="white" if val>.65 else "#12263a")
        ax.set_title(f"Event F1   /   {len(main)} trên {expected} lượt chuẩn đã hoàn thành")
        fig.savefig(figdir/"fig9_cross_dataset_stability.png",dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
