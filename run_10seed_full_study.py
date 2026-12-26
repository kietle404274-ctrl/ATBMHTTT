"""10-Seed Rigorous Experimental Suite on HAI 21.03:
  Part A (--part ablation): Leave-One-Component-Out (LOCO) Ablation Study on BiMamba-iTransKAN
      (8 configurations x 10 seeds = 80 evaluations, strictly self-contained vs. Full model).
  Part B (--part sota):     External Modern SOTA Benchmark (Method A)
      (5 independent external models + BiMamba-iTransKAN x 10 seeds = 60 evaluations).

Computes full threshold-free & range-based metrics on every run:
  Accuracy, ROC-AUC, PR-AUC, R-AUC-ROC, R-AUC-PR, VUS-ROC, VUS-PR (VLDB 2022),
  Point F1, PA-F1, TaF1, Event F1, Detected/50, Mean Delay, FPR/h, XAI Top-3, Latency (ms),
  plus 10-seed Paired t-test, Wilcoxon signed-rank test & 95% CI.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.dataset import (
    SlidingWindowDataset,
    TimeSeriesPreprocessor,
    load_hai_local_split,
    load_hai_split,
    split_train_val_chronological,
)
from src.metrics import (
    analyze_attack_events,
    compute_statistical_comparison,
    evaluate_predictions,
)
from src.scoring import EVTPOTThreshold, StudentizedTopKScorer, smooth_causal
from src.sota_benchmarks import (
    AnomalyTransformerAD,
    PatchTSTAD,
    TimesNetAD,
    TranADModel,
)
from src.sota_models import (
    BiMambaITransKAN,
    PaperDNN,
    count_parameters,
    measure_inference_latency_ms,
    predict_residuals_fast,
    smooth_scores,
    train_model,
)

SEEDS_10 = [42, 123, 2026, 7, 99, 256, 512, 1024, 1337, 2025]

LOCO_ORDER = [
    "BiMamba-iTransKAN (Full)",
    "w/o Bi-Mamba (Nhánh A)",
    "w/o iTransformer (Nhánh B)",
    "w/o Fourier-KAN",
    "w/o Stabilized RevIN",
    "w/o Self-Masking",
    "w/o Gated Fusion",
    "w/o Top-K & EVT/POT",
]

SOTA_EXTERNAL_ORDER = [
    "Paper DNN (C&S 2025)",
    "Anomaly Transformer (ICLR 2022)",
    "TranAD (VLDB 2022)",
    "TimesNet (ICLR 2023)",
    "PatchTST (ICLR 2023)",
    "BiMamba-iTransKAN (Proposed)",
]

METRIC_COLS = [
    "accuracy", "roc_auc", "pr_auc", "r_auc_roc", "r_auc_pr", "vus_roc", "vus_pr",
    "point_f1", "pa_f1", "TaF1", "event_f1", "event_recall", "detected_events",
    "mean_delay_sec", "median_delay_sec", "fpr_events_per_hour", "inference_ms", "runtime_sec",
]


def load_hai2103(cfg: dict):
    local_2103 = Path("D:/TAI_LIEU_HOC_TAP/ATBMHTTT/Dataset/hai-master/hai-master/hai-21.03")
    t0 = time.time()
    if local_2103.exists():
        print(f"[DATA] Loading HAI 21.03 from local folder: {local_2103}...")
        train_dfs, test_dfs, feature_cols, _ = load_hai_local_split(local_2103, version="hai-21.03")
    else:
        print(f"[DATA] Loading HAI 21.03 from zip: {cfg['dataset_zip']}...")
        train_dfs, test_dfs, feature_cols, _ = load_hai_split(cfg["dataset_zip"], version="hai-21.03")
    print(f"       Loaded {len(train_dfs)} train & {len(test_dfs)} test files in {time.time() - t0:.1f}s.")

    raw_train_list, raw_val_list = split_train_val_chronological(
        train_dfs, feature_cols, val_ratio=cfg.get("val_ratio", 0.2)
    )
    preprocessor = TimeSeriesPreprocessor(scaler_type="standard").fit(raw_train_list, feature_cols)
    train_seqs = [preprocessor.transform(arr) for arr in raw_train_list]
    val_seqs = [preprocessor.transform(arr) for arr in raw_val_list]
    test_seqs = [preprocessor.transform(df[feature_cols].values.astype(np.float32)) for _, df in test_dfs]
    y_test_list = [df["attack"].fillna(0).astype(int).values for _, df in test_dfs]

    window_size = 90
    seq_len = len(range(0, window_size - 1, 2))  # 45
    # Non-overlapping 90s training windows (zero redundancy, 100% identical across all models)
    train_ds = SlidingWindowDataset(train_seqs, window_size=window_size, stride=90)
    val_ds = SlidingWindowDataset(val_seqs, window_size=window_size, stride=60)
    print(f"       Active sensors: {len(preprocessor.active_features)} | Train windows: {len(train_ds)} | Val windows: {len(val_ds)}")
    return {
        "test_dfs": test_dfs,
        "preprocessor": preprocessor,
        "val_seqs": val_seqs,
        "test_seqs": test_seqs,
        "y_test_list": y_test_list,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "n_active": len(preprocessor.active_features),
        "window_size": window_size,
        "seq_len": seq_len,
        "eval_stride": 10,
        "epochs": 6,
    }


def eval_with_pot(model, model_name, seed, train_sec, data_pack, s_cfg, eval_bs=256, compute_xai=False):
    val_res_list = [
        predict_residuals_fast(model, s, data_pack["window_size"], eval_stride=data_pack["eval_stride"], batch_size=eval_bs)[1]
        for s in data_pack["val_seqs"]
    ]
    test_out = [
        predict_residuals_fast(model, s, data_pack["window_size"], eval_stride=data_pack["eval_stride"], batch_size=eval_bs)
        for s in data_pack["test_seqs"]
    ]
    test_mse_list = [o[0] for o in test_out]
    test_res_list = [o[1] for o in test_out]

    scorer = StudentizedTopKScorer(top_k=s_cfg["topk_sensors"]).fit(val_res_list)
    val_topk_sm = np.concatenate([
        smooth_causal(scorer.score_sequence(r)[0], s_cfg["proposed_smooth_window"])
        for r in val_res_list
    ])
    pot = EVTPOTThreshold(
        init_quantile=s_cfg["pot_init_quantile"],
        risk_q=s_cfg["pot_risk_q"],
        hysteresis_ratio=s_cfg["hysteresis_ratio"],
        min_persist_sec=s_cfg["min_persist_sec"],
    ).fit(val_topk_sm)

    t_scores, t_preds, t_zmats = [], [], []
    for r in test_res_list:
        sc_raw, z_mat = scorer.score_sequence(r)
        sc_sm = smooth_causal(sc_raw, s_cfg["proposed_smooth_window"])
        t_scores.append(sc_sm)
        t_preds.append(pot.predict(sc_sm))
        t_zmats.append(z_mat)

    metrics = evaluate_predictions(data_pack["y_test_list"], t_preds, t_scores)
    lat_ms = measure_inference_latency_ms(model, data_pack["seq_len"], data_pack["n_active"], n_runs=40)
    n_params = count_parameters(model)

    xai_pct = np.nan
    if compute_xai:
        atk_df = analyze_attack_events(
            data_pack["test_dfs"], t_preds, t_scores, t_zmats, data_pack["preprocessor"].active_features
        )
        xai_pct = round(float(atk_df["root_cause_hit"].mean() * 100.0), 1)

    metrics.update({
        "model": model_name,
        "seed": seed,
        "threshold": round(pot.threshold_high_, 4),
        "params_count": n_params,
        "inference_ms": lat_ms,
        "runtime_sec": round(train_sec, 2),
        "xai_top3_pct": xai_pct,
    })
    return metrics, val_res_list, test_mse_list, test_res_list


def eval_static_from_residuals(val_mse_list, test_mse_list, model_name, seed, train_sec, n_params, lat_ms, data_pack, s_cfg):
    val_sm = np.concatenate([smooth_scores(m, s_cfg["static_smooth_window"]) for m in val_mse_list])
    thresh = float(np.quantile(val_sm, s_cfg["static_quantile"]))
    t_scores = [smooth_scores(m, s_cfg["static_smooth_window"]) for m in test_mse_list]
    t_preds = [(sc > thresh).astype(int) for sc in t_scores]
    metrics = evaluate_predictions(data_pack["y_test_list"], t_preds, t_scores)
    metrics.update({
        "model": model_name,
        "seed": seed,
        "threshold": round(thresh, 4),
        "params_count": n_params,
        "inference_ms": lat_ms,
        "runtime_sec": round(train_sec, 2),
        "xai_top3_pct": np.nan,
    })
    return metrics


def summarize_runs(runs_df: pd.DataFrame, model_order: list[str]) -> pd.DataFrame:
    rows = []
    for m_name in model_order:
        grp = runs_df[runs_df["model"] == m_name]
        if len(grp) == 0:
            continue
        xai_vals = grp["xai_top3_pct"].dropna() if "xai_top3_pct" in grp.columns else pd.Series([], dtype=float)
        row = {
            "model": m_name,
            "n_seeds": int(len(grp)),
            "params_count": int(grp["params_count"].iloc[0]),
            "xai_top3_pct": round(float(xai_vals.mean()), 1) if len(xai_vals) > 0 else np.nan,
        }
        for mc in METRIC_COLS:
            row[f"{mc}_mean"] = round(float(grp[mc].mean()), 4)
            row[f"{mc}_std"] = round(float(grp[mc].std(ddof=0)), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_loco_ablation(summary_df: pd.DataFrame, out_path: Path):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.edgecolor"] = "#334155"

    short_lbl = [
        "Full Proposed\n(All ON)",
        "w/o Bi-Mamba\n(Branch A)",
        "w/o iTrans.\n(Branch B)",
        "w/o Fourier-\nKAN",
        "w/o Stabilized\nRevIN",
        "w/o Self-\nMasking",
        "w/o Gated\nFusion",
        "w/o Top-K &\nEVT/POT",
    ]
    n = len(summary_df)
    x = np.arange(n)
    w = 0.21

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6))

    # Left: Event F1, TaF1, VUS-ROC, VUS-PR (Mean ± Std over 10 seeds)
    b1 = axes[0].bar(x - 1.5 * w, summary_df["event_f1_mean"], w, yerr=summary_df["event_f1_std"], capsize=2, label="Event F1", color="#0F2C59")
    b2 = axes[0].bar(x - 0.5 * w, summary_df["TaF1_mean"], w, yerr=summary_df["TaF1_std"], capsize=2, label="TaPR F1 (TaF1)", color="#2563EB")
    b3 = axes[0].bar(x + 0.5 * w, summary_df["vus_roc_mean"], w, yerr=summary_df["vus_roc_std"], capsize=2, label="VUS-ROC", color="#0284C7")
    b4 = axes[0].bar(x + 1.5 * w, summary_df["vus_pr_mean"], w, yerr=summary_df["vus_pr_std"], capsize=2, label="VUS-PR", color="#0D9488")
    axes[0].axvspan(-0.48, 0.48, color="#DBEAFE", alpha=0.45, zorder=0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_lbl[:n], fontsize=7.8, fontweight="bold")
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Score (Mean ± Std over 10 Seeds)", fontweight="bold")
    axes[0].set_title("Leave-One-Component-Out (LOCO) Ablation Study (10 Seeds)", fontweight="bold", fontsize=10.8)
    axes[0].legend(loc="lower left", fontsize=8.0, ncol=2, framealpha=0.92)
    axes[0].grid(True, axis="y", ls="--", alpha=0.4)
    for bg in (b1, b2, b3, b4):
        axes[0].bar_label(bg, fmt="%.2f", padding=2, fontsize=6.0, rotation=90)

    # Right: Detected Attacks (%) vs FPR/h
    ax_r = axes[1]
    det_pct = summary_df["event_recall_mean"] * 100.0
    bar_colors = ["#1D4ED8"] + ["#64748B"] * (n - 1)
    bars = ax_r.bar(x - 0.16, det_pct, 0.36, color=bar_colors, edgecolor="#0F172A", linewidth=0.5, label="Attack Detection Recall (%)")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(short_lbl[:n], fontsize=7.8, fontweight="bold")
    ax_r.set_ylim(0, 112)
    ax_r.set_ylabel("Detected Attacks (% of 50)", color="#1E3A8A", fontweight="bold")
    ax_r.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=7.2, fontweight="bold")
    ax_r.grid(True, axis="y", ls="--", alpha=0.4)

    ax_r2 = ax_r.twinx()
    fpr_vals = summary_df["fpr_events_per_hour_mean"].values
    ax_r2.plot(x + 0.14, fpr_vals, "o-", color="#DC2626", lw=2.1, markersize=6.5, label="False Alarms / Hour (FPR/h)")
    for xi, fv in zip(x + 0.14, fpr_vals):
        ax_r2.annotate(f"{fv:.2f}/h", (xi, fv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.2, fontweight="bold", color="#B91C1C")
    ax_r2.set_ylabel("False Alarm Events / Hour (Lower is Better)", color="#B91C1C", fontweight="bold")
    ax_r2.set_ylim(0, max(float(np.max(fpr_vals)) * 1.35, 0.65))
    ax_r.set_title("Impact of Component Removal on Recall & False Alarm Rate", fontweight="bold", fontsize=10.8)

    h1, l1 = ax_r.get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    ax_r.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_sota_10seeds(summary_df: pd.DataFrame, out_path: Path):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.edgecolor"] = "#334155"

    short_lbl = [
        "Paper DNN\n(C&S '25)",
        "Anomaly\nTrans. ('22)",
        "TranAD\n(VLDB '22)",
        "TimesNet\n(ICLR '23)",
        "PatchTST\n(ICLR '23)",
        "BiMamba-\niTransKAN",
    ]
    n = len(summary_df)
    x = np.arange(n)
    w = 0.21

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    b1 = axes[0].bar(x - 1.5 * w, summary_df["event_f1_mean"], w, yerr=summary_df["event_f1_std"], capsize=2.5, label="Event F1", color="#0F2C59")
    b2 = axes[0].bar(x - 0.5 * w, summary_df["TaF1_mean"], w, yerr=summary_df["TaF1_std"], capsize=2.5, label="TaPR F1 (TaF1)", color="#2563EB")
    b3 = axes[0].bar(x + 0.5 * w, summary_df["vus_roc_mean"], w, yerr=summary_df["vus_roc_std"], capsize=2.5, label="VUS-ROC", color="#0284C7")
    b4 = axes[0].bar(x + 1.5 * w, summary_df["vus_pr_mean"], w, yerr=summary_df["vus_pr_std"], capsize=2.5, label="VUS-PR", color="#0D9488")
    axes[0].axvspan(n - 1.48, n - 0.52, color="#DBEAFE", alpha=0.45, zorder=0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_lbl[:n], fontsize=8.2, fontweight="bold")
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Score (Mean ± Std over 10 Seeds)", fontweight="bold")
    axes[0].set_title("Fair External SOTA Benchmark on HAI 21.03 (10 Seeds)", fontweight="bold", fontsize=10.8)
    axes[0].legend(loc="lower right", fontsize=8.0, ncol=2, framealpha=0.92)
    axes[0].grid(True, axis="y", ls="--", alpha=0.4)
    for bg in (b1, b2, b3, b4):
        axes[0].bar_label(bg, fmt="%.3f", padding=2, fontsize=6.2, rotation=90)

    ax_r = axes[1]
    det_pct = summary_df["event_recall_mean"] * 100.0
    bar_colors = ["#64748B"] * (n - 1) + ["#1D4ED8"]
    bars = ax_r.bar(x - 0.16, det_pct, 0.36, color=bar_colors, edgecolor="#0F172A", linewidth=0.5, label="Attack Detection Recall (%)")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(short_lbl[:n], fontsize=8.2, fontweight="bold")
    ax_r.set_ylim(0, 112)
    ax_r.set_ylabel("Detected Attacks (% of 50)", color="#1E3A8A", fontweight="bold")
    ax_r.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=7.6, fontweight="bold")
    ax_r.grid(True, axis="y", ls="--", alpha=0.4)

    ax_r2 = ax_r.twinx()
    fpr_vals = summary_df["fpr_events_per_hour_mean"].values
    ax_r2.plot(x + 0.14, fpr_vals, "o-", color="#DC2626", lw=2.2, markersize=7, label="False Alarms / Hour (FPR/h)")
    for xi, fv in zip(x + 0.14, fpr_vals):
        ax_r2.annotate(f"{fv:.2f}/h", (xi, fv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.6, fontweight="bold", color="#B91C1C")
    ax_r2.set_ylabel("False Alarm Events / Hour (Lower is Better)", color="#B91C1C", fontweight="bold")
    ax_r2.set_ylim(0, max(float(np.max(fpr_vals)) * 1.38, 0.65))
    ax_r.set_title("Operational Reliability: Recall vs. FPR/h (10 Seeds)", fontweight="bold", fontsize=10.8)

    h1, l1 = ax_r.get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    ax_r.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def run_ablation_part(data_pack, cfg, out_dir: Path):
    m_cfg = cfg["model"]
    s_cfg = cfg["scoring"]
    n_active = data_pack["n_active"]
    seq_len = data_pack["seq_len"]

    runs_csv = out_dir / "ablation_loco_10seeds_runs.csv"
    records = []
    done_pairs = set()
    if runs_csv.exists():
        prev = pd.read_csv(runs_csv)
        records = prev.to_dict(orient="records")
        done_pairs = {(r["model"], int(r["seed"])) for r in records}
        print(f"[ABLATION] Resuming from {len(done_pairs)} already-completed runs.")

    base_kwargs = dict(
        n_features=n_active,
        seq_len=seq_len,
        d_model=m_cfg["d_model"],
        d_temporal=m_cfg.get("d_temporal", 96),
        d_state=m_cfg["d_state"],
        n_heads=m_cfg["n_heads"],
        kan_gridsize=m_cfg["kan_gridsize"],
        dropout=m_cfg["dropout"],
    )

    ablation_specs = [
        ("BiMamba-iTransKAN (Full)", dict()),
        ("w/o Bi-Mamba (Nhánh A)", dict(use_temporal_branch=False)),
        ("w/o iTransformer (Nhánh B)", dict(use_spatial_branch=False)),
        ("w/o Fourier-KAN", dict(use_kan=False)),
        ("w/o Stabilized RevIN", dict(use_revin=False)),
        ("w/o Self-Masking", dict(use_self_mask=False)),
        ("w/o Gated Fusion", dict(use_gated_fusion=False)),
    ]

    print(f"\n=== PART A: LEAVE-ONE-COMPONENT-OUT ABLATION STUDY (8 Configs x 10 Seeds) ===")
    for cfg_name, overrides in ablation_specs:
        for seed in SEEDS_10:
            need_full = (cfg_name, int(seed)) not in done_pairs
            need_static = (cfg_name == "BiMamba-iTransKAN (Full)") and (("w/o Top-K & EVT/POT", int(seed)) not in done_pairs)
            if not need_full and not need_static:
                print(f"  [SKIP] {cfg_name:28s} | s={seed:4d}")
                continue

            ts = time.time()
            kw = {**base_kwargs, **overrides}
            model = BiMambaITransKAN(**kw)
            model, _ = train_model(
                model,
                data_pack["train_ds"],
                data_pack["val_ds"],
                epochs=data_pack["epochs"],
                batch_size=m_cfg["batch_size"],
                lr=m_cfg["lr"],
                weight_decay=m_cfg["weight_decay"],
                seed=seed,
            )
            train_sec = time.time() - ts

            rec, _, test_mse_list, _ = eval_with_pot(
                model, cfg_name, seed, train_sec, data_pack, s_cfg, eval_bs=256, compute_xai=(seed == 42)
            )
            if need_full:
                records.append(rec)
                done_pairs.add((cfg_name, int(seed)))
                print(
                    f"  [{cfg_name:28s} | s={seed:4d}] Acc={rec['accuracy']*100:.2f}% | EvF1={rec['event_f1']:.4f} "
                    f"| TaF1={rec['TaF1']:.4f} | VUS-ROC={rec['vus_roc']:.4f} | VUS-PR={rec['vus_pr']:.4f} "
                    f"| Det={rec['detected_events']:2d}/50 | FPR/h={rec['fpr_events_per_hour']:.2f} | t={train_sec:.0f}s"
                )

            if need_static:
                val_mse_list = [
                    predict_residuals_fast(model, s, data_pack["window_size"], eval_stride=data_pack["eval_stride"], batch_size=256)[0]
                    for s in data_pack["val_seqs"]
                ]
                rec_st = eval_static_from_residuals(
                    val_mse_list, test_mse_list, "w/o Top-K & EVT/POT", seed, train_sec,
                    rec["params_count"], rec["inference_ms"], data_pack, s_cfg
                )
                records.append(rec_st)
                done_pairs.add(("w/o Top-K & EVT/POT", int(seed)))
                print(
                    f"  [{'w/o Top-K & EVT/POT':28s} | s={seed:4d}] Acc={rec_st['accuracy']*100:.2f}% | EvF1={rec_st['event_f1']:.4f} "
                    f"| TaF1={rec_st['TaF1']:.4f} | VUS-ROC={rec_st['vus_roc']:.4f} | VUS-PR={rec_st['vus_pr']:.4f} "
                    f"| Det={rec_st['detected_events']:2d}/50 | FPR/h={rec_st['fpr_events_per_hour']:.2f}"
                )

            pd.DataFrame(records).to_csv(runs_csv, index=False)

    runs_df = pd.DataFrame(records)
    summary_df = summarize_runs(runs_df, LOCO_ORDER)
    summary_df.to_csv(out_dir / "ablation_loco_10seeds_summary.csv", index=False)

    # Statistical comparison: Full Proposed vs each component-removed variant
    stats_out = {}
    for variant in LOCO_ORDER[1:]:
        stats_out[variant] = compute_statistical_comparison(
            runs_df, baseline_model=variant, proposed_model="BiMamba-iTransKAN (Full)"
        )
    with open(out_dir / "ablation_loco_10seeds_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)

    plot_loco_ablation(summary_df, out_dir / "figures" / "fig3_loco_ablation_10seeds.png")
    print("\n=== LOCO ABLATION SUMMARY (10 Seeds Mean) ===")
    cols = ["model", "accuracy_mean", "roc_auc_mean", "pr_auc_mean", "r_auc_roc_mean", "vus_roc_mean", "vus_pr_mean", "event_f1_mean", "TaF1_mean", "detected_events_mean", "fpr_events_per_hour_mean"]
    print(summary_df[cols].to_string(index=False))


def run_sota_part(data_pack, cfg, out_dir: Path):
    m_cfg = cfg["model"]
    s_cfg = cfg["scoring"]
    n_active = data_pack["n_active"]
    seq_len = data_pack["seq_len"]

    runs_csv = out_dir / "benchmark_sota_10seeds_runs.csv"
    records = []
    done_pairs = set()
    if runs_csv.exists():
        prev = pd.read_csv(runs_csv)
        records = prev.to_dict(orient="records")
        done_pairs = {(r["model"], int(r["seed"])) for r in records}
        print(f"[SOTA] Resuming from {len(done_pairs)} already-completed runs.")

    sota_specs = [
        ("Paper DNN (C&S 2025)", lambda: PaperDNN(n_features=n_active, dropout=0.3), 512, "static"),
        ("Anomaly Transformer (ICLR 2022)", lambda: AnomalyTransformerAD(n_features=n_active, seq_len=seq_len, d_model=64, n_heads=4, n_layers=2, dropout=m_cfg["dropout"]), 256, "pot"),
        ("TranAD (VLDB 2022)", lambda: TranADModel(n_features=n_active, seq_len=seq_len, d_model=64, n_heads=4, dropout=m_cfg["dropout"]), 256, "pot"),
        ("TimesNet (ICLR 2023)", lambda: TimesNetAD(n_features=n_active, seq_len=seq_len, d_model=48, top_k=3, n_layers=2, dropout=m_cfg["dropout"]), 256, "pot"),
        ("PatchTST (ICLR 2023)", lambda: PatchTSTAD(n_features=n_active, seq_len=seq_len, patch_len=9, d_model=32, n_heads=4, n_layers=2, dropout=m_cfg["dropout"]), 128, "pot"),
    ]

    print(f"\n=== PART B: EXTERNAL MODERN SOTA BENCHMARK (5 External Models + Proposed x 10 Seeds) ===")
    for model_name, factory, eval_bs, mode in sota_specs:
        for seed in SEEDS_10:
            if (model_name, int(seed)) in done_pairs:
                print(f"  [SKIP] {model_name:32s} | s={seed:4d}")
                continue

            ts = time.time()
            model = factory()
            model, _ = train_model(
                model,
                data_pack["train_ds"],
                data_pack["val_ds"],
                epochs=data_pack["epochs"],
                batch_size=m_cfg["batch_size"],
                lr=m_cfg["lr"],
                weight_decay=m_cfg["weight_decay"],
                seed=seed,
            )
            train_sec = time.time() - ts

            if mode == "static":
                val_mse_list = [
                    predict_residuals_fast(model, s, data_pack["window_size"], eval_stride=data_pack["eval_stride"], batch_size=eval_bs)[0]
                    for s in data_pack["val_seqs"]
                ]
                test_out = [
                    predict_residuals_fast(model, s, data_pack["window_size"], eval_stride=data_pack["eval_stride"], batch_size=eval_bs)
                    for s in data_pack["test_seqs"]
                ]
                test_mse_list = [o[0] for o in test_out]
                lat_ms = measure_inference_latency_ms(model, seq_len, n_active, n_runs=40)
                rec = eval_static_from_residuals(
                    val_mse_list, test_mse_list, model_name, seed, train_sec,
                    count_parameters(model), lat_ms, data_pack, s_cfg
                )
            else:
                rec, _, _, _ = eval_with_pot(
                    model, model_name, seed, train_sec, data_pack, s_cfg, eval_bs=eval_bs, compute_xai=(seed == 42)
                )

            records.append(rec)
            done_pairs.add((model_name, int(seed)))
            pd.DataFrame(records).to_csv(runs_csv, index=False)
            print(
                f"  [{model_name:32s} | s={seed:4d}] Acc={rec['accuracy']*100:.2f}% | EvF1={rec['event_f1']:.4f} "
                f"| TaF1={rec['TaF1']:.4f} | VUS-ROC={rec['vus_roc']:.4f} | VUS-PR={rec['vus_pr']:.4f} "
                f"| Det={rec['detected_events']:2d}/50 | FPR/h={rec['fpr_events_per_hour']:.2f} | t={train_sec:.0f}s"
            )

    # Merge BiMamba-iTransKAN (Full) 10-seed runs from Part A as "BiMamba-iTransKAN (Proposed)"
    ab_csv = out_dir / "ablation_loco_10seeds_runs.csv"
    assert ab_csv.exists(), "Run --part ablation first so BiMamba-iTransKAN (Full) 10-seed runs are available!"
    ab_df = pd.read_csv(ab_csv)
    prop_df = ab_df[ab_df["model"] == "BiMamba-iTransKAN (Full)"].copy()
    prop_df["model"] = "BiMamba-iTransKAN (Proposed)"

    ext_df = pd.DataFrame(records)
    ext_df = ext_df[ext_df["model"] != "BiMamba-iTransKAN (Proposed)"]
    combined = pd.concat([ext_df, prop_df], ignore_index=True)
    combined.to_csv(runs_csv, index=False)

    summary_df = summarize_runs(combined, SOTA_EXTERNAL_ORDER)
    venue_map = {
        "Paper DNN (C&S 2025)": "Computers & Security 2025 (Q1)",
        "Anomaly Transformer (ICLR 2022)": "ICLR 2022 Spotlight",
        "TranAD (VLDB 2022)": "VLDB 2022",
        "TimesNet (ICLR 2023)": "ICLR 2023",
        "PatchTST (ICLR 2023)": "ICLR 2023",
        "BiMamba-iTransKAN (Proposed)": "Proposed Hybrid (2024-2026)",
    }
    summary_df.insert(1, "venue", summary_df["model"].map(venue_map))
    summary_df.to_csv(out_dir / "benchmark_sota_10seeds_summary.csv", index=False)

    stats_out = {}
    for comp in SOTA_EXTERNAL_ORDER[:-1]:
        stats_out[comp] = compute_statistical_comparison(
            combined, baseline_model=comp, proposed_model="BiMamba-iTransKAN (Proposed)"
        )
    with open(out_dir / "sota_10seeds_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)

    plot_sota_10seeds(summary_df, out_dir / "figures" / "fig8_sota_benchmark_10seeds.png")
    print("\n=== EXTERNAL SOTA BENCHMARK SUMMARY (10 Seeds Mean) ===")
    cols = ["model", "accuracy_mean", "roc_auc_mean", "pr_auc_mean", "r_auc_roc_mean", "vus_roc_mean", "vus_pr_mean", "event_f1_mean", "TaF1_mean", "detected_events_mean", "fpr_events_per_hour_mean"]
    print(summary_df[cols].to_string(index=False))


def main():
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["ablation", "sota", "all"], default="all")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_pack = load_hai2103(cfg)

    if args.part in ("ablation", "all"):
        run_ablation_part(data_pack, cfg, out_dir)
    if args.part in ("sota", "all"):
        run_sota_part(data_pack, cfg, out_dir)


if __name__ == "__main__":
    main()
