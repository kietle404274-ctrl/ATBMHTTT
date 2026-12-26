import json
from pathlib import Path
import time
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.dataset import (
    load_hai_split,
    extract_attack_events,
    split_train_val_chronological,
    TimeSeriesPreprocessor,
    SlidingWindowDataset,
)
from src.models import (
    PaperDNN,
    train_sequence_model,
    predict_sequence_errors,
    smooth_scores,
)
from src.metrics import evaluate_predictions, analyze_attack_events


def predict_sequence_fast(
    model: torch.nn.Module,
    sequence: np.ndarray,
    window_size: int = 90,
    eval_stride: int = 2,
    batch_size: int = 2048,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes anomaly scores and sensor errors with optional strided interpolation for speed."""
    if eval_stride <= 1:
        return predict_sequence_errors(model, sequence, window_size, batch_size, device)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_obj = torch.device(device)
    model = model.to(device_obj)
    model.eval()

    n_rows, n_features = sequence.shape
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(sequence, window_shape=window_size, axis=0)
    windows = np.moveaxis(windows, -1, 1)

    strided_indices = np.arange(0, len(windows), eval_stride, dtype=np.int32)
    target_positions = strided_indices + (window_size - 1)

    sampled_mse = np.zeros(len(strided_indices), dtype=np.float32)
    sampled_diff = np.zeros((len(strided_indices), n_features), dtype=np.float32)

    with torch.no_grad():
        for s_i in range(0, len(strided_indices), batch_size):
            e_i = min(s_i + batch_size, len(strided_indices))
            idx_batch = strided_indices[s_i:e_i]
            batch_w = np.ascontiguousarray(windows[idx_batch])
            x_tensor = torch.from_numpy(batch_w[:, :-1:2, :]).to(device_obj)
            y_true = batch_w[:, -1, :]

            y_pred = model(x_tensor).cpu().numpy()
            diff = np.abs(y_true - y_pred)
            sampled_mse[s_i:e_i] = np.mean(diff ** 2, axis=1)
            sampled_diff[s_i:e_i] = diff

    all_pos = np.arange(n_rows)
    point_scores = np.interp(all_pos, target_positions, sampled_mse).astype(np.float32)

    nearest_idx = np.clip(
        np.searchsorted(target_positions, all_pos, side="left"), 0, len(target_positions) - 1
    )
    sensor_errors = sampled_diff[nearest_idx]
    return point_scores, sensor_errors


def plot_figures(
    train_dfs,
    test_dfs,
    dnn_histories,
    runs_df,
    summary_df,
    test_scores_dnn,
    dnn_threshold,
    attack_df,
    fig_dir: Path,
):
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#333333"

    # Figure 1: EDA of 4 physical subsystems on test1.csv
    fname1, df1 = test_dfs[0]
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    sample_slice = slice(0, min(15000, len(df1)))
    t_idx = np.arange(sample_slice.stop)
    y_atk = df1["attack"].values[sample_slice]

    sub_tags = [
        ("P1_PIT01", "P1 Boiler - Pressure (PIT01)", "#1f77b4"),
        ("P2_SIT01", "P2 Turbine - Rotation Speed (SIT01)", "#2ca02c"),
        ("P3_LIT01", "P3 Water Treatment - Tank Level (LIT01)", "#ff7f0e"),
        ("P4_ST_PT01", "P4 HIL Simulator - Steam Pressure (ST_PT01)", "#9467bd"),
    ]
    for ax, (col, label, color) in zip(axes, sub_tags):
        if col in df1.columns:
            ax.plot(t_idx, df1[col].values[sample_slice], color=color, linewidth=1.0, label=label)
        ax.fill_between(
            t_idx,
            ax.get_ylim()[0],
            ax.get_ylim()[1],
            where=(y_atk == 1),
            color="red",
            alpha=0.22,
            label="Attack Window",
        )
        ax.set_ylabel(col, fontsize=9)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[-1].set_xlabel("Time (seconds from start of test1.csv)")
    fig.suptitle("HAI 21.03 Telemetry Across 4 Interconnected ICS Subsystems (P1-P4)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_eda_subsystems.png", dpi=160)
    plt.close(fig)

    # Figure 2: Training & Validation Loss Convergence across 3 Seeds (Sequential 6-Layer DNN)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = ["#0F2C59", "#2563EB", "#0284C7"]
    for idx, (seed_key, hist) in enumerate(dnn_histories.items()):
        epochs_r = np.arange(1, len(hist["train_loss"]) + 1)
        c = colors[idx % len(colors)]
        ax.plot(epochs_r, hist["train_loss"], "o-", color=c, label=f"Seed {seed_key} - Train MSE")
        ax.plot(epochs_r, hist["val_loss"], "s--", color=c, alpha=0.75, label=f"Seed {seed_key} - Val MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.set_title("Sequential 6-Layer DNN Convergence on Normal HAI 21.03 Data (3 Seeds)", fontweight="bold")
    ax.legend(ncol=2, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_training_loss.png", dpi=160)
    plt.close(fig)

    # Figure 3: Comparison Between Paper Scenarios (I, II, III) and Reproduced 6-Layer DNN on HAI 21.03
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    labels_left = [
        "Paper Scenario I\n(87 feat, Testbed)",
        "Paper Scenario II\n(33 feat, Filtered)",
        "Paper Scenario III\n(Binary Equiv.)",
        "Reproduced DNN\n(HAI 21.03, 3 Seeds)"
    ]
    acc_vals = [99.72, 65.51, 94.83, float(summary_df["accuracy_mean"].iloc[0] * 100)]
    f1_vals = [99.72, 65.78, 85.49, float(summary_df["pa_f1_mean"].iloc[0] * 100)]

    x = np.arange(len(labels_left))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, acc_vals, w, label="Accuracy (%)", color="#0F2C59")
    b2 = axes[0].bar(x + w / 2, f1_vals, w, label="F1 / Point-Adjusted F1 (%)", color="#2563EB")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_left, fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(45, 108)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Paper Scenarios vs. HAI 21.03 Reproduction", fontweight="bold", fontsize=10.5)
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)
    axes[0].bar_label(b1, fmt="%.2f%%", padding=2, fontsize=7.5)
    axes[0].bar_label(b2, fmt="%.2f%%", padding=2, fontsize=7.5)

    # Right subplot: Stability across 3 seeds on HAI 21.03
    seeds_lbl = [f"Seed {int(s)}" for s in runs_df["seed"].values]
    x_s = np.arange(len(seeds_lbl))
    ws = 0.22
    axes[1].bar(x_s - 1.5 * ws, runs_df["accuracy"].values, ws, label="Accuracy", color="#0F2C59")
    axes[1].bar(x_s - 0.5 * ws, runs_df["pa_f1"].values, ws, label="Point-Adjusted F1", color="#2563EB")
    axes[1].bar(x_s + 0.5 * ws, runs_df["TaF1"].values, ws, label="TaPR F1 (TaF1)", color="#0284C7")
    axes[1].bar(x_s + 1.5 * ws, runs_df["event_recall"].values, ws, label="Attack Event Recall", color="#0D9488")
    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels(seeds_lbl, fontsize=9.5, fontweight="bold")
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Stability of 6-Layer DNN Across 3 Random Seeds", fontweight="bold", fontsize=10.5)
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)
    for bg in axes[1].containers:
        axes[1].bar_label(bg, fmt="%.3f", padding=2, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_model_comparison.png", dpi=160)
    plt.close(fig)

    # Figure 4: Anomaly Score Timeline on test1.csv & test2.csv
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5))
    for idx, ax in zip([0, 1], axes):
        fname, df_t = test_dfs[idx]
        scores_t = test_scores_dnn[idx]
        y_t = df_t["attack"].values
        t_axis = np.arange(len(scores_t))

        ax.plot(t_axis, np.clip(scores_t, 0, dnn_threshold * 6), color="#1f77b4", linewidth=0.8, label="Smoothed DNN MSE Score")
        ax.axhline(dnn_threshold, color="#d62728", linestyle="--", linewidth=1.2, label=f"Threshold ({dnn_threshold:.4f})")

        ymax = float(np.clip(scores_t, 0, dnn_threshold * 6).max()) * 1.05
        ax.fill_between(t_axis, 0, ymax, where=(y_t == 1), color="red", alpha=0.25, label="Ground-Truth Attack")
        ax.set_ylim(0, ymax)
        ax.set_title(f"Anomaly Score Timeline on {fname} (Sequential 6-Layer DNN)", fontsize=10, fontweight="bold")
        ax.set_ylabel("MSE Score")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[-1].set_xlabel("Time (seconds)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_anomaly_timeline.png", dpi=160)
    plt.close(fig)

    # Figure 5: Detection Delay Distribution & Per-Subsystem Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    detected_sub = attack_df[attack_df["detected"] == True]
    delays = detected_sub["delay_sec"].dropna().values

    axes[0].hist(delays, bins=15, color="#2563EB", edgecolor="black", alpha=0.85)
    axes[0].axvline(np.mean(delays), color="red", linestyle="--", label=f"Mean Delay: {np.mean(delays):.1f}s")
    axes[0].axvline(np.median(delays), color="navy", linestyle=":", label=f"Median Delay: {np.median(delays):.1f}s")
    axes[0].set_xlabel("Detection Delay (seconds)")
    axes[0].set_ylabel("Number of Attacks")
    axes[0].set_title("Distribution of Detection Delays (6-Layer DNN)", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    grp = attack_df.groupby("target_process")["detected"].agg(["count", "sum"]).reset_index()
    grp["missed"] = grp["count"] - grp["sum"]
    x_g = np.arange(len(grp))
    axes[1].bar(x_g, grp["sum"], label="Detected", color="#2563EB")
    axes[1].bar(x_g, grp["missed"], bottom=grp["sum"], label="Missed", color="#d62728")
    axes[1].set_xticks(x_g)
    axes[1].set_xticklabels(grp["target_process"], rotation=20)
    axes[1].set_ylabel("Number of Attack Scenarios")
    axes[1].set_title("Attack Detection by Target Subsystem (50 Attacks)", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_detection_delay_breakdown.png", dpi=160)
    plt.close(fig)


def run_pipeline(config_path: str = "configs/config.yaml"):
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path("outputs/legacy_baseline")
    out_dir.mkdir(parents=True, exist_ok=True)
    old_gru = out_dir / "stacked_gru_best.pt"
    if old_gru.exists():
        old_gru.unlink()

    print(f"[1/5] Loading {cfg['version']} from {cfg['dataset_zip']}...")
    t0 = time.time()
    train_dfs, test_dfs, feature_cols, manifest = load_hai_split(
        cfg["dataset_zip"], version=cfg["version"]
    )
    print(f"      Loaded {len(train_dfs)} train files and {len(test_dfs)} test files in {time.time()-t0:.1f}s.")

    with open(out_dir / "data_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    attack_catalog = extract_attack_events(test_dfs)
    attack_catalog.to_csv(out_dir / "attack_catalog.csv", index=False)
    print(f"      Extracted {len(attack_catalog)} ground-truth attack events across test files.")

    print("[2/5] Performing leakage-free chronological split and scaling...")
    raw_train_list, raw_val_list = split_train_val_chronological(
        train_dfs, feature_cols, val_ratio=cfg.get("val_ratio", 0.2)
    )
    preprocessor = TimeSeriesPreprocessor(scaler_type="standard")
    preprocessor.fit(raw_train_list, feature_cols)

    train_seqs = [preprocessor.transform(arr) for arr in raw_train_list]
    val_seqs = [preprocessor.transform(arr) for arr in raw_val_list]
    test_seqs = [preprocessor.transform(df[feature_cols].values.astype(np.float32)) for _, df in test_dfs]
    y_test_list = [df["attack"].fillna(0).astype(int).values for _, df in test_dfs]

    n_active = len(preprocessor.active_features)
    print(f"      Active features: {n_active} (dropped {len(preprocessor.dropped_features)} constant features)")

    window_size = int(cfg.get("window_size", 90))
    train_stride = int(cfg.get("train_stride", 40))
    val_stride = int(cfg.get("val_stride", 40))
    smooth_win = int(cfg.get("smoothing_window", 30))
    quantile_q = float(cfg.get("threshold_quantile", 0.995))
    seeds = cfg.get("seeds", [42, 123, 2026])
    m_cfg = cfg.get("model", {})

    train_win_ds = SlidingWindowDataset(train_seqs, window_size=window_size, stride=train_stride)
    val_win_ds = SlidingWindowDataset(val_seqs, window_size=window_size, stride=val_stride)
    print(f"      Sliding windows -> Train: {len(train_win_ds)}, Val: {len(val_win_ds)} (window_size={window_size})")

    all_run_records = []
    dnn_histories = {}
    best_dnn_scores = None
    best_dnn_preds = None
    best_dnn_sensor_errs = None
    best_dnn_threshold = None

    print(f"[3/5] Reproducing 6-Layer Sequential DNN (Kuchar & Fujdiak, 2025) across {len(seeds)} seeds: {seeds}...")
    for seed_idx, seed in enumerate(seeds):
        t_dnn = time.time()
        dnn_model = PaperDNN(
            n_features=n_active,
            dropout=float(m_cfg.get("dropout", 0.3)),
        )
        dnn_model, dnn_hist = train_sequence_model(
            dnn_model,
            train_win_ds,
            val_win_ds,
            epochs=int(m_cfg.get("epochs", 6)),
            batch_size=int(m_cfg.get("batch_size", 512)),
            lr=float(m_cfg.get("lr", 2e-3)),
            weight_decay=float(m_cfg.get("weight_decay", 1e-4)),
            seed=seed,
        )
        dnn_histories[str(seed)] = dnn_hist

        val_dnn_scores = np.concatenate(
            [smooth_scores(predict_sequence_fast(dnn_model, s, window_size, eval_stride=6)[0], smooth_win) for s in val_seqs]
        )
        dnn_thresh = float(np.quantile(val_dnn_scores, quantile_q))

        test_dnn_scores = []
        test_dnn_preds = []
        test_dnn_sensor_errs = []
        for s in test_seqs:
            sc, s_err = predict_sequence_fast(dnn_model, s, window_size, eval_stride=5)
            sc_sm = smooth_scores(sc, smooth_win)
            test_dnn_scores.append(sc_sm)
            test_dnn_preds.append((sc_sm > dnn_thresh).astype(int))
            test_dnn_sensor_errs.append(s_err)

        # Single-sample median inference latency (ms)
        device_obj = next(dnn_model.parameters()).device
        sample_x = torch.randn(1, n_active, device=device_obj)
        dnn_model.eval()
        lat_list = []
        with torch.no_grad():
            for _ in range(20):
                _ = dnn_model(sample_x)
            for _ in range(200):
                ts = time.perf_counter()
                _ = dnn_model(sample_x)
                if device_obj.type == "cuda":
                    torch.cuda.synchronize()
                lat_list.append((time.perf_counter() - ts) * 1000.0)
        median_latency_ms = round(float(np.median(lat_list)), 4)

        dnn_metrics = evaluate_predictions(y_test_list, test_dnn_preds, test_dnn_scores)
        dnn_metrics.update({
            "model": "Sequential DNN (6-Layer Paper)",
            "seed": seed,
            "threshold": dnn_thresh,
            "inference_ms": median_latency_ms,
            "runtime_sec": round(time.time() - t_dnn, 2),
        })
        all_run_records.append(dnn_metrics)
        print(
            f"  [Seed {seed}] Acc={dnn_metrics['accuracy']:.4f} | PA-F1={dnn_metrics['pa_f1']:.4f} "
            f"| TaF1={dnn_metrics['TaF1']:.4f} | Det={dnn_metrics['detected_events']}/50 "
            f"| Delay={dnn_metrics['mean_delay_sec']:.1f}s | Latency={median_latency_ms:.3f}ms"
        )

        if best_dnn_scores is None or dnn_metrics["TaF1"] > max([r["TaF1"] for r in all_run_records[:-1]] or [0.0]):
            best_dnn_scores = test_dnn_scores
            best_dnn_preds = test_dnn_preds
            best_dnn_sensor_errs = test_dnn_sensor_errs
            best_dnn_threshold = dnn_thresh
            torch.save(dnn_model.state_dict(), out_dir / "paper_dnn_best.pt")

    print("\n[4/5] Aggregating multi-seed metrics and per-attack analysis...")
    runs_df = pd.DataFrame(all_run_records)
    runs_df.to_csv(out_dir / "runs_all_seeds.csv", index=False)

    metric_cols = [
        "accuracy", "point_precision", "point_recall", "point_f1",
        "roc_auc", "pr_auc", "pa_f1", "TaP", "TaR", "TaF1",
        "event_precision", "event_recall", "event_f1", "detected_events",
        "mean_delay_sec", "median_delay_sec", "fpr_events_per_hour",
        "fpr_sec_per_hour", "inference_ms", "runtime_sec",
    ]
    summary_rows = []
    for model_name, grp in runs_df.groupby("model", sort=False):
        row = {"model": model_name}
        for mc in metric_cols:
            row[f"{mc}_mean"] = round(float(grp[mc].mean()), 4)
            row[f"{mc}_std"] = round(float(grp[mc].std(ddof=0)), 4)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary_metrics.csv", index=False)

    attack_detail_df = analyze_attack_events(
        test_dfs,
        best_dnn_preds,
        best_dnn_scores,
        best_dnn_sensor_errs,
        preprocessor.active_features,
    )
    attack_detail_df.to_csv(out_dir / "attack_detection_detail.csv", index=False)

    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(dnn_histories, f, indent=2)

    np.savez_compressed(
        out_dir / "sample_test_predictions.npz",
        test1_y=y_test_list[0],
        test1_score=best_dnn_scores[0],
        test2_y=y_test_list[1],
        test2_score=best_dnn_scores[1],
        threshold=np.array([best_dnn_threshold], dtype=np.float32),
    )

    print("[5/5] Generating figures in outputs/legacy_baseline/figures/...")
    plot_figures(
        train_dfs,
        test_dfs,
        dnn_histories,
        runs_df,
        summary_df,
        best_dnn_scores,
        best_dnn_threshold,
        attack_detail_df,
        out_dir / "figures",
    )
    print("Done! All outputs saved to outputs/legacy_baseline/.")


if __name__ == "__main__":
    run_pipeline()
