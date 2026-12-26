import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


def find_segments(binary_arr: np.ndarray) -> list[tuple[int, int]]:
    """Returns inclusive (start, end) indices for contiguous 1-regions."""
    arr = np.asarray(binary_arr, dtype=int)
    if len(arr) == 0:
        return []
    diff = np.diff(np.concatenate(([0], arr, [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def compute_point_adjusted_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Computes Point-Adjusted Precision, Recall, and F1."""
    adj_pred = np.asarray(y_pred, dtype=int).copy()
    gt_segs = find_segments(y_true)
    for s, e in gt_segs:
        if np.any(adj_pred[s : e + 1] == 1):
            adj_pred[s : e + 1] = 1

    pa_prec = float(precision_score(y_true, adj_pred, zero_division=0))
    pa_rec = float(recall_score(y_true, adj_pred, zero_division=0))
    pa_f1 = float(f1_score(y_true, adj_pred, zero_division=0))
    return {"pa_precision": pa_prec, "pa_recall": pa_rec, "pa_f1": pa_f1}


def compute_tapr(
    y_true_list: list[np.ndarray],
    y_pred_list: list[np.ndarray],
    alpha: float = 0.5,
    theta: float = 0.01,
) -> dict[str, float]:
    """Computes Time-series Aware Precision, Recall, and F1 (TaPR)."""
    gt_detected = 0
    gt_portion_sum = 0.0
    total_gt = 0

    pred_correct = 0
    pred_portion_sum = 0.0
    total_pred = 0

    for y_t, y_p in zip(y_true_list, y_pred_list):
        gt_segs = find_segments(y_t)
        pred_segs = find_segments(y_p)

        total_gt += len(gt_segs)
        total_pred += len(pred_segs)

        for s, e in gt_segs:
            seg_len = e - s + 1
            overlap = int(np.sum(y_p[s : e + 1] == 1))
            ratio = overlap / seg_len
            gt_portion_sum += ratio
            if ratio >= theta:
                gt_detected += 1

        for s, e in pred_segs:
            seg_len = e - s + 1
            overlap = int(np.sum(y_t[s : e + 1] == 1))
            ratio = overlap / seg_len
            pred_portion_sum += ratio
            if ratio >= theta:
                pred_correct += 1

    if total_gt == 0:
        tar = 0.0
    else:
        tar_d = gt_detected / total_gt
        tar_p = gt_portion_sum / total_gt
        tar = alpha * tar_d + (1.0 - alpha) * tar_p

    if total_pred == 0:
        tap = 0.0
    else:
        tap_d = pred_correct / total_pred
        tap_p = pred_portion_sum / total_pred
        tap = alpha * tap_d + (1.0 - alpha) * tap_p

    taf1 = (2.0 * tap * tar / (tap + tar)) if (tap + tar) > 0 else 0.0
    return {"TaP": float(tap), "TaR": float(tar), "TaF1": float(taf1)}


def _build_sloped_label(y_true: np.ndarray, buffer_len: int) -> np.ndarray:
    """Constructs continuous trapezoidal existence label y_tilde in [0, 1]
    following Paparrizos et al. (VLDB 2022, Volume Under the Surface).
    """
    n = len(y_true)
    y_tilde = np.asarray(y_true, dtype=np.float64).copy()
    half = buffer_len // 2
    if half <= 0 or n == 0:
        return y_tilde

    segs = find_segments(y_true)
    for s, e in segs:
        # Left slope: [s - half, s - 1]
        for d in range(1, half + 1):
            idx = s - d
            if idx < 0:
                break
            val = np.sqrt(max(0.0, 1.0 - (d / (half + 1.0)) ** 2))
            if val > y_tilde[idx]:
                y_tilde[idx] = val
        # Right slope: [e + 1, e + half]
        for d in range(1, half + 1):
            idx = e + d
            if idx >= n:
                break
            val = np.sqrt(max(0.0, 1.0 - (d / (half + 1.0)) ** 2))
            if val > y_tilde[idx]:
                y_tilde[idx] = val
    return y_tilde


def compute_range_auc_and_vus(
    y_true_list: list[np.ndarray],
    score_list: list[np.ndarray],
    buffer_grid: tuple[int, ...] = (0, 10, 20, 30, 40, 50, 60),
    ref_buffer: int = 30,
    n_thresholds: int = 160,
) -> dict[str, float]:
    """Computes Range-AUC (R-AUC-ROC, R-AUC-PR) at ref_buffer and
    Volume Under the Surface (VUS-ROC, VUS-PR) across buffer_grid
    (Paparrizos et al., VLDB 2022) in O(N log N) vectorized NumPy.
    """
    scores_all = np.concatenate([np.asarray(s, dtype=np.float64) for s in score_list])
    y_all = np.concatenate([np.asarray(y, dtype=int) for y in y_true_list])
    n = len(scores_all)
    if n == 0 or len(np.unique(y_all)) < 2:
        return {"r_auc_roc": 0.0, "r_auc_pr": 0.0, "vus_roc": 0.0, "vus_pr": 0.0}

    # Precompute segment max scores (exact existence check for any threshold)
    seg_max_scores = []
    for y_t, sc in zip(y_true_list, score_list):
        sc_arr = np.asarray(sc, dtype=np.float64)
        for s, e in find_segments(y_t):
            seg_max_scores.append(float(np.max(sc_arr[s : e + 1])))
    seg_max_arr = np.asarray(seg_max_scores, dtype=np.float64)
    n_segs = len(seg_max_arr)

    # Sort scores descending once for O(1) prefix-sum lookup per threshold
    order = np.argsort(-scores_all, kind="mergesort")
    sorted_scores = scores_all[order]

    # Dense quantile threshold grid covering both normal body & upper tail
    q_grid = np.unique(
        np.concatenate([
            np.linspace(0.0, 0.90, max(20, n_thresholds // 3)),
            np.linspace(0.90, 0.995, max(40, n_thresholds // 2)),
            np.linspace(0.995, 1.0, max(30, n_thresholds // 4)),
        ])
    )
    thresholds = np.unique(np.quantile(scores_all, q_grid))[::-1]  # descending
    # Count of samples with score >= tau via binary search on ascending array
    counts_ge = n - np.searchsorted(sorted_scores[::-1], thresholds, side="left")
    counts_ge = np.clip(counts_ge, 0, n)

    # Existence recall at every threshold: shape (len(thresholds),)
    if n_segs > 0:
        exist_rec = np.mean(seg_max_arr[:, None] >= thresholds[None, :], axis=0)
    else:
        exist_rec = np.ones(len(thresholds), dtype=np.float64)

    rauc_roc_list = []
    rauc_pr_list = []
    ref_roc = 0.0
    ref_pr = 0.0

    orig_pos_total = float(np.sum(y_all))

    for buf in buffer_grid:
        y_tilde = np.concatenate([_build_sloped_label(y_t, buf) for y_t in y_true_list])
        y_sorted = y_tilde[order]
        neg_sorted = 1.0 - y_sorted

        neg_total = float(np.sum(neg_sorted))
        if orig_pos_total <= 1e-12 or neg_total <= 1e-12:
            rauc_roc_list.append(0.0)
            rauc_pr_list.append(0.0)
            continue

        cum_tp = np.concatenate(([0.0], np.cumsum(y_sorted)))
        cum_fp = np.concatenate(([0.0], np.cumsum(neg_sorted)))

        tp_r = cum_tp[counts_ge]
        fp_r = cum_fp[counts_ge]

        # Normalize by true anomaly mass (clamped to 1.0) so a perfect detector scores 1.0
        # while slightly boundary-shifted detections still receive smooth slope credit
        tpr_cont = np.minimum(1.0, tp_r / orig_pos_total)
        tpr_r = tpr_cont * exist_rec if buf > 0 else tpr_cont
        fpr_r = np.minimum(1.0, fp_r / neg_total)
        prec_r = np.where(counts_ge > 0, np.minimum(1.0, tp_r / np.maximum(counts_ge, 1)), 1.0)

        # Anchor ROC endpoints (0, 0) and (1, 1)
        _trapz = getattr(np, "trapezoid", None) or np.trapz
        fpr_curve = np.concatenate(([0.0], fpr_r, [1.0]))
        tpr_curve = np.concatenate(([0.0], tpr_r, [1.0]))
        roc_ord = np.argsort(fpr_curve, kind="mergesort")
        r_roc = float(_trapz(tpr_curve[roc_ord], fpr_curve[roc_ord]))
        r_roc = float(np.clip(r_roc, 0.0, 1.0))

        # Anchor PR curve at recall=0 with precision=1
        rec_curve = np.concatenate(([0.0], tpr_r))
        pr_curve = np.concatenate(([1.0], prec_r))
        pr_ord = np.argsort(rec_curve, kind="mergesort")
        r_pr = float(_trapz(pr_curve[pr_ord], rec_curve[pr_ord]))
        r_pr = float(np.clip(r_pr, 0.0, 1.0))

        rauc_roc_list.append(r_roc)
        rauc_pr_list.append(r_pr)
        if buf == ref_buffer:
            ref_roc = r_roc
            ref_pr = r_pr

    return {
        "r_auc_roc": round(ref_roc, 6),
        "r_auc_pr": round(ref_pr, 6),
        "vus_roc": round(float(np.mean(rauc_roc_list)), 6),
        "vus_pr": round(float(np.mean(rauc_pr_list)), 6),
    }


def evaluate_predictions(
    y_true_list: list[np.ndarray],
    y_pred_list: list[np.ndarray],
    score_list: list[np.ndarray] | None = None,
) -> dict[str, float]:
    """Computes full point-wise, event-level, TaPR, R-AUC/VUS, detection delay, and FPR/hour metrics."""
    y_true_all = np.concatenate(y_true_list).astype(int)
    y_pred_all = np.concatenate(y_pred_list).astype(int)

    acc = float(accuracy_score(y_true_all, y_pred_all))
    pw_prec = float(precision_score(y_true_all, y_pred_all, zero_division=0))
    pw_rec = float(recall_score(y_true_all, y_pred_all, zero_division=0))
    pw_f1 = float(f1_score(y_true_all, y_pred_all, zero_division=0))

    roc_auc = 0.0
    pr_auc = 0.0
    vus_metrics = {"r_auc_roc": 0.0, "r_auc_pr": 0.0, "vus_roc": 0.0, "vus_pr": 0.0}
    if score_list is not None:
        scores_all = np.concatenate(score_list)
        if len(np.unique(y_true_all)) > 1:
            roc_auc = float(roc_auc_score(y_true_all, scores_all))
            pr_auc = float(average_precision_score(y_true_all, scores_all))
            vus_metrics = compute_range_auc_and_vus(y_true_list, score_list)

    # A zero separator prevents merging events at adjacent file boundaries.
    def separated(parts):
        return np.concatenate([np.append(part, 0) for part in parts])

    pa_metrics = compute_point_adjusted_metrics(separated(y_true_list), separated(y_pred_list))
    matched = 0
    tapr_metrics = compute_tapr(y_true_list, y_pred_list)

    total_events = 0
    detected_events = 0
    delays = []
    false_alarm_events = 0
    total_pred_events = 0
    true_pred_events = 0

    for y_t, y_p in zip(y_true_list, y_pred_list):
        gt_segs = find_segments(y_t)
        pred_segs = find_segments(y_p)

        j = 0
        for start, end in gt_segs:
            while j < len(pred_segs) and pred_segs[j][1] < start:
                j += 1
            if j < len(pred_segs) and pred_segs[j][0] <= end:
                matched += 1
                j += 1
        total_events += len(gt_segs)
        total_pred_events += len(pred_segs)

        for s, e in gt_segs:
            alert_indices = np.where(y_p[s : e + 1] == 1)[0]
            if len(alert_indices) > 0:
                detected_events += 1
                delays.append(int(alert_indices[0]))

        for ps, pe in pred_segs:
            if np.any(y_t[ps : pe + 1] == 1):
                true_pred_events += 1
            else:
                false_alarm_events += 1

    ev_recall = detected_events / total_events if total_events > 0 else 0.0
    ev_precision = true_pred_events / total_pred_events if total_pred_events > 0 else 0.0
    ev_f1 = (
        2.0 * ev_precision * ev_recall / (ev_precision + ev_recall)
        if (ev_precision + ev_recall) > 0
        else 0.0
    )

    normal_seconds = int(np.sum(y_true_all == 0))
    normal_hours = max(normal_seconds / 3600.0, 1e-6)
    fp_seconds = int(np.sum((y_true_all == 0) & (y_pred_all == 1)))

    fpr_events_per_hour = false_alarm_events / normal_hours
    fpr_sec_per_hour = fp_seconds / normal_hours

    mean_delay = float(np.mean(delays)) if delays else float("nan")
    median_delay = float(np.median(delays)) if delays else float("nan")
    min_delay = float(np.min(delays)) if delays else float("nan")
    max_delay = float(np.max(delays)) if delays else float("nan")

    return {
        "accuracy": acc,
        "point_precision": pw_prec,
        "point_recall": pw_rec,
        "point_f1": pw_f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "r_auc_roc": vus_metrics["r_auc_roc"],
        "r_auc_pr": vus_metrics["r_auc_pr"],
        "vus_roc": vus_metrics["vus_roc"],
        "vus_pr": vus_metrics["vus_pr"],
        "pa_f1": pa_metrics["pa_f1"],
        "TaP": tapr_metrics["TaP"],
        "TaR": tapr_metrics["TaR"],
        "TaF1": tapr_metrics["TaF1"],
        "event_f1_1to1": 2 * matched / max(1, total_events + total_pred_events),
        "event_precision": float(ev_precision),
        "event_recall": float(ev_recall),
        "event_f1": float(ev_f1),
        "detected_events": int(detected_events),
        "total_events": int(total_events),
        "mean_delay_sec": mean_delay,
        "median_delay_sec": median_delay,
        "min_delay_sec": min_delay,
        "max_delay_sec": max_delay,
        "false_alarm_events": int(false_alarm_events),
        "fpr_events_per_hour": float(fpr_events_per_hour),
        "fpr_sec_per_hour": float(fpr_sec_per_hour),
    }


def analyze_attack_events(
    test_dfs: list[tuple[str, pd.DataFrame]],
    y_pred_list: list[np.ndarray],
    score_list: list[np.ndarray],
    sensor_error_list: list[np.ndarray] | None = None,
    active_features: list[str] | None = None,
) -> pd.DataFrame:
    """Produces a detailed per-attack report across all 50 attacks in the test set."""
    rows = []
    event_num = 1

    for idx, (fname, df) in enumerate(test_dfs):
        y_t = df["attack"].fillna(0).astype(int).values
        y_p = y_pred_list[idx]
        scores = score_list[idx]
        sensor_errs = sensor_error_list[idx] if sensor_error_list is not None else None

        gt_segs = find_segments(y_t)
        for s, e in gt_segs:
            sub_df = df.iloc[s : e + 1]
            p1 = int(sub_df["attack_P1"].max()) if "attack_P1" in sub_df else 0
            p2 = int(sub_df["attack_P2"].max()) if "attack_P2" in sub_df else 0
            p3 = int(sub_df["attack_P3"].max()) if "attack_P3" in sub_df else 0
            targets = [name for name, flag in [("P1", p1), ("P2", p2), ("P3", p3)] if flag > 0]

            alert_pos = np.where(y_p[s : e + 1] == 1)[0]
            detected = len(alert_pos) > 0
            delay_sec = int(alert_pos[0]) if detected else None
            coverage_pct = round(float(np.mean(y_p[s : e + 1] == 1) * 100.0), 1)
            peak_score = round(float(np.max(scores[s : e + 1])), 4)

            top_sensors_str = ""
            root_cause_hit = False
            if sensor_errs is not None and active_features is not None:
                mean_err_per_sensor = np.mean(sensor_errs[s : e + 1], axis=0)
                top_idx = np.argsort(mean_err_per_sensor)[::-1][:3]
                top_sensors = [active_features[i] for i in top_idx]
                top_sensors_str = ", ".join(top_sensors)
                if targets:
                    root_cause_hit = any(
                        any(sn.startswith(f"{t}_") for t in targets) for sn in top_sensors
                    )

            rows.append(
                {
                    "event_id": f"A{event_num:02d}",
                    "file": fname,
                    "start_time": str(df["time"].iloc[s]),
                    "end_time": str(df["time"].iloc[e]),
                    "duration_sec": int(e - s + 1),
                    "target_process": "+".join(targets) if targets else "General",
                    "detected": bool(detected),
                    "delay_sec": delay_sec,
                    "coverage_pct": coverage_pct,
                    "peak_score": peak_score,
                    "top_3_sensors": top_sensors_str,
                    "root_cause_hit": bool(root_cause_hit),
                }
            )
            event_num += 1

    return pd.DataFrame(rows)


def compute_confidence_interval_95(values: list[float] | np.ndarray) -> tuple[float, float, float]:
    """Returns (mean, ci_low, ci_high) using Student's t-distribution at 95% confidence."""
    from scipy import stats

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if n == 1:
        return mean, mean, mean
    se = float(np.std(arr, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * se
    return mean, mean - half, mean + half


def compute_statistical_comparison(
    runs_df: pd.DataFrame,
    baseline_model: str,
    proposed_model: str,
    metrics: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Computes paired t-test (p-value), mean delta, and 95% CI comparing proposed vs. baseline."""
    from scipy import stats

    if metrics is None:
        metrics = [
            "accuracy",
            "roc_auc",
            "pr_auc",
            "r_auc_roc",
            "r_auc_pr",
            "vus_roc",
            "vus_pr",
            "pa_f1",
            "TaF1",
            "event_f1",
            "event_recall",
            "detected_events",
            "mean_delay_sec",
            "fpr_events_per_hour",
        ]

    base_df = runs_df[runs_df["model"] == baseline_model].sort_values("seed")
    prop_df = runs_df[runs_df["model"] == proposed_model].sort_values("seed")

    results = {}
    for m in metrics:
        if m not in base_df.columns or m not in prop_df.columns:
            continue
        b_vals = base_df[m].values.astype(np.float64)
        p_vals = prop_df[m].values.astype(np.float64)
        b_mean, b_lo, b_hi = compute_confidence_interval_95(b_vals)
        p_mean, p_lo, p_hi = compute_confidence_interval_95(p_vals)
        diff = p_vals - b_vals
        if len(diff) >= 2 and np.std(diff, ddof=1) > 1e-12:
            t_stat, p_val = stats.ttest_rel(p_vals, b_vals)
            t_stat, p_val = float(t_stat), float(p_val)
        else:
            t_stat, p_val = (float("inf") if np.mean(diff) != 0 else 0.0), (0.0 if np.mean(diff) != 0 else 1.0)
        # Non-parametric Wilcoxon signed-rank test (ideal for N >= 6 seeds)
        wilcoxon_p = None
        if len(diff) >= 6 and np.any(np.abs(diff) > 1e-12):
            try:
                _, wp = stats.wilcoxon(diff)
                wilcoxon_p = round(float(wp), 5)
            except Exception:
                wilcoxon_p = None
        results[m] = {
            "baseline_mean": round(b_mean, 4),
            "baseline_ci95_low": round(b_lo, 4),
            "baseline_ci95_high": round(b_hi, 4),
            "proposed_mean": round(p_mean, 4),
            "proposed_ci95_low": round(p_lo, 4),
            "proposed_ci95_high": round(p_hi, 4),
            "delta_mean": round(p_mean - b_mean, 4),
            "t_statistic": round(t_stat, 4) if np.isfinite(t_stat) else 999.0,
            "p_value": round(p_val, 5),
            "wilcoxon_p_value": wilcoxon_p,
            "significant_005": bool(p_val < 0.05),
        }
    return results

