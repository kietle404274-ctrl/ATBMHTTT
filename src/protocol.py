"""Chronological forecast evaluation. Prefix padding never enters calibration."""
import numpy as np
import pandas as pd
from .metrics import evaluate_predictions, find_segments
from .scoring import EVTPOTThreshold, StudentizedTopKScorer, smooth_causal
from .sota_models import predict_residuals_fast


def residuals(model, sequences, window, batch):
    out = []
    for x in sequences:
        if len(x) < window:
            raise ValueError("File shorter than the forecast window")
        _, errors = predict_residuals_fast(model, x, window, eval_stride=1,
                                          batch_size=batch, device="cpu")
        out.append(errors[window - 1:])
    return out


def calibrate(validation, mode, cfg, seconds):
    if mode == "static":
        def score(e):
            return smooth_causal((e ** 2).mean(1), cfg["static_smooth_window"]), e
        high = np.quantile(np.concatenate([score(e)[0] for e in validation]),
                           cfg["static_quantile"])
        return score, lambda s: (s > high).astype(int), dict(high=float(high))

    scaler = StudentizedTopKScorer(cfg["topk_sensors"]).fit(validation)

    def score(e):
        raw, z = scaler.score_sequence(e)
        return smooth_causal(raw, cfg["proposed_smooth_window"]), z

    persist = int(np.ceil(cfg["min_persist_sec"] / seconds))
    pot = EVTPOTThreshold(cfg["pot_init_quantile"], cfg["pot_risk_q"],
                          cfg["hysteresis_ratio"], persist)
    pot.fit(np.concatenate([score(e)[0] for e in validation]))
    return score, pot.predict, dict(high=pot.threshold_high_, low=pot.threshold_low_,
                                   median=scaler.med_.tolist(), scale=scaler.scale_.tolist(),
                                   persistence_samples=persist)


def events(name, df, labels, alerts, errors, features, offset):
    for start, end in find_segments(labels):
        hits = np.flatnonzero(alerts[start:end+1])
        first = start + int(hits[0]) if len(hits) else None
        targets = {p for p in ("P1", "P2", "P3", "P4")
                   if "attack_" + p in df and df["attack_" + p].iloc[start:end+1].max() > 0}
        row = dict(file=name, start=start+offset, end=end+offset,
                   detected=first is not None, targets=",".join(sorted(targets)),
                   alert=None if first is None else first+offset)
        for kind, vector in (("offline", errors[start:end+1].mean(0)),
                             ("online", None if first is None else errors[first])):
            if vector is None:
                continue
            top = [features[i] for i in np.argsort(-vector, kind="stable")[:5]]
            row[kind+"_sensors"] = ",".join(top)
            for k in (1, 3, 5):
                row[f"{kind}_top{k}"] = (int(any(x.split("_")[0] in targets for x in top[:k]))
                                          if targets else None)
        yield row


def evaluate(files, test, validation, features, mode, cfg, seconds, offset):
    score, predict, calibration = calibrate(validation, mode, cfg, seconds)
    truth, flags, scores, details = [], [], [], []
    skipped = 0
    for (name, full), errors in zip(files, test, strict=True):
        skipped += sum(s < offset for s, _ in find_segments(full.attack.values))
        df = full.iloc[offset:]
        y = df.attack.to_numpy(dtype=int)
        values, matrix = score(errors)
        if len(y) != len(values) or not np.isfinite(values).all():
            raise ValueError(f"Invalid scores for {name}")
        alerts = predict(values)
        truth.append(y)
        flags.append(alerts)
        scores.append(values)
        details.extend(events(name, df, y, alerts, matrix, features, offset))
    metrics = evaluate_predictions(truth, flags, scores)
    metrics["events_starting_in_warmup"] = skipped
    metrics["warmup_rows"] = offset * len(files)
    for key in ("mean_delay_sec", "median_delay_sec", "min_delay_sec", "max_delay_sec"):
        metrics[key] *= seconds
    metrics["fpr_events_per_hour"] /= seconds
    for kind in ("online", "offline"):
        for k in (1, 3, 5):
            key = f"{kind}_top{k}"
            valid = [row[key] for row in details if row.get(key) is not None]
            metrics[kind+"_labelled"] = len(valid)
            metrics[key] = float(np.mean(valid)) if valid else None
    return metrics, pd.DataFrame(details), calibration
