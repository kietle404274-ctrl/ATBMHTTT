import numpy as np
import pandas as pd
from scipy.stats import genpareto


class StudentizedTopKScorer:
    """Sensor-wise robust residual standardization + Top-K aggregation.
    Eliminates MSE error dilution across 57 sensors so localized subsystem attacks
    (e.g., P3 water treatment attacks A24/A25) stand out clearly while providing
    direct root-cause sensor attribution (XAI).
    """

    def __init__(self, top_k: int = 5, eps: float = 0.12, clip_z: float = 35.0):
        self.top_k = top_k
        self.eps = eps
        self.clip_z = clip_z
        self.med_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, val_residual_list: list[np.ndarray]):
        combined = np.vstack(val_residual_list)
        # Robust 99th-percentile & std scaling per sensor prevents normal switching valves
        # from generating spurious z-score spikes while preserving sensitivity on P3 sensors
        self.med_ = np.median(combined, axis=0).astype(np.float32)
        q99 = np.quantile(combined, 0.99, axis=0).astype(np.float32)
        std = np.std(combined, axis=0).astype(np.float32)
        self.scale_ = np.maximum(np.maximum(std, (q99 - self.med_) / 2.326), self.eps).astype(np.float32)
        return self

    def score_sequence(self, sensor_residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.med_ is None or self.scale_ is None:
            raise RuntimeError("StudentizedTopKScorer must be fitted on validation residuals first.")
        z = np.maximum(0.0, (sensor_residuals - self.med_) / self.scale_)
        z = np.clip(z, 0.0, self.clip_z).astype(np.float32)

        k = min(self.top_k, z.shape[1])
        topk_vals = np.partition(z, -k, axis=1)[:, -k:]
        topk_mean = np.mean(topk_vals, axis=1)
        global_rms = np.sqrt(np.mean(z ** 2, axis=1))
        agg_score = (0.65 * topk_mean + 0.35 * global_rms).astype(np.float32)
        return agg_score, z


class EVTPOTThreshold:
    """Extreme Value Theory — Peaks-Over-Threshold (POT) dynamic threshold
    using Generalized Pareto Distribution (GPD) fitted on validation upper tail,
    paired with Hysteresis filtering to prevent alert chattering and lower FPR/h.
    """

    def __init__(
        self,
        init_quantile: float = 0.98,
        risk_q: float = 0.0025,
        hysteresis_ratio: float = 0.85,
        min_persist_sec: int = 3,
    ):
        self.init_quantile = init_quantile
        self.risk_q = risk_q
        self.hysteresis_ratio = hysteresis_ratio
        self.min_persist_sec = min_persist_sec
        self.threshold_high_: float = 0.0
        self.threshold_low_: float = 0.0
        self.gpd_params_: dict[str, float] = {}

    def fit(self, val_scores: np.ndarray):
        s = np.asarray(val_scores, dtype=np.float64)
        s = s[np.isfinite(s)]
        if len(s) < 50:
            self.threshold_high_ = float(np.quantile(s, 0.995)) if len(s) > 0 else 1.0
            self.threshold_low_ = self.threshold_high_ * self.hysteresis_ratio
            return self

        t_init = float(np.quantile(s, self.init_quantile))
        excesses = s[s > t_init] - t_init
        n_total = len(s)
        n_exceed = len(excesses)

        if n_exceed < 15 or np.std(excesses) < 1e-8:
            z_q = float(np.quantile(s, 1.0 - self.risk_q))
            self.gpd_params_ = {"t_init": t_init, "xi": 0.0, "beta": 0.0, "fallback": 1.0}
        else:
            try:
                xi, _, beta = genpareto.fit(excesses, floc=0.0)
                # Guard against unstable heavy-tail extrapolation on industrial spikes
                xi = float(np.clip(xi, -0.25, 0.25))
                beta = float(max(beta, 1e-6))
                ratio = (self.risk_q * n_total) / max(n_exceed, 1)
                ratio = max(min(ratio, 0.9999), 1e-6)
                if abs(xi) < 1e-5:
                    z_q = t_init - beta * np.log(ratio)
                else:
                    z_q = t_init + (beta / xi) * (ratio ** (-xi) - 1.0)
                # Sanity clamp relative to empirical validation max
                emp_max = float(np.quantile(s, 0.9995))
                z_q = float(np.clip(z_q, float(np.quantile(s, 0.992)), emp_max * 1.15))
                self.gpd_params_ = {"t_init": t_init, "xi": xi, "beta": beta, "fallback": 0.0}
            except Exception:
                z_q = float(np.quantile(s, 1.0 - self.risk_q))
                self.gpd_params_ = {"t_init": t_init, "xi": 0.0, "beta": 0.0, "fallback": 1.0}

        self.threshold_high_ = float(z_q)
        self.threshold_low_ = float(z_q * self.hysteresis_ratio)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float32)
        n = len(s)
        preds = np.zeros(n, dtype=int)
        in_alert = False
        consec = 0

        for i in range(n):
            val = float(s[i])
            if not in_alert:
                if val > self.threshold_high_:
                    consec += 1
                    if consec >= self.min_persist_sec:
                        in_alert = True
                        preds[i] = 1  # First confirmed alert, never backdate it
                else:
                    consec = 0
            else:
                if val >= self.threshold_low_:
                    preds[i] = 1
                else:
                    in_alert = False
                    consec = 0
        return preds


def smooth_causal(scores: np.ndarray, window: int = 8) -> np.ndarray:
    if window <= 1:
        return scores.copy()
    return pd.Series(scores).rolling(window=window, min_periods=1).mean().values.astype(np.float32)
