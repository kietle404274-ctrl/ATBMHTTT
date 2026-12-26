import numpy as np
import pandas as pd
import torch

from src.dataset import TimeSeriesPreprocessor, SlidingWindowDataset
from src.sota_models import (
    StabilizedRevIN,
    FourierKANLinear,
    BiMambaEncoder,
    BiMambaOnly,
    iTransformerOnly,
    BiMambaITransKAN,
    PaperDNN,
    predict_residuals_fast,
)
from src.scoring import StudentizedTopKScorer, EVTPOTThreshold
from src.metrics import evaluate_predictions, compute_statistical_comparison


# ==================== UNIT TESTS ====================

def test_fourier_kan_linear_shape_and_grad():
    layer = FourierKANLinear(in_features=16, out_features=8, gridsize=4)
    x = torch.randn(4, 10, 16, requires_grad=True)
    y = layer(x)
    assert y.shape == (4, 10, 8)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_bimamba_itranskan_forward_and_attention_map():
    model = BiMambaITransKAN(n_features=12, seq_len=45, d_model=24, d_state=8, n_heads=4, kan_gridsize=3)
    model.eval()
    x = torch.randn(3, 45, 12)
    y, attn = model(x, return_attention=True)
    assert y.shape == (3, 12)
    assert attn.shape == (3, 12, 12)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(3, 12), atol=1e-4)


def test_ablation_models_forward_shapes():
    x = torch.randn(2, 45, 15)
    for cls in [PaperDNN, BiMambaOnly, iTransformerOnly]:
        m = cls(n_features=15)
        y = m(x)
        assert y.shape == (2, 15)


def test_studentized_topk_and_evt_pot_threshold():
    rng = np.random.default_rng(42)
    val_res = [np.abs(rng.normal(0.0, 0.2, size=(1000, 10))).astype(np.float32)]
    scorer = StudentizedTopKScorer(top_k=2).fit(val_res)
    val_scores, _ = scorer.score_sequence(val_res[0])

    pot = EVTPOTThreshold(init_quantile=0.95, risk_q=0.005, min_persist_sec=3).fit(val_scores)
    assert pot.threshold_high_ > 0.0
    assert pot.threshold_low_ < pot.threshold_high_

    # Inject localized single-sensor attack (only sensor 7 spikes)
    test_res = np.abs(rng.normal(0.0, 0.2, size=(300, 10))).astype(np.float32)
    test_res[120:150, 7] += 8.0
    t_scores, z_mat = scorer.score_sequence(test_res)
    preds = pot.predict(t_scores)
    assert preds[120:150].sum() >= 20
    assert int(np.argmax(z_mat[120:150].mean(axis=0))) == 7


# ==================== INTEGRATION TEST ====================

def test_end_to_end_pipeline_and_stat_comparison():
    rng = np.random.default_rng(7)
    n_feat = 10
    train_seq = rng.normal(0, 1, size=(200, n_feat)).astype(np.float32)
    test_seq = rng.normal(0, 1, size=(200, n_feat)).astype(np.float32)
    test_seq[120:145, 3] += 6.0
    y_true = np.zeros(200, dtype=int)
    y_true[120:145] = 1

    model = BiMambaITransKAN(n_features=n_feat, seq_len=45, d_model=16, d_state=6, n_heads=2)
    _, val_res = predict_residuals_fast(model, train_seq, window_size=90, eval_stride=2)
    _, test_res = predict_residuals_fast(model, test_seq, window_size=90, eval_stride=2)

    scorer = StudentizedTopKScorer(top_k=2).fit([val_res])
    v_sc, _ = scorer.score_sequence(val_res)
    t_sc, _ = scorer.score_sequence(test_res)
    pot = EVTPOTThreshold(min_persist_sec=2).fit(v_sc)
    preds = pot.predict(t_sc)

    metrics = evaluate_predictions([y_true], [preds], [t_sc])
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert "event_f1" in metrics and "fpr_events_per_hour" in metrics

    dummy_runs = pd.DataFrame([
        {"model": "Paper DNN", "seed": 1, "event_f1": 0.60, "TaF1": 0.55, "accuracy": 0.98, "pa_f1": 0.80, "event_recall": 0.84, "detected_events": 42, "mean_delay_sec": 30.0, "fpr_events_per_hour": 0.40},
        {"model": "Paper DNN", "seed": 2, "event_f1": 0.62, "TaF1": 0.56, "accuracy": 0.98, "pa_f1": 0.81, "event_recall": 0.84, "detected_events": 42, "mean_delay_sec": 31.0, "fpr_events_per_hour": 0.38},
        {"model": "Proposed",  "seed": 1, "event_f1": 0.78, "TaF1": 0.72, "accuracy": 0.99, "pa_f1": 0.90, "event_recall": 0.94, "detected_events": 47, "mean_delay_sec": 18.0, "fpr_events_per_hour": 0.20},
        {"model": "Proposed",  "seed": 2, "event_f1": 0.80, "TaF1": 0.74, "accuracy": 0.99, "pa_f1": 0.91, "event_recall": 0.94, "detected_events": 47, "mean_delay_sec": 19.0, "fpr_events_per_hour": 0.19},
    ])
    stat = compute_statistical_comparison(dummy_runs, "Paper DNN", "Proposed")
    assert stat["event_f1"]["delta_mean"] > 0.15


# ==================== NEGATIVE TESTS ====================

def test_negative_no_leakage_and_constant_feature_drop():
    # Train has constant column 2; Test has non-zero spike on column 2 -> must stay dropped (no leakage)
    train_arr = np.ones((100, 4), dtype=np.float32)
    train_arr[:, 0] = np.linspace(0, 1, 100)
    train_arr[:, 1] = np.linspace(1, 2, 100)
    train_arr[:, 3] = np.sin(np.linspace(0, 5, 100))

    test_arr = train_arr.copy()
    test_arr[:, 2] = 999.0  # Adversarial shift on constant col
    test_arr[10, 0] = np.nan
    test_arr[11, 1] = np.inf

    pre = TimeSeriesPreprocessor("standard").fit([train_arr], ["f0", "f1", "f2_const", "f3"])
    assert "f2_const" in pre.dropped_features
    out_test = pre.transform(test_arr)
    assert out_test.shape == (100, 3)
    assert np.isfinite(out_test).all()


def test_negative_short_sequence_graceful_handling():
    model = BiMambaITransKAN(n_features=6, seq_len=45, d_model=16, d_state=4, n_heads=2)
    short_seq = np.zeros((20, 6), dtype=np.float32)  # Shorter than window_size=90
    ds = SlidingWindowDataset([short_seq], window_size=90, stride=1)
    assert len(ds) == 0
    mse, res = predict_residuals_fast(model, short_seq, window_size=90)
    assert mse.shape == (20,) and np.all(mse == 0.0)
    assert res.shape == (20, 6)


def test_modern_sota_benchmark_models_forward_and_backward():
    from src.sota_benchmarks import AnomalyTransformerAD, TranADModel, TimesNetAD, PatchTSTAD

    x = torch.randn(4, 45, 12)
    y = torch.randn(4, 12)
    models = [
        AnomalyTransformerAD(n_features=12, seq_len=45, d_model=32, n_heads=4, n_layers=1),
        TranADModel(n_features=12, seq_len=45, d_model=32, n_heads=4),
        TimesNetAD(n_features=12, seq_len=45, d_model=24, top_k=2, n_layers=1),
        PatchTSTAD(n_features=12, seq_len=45, patch_len=5, d_model=16, n_heads=4, n_layers=1),
    ]
    for m in models:
        m.train()
        out = m(x)
        assert out.shape == (4, 12), f"{m.__class__.__name__} wrong shape {out.shape}"
        assert torch.isfinite(out).all(), f"{m.__class__.__name__} non-finite output"
        loss = torch.nn.functional.mse_loss(out, y)
        loss.backward()


def test_multi_dataset_loaders_synthetic(tmp_path):
    import pandas as pd
    from src.dataset import load_hai_local_split, load_psm_split

    # Synthetic HAI local folder
    hai_dir = tmp_path / "hai_mock"
    hai_dir.mkdir()
    tr = pd.DataFrame({"time": range(50), "s1": np.random.randn(50), "s2": np.random.randn(50), "attack": [0] * 50})
    te = pd.DataFrame({"time": range(50), "s1": np.random.randn(50), "s2": np.random.randn(50), "attack": [0] * 40 + [1] * 10})
    tr.to_csv(hai_dir / "train1.csv", index=False)
    te.to_csv(hai_dir / "test1.csv", index=False)
    tr_dfs, te_dfs, fcols, man = load_hai_local_split(hai_dir, version="hai-20.07")
    assert fcols == ["s1", "s2"]
    assert man["files"][1]["attack_events"] == 1

    # Synthetic PSM folder with NaN in train
    psm_dir = tmp_path / "psm_mock"
    psm_dir.mkdir()
    p_tr = pd.DataFrame({"timestamp_(min)": range(40), "feature_0": [np.nan] + list(np.ones(39)), "feature_1": np.linspace(0, 1, 40)})
    p_te = pd.DataFrame({"timestamp_(min)": range(30), "feature_0": np.ones(30), "feature_1": np.linspace(0, 1, 30)})
    p_lb = pd.DataFrame({"timestamp_(min)": range(30), "label": [0] * 20 + [1] * 10})
    p_tr.to_csv(psm_dir / "train.csv", index=False)
    p_te.to_csv(psm_dir / "test.csv", index=False)
    p_lb.to_csv(psm_dir / "test_label.csv", index=False)
    tr_p, te_p, f_p, man_p = load_psm_split(psm_dir)
    assert f_p == ["feature_0", "feature_1"]
    assert not tr_p[0][1][f_p].isna().any().any()
    assert man_p["files"][1]["attack_events"] == 1


def test_range_auc_and_vus_metrics():
    from src.metrics import compute_range_auc_and_vus

    y = np.zeros(400, dtype=int)
    y[100:130] = 1
    y[260:290] = 1

    # Strong score peaking inside ground truth
    good_score = np.random.default_rng(0).normal(0.0, 0.2, size=400)
    good_score[100:130] += 5.0
    good_score[260:290] += 5.0

    # Pure noise score
    noise_score = np.random.default_rng(1).normal(0.0, 1.0, size=400)

    res_good = compute_range_auc_and_vus([y], [good_score])
    res_noise = compute_range_auc_and_vus([y], [noise_score])

    assert res_good["r_auc_roc"] > 0.95 and res_good["vus_roc"] > 0.95
    assert res_good["r_auc_pr"] > 0.85 and res_good["vus_pr"] > 0.85
    assert res_good["vus_roc"] > res_noise["vus_roc"] + 0.25
    assert res_good["vus_pr"] > res_noise["vus_pr"] + 0.45


def test_bimamba_itranskan_loco_ablation_flags():
    x = torch.randn(3, 45, 12)
    y_target = torch.randn(3, 12)
    configs = [
        {"use_temporal_branch": False},
        {"use_spatial_branch": False},
        {"use_kan": False},
        {"use_revin": False},
        {"use_self_mask": False},
        {"use_gated_fusion": False},
    ]
    for kw in configs:
        m = BiMambaITransKAN(n_features=12, seq_len=45, d_model=16, d_temporal=24, d_state=4, n_heads=2, **kw)
        m.train()
        out = m(x)
        assert out.shape == (3, 12)
        assert torch.isfinite(out).all()
        torch.nn.functional.mse_loss(out, y_target).backward()


