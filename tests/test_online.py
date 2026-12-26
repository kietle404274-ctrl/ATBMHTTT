import numpy as np
import pandas as pd
import pytest
import torch
from src.dataset import load_psm_split
from src.metrics import evaluate_predictions
from src.protocol import residuals, events, evaluate
from src.scoring import EVTPOTThreshold
from src.sota_benchmarks import TimesNetAD
from src.sota_models import predict_residuals_fast


class Zero(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x[:, 0])


@pytest.mark.parametrize("stride", [1, 6])
def test_future_cannot_change_history(stride):
    x = np.arange(123, dtype="float32")[:, None]
    def forecast(a):
        return predict_residuals_fast(Zero(), a, 90, stride, device="cpu")
    full = forecast(x)
    for cut in range(88, 123):
        for part, whole in zip(forecast(x[:cut]), full):
            np.testing.assert_array_equal(part, whole[:cut])


def test_warmup_excluded():
    x = np.ones((100, 3), dtype="float32")
    errors, = residuals(Zero(), [x], 90, 32)
    assert errors.shape == (11, 3) and errors.min() == 1
    with pytest.raises(ValueError):
        residuals(Zero(), [x[:89]], 90, 32)


@pytest.mark.parametrize("length", [9, 10, 11])
def test_confirmation_time(length):
    pot = EVTPOTThreshold(min_persist_sec=10)
    pot.threshold_high_, pot.threshold_low_ = 1, .8
    np.testing.assert_array_equal(pot.predict(np.full(length, 2)), np.arange(length) >= 9)


def test_alert_reset():
    pot = EVTPOTThreshold(min_persist_sec=2)
    pot.threshold_high_, pot.threshold_low_ = 1, .8
    assert pot.predict([2, 0, 2, 2, .9, .7, 2]).tolist() == [0, 0, 0, 1, 1, 0, 0]


def test_timesnet_independent_windows():
    torch.manual_seed(42)
    net = TimesNetAD(n_features=4, seq_len=45, d_model=8, top_k=2, n_layers=1).eval()
    x = torch.randn(5, 45, 4)
    torch.testing.assert_close(net(x[:1]), net(x)[:1], atol=1e-5, rtol=1e-5)


def test_psm_train_only(tmp_path):
    base = pd.DataFrame({"timestamp_(min)": range(10), "feature_0": range(10)})
    base.to_csv(tmp_path/"test.csv", index=False)
    base.rename(columns={"feature_0":"label"}).to_csv(tmp_path/"test_label.csv", index=False)
    first = []
    for tail in (-999, 999):
        data = base.copy()
        data.loc[0, "feature_0"] = np.nan
        data.loc[8:, "feature_0"] = tail
        data.to_csv(tmp_path/"train.csv", index=False)
        first.append(load_psm_split(tmp_path)[0][0][1].feature_0.iloc[0])
    assert first == [4, 4]


def test_pa_boundary():
    metrics = evaluate_predictions([np.array([0, 1]), np.array([1, 0])],
                                   [np.array([0, 1]), np.array([0, 0])])
    assert metrics["pa_f1"] == pytest.approx(2/3)


@pytest.mark.parametrize("a,b", [([1,0,1], [1,1,1]), ([1,1,1], [1,0,1])])
def test_event_matching(a,b):
    metrics = evaluate_predictions([np.array(a)], [np.array(b)])
    assert metrics["event_f1"] == 1
    assert metrics["event_f1_1to1"] == pytest.approx(2/3)


def test_explanation_at_alert():
    row, = events("x", pd.DataFrame({"attack_P1":[1,1]}), [1,1], np.array([1,0]),
                  np.array([[0,1],[3,0]]), ["P1_a","P2_b"], 89)
    assert row["online_top1"] == 0 and row["offline_top1"] == 1 and row["alert"] == 89


@pytest.mark.parametrize("mode", ["static", "pot"])
def test_threshold_label_independence(mode):
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text("utf8"))["scoring"]
    x = np.random.default_rng(1).random((1000, 3)).astype("float32")
    def run(y):
        return evaluate([("file", pd.DataFrame({"attack": y}))], [x], [x],
                        ["a","b","c"], mode, cfg, 1, 0)[2]
    assert run(np.arange(1000)%2) == run(np.arange(1000)%3 == 0)
