import numpy as np
import pytest
from src.dataset import TimeSeriesPreprocessor, SlidingWindowDataset
from src.metrics import find_segments, evaluate_predictions, compute_tapr


def test_leakage_free_preprocessor():
    # Feature 0 has normal variance, Feature 1 is constant in train but varies in test
    train_seq = [np.column_stack([np.linspace(0, 10, 100), np.ones(100)])]
    test_seq = np.column_stack([np.linspace(0, 10, 50), np.linspace(1, 100, 50)])

    prep = TimeSeriesPreprocessor(scaler_type="standard")
    prep.fit(train_seq, ["f0", "f1_const"])

    assert prep.active_features == ["f0"]
    assert prep.dropped_features == ["f1_const"]

    transformed = prep.transform(test_seq)
    assert transformed.shape == (50, 1)


def test_sliding_window_no_cross_file_boundary():
    seq1 = np.arange(20, dtype=np.float32).reshape(10, 2)
    seq2 = (np.arange(20, dtype=np.float32) + 1000).reshape(10, 2)

    ds = SlidingWindowDataset([seq1, seq2], window_size=5, stride=2)
    for i in range(len(ds)):
        x, y = ds[i]
        all_vals = np.vstack([x.numpy(), y.numpy()])
        # A window must belong wholly to seq1 (< 100) or wholly to seq2 (>= 1000)
        assert np.all(all_vals < 100) or np.all(all_vals >= 1000)


def test_event_delay_and_fpr_metrics():
    # 3600 seconds (1 hour) of data
    y_true = np.zeros(3610, dtype=int)
    # 1 attack of length 10 seconds at [100, 109] -> leaving 3600 normal seconds (1.0 normal hour)
    y_true[100:110] = 1

    y_pred = np.zeros(3610, dtype=int)
    # Alert starts at 104 -> delay = 4 seconds
    y_pred[104:108] = 1
    # 2 separate false alarm events in normal region: [500, 502] (3 sec) and [1000, 1001] (2 sec)
    y_pred[500:503] = 1
    y_pred[1000:1002] = 1

    res = evaluate_predictions([y_true], [y_pred])

    assert res["total_events"] == 1
    assert res["detected_events"] == 1
    assert res["event_recall"] == pytest.approx(1.0)
    assert res["event_precision"] == pytest.approx(1.0 / 3.0)
    assert res["mean_delay_sec"] == pytest.approx(4.0)
    assert res["false_alarm_events"] == 2
    assert res["fpr_events_per_hour"] == pytest.approx(2.0, rel=1e-3)
    assert res["fpr_sec_per_hour"] == pytest.approx(5.0, rel=1e-3)

