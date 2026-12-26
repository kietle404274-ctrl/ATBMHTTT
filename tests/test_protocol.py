"""Small integration tests for the same runners used in the CPU benchmark."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
import pytest
from run_protocol import IDS, run_one, aggregate
from src.dataset import SlidingWindowDataset


@pytest.mark.parametrize("model", IDS)
def test_train_reload_and_evaluate(tmp_path, model):
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text("utf8"))
    cfg["model"]["epochs"] = 1
    cfg["model"]["batch_size"] = 8
    cfg["val_stride"] = 2
    rng = np.random.default_rng(7)
    samples = [rng.normal(size=(120, 6)).astype("float32") for _ in range(3)]
    labels = pd.DataFrame({"attack": np.arange(120) >= 110})
    data = (SlidingWindowDataset(samples[:1],90,5), samples[1:2], samples[2:],
            [("demo",labels)], {"features":[f"P1_{j}" for j in range(6)]})
    out = tmp_path / "hai2103" / model / "42"
    out.mkdir(parents=True)
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        run_one(out, data, "hai2103", cfg, model, 42)
        aggregate(tmp_path)
        results = pd.read_csv(tmp_path/"runs.csv")
        assert results.total_events.eq(1).all()
        assert results.warmup_rows.eq(89).all()
        assert results.benchmark.sum() == int(model != "mamba")
        assert len(json.loads((out/"history.json").read_text())["val_loss"]) == 1
        if model == "dnn":
            before = (out/"validation.pt").read_bytes()
            labels["attack"] = 1 - labels.attack
            run_one(out, data, "hai2103", cfg, model, 42)
            assert before == (out/"validation.pt").read_bytes()
            assert results["mode"].tolist() == ["static", "pot"]
    finally:
        torch.set_num_threads(old_threads)
