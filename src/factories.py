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
    iTransformerOnly,
    measure_inference_latency_ms,
    predict_residuals_fast,
    smooth_scores,
    train_model,
)


MODEL_ORDER = [
    "Paper DNN (C&S 2025)",
    "Anomaly Transformer (ICLR 2022)",
    "TranAD (VLDB 2022)",
    "TimesNet (ICLR 2023)",
    "PatchTST (ICLR 2023)",
    "iTransformer (ICLR 2024)",
    "BiMamba-iTransKAN (Proposed)",
]


def build_model_factories(n_active, seq_len, config):
    dropout = config["dropout"]
    return [
        ("Paper DNN (C&S 2025)", lambda: PaperDNN(n_features=n_active, dropout=0.3), 512, "static"),
        (
            "Anomaly Transformer (ICLR 2022)",
            lambda: AnomalyTransformerAD(n_features=n_active, seq_len=seq_len, d_model=64, n_heads=4, n_layers=2, dropout=dropout),
            256,
            "pot",
        ),
        (
            "TranAD (VLDB 2022)",
            lambda: TranADModel(n_features=n_active, seq_len=seq_len, d_model=64, n_heads=4, dropout=dropout),
            256,
            "pot",
        ),
        (
            "TimesNet (ICLR 2023)",
            lambda: TimesNetAD(n_features=n_active, seq_len=seq_len, d_model=48, top_k=3, n_layers=2, dropout=dropout),
            256,
            "pot",
        ),
        (
            "PatchTST (ICLR 2023)",
            lambda: PatchTSTAD(n_features=n_active, seq_len=seq_len, patch_len=9, d_model=32, n_heads=4, n_layers=2, dropout=dropout),
            128,
            "pot",
        ),
        (
            "iTransformer (ICLR 2024)",
            lambda: iTransformerOnly(n_features=n_active, seq_len=seq_len, d_model=48, n_heads=4, dropout=dropout),
            256,
            "pot",
        ),
        (
            "BiMamba-iTransKAN (Proposed)",
            lambda: BiMambaITransKAN(
                n_features=n_active,
                seq_len=seq_len,
                d_model=config["d_model"],
                d_temporal=config["d_temporal"],
                d_state=config["d_state"],
                n_heads=config["n_heads"],
                kan_gridsize=config["kan_gridsize"],
                use_revin=True,
                dropout=dropout,
            ),
            256,
            "pot",
        ),
    ]


