import time
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class PaperDNN(nn.Module):
    """6-hidden-layer Sequential DNN faithfully reproducing Listing 1 of Kuchar & Fujdiak (2025):
    norm_layer (handled via leakage-free StandardScaler on train split)
    -> Dense(100, ReLU) -> Dense(70, Tanh) -> Dense(100, ReLU)
    -> Dense(80, Tanh) -> Dense(60, Tanh) -> Dropout(0.3)
    -> Dense(10, Tanh) -> Dropout(0.3) -> Output.
    """

    def __init__(self, n_features: int, dropout: float = 0.3):
        super().__init__()
        self.n_features = n_features
        self.net = nn.Sequential(
            nn.Linear(n_features, 100),
            nn.ReLU(),
            nn.Linear(100, 70),
            nn.Tanh(),
            nn.Linear(70, 100),
            nn.ReLU(),
            nn.Linear(100, 80),
            nn.Tanh(),
            nn.Linear(80, 60),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(60, 10),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(10, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x[:, -1, :]
        return self.net(x)


def train_sequence_model(
    model: nn.Module,
    train_dataset,
    val_dataset,
    epochs: int = 6,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str | None = None,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_obj = torch.device(device)
    model = model.to(device_obj)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=False, generator=g
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": [], "epoch_time_sec": []}
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_samples = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device_obj)
            y_batch = y_batch.to(device_obj)

            optimizer.zero_grad()
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            bs = x_batch.size(0)
            running_loss += loss.item() * bs
            n_samples += bs

        scheduler.step()
        train_loss = running_loss / max(1, n_samples)

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val = x_val.to(device_obj)
                y_val = y_val.to(device_obj)
                pred_val = model(x_val)
                v_loss = criterion(pred_val, y_val)
                bs = x_val.size(0)
                val_loss_sum += v_loss.item() * bs
                val_samples += bs

        val_loss = val_loss_sum / max(1, val_samples)
        elapsed = time.time() - t0

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["epoch_time_sec"].append(round(elapsed, 2))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_sequence_errors(
    model: nn.Module,
    sequence: np.ndarray,
    window_size: int = 90,
    batch_size: int = 2048,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes point-wise MSE anomaly scores and per-sensor absolute errors for a continuous sequence."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_obj = torch.device(device)
    model = model.to(device_obj)
    model.eval()

    n_rows, n_features = sequence.shape
    point_scores = np.zeros(n_rows, dtype=np.float32)
    sensor_errors = np.zeros((n_rows, n_features), dtype=np.float32)

    if n_rows < window_size:
        return point_scores, sensor_errors

    windows = sliding_window_view(sequence, window_shape=window_size, axis=0)
    windows = np.moveaxis(windows, -1, 1)

    n_windows = len(windows)
    for start_idx in range(0, n_windows, batch_size):
        end_idx = min(start_idx + batch_size, n_windows)
        batch_w = np.ascontiguousarray(windows[start_idx:end_idx])
        x_tensor = torch.from_numpy(batch_w[:, :-1:2, :]).to(device_obj)
        y_true = batch_w[:, -1, :]

        y_pred = model(x_tensor).cpu().numpy()
        diff = np.abs(y_true - y_pred)
        mse = np.mean(diff ** 2, axis=1)

        target_indices = slice(start_idx + window_size - 1, end_idx + window_size - 1)
        point_scores[target_indices] = mse
        sensor_errors[target_indices] = diff

    first_valid = point_scores[window_size - 1]
    point_scores[: window_size - 1] = first_valid
    sensor_errors[: window_size - 1] = sensor_errors[window_size - 1]

    return point_scores, sensor_errors


def smooth_scores(scores: np.ndarray, window: int = 30) -> np.ndarray:
    if window <= 1:
        return scores.copy()
    s = pd.Series(scores)
    return s.rolling(window=window, min_periods=1).mean().values.astype(np.float32)
