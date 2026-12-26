import math
import time
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class StabilizedRevIN(nn.Module):
    """Reversible Instance Normalization stabilized for ICS telemetry."""

    def __init__(self, num_features: int, min_std: float = 0.25, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.min_std = min_std
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def normalize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        std = torch.clamp(std, min=self.min_std)
        x_norm = (x - mean) / std
        if self.affine:
            x_norm = x_norm * self.affine_weight + self.affine_bias
        return x_norm, mean.squeeze(1), std.squeeze(1)

    def denormalize(self, y: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        if self.affine:
            w = self.affine_weight.squeeze(1)
            b = self.affine_bias.squeeze(1)
            y = (y - b) / (w + 1e-6)
        return y * std + mean


class FourierKANLinear(nn.Module):
    """Kolmogorov-Arnold Network (KAN) layer with learnable Fourier basis functions
    on edges (2024-2025), replacing fixed MLP linear + ReLU/Tanh activations.
    """

    def __init__(self, in_features: int, out_features: int, gridsize: int = 3, add_bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gridsize = gridsize

        self.base_linear = nn.Linear(in_features, out_features, bias=add_bias)
        scale = 1.0 / (math.sqrt(in_features) * math.sqrt(gridsize))
        self.fourier_cos = nn.Parameter(torch.randn(out_features, in_features, gridsize) * scale * 0.2)
        self.fourier_sin = nn.Parameter(torch.randn(out_features, in_features, gridsize) * scale * 0.2)
        self.register_buffer("freqs", torch.arange(1, gridsize + 1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_features)
        base_out = self.base_linear(F.silu(x_flat))

        x_scaled = torch.tanh(x_flat).unsqueeze(-1) * self.freqs * math.pi
        cos_feat = torch.cos(x_scaled)
        sin_feat = torch.sin(x_scaled)

        kan_out = (
            torch.einsum("mig,oig->mo", cos_feat, self.fourier_cos)
            + torch.einsum("mig,oig->mo", sin_feat, self.fourier_sin)
        )
        out = base_out + kan_out
        return out.reshape(*orig_shape, self.out_features)


class SelectiveSSMBlock(nn.Module):
    """Pure-PyTorch Selective State Space Model (Mamba) block with O(L) complexity
    and input-dependent discretization parameters (delta, B, C).
    """

    def __init__(self, d_model: int, d_state: int = 8, d_conv: int = 3, expand: int = 2, dropout: float = 0.08):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
        )
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + self.d_inner)
        A_init = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model)
        self.dropout = nn.Dropout(dropout)

    def _selective_scan(self, u: torch.Tensor) -> torch.Tensor:
        B, L, D = u.shape
        x_dbl = self.x_proj(u)
        dt_raw, B_sel, C_sel = torch.split(x_dbl, [D, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt_raw)
        A = -torch.exp(self.A_log)

        A_bar = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        B_u = (dt * u).unsqueeze(-1) * B_sel.unsqueeze(2)

        h = torch.zeros(B, D, self.d_state, device=u.device, dtype=u.dtype)
        ys = []
        for t in range(L):
            h = A_bar[:, t] * h + B_u[:, t]
            y_t = torch.sum(h * C_sel[:, t].unsqueeze(1), dim=-1)
            ys.append(y_t)
        y = torch.stack(ys, dim=1)
        return y + u * self.D.unsqueeze(0).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_n = self.norm(x)
        xz = self.in_proj(x_n)
        x_branch, z_branch = xz.chunk(2, dim=-1)

        x_conv = self.conv1d(x_branch.transpose(1, 2))[:, :, : x.size(1)].transpose(1, 2)
        x_conv = F.silu(x_conv)

        y = self._selective_scan(x_conv)
        y = y * F.silu(z_branch)
        out = self.dropout(self.out_proj(y))
        return residual + out


class BiMambaEncoder(nn.Module):
    """Bidirectional Selective SSM (Bi-Mamba) encoder with high-capacity temporal
    patch representation (no channel bottleneck)."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 96,
        d_state: int = 12,
        patch_len: int = 5,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.patch_proj = nn.Linear(n_features * patch_len, d_model)
        self.fwd_ssm = SelectiveSSMBlock(d_model, d_state=d_state, dropout=dropout)
        self.bwd_ssm = SelectiveSSMBlock(d_model, d_state=d_state, dropout=dropout)
        self.merge = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, N = x.shape
        n_patches = L // self.patch_len
        x_trim = x[:, L - n_patches * self.patch_len :, :]
        x_patch = x_trim.reshape(B, n_patches, self.patch_len * N)
        h = self.patch_proj(x_patch)  # (B, 9, d_model)

        h_fwd = self.fwd_ssm(h)
        h_bwd = torch.flip(self.bwd_ssm(torch.flip(h, dims=[1])), dims=[1])

        h_bi = self.merge(torch.cat([h_fwd, h_bwd], dim=-1))
        return 0.75 * h_bi[:, -1, :] + 0.25 * h_bi.mean(dim=1)


class iTransformerBlock(nn.Module):
    """Inverted Transformer block (ICLR 2024 Spotlight): each sensor variable is a token;
    computes Cross-Sensor Self-Attention + optional Fourier-KAN FFN.
    """

    def __init__(
        self,
        d_model: int = 48,
        n_heads: int = 4,
        use_kan_ffn: bool = True,
        kan_gridsize: int = 3,
        mask_self: bool = False,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.mask_self = mask_self
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        if use_kan_ffn:
            self.ffn = nn.Sequential(
                FourierKANLinear(d_model, d_model, gridsize=kan_gridsize),
                nn.Dropout(dropout),
            )
        else:
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout),
            )

    def forward(self, x: torch.Tensor, need_weights: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_n = self.norm1(x)
        attn_mask = None
        if self.mask_self and x.size(1) > 1:
            attn_mask = torch.eye(x.size(1), device=x.device, dtype=torch.bool)
        attn_out, attn_weights = self.attn(
            x_n, x_n, x_n, attn_mask=attn_mask, need_weights=need_weights, average_attn_weights=True
        )
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class PaperDNN(nn.Module):
    """Original baseline from Kuchar & Fujdiak (2025), Listing 1."""

    def __init__(self, n_features: int, dropout: float = 0.3):
        super().__init__()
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


class BiMambaOnly(nn.Module):
    """Ablation 1: Temporal-only Bidirectional Selective SSM (Bi-Mamba)."""

    def __init__(self, n_features: int, seq_len: int = 45, d_model: int = 96, d_state: int = 12, dropout: float = 0.08):
        super().__init__()
        self.encoder = BiMambaEncoder(n_features, d_model=d_model, d_state=d_state, patch_len=5, dropout=dropout)
        self.head = nn.Linear(d_model, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


class iTransformerOnly(nn.Module):
    """Ablation 2: Spatial Cross-Sensor Inverted Transformer (standard MLP FFN)."""

    def __init__(self, n_features: int, seq_len: int = 45, d_model: int = 48, n_heads: int = 4, dropout: float = 0.08):
        super().__init__()
        self.sensor_embed = nn.Linear(seq_len, d_model)
        self.sensor_pos = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)
        self.block1 = iTransformerBlock(d_model=d_model, n_heads=n_heads, use_kan_ffn=False, mask_self=False, dropout=dropout)
        self.block2 = iTransformerBlock(d_model=d_model, n_heads=n_heads, use_kan_ffn=False, mask_self=False, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.sensor_embed(x.transpose(1, 2)) + self.sensor_pos
        tok, _ = self.block1(tok, need_weights=False)
        tok, _ = self.block2(tok, need_weights=False)
        return self.head(self.norm(tok)).squeeze(-1)


class BiMambaITransKAN(nn.Module):
    """Proposed SOTA Hybrid Architecture (2024-2026) — Bottleneck-Free Design:
    1) High-capacity Bi-Mamba Selective SSM (d_temporal=96) capturing O(L) temporal dynamics
       stabilized by RevIN;
    2) Inverted Transformer (ICLR 2024) + Fourier-KAN FFN (2024-2025) learning exact
       57x57 cross-sensor physical laws across P1-P4;
    3) Gated Spatio-Temporal Fusion combining both predictions cleanly without bottleneck compression.
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int = 45,
        d_model: int = 48,
        d_temporal: int = 96,
        d_state: int = 12,
        n_heads: int = 4,
        kan_gridsize: int = 3,
        use_revin: bool = True,
        use_temporal_branch: bool = True,
        use_spatial_branch: bool = True,
        use_kan: bool = True,
        use_self_mask: bool = True,
        use_gated_fusion: bool = True,
        dropout: float = 0.08,
    ):
        super().__init__()
        if not use_temporal_branch and not use_spatial_branch:
            raise ValueError("At least one branch (temporal or spatial) must be enabled.")

        self.n_features = n_features
        self.seq_len = seq_len
        self.d_model = d_model
        self.use_revin = use_revin
        self.use_temporal_branch = use_temporal_branch
        self.use_spatial_branch = use_spatial_branch
        self.use_kan = use_kan
        self.use_self_mask = use_self_mask
        self.use_gated_fusion = use_gated_fusion

        self.revin = StabilizedRevIN(n_features, min_std=0.25, affine=True) if use_revin else None

        # Branch A: High-capacity Temporal Bi-Mamba Selective SSM -> direct temporal forecast
        if use_temporal_branch:
            self.temporal_mamba = BiMambaEncoder(
                n_features=n_features, d_model=d_temporal, d_state=d_state, patch_len=5, dropout=dropout
            )
            self.temporal_head = (
                FourierKANLinear(d_temporal, n_features, gridsize=kan_gridsize)
                if use_kan
                else nn.Linear(d_temporal, n_features)
            )
        else:
            self.temporal_mamba = None
            self.temporal_head = None

        # Branch B: Spatial Cross-Sensor iTransformer + Fourier-KAN FFN (or standard MLP FFN when use_kan=False)
        if use_spatial_branch:
            self.sensor_embed = nn.Linear(seq_len, d_model)
            self.sensor_pos = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)
            self.itrans_block1 = iTransformerBlock(
                d_model=d_model, n_heads=n_heads, use_kan_ffn=use_kan, kan_gridsize=kan_gridsize, mask_self=False, dropout=dropout
            )
            self.itrans_block2 = iTransformerBlock(
                d_model=d_model, n_heads=n_heads, use_kan_ffn=use_kan, kan_gridsize=kan_gridsize, mask_self=use_self_mask, dropout=dropout
            )
            self.spatial_norm = nn.LayerNorm(d_model)
            self.spatial_head = (
                FourierKANLinear(d_model, 1, gridsize=kan_gridsize)
                if use_kan
                else nn.Linear(d_model, 1)
            )
        else:
            self.sensor_embed = None
            self.sensor_pos = None
            self.itrans_block1 = None
            self.itrans_block2 = None
            self.spatial_norm = None
            self.spatial_head = None

        # Per-sensor learnable Gated Spatio-Temporal Fusion (adapts per sensor from context)
        if use_temporal_branch and use_spatial_branch and use_gated_fusion:
            self.gate_net = nn.Sequential(
                nn.Linear(d_model + 2, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
                nn.Sigmoid(),
            )
        else:
            self.gate_net = None

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, N)
        y_t = None
        if self.use_temporal_branch:
            if self.revin is not None:
                x_rev, mean, std = self.revin.normalize(x)
                h_t = self.temporal_mamba(x_rev)
                y_t = self.revin.denormalize(self.temporal_head(h_t), mean, std)
            else:
                h_t = self.temporal_mamba(x)
                y_t = self.temporal_head(h_t)  # (B, N)

        y_s = None
        h_s_n = None
        attn_weights = None
        if self.use_spatial_branch:
            tok = self.sensor_embed(x.transpose(1, 2)) + self.sensor_pos  # (B, N, d_model)
            tok, _ = self.itrans_block1(tok, need_weights=False)
            h_s, attn_weights = self.itrans_block2(tok, need_weights=return_attention)
            h_s_n = self.spatial_norm(h_s)
            y_s = self.spatial_head(h_s_n).squeeze(-1)  # (B, N)

        if self.use_temporal_branch and self.use_spatial_branch:
            if self.gate_net is not None:
                gate_in = torch.cat([h_s_n, y_t.unsqueeze(-1), y_s.unsqueeze(-1)], dim=-1)
                g = self.gate_net(gate_in).squeeze(-1)  # (B, N)
                y_pred = g * y_t + (1.0 - g) * y_s
            else:
                y_pred = 0.5 * y_t + 0.5 * y_s
        elif self.use_temporal_branch:
            y_pred = y_t
        else:
            y_pred = y_s

        if return_attention:
            return y_pred, attn_weights
        return y_pred


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(
    model: nn.Module,
    train_dataset,
    val_dataset,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 2e-3,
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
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
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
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
def predict_residuals_fast(
    model: nn.Module,
    sequence: np.ndarray,
    window_size: int = 90,
    eval_stride: int = 1,
    batch_size: int = 512,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_obj = torch.device(device)
    model = model.to(device_obj)
    model.eval()

    n_rows, n_features = sequence.shape
    if n_rows < window_size:
        return np.zeros(n_rows, dtype=np.float32), np.zeros((n_rows, n_features), dtype=np.float32)

    windows = sliding_window_view(sequence, window_shape=window_size, axis=0)
    windows = np.moveaxis(windows, -1, 1)

    strided_indices = np.arange(0, len(windows), max(1, eval_stride), dtype=np.int32)
    target_positions = strided_indices + (window_size - 1)

    sampled_mse = np.zeros(len(strided_indices), dtype=np.float32)
    sampled_diff = np.zeros((len(strided_indices), n_features), dtype=np.float32)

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

    # Preserve alignment for callers. The first window_size-1 rows are
    # placeholders only and must be excluded before scoring.
    point_mse = np.zeros(n_rows, dtype=np.float32)
    sensor_residuals = np.zeros_like(sequence, dtype=np.float32)
    valid = slice(window_size - 1, None)
    indices = np.arange(n_rows - window_size + 1) // max(1, eval_stride)
    point_mse[valid] = sampled_mse[indices]
    sensor_residuals[valid] = sampled_diff[indices]
    return point_mse, sensor_residuals


@torch.no_grad()
def measure_inference_latency_ms(model: nn.Module, seq_len: int, n_features: int, n_runs: int = 100) -> float:
    device_obj = next(model.parameters()).device
    model.eval()
    sample_x = torch.randn(1, seq_len, n_features, device=device_obj)
    for _ in range(15):
        _ = model(sample_x)
    times = []
    for _ in range(n_runs):
        ts = time.perf_counter()
        _ = model(sample_x)
        if device_obj.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - ts) * 1000.0)
    return round(float(np.median(times)), 4)


@torch.no_grad()
def extract_mean_sensor_attention(
    model: BiMambaITransKAN,
    val_sequence: np.ndarray,
    window_size: int = 90,
    max_samples: int = 128,
) -> np.ndarray:
    device_obj = next(model.parameters()).device
    model.eval()
    windows = sliding_window_view(val_sequence, window_shape=window_size, axis=0)
    windows = np.moveaxis(windows, -1, 1)
    step = max(1, len(windows) // max_samples)
    batch_w = np.ascontiguousarray(windows[::step][:max_samples])
    x_tensor = torch.from_numpy(batch_w[:, :-1:2, :]).to(device_obj)
    _, attn = model(x_tensor, return_attention=True)
    return attn.mean(dim=0).cpu().numpy()


def smooth_scores(scores: np.ndarray, window: int = 10) -> np.ndarray:
    if window <= 1:
        return scores.copy()
    return pd.Series(scores).rolling(window=window, min_periods=1).mean().values.astype(np.float32)
