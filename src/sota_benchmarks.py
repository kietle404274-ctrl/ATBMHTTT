"""Modern 2022-2024 SOTA Time-Series Anomaly Detection Benchmark Models (PyTorch, CPU-friendly).

Includes faithful lightweight implementations of:
1. AnomalyTransformerAD  — Xu et al., ICLR 2022 Spotlight (Association Discrepancy: Series vs. Gaussian Prior)
2. TranADModel           — Tuli et al., VLDB 2022 (Two-phase Self-Conditioned Transformer with Focus Score)
3. TimesNetAD            — Wu et al., ICLR 2023 (FFT Period Discovery + 2D Inception Block)
4. PatchTSTAD            — Nie et al., ICLR 2023 (Channel-Independent Patching + Shared Transformer Encoder)

All models accept input tensor x of shape (B, L, N) and return target-step prediction of shape (B, N),
enabling apples-to-apples fair evaluation alongside PaperDNN, iTransformerOnly, and BiMambaITransKAN.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.sota_models import StabilizedRevIN


# =============================================================================
# 1. Anomaly Transformer (Xu et al., ICLR 2022 Spotlight)
# =============================================================================
class AnomalyAttentionLayer(nn.Module):
    """Anomaly-Attention combining learned Series-Association and Gaussian Prior-Association."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.08):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.sigma_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        series_assoc = F.softmax(scores, dim=-1)  # (B, H, L, L)

        # Learnable Gaussian Prior-Association centered at each timestamp
        sigma = F.softplus(self.sigma_proj(x)) + 0.5  # (B, L, H)
        sigma = sigma.transpose(1, 2).unsqueeze(-1)  # (B, H, L, 1)
        pos = torch.arange(L, device=x.device, dtype=x.dtype)
        dist_sq = (pos.unsqueeze(0) - pos.unsqueeze(1)).pow(2)  # (L, L)
        prior_logits = -dist_sq.unsqueeze(0).unsqueeze(0) / (2.0 * sigma.pow(2))
        prior_assoc = F.softmax(prior_logits, dim=-1)

        # Association discrepancy KL(Prior || Series) averaged per step
        eps = 1e-6
        kl_ps = torch.sum(prior_assoc * (torch.log(prior_assoc + eps) - torch.log(series_assoc + eps)), dim=-1)
        discrepancy = kl_ps.mean(dim=1)  # (B, L)

        # Blend series & prior attention (weighted emphasis on learned series dependency)
        attn = self.dropout(0.75 * series_assoc + 0.25 * prior_assoc)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out), discrepancy


class AnomalyTransformerAD(nn.Module):
    """Lightweight faithful Anomaly Transformer (ICLR 2022 Spotlight) for multivariate ICS telemetry."""

    def __init__(self, n_features: int, seq_len: int = 45, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.08):
        super().__init__()
        self.revin = StabilizedRevIN(n_features, min_std=0.25, affine=True)
        self.in_proj = nn.Linear(n_features, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

        self.attn_layers = nn.ModuleList([AnomalyAttentionLayer(d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)])
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout),
            )
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rev, mean, std = self.revin.normalize(x)
        L = x_rev.size(1)
        h = self.in_proj(x_rev) + self.pos_emb[:, :L, :]
        for attn, n1, ffn, n2 in zip(self.attn_layers, self.norms1, self.ffns, self.norms2):
            a_out, _ = attn(n1(h))
            h = h + a_out
            h = h + ffn(n2(h))
        h = self.out_norm(h)
        y_norm = self.head(0.75 * h[:, -1, :] + 0.25 * h.mean(dim=1))
        return self.revin.denormalize(y_norm, mean, std)


# =============================================================================
# 2. TranAD (Tuli et al., VLDB 2022)
# =============================================================================
class TranADModel(nn.Module):
    """Two-phase Self-Conditioned Transformer (VLDB 2022) using Focus Score refinement."""

    def __init__(self, n_features: int, seq_len: int = 45, d_model: int = 64, n_heads: int = 4, dropout: float = 0.08):
        super().__init__()
        self.revin = StabilizedRevIN(n_features, min_std=0.25, affine=True)
        # Concatenate input window with focus score (2 * n_features) as in TranAD Eq. (3)
        self.enc_in = nn.Linear(n_features * 2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)

        dec_layer1 = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True
        )
        dec_layer2 = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True
        )
        self.decoder1 = nn.TransformerDecoder(dec_layer1, num_layers=1)
        self.decoder2 = nn.TransformerDecoder(dec_layer2, num_layers=1)

        self.tgt_proj = nn.Linear(n_features, d_model)
        self.out_proj1 = nn.Linear(d_model, n_features)
        self.out_proj2 = nn.Linear(d_model, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rev, mean, std = self.revin.normalize(x)
        B, L, N = x_rev.shape
        tgt = self.tgt_proj(x_rev[:, -1:, :])  # query on latest timestamp (B, 1, D)

        # Phase 1: Zero focus score -> initial prediction O1
        zeros_focus = torch.zeros_like(x_rev)
        src1 = self.enc_in(torch.cat([x_rev, zeros_focus], dim=-1)) + self.pos_emb[:, :L, :]
        mem1 = self.encoder(src1)
        o1 = self.out_proj1(self.decoder1(tgt, mem1)).squeeze(1)  # (B, N)

        # Phase 2: Focus score |x_last - O1| broadcasted across window -> conditioned prediction O2
        focus = (x_rev[:, -1, :] - o1.detach()).pow(2).unsqueeze(1).expand(-1, L, -1)
        src2 = self.enc_in(torch.cat([x_rev, focus], dim=-1)) + self.pos_emb[:, :L, :]
        mem2 = self.encoder(src2)
        o2 = self.out_proj2(self.decoder2(tgt, mem2)).squeeze(1)  # (B, N)

        y_norm = 0.5 * o1 + 0.5 * o2
        return self.revin.denormalize(y_norm, mean, std)


# =============================================================================
# 3. TimesNet (Wu et al., ICLR 2023)
# =============================================================================
class Inception2DBlock(nn.Module):
    """Multi-scale 2D Inception block operating on period-folded 2D time-series tensors."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        c_mid = max(8, out_ch // 2)
        self.b1 = nn.Conv2d(in_ch, c_mid, kernel_size=1)
        self.b3 = nn.Conv2d(in_ch, c_mid, kernel_size=3, padding=1)
        self.b5 = nn.Conv2d(in_ch, c_mid, kernel_size=5, padding=2)
        self.fuse = nn.Conv2d(c_mid * 3, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([F.gelu(self.b1(x)), F.gelu(self.b3(x)), F.gelu(self.b5(x))], dim=1)
        return self.fuse(out)


class TimesBlock(nn.Module):
    """Core TimesNet block: FFT top-k period discovery -> 1D-to-2D fold -> 2D Inception -> adaptive aggregate."""

    def __init__(self, d_model: int, top_k: int = 3):
        super().__init__()
        self.top_k = top_k
        self.conv = nn.Sequential(
            Inception2DBlock(d_model, d_model),
            nn.GELU(),
            Inception2DBlock(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        # Select periods per window. Other windows may be later in time.
        spectrum = torch.fft.rfft(x, dim=1).abs().mean(dim=-1)[:, 1:]
        values, indices = spectrum.topk(min(self.top_k, spectrum.size(1)), dim=1)
        periods = (L // (indices + 1)).clamp(min=2, max=L)
        weights = values.softmax(dim=1)
        agg = torch.zeros_like(x)
        for p in periods.unique().tolist():
            mask = periods == p
            rows = mask.any(dim=1).nonzero(as_tuple=True)[0]
            part = F.pad(x[rows], (0, 0, 0, (-L) % p))
            grid = part.reshape(len(rows), -1, p, D).permute(0, 3, 1, 2)
            out = self.conv(grid).permute(0, 2, 3, 1).reshape(len(rows), -1, D)
            weight = (weights[rows] * mask[rows]).sum(dim=1)
            agg = agg.index_add(0, rows, out[:, :L] * weight[:, None, None])
        return self.norm(x + agg)


class TimesNetAD(nn.Module):
    """TimesNet (ICLR 2023) adapted for multivariate ICS telemetry anomaly detection."""

    def __init__(self, n_features: int, seq_len: int = 45, d_model: int = 48, top_k: int = 3, n_layers: int = 2, dropout: float = 0.08):
        super().__init__()
        self.revin = StabilizedRevIN(n_features, min_std=0.25, affine=True)
        self.embed = nn.Linear(n_features, d_model)
        self.blocks = nn.ModuleList([TimesBlock(d_model, top_k=top_k) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rev, mean, std = self.revin.normalize(x)
        h = self.embed(x_rev)
        for blk in self.blocks:
            h = blk(h)
        h = self.dropout(h)
        y_norm = self.head(0.75 * h[:, -1, :] + 0.25 * h.mean(dim=1))
        return self.revin.denormalize(y_norm, mean, std)


# =============================================================================
# 4. PatchTST (Nie et al., ICLR 2023)
# =============================================================================
class PatchTSTAD(nn.Module):
    """Channel-Independent Patch Time Series Transformer (ICLR 2023)."""

    def __init__(self, n_features: int, seq_len: int = 45, patch_len: int = 5, d_model: int = 32, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.08):
        super().__init__()
        self.n_features = n_features
        self.patch_len = patch_len
        self.n_patches = seq_len // patch_len

        self.revin = StabilizedRevIN(n_features, min_std=0.25, affine=True)
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(self.n_patches * d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rev, mean, std = self.revin.normalize(x)
        B, L, N = x_rev.shape
        use_len = self.n_patches * self.patch_len
        x_trim = x_rev[:, L - use_len :, :]  # (B, use_len, N)
        # Channel-independent reshape: (B * N, n_patches, patch_len)
        x_ci = x_trim.transpose(1, 2).contiguous().reshape(B * N, self.n_patches, self.patch_len)
        h = self.patch_embed(x_ci) + self.pos_emb
        h = self.norm(self.encoder(h))
        y_ci = self.head(h.reshape(B * N, -1)).reshape(B, N)
        return self.revin.denormalize(y_ci, mean, std)
