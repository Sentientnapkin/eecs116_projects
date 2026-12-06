"""Causal visual/temporal residual pilots. All outputs are anchor-body meters.

Input names and shapes follow ../CONTRACT.md. Features must be normalized with
training-only statistics before entering these models; missing values are zeroed
and accompanied by their masks. No ground-truth orientations enter inference.
"""
import torch
from torch import nn


def global_input(features, priors, prior_mask, feature_mask=None):
    if feature_mask is None:
        feature_mask = torch.ones_like(features)
    pm = prior_mask.to(features.dtype)
    fm = feature_mask.to(features.dtype)
    return torch.cat((features * fm, fm, (priors * pm.unsqueeze(-1)).flatten(-2), pm), dim=-1)


class SetResidual(nn.Module):
    """Shared per-track MLP, masked mean pooling and compact global head."""
    def __init__(self, global_dim, track_dim, track_budget=16, width=32, predict_uncertainty=False, max_residual_m=None, pool_max=False):
        super().__init__()
        self.max_residual_m, self.pool_max = max_residual_m, pool_max
        if track_budget not in (8, 16, 32, 60):
            raise ValueError('track_budget must be 8, 16, 32 or 60')
        self.track_budget = track_budget
        self.track_net = nn.Sequential(nn.Linear(track_dim, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * global_dim + 16 + 16 * (2 if pool_max else 1), width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.log_scale_head = nn.Linear(width, 3) if predict_uncertainty else None
        if self.log_scale_head is not None:
            nn.init.zeros_(self.log_scale_head.weight)
            nn.init.constant_(self.log_scale_head.bias, -3.0)

    def forward(self, global_features, prior_body_m, prior_mask, global_mask=None, tracks=None, track_mask=None, images=None, **kwargs):
        if tracks is None or track_mask is None:
            raise ValueError('set model requires tracks and track_mask')
        # Select valid entries before padding, deterministically preserving source order.
        s = tracks.shape[-2]
        budget = min(self.track_budget, s)
        valid = track_mask.bool()
        order = torch.arange(s, device=tracks.device).expand(valid.shape)
        order = torch.argsort(order + (~valid).long() * s, dim=-1)[..., :budget]
        tr = tracks.gather(-2, order.unsqueeze(-1).expand(*order.shape, tracks.shape[-1]))
        mask = valid.gather(-1, order).to(tr.dtype).unsqueeze(-1)
        encoded = self.track_net(tr) * mask
        pooled = encoded.sum(dim=-2) / mask.sum(dim=-2).clamp_min(1)
        if self.pool_max:
            maximum = encoded.masked_fill(~mask.bool(), float("-inf")).max(dim=-2).values
            maximum = torch.where(mask.any(dim=-2), maximum, torch.zeros_like(maximum))
            pooled = torch.cat((pooled, maximum), dim=-1)
        feat = torch.cat((global_input(global_features, prior_body_m, prior_mask, global_mask), pooled), dim=-1)
        hidden = self.head[:-1](feat)
        residual = self.head[-1](hidden)
        if self.max_residual_m is not None:
            residual = self.max_residual_m * torch.tanh(residual)
            residual = residual * (self.max_residual_m / torch.linalg.vector_norm(residual, dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        if self.log_scale_head is not None:
            return residual, self.log_scale_head(hidden)
        return residual


class TemporalResidual(nn.Module):
    """GRUCell unrolled causally, resetting before episode/gap boundaries."""
    def __init__(self, global_dim, hidden_dim=32, predict_uncertainty=False, max_residual_m=None):
        super().__init__()
        self.max_residual_m = max_residual_m
        self.hidden_dim = hidden_dim
        self.input_net = nn.Sequential(nn.Linear(2 * global_dim + 16, hidden_dim), nn.ReLU())
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.log_scale_head = nn.Linear(hidden_dim, 3) if predict_uncertainty else None
        if self.log_scale_head is not None:
            nn.init.zeros_(self.log_scale_head.weight)
            nn.init.constant_(self.log_scale_head.bias, -3.0)

    def forward(self, global_features, prior_body_m, prior_mask, global_mask=None, tracks=None, track_mask=None, images=None, reset_mask=None, hidden=None, return_hidden=False):
        x = self.input_net(global_input(global_features, prior_body_m, prior_mask, global_mask))
        if x.ndim != 3:
            raise ValueError('temporal model expects [batch,time,features]')
        h = x.new_zeros(x.shape[0], self.hidden_dim) if hidden is None else hidden
        outputs = []
        scales = []
        for t in range(x.shape[1]):
            if reset_mask is not None:
                h = h * (~reset_mask[:, t].bool()).to(x.dtype).unsqueeze(-1)
            h = self.gru(x[:, t], h)
            outputs.append(self.head(h))
            if self.log_scale_head is not None:
                scales.append(self.log_scale_head(h))
        y = torch.stack(outputs, dim=1)
        if self.max_residual_m is not None:
            y = self.max_residual_m * torch.tanh(y)
            y = y * (self.max_residual_m / torch.linalg.vector_norm(y, dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        if self.log_scale_head is not None:
            ls = torch.stack(scales, dim=1)
            return (y, ls, h) if return_hidden else (y, ls)
        return (y, h) if return_hidden else y


class CausalTCNResidual(nn.Module):
    """Two-layer causal 3-tap temporal convolution respecting reset_mask boundaries."""
    def __init__(self, global_dim, hidden_dim=32, predict_uncertainty=False, max_residual_m=None):
        super().__init__()
        self.max_residual_m = max_residual_m
        self.hidden_dim = hidden_dim
        self.input_net = nn.Sequential(nn.Linear(2 * global_dim + 16, hidden_dim), nn.ReLU())
        self.conv1 = nn.Linear(hidden_dim * 3, hidden_dim)
        self.conv2 = nn.Linear(hidden_dim * 3, hidden_dim)
        self.head = nn.Linear(hidden_dim, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.log_scale_head = nn.Linear(hidden_dim, 3) if predict_uncertainty else None
        if self.log_scale_head is not None:
            nn.init.zeros_(self.log_scale_head.weight)
            nn.init.constant_(self.log_scale_head.bias, -3.0)

    @staticmethod
    def _causal_3tap(x, reset_mask, dilation=1):
        b, t, _ = x.shape
        same_ep = torch.ones((b, t), dtype=torch.bool, device=x.device) if reset_mask is None else ~reset_mask.bool()
        taps = [x]
        for step in range(1, 3):
            shift = step * dilation
            if shift >= t:
                taps.append(torch.zeros_like(x))
                continue
            cum = torch.ones((b, t), dtype=torch.bool, device=x.device)
            for k in range(shift):
                shifted_ep = torch.zeros((b, t), dtype=torch.bool, device=x.device)
                shifted_ep[:, k:] = same_ep[:, :t - k]
                cum = cum & shifted_ep
            past = torch.zeros_like(x)
            past[:, shift:] = x[:, :-shift]
            taps.append(past * cum.to(x.dtype).unsqueeze(-1))
        return torch.cat(taps, dim=-1)

    def forward(self, global_features, prior_body_m, prior_mask, global_mask=None, tracks=None, track_mask=None, images=None, reset_mask=None, **kwargs):
        x = self.input_net(global_input(global_features, prior_body_m, prior_mask, global_mask))
        if x.ndim != 3:
            raise ValueError('tcn model expects [batch,time,features]')
        h = x + torch.relu(self.conv1(self._causal_3tap(x, reset_mask, dilation=1)))
        h = h + torch.relu(self.conv2(self._causal_3tap(h, reset_mask, dilation=2)))
        residual = self.head(h)
        if self.max_residual_m is not None:
            residual = self.max_residual_m * torch.tanh(residual)
            residual = residual * (self.max_residual_m / torch.linalg.vector_norm(residual, dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        if self.log_scale_head is not None:
            return residual, self.log_scale_head(h)
        return residual


class ImageResidual(nn.Module):
    """Tiny shared grayscale encoder for anchor/endpoint, plus estimator state."""
    def __init__(self, global_dim, width=32, predict_uncertainty=False):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 4, 5, stride=2, padding=2), nn.ReLU(), nn.Conv2d(4, 8, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(2 * global_dim + 16 + 64, width), nn.ReLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.log_scale_head = nn.Linear(width, 3) if predict_uncertainty else None
        if self.log_scale_head is not None:
            nn.init.zeros_(self.log_scale_head.weight)
            nn.init.constant_(self.log_scale_head.bias, -3.0)

    def forward(self, global_features, prior_body_m, prior_mask, global_mask=None, tracks=None, track_mask=None, images=None, **kwargs):
        if images is None or images.shape[-3] != 2:
            raise ValueError('image model requires [batch,time,2,height,width] images')
        shape = images.shape[:-3]
        frames = images.reshape(-1, 1, *images.shape[-2:]).to(global_features.dtype) / 255.0
        encoded = self.encoder(frames).reshape(*shape, 64)
        feat = torch.cat((global_input(global_features, prior_body_m, prior_mask, global_mask), encoded), dim=-1)
        hidden = self.head[:-1](feat)
        residual = self.head[-1](hidden)
        if self.log_scale_head is not None:
            return residual, self.log_scale_head(hidden)
        return residual


def build_model(kind, global_dim, track_dim=0, track_budget=16, hidden_dim=32, predict_uncertainty=False, max_residual_m=None, pool_max=False):
    if kind == 'set':
        if track_dim <= 0:
            raise ValueError('set model requires positive track_dim')
        return SetResidual(global_dim, track_dim, track_budget, width=hidden_dim, predict_uncertainty=predict_uncertainty, max_residual_m=max_residual_m, pool_max=pool_max)
    if kind == 'gru':
        return TemporalResidual(global_dim, hidden_dim, predict_uncertainty=predict_uncertainty, max_residual_m=max_residual_m)
    if kind == 'tcn':
        return CausalTCNResidual(global_dim, hidden_dim, predict_uncertainty=predict_uncertainty, max_residual_m=max_residual_m)
    if kind == 'image':
        return ImageResidual(global_dim, predict_uncertainty=predict_uncertainty)
    raise ValueError(f'unknown model: {kind}')
