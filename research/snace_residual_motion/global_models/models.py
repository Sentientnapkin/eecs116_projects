"""Causal compact global residual models. Priors are in anchor-body meters.

The caller normalizes global features using training-only statistics. Masks must
represent information available immediately after vision, before same-frame A2.
"""
import math
import torch
from torch import nn


def _inputs(features, priors, prior_mask, global_mask):
    if global_mask is not None:
        features = features * global_mask.to(features.dtype)
    mask = prior_mask.to(priors.dtype)
    # Mask again at inference: stored values in unavailable slots are not trusted.
    priors = priors * mask.unsqueeze(-1)
    return torch.cat((features, priors.flatten(-2), mask), dim=-1), priors, mask


def _network(n_in, hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


class GlobalResidualMLP(nn.Module):
    def __init__(self, feature_dim, hidden=64, max_residual_m=0.25, predict_uncertainty=False):
        super().__init__()
        self.net = _network(feature_dim + 16, hidden, 3)
        self.max_residual_m = float(max_residual_m)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.log_scale_head = nn.Linear(hidden, 3) if predict_uncertainty else None
        if self.log_scale_head is not None:
            nn.init.zeros_(self.log_scale_head.weight)
            nn.init.constant_(self.log_scale_head.bias, -3.0)

    def forward(self, global_features, prior_body_m, prior_mask, global_mask=None):
        x, _, _ = _inputs(global_features, prior_body_m, prior_mask, global_mask)
        h = self.net[:-1](x)
        residual = self.max_residual_m * torch.tanh(self.net[-1](h))
        residual = residual * (self.max_residual_m / torch.linalg.vector_norm(residual, dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        if self.log_scale_head is not None:
            return residual, self.log_scale_head(h)
        return residual


class MotionMixture(nn.Module):
    """Masked convex mixture, optionally per-axis, plus bounded correction."""
    def __init__(self, feature_dim, hidden=48, per_axis=False, max_residual_m=0.05, predict_uncertainty=False):
        super().__init__()
        self.per_axis = bool(per_axis)
        self.max_residual_m = float(max_residual_m)
        self.net = _network(feature_dim + 16, hidden, (12 if per_axis else 4) + 3)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # Initially lean toward production while allowing all available priors.
        with torch.no_grad():
            self.net[-1].bias[:3 if per_axis else 1].fill_(2.0)
        self.log_scale_head = nn.Linear(hidden, 3) if predict_uncertainty else None
        if self.log_scale_head is not None:
            nn.init.zeros_(self.log_scale_head.weight)
            nn.init.constant_(self.log_scale_head.bias, -3.0)

    def weights_and_residual(self, global_features, prior_body_m, prior_mask, global_mask=None):
        x, priors, mask = _inputs(global_features, prior_body_m, prior_mask, global_mask)
        if not torch.all(mask[..., 0] > 0):
            raise ValueError('production prior must be available')
        h = self.net[:-1](x)
        output = self.net[-1](h)
        if self.per_axis:
            logits = output[..., :12].reshape(*output.shape[:-1], 4, 3)
            weights = torch.softmax(logits.masked_fill(mask.unsqueeze(-1) <= 0, -1e9), dim=-2)
            correction = output[..., 12:]
        else:
            logits = output[..., :4]
            weights = torch.softmax(logits.masked_fill(mask <= 0, -1e9), dim=-1).unsqueeze(-1)
            correction = output[..., 4:]
        residual = (weights * priors).sum(dim=-2) - priors[..., 0, :]
        total = residual + self.max_residual_m * torch.tanh(correction)
        if self.log_scale_head is not None:
            return weights, (total, self.log_scale_head(h))
        return weights, total

    def forward(self, global_features, prior_body_m, prior_mask, global_mask=None):
        return self.weights_and_residual(global_features, prior_body_m, prior_mask, global_mask)[1]


class ProcessNoiseAdaptation(nn.Module):
    """Predict a bounded accel process-noise SD multiplier; train via proxy.

    The controlled proxy treats CV as a prior and production displacement as
    a measurement with equal fixed variances. Q scales as multiplier**2, so
    K(q)=q/(1+q). It predicts the difference from the multiplier=1 update,
    not the real filter response. Real replay is required to validate it.
    """
    def __init__(self, feature_dim, hidden=48, min_multiplier=0.5, max_multiplier=2.0):
        super().__init__()
        if not (0 < min_multiplier < 1 < max_multiplier):
            raise ValueError('multiplier bounds must contain 1')
        self.net = _network(feature_dim + 16, hidden, 1)
        self.min_multiplier = float(min_multiplier)
        self.max_multiplier = float(max_multiplier)
        # Asymmetric sigmoid maps zero output exactly to multiplier 1.
        self.offset = math.log((1 - min_multiplier) / (max_multiplier - 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward_controls(self, global_features, prior_body_m, prior_mask, global_mask=None):
        x, _, _ = _inputs(global_features, prior_body_m, prior_mask, global_mask)
        return self.min_multiplier + (self.max_multiplier - self.min_multiplier) * torch.sigmoid(self.net(x) + self.offset)

    def forward(self, global_features, prior_body_m, prior_mask, global_mask=None):
        multiplier = self.forward_controls(global_features, prior_body_m, prior_mask, global_mask)
        _, priors, mask = _inputs(global_features, prior_body_m, prior_mask, global_mask)
        gain = multiplier.square() / (1.0 + multiplier.square())
        return (gain - 0.5) * (priors[..., 0, :] - priors[..., 1, :]) * mask[..., 1:2]


def build_model(kind, feature_dim, **kwargs):
    models = {'mlp': GlobalResidualMLP, 'mixture': MotionMixture,
              'filter_adaptation': ProcessNoiseAdaptation}
    if kind not in models:
        raise ValueError(f'unknown model {kind!r}; choose from {tuple(models)}')
    return models[kind](feature_dim, **kwargs)
