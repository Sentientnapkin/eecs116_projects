# Pure-PyTorch stand-in for mmcv.ops.MultiScaleDeformableAttention (same params/state-dict keys as mmcv 2.x)
import math, torch, torch.nn as nn, torch.nn.functional as F

def msda_pytorch(value, shapes, locs, aw):
    B, _, H, D = value.shape; _, Lq, _, L, P, _ = locs.shape
    vl = value.split([int(h) * int(w) for h, w in shapes], dim=1)
    grids = 2 * locs - 1; out = []
    for l, (h, w) in enumerate(shapes):
        v = vl[l].flatten(2).transpose(1, 2).reshape(B * H, D, int(h), int(w))
        g = grids[:, :, :, l].transpose(1, 2).flatten(0, 1)
        out.append(F.grid_sample(v, g, mode='bilinear', padding_mode='zeros', align_corners=False))
    aw = aw.transpose(1, 2).reshape(B * H, 1, Lq, L * P)
    o = (torch.stack(out, dim=-2).flatten(-2) * aw).sum(-1).view(B, H * D, Lq)
    return o.transpose(1, 2).contiguous()

class MultiScaleDeformableAttention(nn.Module):
    def __init__(self, embed_dims=256, num_heads=8, num_levels=4, num_points=4, im2col_step=64, dropout=0.1, batch_first=False, norm_cfg=None, init_cfg=None, value_proj_ratio=1.0):
        super().__init__()
        self.embed_dims, self.num_heads, self.num_levels, self.num_points = embed_dims, num_heads, num_levels, num_points
        self.batch_first = batch_first; self.dropout = nn.Dropout(dropout)
        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        vd = int(embed_dims * value_proj_ratio); self.value_proj = nn.Linear(embed_dims, vd); self.output_proj = nn.Linear(vd, embed_dims)
    def forward(self, query, key=None, value=None, identity=None, query_pos=None, key_padding_mask=None, reference_points=None, spatial_shapes=None, level_start_index=None, **kw):
        if value is None: value = query
        if identity is None: identity = query
        if query_pos is not None: query = query + query_pos
        if not self.batch_first: query = query.permute(1, 0, 2); value = value.permute(1, 0, 2)
        B, Lq, _ = query.shape; _, Lv, _ = value.shape
        value = self.value_proj(value)
        if key_padding_mask is not None: value = value.masked_fill(key_padding_mask[..., None], 0.0)
        value = value.view(B, Lv, self.num_heads, -1)
        so = self.sampling_offsets(query).view(B, Lq, self.num_heads, self.num_levels, self.num_points, 2)
        aw = self.attention_weights(query).view(B, Lq, self.num_heads, self.num_levels * self.num_points).softmax(-1).view(B, Lq, self.num_heads, self.num_levels, self.num_points)
        if reference_points.shape[-1] == 2:
            nf = torch.stack([spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            locs = reference_points[:, :, None, :, None, :] + so / nf[None, None, None, :, None, :]
        else:
            locs = reference_points[:, :, None, :, None, :2] + so / self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5
        out = msda_pytorch(value, spatial_shapes.tolist(), locs, aw)
        out = self.output_proj(out)
        if not self.batch_first: out = out.permute(1, 0, 2)
        return self.dropout(out) + identity

def _iw(self): pass
MultiScaleDeformableAttention.init_weights = _iw
