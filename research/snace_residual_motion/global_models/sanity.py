"""Small deterministic shape, masking, initial control and gradient checks."""
import torch
from models import build_model

torch.manual_seed(41)
f = torch.randn(2, 5, 21)
p = torch.randn(2, 5, 4, 3) * 0.1
m = torch.tensor([1, 1, 0, 0]).expand(2, 5, 4).clone()
gm = torch.ones_like(f)
gm[..., 3] = 0
for kind, kwargs in [('mlp', {}), ('mixture', {}), ('mixture', {'per_axis': True}), ('filter_adaptation', {})]:
    model = build_model(kind, f.shape[-1], **kwargs)
    y = model(f, p, m, gm)
    assert y.shape == (2, 5, 3) and torch.isfinite(y).all()
    p2, f2 = p.clone(), f.clone()
    p2[..., 2:, :] = 999
    f2[..., 3] = 999
    torch.testing.assert_close(y, model(f2, p2, m, gm))
    if kind == 'mixture':
        w, _ = model.weights_and_residual(f, p, m, gm)
        assert (w[..., 2:, :] == 0).all()
        torch.testing.assert_close(w.sum(-2), torch.ones_like(w.sum(-2)))
    if kind == 'filter_adaptation':
        c = model.forward_controls(f, p, m, gm)
        torch.testing.assert_close(c, torch.ones_like(c))
        # A production/CV disagreement creates a learning signal from real residual loss.
        (y - 0.03).square().mean().backward()
        assert model.net[-1].weight.grad.abs().sum() > 0
        no_cv = m.clone(); no_cv[..., 1] = 0
        assert model(f, p, no_cv, gm).abs().max() == 0
    print(kind, kwargs, 'parameters', sum(t.numel() for t in model.parameters()))
print('sanity passed')
