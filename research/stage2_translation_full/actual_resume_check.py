"""Exercise the production sampler/checkpoint helpers on a bounded CPU fixture."""
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

import training
from training_model import build_model


def check():
    torch.set_num_threads(1)
    refs = np.asarray([(f, j) for f, n in enumerate((5, 7, 9)) for j in range(n)], np.int32)
    order = training.epoch_order(refs, 3, 116, 1, 2)
    assert set(map(tuple, order)) == set(map(tuple, refs)) and len(order) == len(refs)
    assert np.array_equal(order, training.epoch_order(refs, 3, 116, 1, 2))
    torch.manual_seed(123)
    x = torch.randn(12, 5, 48, 64)
    aux = torch.randn(12, 19)
    y = torch.randn(12, 3)

    def make():
        torch.manual_seed(991)
        model = build_model(torch, width=8)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        return model, opt, scaler

    def step(model, opt, lo):
        opt.zero_grad(set_to_none=True)
        loss = (model(x[lo:lo+4], aux[lo:lo+4])-y[lo:lo+4]).square().mean()
        loss.backward()
        opt.step()

    whole, wo, _ = make()
    for lo in range(0, 12, 4):
        step(whole, wo, lo)
    first, fo, scaler = make()
    step(first, fo, 0)
    state = training._torch_state(torch, first, fo, scaler, 0, 1, float('inf'), 0,
                                  {'fit_split': 'train'}, 'fixture', 116,
                                  np.random.default_rng(116), random.Random(116),
                                  sampler_epoch=1, next_offset=4, examples_seen=4)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'last.pt'
        training.atomic_torch_save(torch, p, state)
        saved = torch.load(p, map_location='cpu', weights_only=False)
        resumed, ro, rs = make()
        resumed.load_state_dict(saved['model'])
        ro.load_state_dict(saved['optimizer'])
        rs.load_state_dict(saved['scaler'])
        torch.set_rng_state(saved['torch_rng_state'])
        assert saved['sampler_epoch'] == 1 and saved['next_sample_offset'] == 4
        for lo in range(saved['next_sample_offset'], 12, 4):
            step(resumed, ro, lo)
        assert all(torch.equal(a, b) for a, b in zip(whole.parameters(), resumed.parameters()))
        for a, b in zip(wo.state.values(), ro.state.values()):
            assert all(torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k] for k in a)
    result = {'passed': True, 'actual_production_checkpoint_helper': True,
              'actual_spatial_model': True, 'mid_epoch_resume_weights_exact': True,
              'optimizer_state_exact': True, 'sampler_all_rows_exactly_once': True,
              'sampler_rows': 21, 'training_source_sha256': training.sha256(Path(training.__file__))}
    training.atomic_json(Path(__file__).with_name('actual_resume_evidence.json'), result)
    return result


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
