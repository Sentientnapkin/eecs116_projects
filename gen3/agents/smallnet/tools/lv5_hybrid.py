"""lv5_hybrid.py: Hybrid real+synthetic smallnet training on SentientNapkin/viobench-hybrid-large.

Reuses SNet, build_lo, flip, and predict_multi from lv5.py and D/weights/report from lv4.py.
Trains on the 900-ep hybrid_large train split (400 real + 500 synth) with source-balanced sampling
and validates every epoch on both real75 (EuRoC, TUM-VI, Hilti21, UZH-FPV) and val749 (synth).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/data/backups/rganapa/Sebastian/eecs116_projects/gen3/agents/smallnet/tools")
sys.path.insert(0, "/data/backups/rganapa/Sebastian/gen3/agents/netv2/tools")

import lv4
import lv5

HYBRID_MANIFEST = Path("/data/backups/rganapa/Sebastian/hybrid_large/manifest.parquet")
HYBRID_CACHE = Path("/data/backups/rganapa/Sebastian/tmp/smallnet_hybrid/cache")
RUNS_DIR = Path("/data/backups/rganapa/Sebastian/eecs116_projects/gen3/agents/smallnet/runs")
A2_KD_PT = Path("/data/backups/rganapa/Sebastian/gen3/agents/smallnet/runs/A2_kd/best.pt")


def hybrid_weights(
    Dd: lv4.D,
    st: torch.Tensor,
    sources: list[str],
    alpha: float,
    real_share: float,
) -> torch.Tensor:
    """Balance real_share across the 4 real sources equally, and (1 - real_share) on synth,
    with alpha-tempered speed x direction balancing inside each source."""
    sp = Dd.vb[st + 1].norm(dim=-1)
    sb = torch.bucketize(sp, torch.tensor([0.3, 1.0, 1.5, 2.5], device=sp.device))
    dc = lv4.dir_class(Dd.vb[st + 1], Dd.Rbc) + 1  # 0..3
    src_names = sorted(set(sources))
    src_to_id = {s: i for i, s in enumerate(src_names)}
    fid_to_src = torch.tensor([src_to_id[s] for s in sources], device=st.device, dtype=torch.long)
    sr = fid_to_src[Dd.fid[st]]

    key = (sr * 6 + sb) * 4 + dc
    cnt = torch.bincount(key, minlength=int(key.max()) + 1).float().clamp(min=1.0)
    w = cnt[key] ** (-alpha)

    real_srcs = [s for s in src_names if s != "stage3"]
    synth_srcs = [s for s in src_names if s == "stage3"]
    per_real = real_share / max(1, len(real_srcs))
    per_synth = (1.0 - real_share) / max(1, len(synth_srcs))

    for s in src_names:
        m = sr == src_to_id[s]
        if m.any():
            target = per_real if s != "stage3" else per_synth
            w[m] = w[m] / w[m].sum() * target
    return w / w.sum()


def real_report(
    mu: torch.Tensor,
    lv: torch.Tensor,
    y: torch.Tensor,
    Dd: lv4.D,
    st: torch.Tensor,
    sources: list[str],
) -> dict:
    e = (mu - y).norm(dim=-1)
    sp = y.norm(dim=-1)
    z = (mu - y) / torch.exp(0.5 * lv)
    fl = Dd.fid[st].cpu().numpy()
    en = e.cpu().numpy()
    r = dict(
        n=int(len(e)),
        all=float(e.mean()),
        fast=float(e[sp > 1.5].mean()) if (sp > 1.5).any() else 0.0,
        zrms=float(z.pow(2).mean().sqrt()),
    )
    m = sp > 1.0
    r["scale_gt1"] = float(((mu[m] * y[m]).sum(-1) / sp[m] ** 2).mean()) if m.any() else 1.0
    by_src = {}
    for s in sorted(set(sources)):
        fids = [i for i, x in enumerate(sources) if x == s]
        by_src[s] = round(float(en[np.isin(fl, fids)].mean()), 4)
    r["source"] = by_src
    return r


def build_batch_aug(Dd, g, train, rev, c, gamma=0.0):
    img, vec, tgt = lv5.build_any(Dd, g, train, rev, c)
    if train and gamma > 0:
        B = len(g)
        # Mild brightness/contrast jitter on normalized image channels (0, 1)
        scale = torch.exp(gamma * torch.randn(B, 1, 1, 1, device=img.device))
        shift = 0.1 * gamma * torch.randn(B, 2, 1, 1, device=img.device)
        m = img[:, 2:3] if img.shape[1] >= 3 else 1.0
        img = img.clone()
        img[:, 0:1] = img[:, 0:1] * scale + shift[:, 0:1]
        img[:, 1:2] = (img[:, 1:2] * scale + shift[:, 1:2]) * m
    return img, vec, tgt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cfgs", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--real_share", type=float, default=0.6)
    ap.add_argument("--rev", type=float, default=0.3)
    ap.add_argument("--mirror", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--val749", type=int, default=1, help="1: full val749 every epoch; 0: 80-ep hybrid val synth only")
    args = ap.parse_args()

    dev = "cuda"
    torch.set_num_threads(4)
    torch.manual_seed(0)
    np.random.seed(0)

    cfgs = lv5.parse(args.cfgs)
    df = pd.read_parquet(HYBRID_MANIFEST)

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    tr_files = [HYBRID_CACHE / "train" / f"{eid}.npz" for eid in tr_df["episode_id"]]
    tr_sources = tr_df["source"].tolist()
    miss_tr = [f for f in tr_files if not f.exists()]
    assert not miss_tr, f"Missing {len(miss_tr)} train cache files, e.g. {miss_tr[:3]}"

    va_real_df = df[(df["split"] == "val") & (df["domain"] == "real")].reset_index(drop=True)
    va_real_files = [HYBRID_CACHE / "val" / f"{eid}.npz" for eid in va_real_df["episode_id"]]
    va_real_sources = va_real_df["source"].tolist()
    miss_va = [f for f in va_real_files if not f.exists()]
    assert not miss_va, f"Missing {len(miss_va)} real val cache files, e.g. {miss_va[:3]}"

    vm = lv4.val_meta()
    if args.val749:
        vk = set(l.strip() for l in open(lv4.A2 / "lists/val749.txt"))
        va_syn_files = sorted(f for f in (HYBRID_CACHE / "val749").glob("*.npz") if f.stem in vk)
    else:
        va_syn_df = df[(df["split"] == "val") & (df["domain"] == "synth")].reset_index(drop=True)
        va_syn_files = [HYBRID_CACHE / "val" / f"{eid}.npz" for eid in va_syn_df["episode_id"]]

    t0 = time.time()
    tr = lv4.D(tr_files, dev, (0, 2))
    va_real = lv4.D(va_real_files, dev, (0,))
    va_syn = lv4.D(va_syn_files, dev, (0,))
    trs = tr.starts()
    vas_real = va_real.starts()
    vas_syn = va_syn.starts()
    w = hybrid_weights(tr, trs, tr_sources, args.alpha, args.real_share)
    print(
        f"[{args.tag}] train={len(tr_files)} (real={sum(s!='stage3' for s in tr_sources)}, synth={sum(s=='stage3' for s in tr_sources)}) "
        f"anchors={len(trs)} | val_real={len(va_real_files)} ({len(vas_real)}) | val_syn={len(va_syn_files)} ({len(vas_syn)}) "
        f"| real_share={args.real_share} load={time.time()-t0:.1f}s",
        flush=True,
    )

    # Evaluate baseline A2_kd before training for direct comparison
    if A2_KD_PT.exists():
        bcfg = dict(lv5.DEF, chs="8,16,24,32", pre="lo", res=64, cin=5, hid=128, fvd=32, gp=0, name="A2_kd_base")
        bnet = lv5.SNet(bcfg).to(dev)
        bnet.load_state_dict(torch.load(A2_KD_PT, map_location=dev))
        pr_r = lv5.predict_multi([bnet], [bcfg], va_real, vas_real)[0]
        pr_s = lv5.predict_multi([bnet], [bcfg], va_syn, vas_syn)[0]
        rr = real_report(*pr_r, va_real, vas_real, va_real_sources)
        rs = lv4.report(*pr_s, va_syn, vas_syn, vm)
        print(
            f"BASELINE A2_kd | real_all {rr['all']:.4f} {rr['source']} zrms {rr['zrms']:.2f} | "
            f"val749 {rs['all']:.4f} fast {rs['fast']:.4f} zrms {rs['zrms']:.2f}",
            flush=True,
        )
        del bnet

    nets, opts, scheds, best_comb, best_real, outs = [], [], [], [], [], []
    tot = args.epochs * args.steps
    for c in cfgs:
        torch.manual_seed(int(c["seed"]))
        n = lv5.SNet(c).to(dev)
        if c["init"]:
            sd = torch.load(c["init"], map_location=dev)
            own = n.state_dict()
            ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
            own.update(ok)
            n.load_state_dict(own)
            print(f"  init {c['name']} from {c['init']} ({len(ok)}/{len(own)} tensors)", flush=True)
        nets.append(n)
        o = torch.optim.AdamW(n.parameters(), lr=float(c["lr"]), weight_decay=float(c["wd"]))
        opts.append(o)
        scheds.append(torch.optim.lr_scheduler.OneCycleLR(o, max_lr=float(c["lr"]), total_steps=tot, pct_start=0.1))
        best_comb.append((1e9, -1))
        best_real.append((1e9, -1))
        out = RUNS_DIR / c["name"]
        out.mkdir(parents=True, exist_ok=True)
        outs.append(out)
        c["macs"] = lv5.macs(n, c)
        c["params"] = sum(p.numel() for p in n.parameters())
        print("cfg", json.dumps(c), flush=True)

    logs = [[] for _ in cfgs]
    train_t0 = time.time()
    for ep in range(args.epochs):
        ep_t0 = time.time()
        for n in nets:
            n.train()
        tl = [0.0] * len(nets)
        for _ in range(args.steps):
            g = trs[torch.multinomial(w, args.bs, replacement=True)]
            rev = torch.rand(args.bs, device=dev) < args.rev
            fl = torch.rand(args.bs, device=dev) < args.mirror
            cache = {}
            for j, (n, c) in enumerate(zip(nets, cfgs)):
                k = lv5.key(c)
                if k not in cache:
                    img, vec, tgt = build_batch_aug(tr, g, True, rev, c, gamma=args.gamma)
                    i2, v2, t2 = lv5.flip(img[fl], vec[fl], tgt[fl], int(c["cin"]))
                    img = img.clone()
                    vec = vec.clone()
                    tgt = tgt.clone()
                    img[fl], vec[fl], tgt[fl] = i2, v2, t2
                    cache[k] = (img, vec, tgt)
                img, vec, tgt = cache[k]
                mu, lv = n(img, vec)
                if ep >= 1 or c["init"]:
                    loss = (lv5.T.nll(mu, lv, tgt) * (torch.exp(lv.detach()) ** args.beta if args.beta else 1)).sum(-1).mean(-1).mean()
                else:
                    loss = (0.5 * (mu - tgt) ** 2).sum(-1).mean()
                opts[j].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(n.parameters(), 5.0)
                opts[j].step()
                scheds[j].step()
                tl[j] += loss.item()

        preds_real = lv5.predict_multi(nets, cfgs, va_real, vas_real)
        preds_syn = lv5.predict_multi(nets, cfgs, va_syn, vas_syn)

        ep_dt = time.time() - ep_t0
        elapsed = time.time() - train_t0
        avg_ep = elapsed / (ep + 1)
        eta = avg_ep * (args.epochs - ep - 1)
        samp_s = (args.steps * args.bs) / max(ep_dt, 1e-6)

        for j, (n, c) in enumerate(zip(nets, cfgs)):
            rr = real_report(*preds_real[j], va_real, vas_real, va_real_sources)
            rs = lv4.report(*preds_syn[j], va_syn, vas_syn, vm)
            comb = 0.5 * rr["all"] + 0.5 * rs["all"]
            logs[j].append(dict(epoch=ep, train=tl[j] / args.steps, comb=comb, val_real=rr, val_syn=rs, ep_s=round(ep_dt, 2)))
            src_str = " ".join(f"{k[:3]}={v:.3f}" for k, v in rr["source"].items())
            print(
                f"ep {ep:3d}/{args.epochs} {c['name']:14s} loss {tl[j]/args.steps:+.3f} | "
                f"real {rr['all']:.4f} ({src_str} z={rr['zrms']:.2f}) | "
                f"v749 {rs['all']:.4f} (f={rs['fast']:.4f} z={rs['zrms']:.2f}) | "
                f"comb {comb:.4f} | {samp_s:.0f} samp/s ep={ep_dt:.1f}s ETA={eta/60:.1f}m",
                flush=True,
            )
            if comb < best_comb[j][0]:
                best_comb[j] = (comb, ep)
                torch.save(n.state_dict(), outs[j] / "best.pt")
            if rr["all"] < best_real[j][0]:
                best_real[j] = (rr["all"], ep)
                torch.save(n.state_dict(), outs[j] / "best_real.pt")
            torch.save(n.state_dict(), outs[j] / "last.pt")
            json.dump(
                dict(
                    cfg=c,
                    args=vars(args),
                    best_epoch=best_comb[j][1],
                    best_comb=best_comb[j][0],
                    best_real_epoch=best_real[j][1],
                    best_real=best_real[j][0],
                    log=logs[j],
                ),
                open(outs[j] / "result.json", "w"),
                indent=1,
            )

    for j, (n, c) in enumerate(zip(nets, cfgs)):
        n.load_state_dict(torch.load(outs[j] / "best.pt"))
    preds_real = lv5.predict_multi(nets, cfgs, va_real, vas_real)
    preds_syn = lv5.predict_multi(nets, cfgs, va_syn, vas_syn)
    for j, (n, c) in enumerate(zip(nets, cfgs)):
        rr = real_report(*preds_real[j], va_real, vas_real, va_real_sources)
        rs = lv4.report(*preds_syn[j], va_syn, vas_syn, vm)
        json.dump(
            dict(
                cfg=c,
                args=vars(args),
                best_epoch=best_comb[j][1],
                best_comb=best_comb[j][0],
                best_real_epoch=best_real[j][1],
                best_real=best_real[j][0],
                val_real=rr,
                val=rs,
                log=logs[j],
            ),
            open(outs[j] / "result.json", "w"),
            indent=1,
        )
        print(
            f"DONE {c['name']} best_comb_ep={best_comb[j][1]} ({best_comb[j][0]:.4f}) "
            f"best_real_ep={best_real[j][1]} ({best_real[j][0]:.4f}) real={rr['source']} v749={rs['all']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
