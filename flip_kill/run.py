"""Train one model on one condition, then evaluate on the fixed test pairs.

python run.py --model D|F|R --cond P|B|C|G --N 4000 --seed 0 --steps 6000 --bs 64 --lr 1e-3 --threads 1 --out results/
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as Fn

import model as M
import scenes as S


def pair_summary(ok, lenient, outc, task):
    """ok: video correct; lenient: e_true < e_alt; outc: true outcome; task: per video."""
    pair_ok = ok.view(-1, 2).all(1)
    per = {name: pair_ok[task[0::2] == t].float().mean().item() for t, name in enumerate(S.NAMES)}
    read = torch.where(lenient, outc, ~outc)              # outcome each video is read as
    return dict(per_task_pair_acc=per, mean_pair_acc=float(np.mean(list(per.values()))),
                single_strict_acc=ok.float().mean().item(), lenient_acc=lenient.float().mean().item(),
                same_outcome_frac=(read[0::2] == read[1::2]).float().mean().item())


def pair_metrics(pred, vt, va, outc, task):
    """pred, vt, va: float (n,9,3,S,S). Ratio = e_true / (e_true + e_alt)."""
    et = (pred - vt).pow(2).flatten(1).mean(1)
    ea = (pred - va).pow(2).flatten(1).mean(1)
    ratio = et / (et + ea + 1e-12)
    summ = pair_summary(ratio < 0.1, et < ea, outc, task)
    # secondary: weight on the true outcome along the line alt -> true, ignores unrelated rendering error
    d = (vt - va).flatten(1)
    w = ((pred - va).flatten(1) * d).sum(1) / d.pow(2).sum(1)
    sec = pair_summary(w >= 0.75, et < ea, outc, task)
    summ.update(proj_per_task=sec['per_task_pair_acc'], proj_mean_pair_acc=sec['mean_pair_acc'])
    return summ, ratio


def reader_metrics(p, outc, task):
    """p: P(outcome True) per scene from the first frame."""
    ok = torch.where(outc, p >= 0.75, 1 - p >= 0.75)
    return pair_summary(ok, (p > 0.5) == outc, outc, task), p


class Epoch:   # sampling without replacement, reshuffled every pass over idx
    def __init__(s, idx, gen):
        s.idx, s.gen, s.perm, s.i = idx, gen, None, 0

    def take(s, k):
        out = []
        while k > 0:
            if s.perm is None or s.i >= len(s.idx):
                s.perm, s.i = s.idx[torch.randperm(len(s.idx), generator=s.gen)], 0
            j = min(k, len(s.idx) - s.i)
            out.append(s.perm[s.i:s.i + j])
            s.i += j
            k -= j
        return torch.cat(out)


SCALE = 10.   # residuals have standard deviation near 0.1; the flow works on unit scale


def flow_sample(net, first, steps=20):
    """Euler steps on v = (x1_hat - x) / (1 - t); the network predicts the clean residual x1."""
    x = torch.randn(first.shape[0], 24, 32, 32)
    for k in range(steps):
        t = k / steps
        x = x + (net(x, first, torch.full((first.shape[0],), t)) - x) / (steps - k)
    return x


def train(kind, cond, vid, outc, pidx, a):
    torch.manual_seed(a.seed)
    net = {'D': M.Det, 'F': M.Flow, 'R': M.Reader}[kind](a.base)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    lr_f = lambda s: (s + 1) / 200 if s < 200 else 0.5 * (1 + math.cos(math.pi * (s - 200) / max(1, a.steps - 200)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_f)
    N, g = vid.shape[0], torch.Generator().manual_seed(a.seed)
    paired = kind != 'R' and cond == 'C'
    if paired:   # batch = bs/2 natural videos + bs/4 whole pairs (members adjacent at positions P+2j, P+2j+1)
        nat = Epoch(torch.nonzero(pidx < 0).flatten(), g)
        starts = Epoch(torch.nonzero(pidx == torch.arange(N) + 1).flatten(), g)
        P = a.bs // 2

        def draw():
            b = starts.take(a.bs // 4)
            return torch.cat([nat.take(P), torch.stack([b, b + 1], 1).flatten()]), P
    else:
        ep = Epoch(torch.arange(N), g)

        def draw():
            return ep.take(a.bs), None

    losses, t0 = [], time.time()
    net.train()
    for s in range(a.steps):
        idx, P = draw()
        fr = vid[idx].float() / 255
        first = fr[:, 0]
        if kind == 'R':
            loss = Fn.binary_cross_entropy_with_logits(net(first), outc[idx].float())
        else:
            y = (fr[:, 1:] - first[:, None]).flatten(1, 2)          # residuals, (B,24,32,32)
            if kind == 'D':
                pred = net(first)
                # absolute error from scratch stays at the static scene, so it starts after half of the steps
                loss = Fn.l1_loss(pred, y) if a.loss == 'l1' and s >= a.steps // 2 else Fn.mse_loss(pred, y)
                if P is not None:
                    loss = loss + Fn.mse_loss(pred[P::2] - pred[P + 1::2], y[P::2] - y[P + 1::2])
            else:
                x1 = SCALE * y
                x0, t = torch.randn(x1.shape, generator=g), torch.rand(x1.shape[0], generator=g)
                if P is not None:                                    # pair members share noise and t
                    x0[P + 1::2], t[P + 1::2] = x0[P::2], t[P::2]
                xt = (1 - t).view(-1, 1, 1, 1) * x0 + t.view(-1, 1, 1, 1) * x1
                v, tgt = net(xt, first, t), x1        # clean-residual prediction
                loss = Fn.mse_loss(v, tgt)
                if P is not None:
                    loss = loss + Fn.mse_loss(v[P::2] - v[P + 1::2], tgt[P::2] - tgt[P + 1::2])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        losses.append(loss.item())
        if (s + 1) % 1000 == 0:
            print(f'step {s + 1}/{a.steps} loss {np.mean(losses[-1000:]):.4f} {time.time() - t0:.0f}s', flush=True)
    return net, losses, time.time() - t0


@torch.no_grad()
def evaluate(kind, net, seed, band='test', n=300):
    vt, va, outc, task = S.test_pairs(n, seed=0, kind=band)
    vt, va = vt.float() / 255, va.float() / 255
    first = vt[:, 0]
    net.eval()
    torch.manual_seed(seed + 1)
    if kind == 'R':
        p = torch.cat([torch.sigmoid(net(first[s:s + 300])) for s in range(0, len(first), 300)])
        summ, arr = reader_metrics(p, outc, task)
        return summ, dict(prob=p.numpy(), outcome=outc.numpy(), task=task.numpy())
    preds = []
    for s in range(0, len(first), 300):
        f = first[s:s + 300]
        res = net(f) if kind == 'D' else flow_sample(net, f) / SCALE
        preds.append(torch.cat([f[:, None], f[:, None] + res.view(-1, 8, 3, 32, 32)], 1))
    summ, ratio = pair_metrics(torch.cat(preds), vt, va, outc, task)
    return summ, dict(ratio=ratio.numpy(), outcome=outc.numpy(), task=task.numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['D', 'F', 'R'], required=True)
    ap.add_argument('--cond', choices=['P', 'B', 'C', 'G'], required=True)
    ap.add_argument('--N', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--base', type=int, default=16, help='channels at full resolution')
    ap.add_argument('--loss', choices=['mse', 'l1'], default='mse', help='D only')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out', default='results/')
    ap.add_argument('--no_eval', action='store_true', help='timing runs: train only')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tag = f'{a.model}_{a.cond}_{a.N}_{a.seed}' + ('_l1' if a.loss == 'l1' else '') + (f'_s{a.steps}' if a.steps != 6000 else '')
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, tag + '.json')):
        print('exists, skipping', tag, flush=True)
        return
    t0 = time.time()
    vid, outc, pidx = S.make_set(a.cond, a.N, a.seed)
    net, losses, t_train = train(a.model, a.cond, vid, outc, pidx, a)
    res = dict(model=a.model, cond=a.cond, N=a.N, seed=a.seed, args=vars(a),
               final_train_loss=float(np.mean(losses[-100:])), train_seconds=t_train,
               ms_per_step=1000 * t_train / a.steps)
    os.makedirs('ckpt', exist_ok=True)
    torch.save(net.state_dict(), f'ckpt/{tag}.pt')
    if not a.no_eval:
        summ, arrs = evaluate(a.model, net, a.seed)
        res.update(summ)
        easy, _ = evaluate(a.model, net, a.seed, 'easy', 100)
        res.update({'easy_' + k: v for k, v in easy.items()})
        np.savez(os.path.join(a.out, tag + '.npz'), **arrs)
    res['seconds'] = time.time() - t0
    with open(os.path.join(a.out, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in res if k not in ('args',)}, indent=1), flush=True)


if __name__ == '__main__':
    main()
