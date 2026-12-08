"""Float zeroth-order adaptation on rot_z: tune on seed 0, then run all seeds."""
import csv, itertools
import numpy as np
import torch
import torch.nn.functional as F
from adapt import split
from baseline import OUT, SEEDS, Net, fetch, load, rotate

BUDGET, BATCH, BETA = 1_280_000, 32, 0.9  # budget = sample forward passes


def forward(p, x, version, d1):
    if version == 2:
        x = torch.relu(F.linear(x, p[:2048].view(32, 64), p[2048:2080]))
        p = p[2080:]
    else:
        x = torch.relu(d1(x))
    return F.linear(x, p[:192].view(6, 32), p[192:])


@torch.no_grad()
def run(model, f, y, idx, version, seed, mu, lr, q):
    ad, va, te = idx
    gen = torch.Generator().manual_seed(seed)
    layers = [model.dense2] if version == 1 else [model.dense1, model.dense2]
    w = torch.cat([t.flatten() for l in layers for t in (l.weight, l.bias)]).clone()
    vel = torch.zeros_like(w)
    acc = lambda i: 100 * (forward(w, f[i], version, model.dense1).argmax(1) == y[i]).float().mean().item()
    steps = BUDGET // (2 * q * BATCH)
    best_val, best_test = acc(va), acc(te)
    for step in range(1, steps + 1):
        b = ad[torch.randint(len(ad), (BATCH,), generator=gen)]
        xb, yb = f[b], y[b]
        g = torch.zeros_like(w)
        for _ in range(q):
            z = torch.randint(0, 2, w.shape, generator=gen).float() * 2 - 1
            lp = F.cross_entropy(forward(w + mu * z, xb, version, model.dense1), yb)
            lm = F.cross_entropy(forward(w - mu * z, xb, version, model.dense1), yb)
            g += (lp - lm) / (2 * mu) * z
        vel = BETA * vel + g / q
        w -= lr * vel
        if step % max(1, steps // 50) == 0:
            v = acc(va)
            if v > best_val:
                best_val, best_test = v, acc(te)
    return best_val, best_test


def main():
    torch.set_num_threads(4)
    base = fetch()
    x, y = load(base, "test")
    idx = split(np.loadtxt(base / "test" / "subject_test.txt", dtype=int), y)
    yt = torch.from_numpy(y)
    models, feats = {}, {}
    for s in SEEDS:
        ck = torch.load(OUT / f"float_seed{s}.pt", weights_only=False)  # own file
        m = Net()
        m.load_state_dict(ck["model"])
        m.eval()
        with torch.no_grad():
            feats[s] = m.backbone(torch.from_numpy((rotate(x, "z") - ck["mean"]) / ck["std"]))
        models[s] = m
    rows = []
    for version in (1, 2):
        grid = itertools.product((1e-3, 1e-2), (1e-3, 3e-3, 1e-2), (1, 10))
        best = max(grid, key=lambda c: run(models[0], feats[0], yt, idx, version, 0, *c)[0])
        print(f"V{version} best mu, lr, q = {best}", flush=True)
        res = []
        for s in SEEDS:
            val, test = run(models[s], feats[s], yt, idx, version, s, *best)
            res.append(test)
            rows.append(dict(version=version, seed=s, mu=best[0], lr=best[1], q=best[2], val=val, test=test))
        print(f"V{version} float ZO test {np.mean(res):.1f} +/- {np.std(res, ddof=1):.1f}", flush=True)
    with open(OUT / "zo_float.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
