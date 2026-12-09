"""Gate: FP16 vs INT8 weight storage under ZO on rot_z.
Approximations: activations/logits inside the trained part and INT8-mode biases stay float
(optimistic for INT8); backbone is float with INT8-rounded output features."""
import csv, itertools
import numpy as np
import torch
import torch.nn.functional as F
from adapt import split
from baseline import OUT, SEEDS, Net, fetch, load, rotate
from zo import BATCH, BETA, BUDGET, forward

GRIDS = {  # (mu for fp16 | range headroom for int8, lr, q): 12 configs each
    "fp16": list(itertools.product((1e-3, 1e-2), (1e-4, 3e-4, 1e-3), (10, 50))),
    "int8": list(itertools.product((1, 2), (1e-3, 1e-2, 1e-1), (10, 50))),
}


@torch.no_grad()
def run(model, f, y, idx, version, seed, mode, cfg):
    a, lr, q = cfg
    ad, va, te = idx
    gen = torch.Generator().manual_seed(seed)
    layers = [model.dense2] if version == 1 else [model.dense1, model.dense2]
    w = torch.cat([t.flatten() for l in layers for t in (l.weight, l.bias)]).clone()
    if mode == "int8":
        step, mask = [], []
        for l in layers:
            s = l.weight.abs().max().item() * a / 127
            n = l.weight.numel() + l.bias.numel()
            step += [s] * n
            mask += [True] * l.weight.numel() + [False] * l.bias.numel()
        mu, mask = torch.tensor(step), torch.tensor(mask)
        store = lambda v: torch.where(mask, torch.round(v / mu).clamp(-127, 127) * mu, v)
    else:
        mu, mask = a, torch.ones_like(w, dtype=torch.bool)
        store = lambda v: v.half().float()
    w = store(w)
    vel = torch.zeros_like(w)
    acc = lambda i: 100 * (forward(w, f[i], version, model.dense1).argmax(1) == y[i]).float().mean().item()
    loss = lambda p, b: F.cross_entropy(forward(p, f[b], version, model.dense1), y[b])
    steps = BUDGET // (2 * q * BATCH)
    best_val, best_test, unchanged = acc(va), acc(te), 0.0
    for t in range(1, steps + 1):
        b = ad[torch.randint(len(ad), (BATCH,), generator=gen)]
        g = torch.zeros_like(w)
        for _ in range(q):
            z = torch.randint(0, 2, w.shape, generator=gen).float() * 2 - 1
            g += (loss(store(w + mu * z), b) - loss(store(w - mu * z), b)) / (2 * mu) * z
        vel = BETA * vel + g / q
        new = store(w - lr * vel)
        unchanged += (new == w)[mask].float().mean().item()
        w = new
        if t % max(1, steps // 50) == 0:
            v = acc(va)
            if v > best_val:
                best_val, best_test = v, acc(te)
    return best_val, best_test, 100 * unchanged / steps


def main():
    torch.set_num_threads(4)
    base = fetch()
    xtr, _ = load(base, "train")
    x, y = load(base, "test")
    idx = split(np.loadtxt(base / "test" / "subject_test.txt", dtype=int), y)
    yt = torch.from_numpy(y)
    data = {}
    for s in SEEDS:
        ck = torch.load(OUT / f"float_seed{s}.pt", weights_only=False)  # own file
        m = Net()
        m.load_state_dict(ck["model"])
        m.eval()
        prep = lambda v: torch.from_numpy((v - ck["mean"]) / ck["std"])
        with torch.no_grad():
            scale = m.backbone(prep(xtr)).max().item() / 127
            feat = m.backbone(prep(rotate(x, "z")))
        data[s] = (m, torch.round(feat / scale).clamp(0, 127) * scale)
    rows = []
    for version in (1, 2):
        mean = {}
        for mode, grid in GRIDS.items():
            scores = {c: np.mean([run(*data[s], yt, idx, version, s, mode, c)[0] for s in (0, 1)])
                      for c in grid}
            best = max(scores, key=scores.get)
            res = [run(*data[s], yt, idx, version, s, mode, best) for s in SEEDS]
            test = [r[1] for r in res]
            mean[mode] = np.mean(test)
            print(f"V{version} {mode} best={best} test {mean[mode]:.1f} +/- {np.std(test, ddof=1):.1f} "
                  f"unchanged updates {np.mean([r[2] for r in res]):.0f}%", flush=True)
            rows += [dict(version=version, mode=mode, seed=s, a=best[0], lr=best[1], q=best[2], test=t)
                     for s, t in zip(SEEDS, test)]
        print(f"== V{version} FP16 - INT8 = {mean['fp16'] - mean['int8']:.1f} points", flush=True)
    with open(OUT / "gate.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
