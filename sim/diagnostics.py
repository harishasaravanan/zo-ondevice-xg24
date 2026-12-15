"""SAD 7.3 FP32-master diagnostic and SAD 9 shifted-vs-original accuracy (simulation, V1, board settings)."""
import csv
import numpy as np, torch, torch.nn.functional as F
from adapt import split
from baseline import OUT, SEEDS, Net, fetch, load, rotate
from zo import BATCH, BETA, BUDGET, forward

MU, LR, Q = 1e-2, 1e-4, 5
r16 = lambda v: v.half().float()


@torch.no_grad()
def adapt(model, f, y, idx, seed, fp32_master):
    ad, va, te = idx
    gen = torch.Generator().manual_seed(seed)
    w = torch.cat([model.dense2.weight.flatten(), model.dense2.bias]).clone()
    w = w if fp32_master else r16(w)
    vel = torch.zeros_like(w)
    steps = BUDGET // (2 * Q * BATCH)
    acc = lambda p, i: 100 * (forward(p, f[i], 1, model.dense1).argmax(1) == y[i]).float().mean().item()
    best_w, best_val = w.clone(), acc(r16(w), va)
    for t in range(1, steps + 1):
        b = ad[torch.randint(len(ad), (BATCH,), generator=gen)]
        g = torch.zeros_like(w)
        for _ in range(Q):
            z = torch.randint(0, 2, w.shape, generator=gen).float() * 2 - 1
            lp = F.cross_entropy(forward(r16(w + MU * z), f[b], 1, model.dense1), y[b])
            lm = F.cross_entropy(forward(r16(w - MU * z), f[b], 1, model.dense1), y[b])
            g += (lp - lm) / (2 * MU) * z
        vel = BETA * vel + g / Q
        w = w - LR * vel
        if not fp32_master:
            w = r16(w)
        if t % (steps // 50) == 0:
            v = acc(r16(w), va)
            if v > best_val:
                best_val, best_w = v, w.clone()
    return r16(best_w)


def main():
    torch.set_num_threads(4)
    base = fetch()
    xtr, _ = load(base, "train")
    x, y = load(base, "test")
    idx = split(np.loadtxt(base / "test" / "subject_test.txt", dtype=int), y)
    yt = torch.from_numpy(y)
    te = idx[2]
    rows = []
    for s in SEEDS:
        ck = torch.load(OUT / f"float_seed{s}.pt", weights_only=False)
        m = Net(); m.load_state_dict(ck["model"]); m.eval()
        prep = lambda v: torch.from_numpy(((v - ck["mean"]) / ck["std"]).astype(np.float32))
        with torch.no_grad():
            scale = m.backbone(prep(xtr)).max().item() / 127
            q = lambda a: torch.round(a / scale).clamp(0, 127) * scale
            fs = q(m.backbone(prep(rotate(x, "z"))))
            fo = q(m.backbone(prep(x)))
        w0 = r16(torch.cat([m.dense2.weight.flatten(), m.dense2.bias]).detach())
        acc = lambda w, f: 100 * (forward(w, f[te], 1, m.dense1).argmax(1) == yt[te]).float().mean().item()
        row = dict(seed=s, none_shift=acc(w0, fs), none_orig=acc(w0, fo))
        for name, fp32 in (("fp16", False), ("fp32master", True)):
            w = adapt(m, fs, yt, idx, s, fp32)
            row[f"{name}_shift"], row[f"{name}_orig"] = acc(w, fs), acc(w, fo)
        print(row, flush=True)
        rows.append(row)
    with open(OUT / "diagnostics.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)
    for k in rows[0]:
        if k != "seed":
            v = [r[k] for r in rows]
            print(f"{k}: {np.mean(v):.2f} +/- {np.std(v, ddof=1):.2f}")


if __name__ == "__main__":
    main()
