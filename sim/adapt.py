"""Exact-gradient recovery ceiling when only the dense layers adapt."""
import copy, csv
import numpy as np
import torch
from torch import nn
from baseline import OUT, SEEDS, Net, accuracy, fetch, load, rotate


def split(subject, y):
    """Contiguous 50/20/30 blocks per (subject, activity); drop boundary windows."""
    parts = ([], [], [])
    for s in np.unique(subject):
        for c in np.unique(y):
            i = np.where((subject == s) & (y == c))[0]
            a, b = int(0.5 * len(i)), int(0.7 * len(i))
            for part, chunk in zip(parts, (i[:a], i[a + 1:b], i[b + 1:])):
                part.extend(chunk)
    return [torch.tensor(p) for p in parts]


def main():
    torch.set_num_threads(4)
    base = fetch()
    x, y = load(base, "test")
    subject = np.loadtxt(base / "test" / "subject_test.txt", dtype=int)
    ad, va, te = split(subject, y)
    yt = torch.from_numpy(y)
    rows = []
    for seed in SEEDS:
        ck = torch.load(OUT / f"float_seed{seed}.pt", weights_only=False)  # own file
        model = Net()
        model.load_state_dict(ck["model"])
        model.eval()
        for axis in "xyz":
            xr = torch.from_numpy((rotate(x, axis) - ck["mean"]) / ck["std"])
            with torch.no_grad():
                f = model.backbone(xr)
            for version in (1, 2):
                torch.manual_seed(seed)
                head = nn.Sequential(copy.deepcopy(model.dense1), nn.ReLU(), copy.deepcopy(model.dense2))
                params = head[2].parameters() if version == 1 else head.parameters()
                opt = torch.optim.Adam(params, lr=1e-3)
                before = accuracy(head, f[te], yt[te])
                best_val, best_test = accuracy(head, f[va], yt[va]), before
                for _ in range(100):
                    head.train()
                    for b in ad[torch.randperm(len(ad))].split(32):
                        head.zero_grad()
                        nn.functional.cross_entropy(head(f[b]), yt[b]).backward()
                        opt.step()
                    v = accuracy(head, f[va], yt[va])
                    if v > best_val:
                        best_val, best_test = v, accuracy(head, f[te], yt[te])
                rows.append({"seed": seed, "axis": axis, "version": version,
                             "before": before, "after": best_test})
    with open(OUT / "adapt_ceiling.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("split sizes", len(ad), len(va), len(te))
    for axis in "xyz":
        for version in (1, 2):
            r = [q for q in rows if q["axis"] == axis and q["version"] == version]
            print(f"rot_{axis} V{version}: {np.mean([q['before'] for q in r]):.1f} -> "
                  f"{np.mean([q['after'] for q in r]):.1f}")


if __name__ == "__main__":
    main()
