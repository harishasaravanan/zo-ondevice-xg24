"""Wider float ZO search on rot_z; selects on validation accuracy over 2 seeds."""
import csv, itertools
import numpy as np
import torch
from adapt import split
from baseline import OUT, SEEDS, Net, fetch, load, rotate
from zo import run


def main():
    torch.set_num_threads(4)
    base = fetch()
    x, y = load(base, "test")
    idx = split(np.loadtxt(base / "test" / "subject_test.txt", dtype=int), y)
    yt = torch.from_numpy(y)
    data = {}
    for s in SEEDS:
        ck = torch.load(OUT / f"float_seed{s}.pt", weights_only=False)  # own file
        m = Net()
        m.load_state_dict(ck["model"])
        m.eval()
        with torch.no_grad():
            data[s] = (m, m.backbone(torch.from_numpy((rotate(x, "z") - ck["mean"]) / ck["std"])))
    rows = []
    for version in (1, 2):
        scores = {}
        for c in itertools.product((1e-3, 1e-2), (3e-5, 1e-4, 3e-4, 1e-3), (10, 50)):
            scores[c] = np.mean([run(*data[s], yt, idx, version, s, *c)[0] for s in (0, 1)])
            print(f"V{version} mu={c[0]} lr={c[1]} q={c[2]} val={scores[c]:.1f}", flush=True)
        best = max(scores, key=scores.get)
        test = [run(*data[s], yt, idx, version, s, *best)[1] for s in SEEDS]
        print(f"== V{version} best {best}: test {np.mean(test):.1f} +/- {np.std(test, ddof=1):.1f}", flush=True)
        rows += [dict(version=version, seed=s, mu=best[0], lr=best[1], q=best[2], test=t)
                 for s, t in zip(SEEDS, test)]
    with open(OUT / "zo_float_tuned.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
