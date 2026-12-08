"""Float baseline on UCI HAR and accuracy drop under 90-degree sensor rotation."""
import csv, io, subprocess, urllib.request, zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
CHANNELS = [f"{s}_{a}" for s in ("body_acc", "body_gyro", "total_acc") for a in "xyz"]
SEEDS, EPOCHS, BATCH = range(5), 20, 64


def fetch():
    base = RAW / "UCI HAR Dataset"
    if base.exists():
        return base
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / "har.zip"
    if not archive.exists():
        part = RAW / "har.zip.part"
        urllib.request.urlretrieve(URL, part)
        part.rename(archive)
    with zipfile.ZipFile(archive) as z:
        inner = [n for n in z.namelist() if n.endswith("UCI HAR Dataset.zip")]
        if inner:  # archive may nest a second zip
            with zipfile.ZipFile(io.BytesIO(z.read(inner[0]))) as nested:
                nested.extractall(RAW)
        else:
            z.extractall(RAW)
    return base


def load(base, split):
    folder = base / split / "Inertial Signals"
    x = np.stack([np.loadtxt(folder / f"{c}_{split}.txt", dtype=np.float32) for c in CHANNELS], axis=1)
    y = np.loadtxt(base / split / f"y_{split}.txt", dtype=np.int64) - 1
    return x, y  # x: (N, 9, 128)


def rotate(x, axis):
    """Rotate every 3-axis group by +90 degrees about one axis (raw values)."""
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    out = x.copy()
    for g in (0, 3, 6):
        out[:, g + i] = -x[:, g + j]
        out[:, g + j] = x[:, g + i]
    return out


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(9, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(4),
            nn.Flatten(), nn.Linear(32 * 8, 64), nn.ReLU())
        self.dense1 = nn.Linear(64, 32)
        self.dense2 = nn.Linear(32, 6)

    def forward(self, x):
        return self.dense2(torch.relu(self.dense1(self.backbone(x))))


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    return 100 * (model(x).argmax(1) == y).float().mean().item()


def main():
    torch.set_num_threads(4)
    base = fetch()
    xtr, ytr = load(base, "train")
    xte, yte = load(base, "test")
    mean = xtr.mean(axis=(0, 2), keepdims=True)
    std = xtr.std(axis=(0, 2), keepdims=True) + 1e-8
    prep = lambda a: torch.from_numpy((a - mean) / std)
    xtr_t, ytr_t, yte_t = prep(xtr), torch.from_numpy(ytr), torch.from_numpy(yte)
    tests = {"original": prep(xte), **{f"rot_{a}": prep(rotate(xte, a)) for a in "xyz"}}

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    OUT.mkdir(exist_ok=True)
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Net()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(EPOCHS):
            model.train()
            for idx in torch.randperm(len(ytr_t)).split(BATCH):
                opt.zero_grad()
                nn.functional.cross_entropy(model(xtr_t[idx]), ytr_t[idx]).backward()
                opt.step()
        acc = {k: accuracy(model, v, yte_t) for k, v in tests.items()}
        print(seed, {k: round(v, 2) for k, v in acc.items()}, flush=True)
        rows.append({"seed": seed, "git_commit": commit, **acc})
        torch.save({"model": model.state_dict(), "mean": mean, "std": std}, OUT / f"float_seed{seed}.pt")

    with open(OUT / "baseline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for k in tests:
        v = np.array([r[k] for r in rows])
        print(f"{k:9s} {v.mean():.2f} +/- {v.std(ddof=1):.2f}")


if __name__ == "__main__":
    main()
