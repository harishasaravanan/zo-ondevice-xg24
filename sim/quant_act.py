"""Gate rerun with rounded activations: FP16 outputs, INT8 outputs with fixed scales."""
import itertools, shutil
import torch
import torch.nn.functional as F
import quant

MODE, SC = "fp16", {}
orig_run = quant.run


def q(v, key):
    if MODE == "fp16":
        return v.half().float()
    return torch.round(v / SC[key]).clamp(-128, 127) * SC[key]


def forward(p, x, version, d1):
    if version == 2:
        x = q(torch.relu(F.linear(x, p[:2048].view(32, 64), p[2048:2080])), "h")
        p = p[2080:]
    else:
        x = q(torch.relu(d1(x)), "h")
    return q(F.linear(x, p[:192].view(6, 32), p[192:]), "l")


@torch.no_grad()
def run(model, f, y, idx, version, seed, mode, cfg):
    global MODE
    MODE = mode
    h = torch.relu(model.dense1(f))
    SC["h"] = 2 * h.max().item() / 127
    SC["l"] = 2 * model.dense2(h).abs().max().item() / 127
    return orig_run(model, f, y, idx, version, seed, mode, cfg)


quant.forward, quant.run = forward, run
quant.GRIDS["int8"] += list(itertools.product((1, 2), (1e-4, 3e-4), (10, 50, 100)))
quant.GRIDS["fp16"] += list(itertools.product((1e-2, 3e-2), (3e-5, 1e-4), (5, 20, 100)))

old = open("results/gate.csv", "rb").read()
quant.main()
shutil.copy("results/gate.csv", "results/gate_rounded.csv")
open("results/gate.csv", "wb").write(old)
