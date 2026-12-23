"""Convolution shapes in eager mode on the neuron device: forward + backward against CPU.

    python conv_probe.py depthwise BATCH     # depthwise k x k convolutions over channels / map sizes
    python conv_probe.py one BATCH CHANNELS MAP KERNEL [same|PAD] [INPUT_GRAD 0|1] [SEED]   # a single depthwise convolution
    python conv_probe.py scan BATCH CHANNELS [GROUPS] [KERNELS]   # one convolution, every map size 6..40, kernels 5,3,7
    python conv_probe.py grid BATCH KERNEL CH1,CH2,... MAP1,MAP2,...   # depthwise, every combination
    python conv_probe.py wide BATCH KERNEL CHANNELS MAPS [stride=1] [mult=1] [groups=CH] [dw=0] [pad=K//2] [bias=1]   # e.g. wide 16 5 6-16 14-31; output and weight gradient reported separately
    python conv_probe.py convmixer BATCH     # ConvMixer (patch embedding, then depthwise k x k with a residual + pointwise 1x1)
"""
import json
import re
import sys

import torch
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"


def short(e):
    msg = " ".join(str(e).split())
    hit = re.search(r"NCC_[A-Z]+\d+[^-]{0,160}", msg)
    return f"{type(e).__name__}: {hit.group(0) if hit else msg[:240]}"


def check(make, shape, seed=0, input_grad=True):
    torch.manual_seed(seed)
    ref = make()
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    xr = x.clone().requires_grad_(input_grad)
    ref(xr).pow(2).mean().backward()
    g_ref = torch.cat([p.grad.flatten() for p in ref.parameters()] + ([xr.grad.flatten()] if input_grad else []))
    torch.manual_seed(seed)
    net = make().to("neuron")
    xd = x.clone().to("neuron").requires_grad_(input_grad)
    try:
        net(xd).pow(2).mean().backward()
        g = torch.cat([p.grad.cpu().flatten() for p in net.parameters()] + ([xd.grad.cpu().flatten()] if input_grad else []))
        rel = float((g - g_ref).norm() / g_ref.norm())
        return "ok" if rel < 1e-3 else f"WRONG gradient (rel {rel:.1e})"
    except Exception as e:  # noqa: BLE001
        return short(e)


def detail(make, shape, seed=0):
    """Like check(), but reports the forward output and the weight gradient separately."""
    torch.manual_seed(seed)
    ref = make()
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    y_ref = ref(x)
    y_ref.pow(2).mean().backward()
    torch.manual_seed(seed)
    net = make().to("neuron")
    try:
        y = net(x.to("neuron"))
        y.pow(2).mean().backward()
        rel = lambda a, b: float(f"{float((a.detach().cpu() - b.detach()).norm() / b.detach().norm()):.2e}")
        return {"out": rel(y, y_ref), "wgrad": rel(net.weight.grad, ref.weight.grad)}
    except Exception as e:  # noqa: BLE001
        return {"error": short(e)}


def span(text):
    """"6,8,12-16" -> [6, 8, 12, 13, 14, 15, 16]"""
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


def convmixer(dim=64, depth=6, kernel=9, patch=7):
    """ConvMixer as in "Patches Are All You Need?": patch embedding, then depth x (depthwise k x k
    with a residual, pointwise 1x1), BatchNorm + ReLU after every convolution, global max pooling."""

    class ConvMixer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            unit = lambda conv: torch.nn.Sequential(conv, torch.nn.BatchNorm2d(dim), torch.nn.ReLU())
            self.stem = unit(torch.nn.Conv2d(3, dim, patch, patch))
            self.depthwise = torch.nn.ModuleList(unit(torch.nn.Conv2d(dim, dim, kernel, groups=dim, padding="same")) for _ in range(depth))
            self.pointwise = torch.nn.ModuleList(unit(torch.nn.Conv2d(dim, dim, 1)) for _ in range(depth))
            self.head = torch.nn.Linear(dim, 10)

        def forward(self, x):
            x = self.stem(x)
            for a, b in zip(self.depthwise, self.pointwise):
                x = b(x + a(x))
            return self.head(torch.amax(x, dim=(2, 3)))

    return ConvMixer()


if __name__ == "__main__":
    kind, batch = sys.argv[1], int(sys.argv[2])
    print(versions(), flush=True)
    if kind == "depthwise":
        for ch in (8, 16, 32, 64, 256):
            for size in (8, 16, 32):
                for k in (3, 5, 7, 9):
                    r = check(lambda: torch.nn.Conv2d(ch, ch, k, padding=k // 2, groups=ch), (batch, ch, size, size))
                    print("CONV", json.dumps({"kind": "depthwise", "batch": batch, "channels": ch, "map": size, "kernel": k, "result": r}), flush=True)
    elif kind == "one":  # python conv_probe.py one BATCH CHANNELS MAP KERNEL [same|int] [input_grad 0|1] [seed]
        ch, size, k = (int(a) for a in sys.argv[3:6])
        pad = sys.argv[6] if len(sys.argv) > 6 else "same"
        pad = pad if pad == "same" else int(pad)
        ig = bool(int(sys.argv[7])) if len(sys.argv) > 7 else False
        seed = int(sys.argv[8]) if len(sys.argv) > 8 else 0
        r = check(lambda: torch.nn.Conv2d(ch, ch, k, padding=pad, groups=ch), (batch, ch, size, size), seed=seed, input_grad=ig)
        print("CONV", json.dumps({"kind": "depthwise", "batch": batch, "channels": ch, "map": size, "kernel": k, "padding": pad, "input_grad": ig, "seed": seed, "result": r}), flush=True)
    elif kind == "scan":  # python conv_probe.py scan BATCH CHANNELS [GROUPS] [KERNELS]: every map size 6..40
        ch = int(sys.argv[3])
        groups = int(sys.argv[4]) if len(sys.argv) > 4 else ch
        kernels = [int(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else [5, 3, 7]
        for k in kernels:
            for size in range(6, 41):
                r = check(lambda: torch.nn.Conv2d(ch, ch, k, padding=k // 2, groups=groups), (batch, ch, size, size), input_grad=False)
                print("CONV", json.dumps({"kind": "scan", "batch": batch, "channels": ch, "groups": groups, "map": size, "kernel": k, "result": r}), flush=True)
    elif kind == "wide":  # python conv_probe.py wide BATCH KERNEL CHANNELS MAPS [stride=1] [mult=1] [groups=CH] [dw=0] [pad=K//2] [bias=1]
        k = int(sys.argv[3])
        opt = {"stride": 1, "mult": 1, "groups": 0, "dw": 0, "pad": k // 2, "bias": 1}
        opt.update((a.split("=")[0], int(a.split("=")[1])) for a in sys.argv[6:])
        for ch in span(sys.argv[4]):
            for size in span(sys.argv[5]):
                groups = opt["groups"] or ch
                make = lambda: torch.nn.Conv2d(ch, ch * opt["mult"], k, stride=opt["stride"], padding=opt["pad"], groups=groups, bias=bool(opt["bias"]))
                r = detail(make, (batch, ch, size, size + opt["dw"]))
                print("CONV", json.dumps({"kind": "wide", "batch": batch, "channels": ch, "groups": groups, "map": size, "kernel": k, **{a: b for a, b in opt.items() if a != "groups"}, **r}), flush=True)
    elif kind == "grid":  # python conv_probe.py grid BATCH KERNEL CH1,CH2,... MAP1,MAP2,...: depthwise, every combination
        k = int(sys.argv[3])
        for ch in (int(v) for v in sys.argv[4].split(",")):
            for size in (int(v) for v in sys.argv[5].split(",")):
                r = check(lambda: torch.nn.Conv2d(ch, ch, k, padding=k // 2, groups=ch), (batch, ch, size, size), input_grad=False)
                print("CONV", json.dumps({"kind": "grid", "batch": batch, "channels": ch, "groups": ch, "map": size, "kernel": k, "result": r}), flush=True)
    else:
        for dim, depth, kernel, patch, img in ((64, 6, 9, 7, 224), (64, 6, 9, 7, 112), (64, 6, 9, 2, 32), (64, 6, 3, 2, 32), (16, 2, 3, 2, 32), (256, 8, 9, 7, 224)):
            r = check(lambda: convmixer(dim, depth, kernel, patch), (batch, 3, img, img))
            print("CONV", json.dumps({"kind": "convmixer", "batch": batch, "dim": dim, "depth": depth, "kernel": kernel, "patch": patch, "img": img, "result": r}), flush=True)
