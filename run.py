"""Eager mode: the weight gradient of one depthwise convolution is wrong for one input shape (no error).

    python run.py [BATCH=1] [CHANNELS=8] [MAP=16] [KERNEL=5] [GROUPS=CHANNELS] [SEED=0]

Conv2d(8, 8, 5, padding=2, groups=8) on a 1 x 8 x 16 x 16 input: the output matches CPU, the weight
gradient does not. Other batch sizes, channel counts, map sizes and kernel sizes match.
"""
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

a = [int(v) for v in sys.argv[1:]]
batch, ch, size, k = (a + [1, 8, 16, 5][len(a):])[:4]
groups = a[4] if len(a) > 4 else ch
seed = a[5] if len(a) > 5 else 0


def step(device):
    torch.manual_seed(seed)
    conv = torch.nn.Conv2d(ch, ch, k, padding=k // 2, groups=groups).to(device)
    x = torch.randn(batch, ch, size, size, generator=torch.Generator().manual_seed(seed + 1)).to(device)
    y = conv(x)
    y.pow(2).mean().backward()
    return y.detach().cpu(), conv.weight.grad.cpu(), conv.bias.grad.cpu()


rel = lambda u, v: float((u - v).norm() / v.norm())
print(versions())
(y0, w0, b0), (y1, w1, b1) = step("cpu"), step("neuron")
print(f"Conv2d({ch}, {ch}, {k}, padding={k // 2}, groups={groups}), input {batch}x{ch}x{size}x{size}, seed {seed}")
print(f"  output        relative difference to CPU {rel(y1, y0):.1e}")
print(f"  weight.grad   relative difference to CPU {rel(w1, w0):.1e}")
print(f"  bias.grad     relative difference to CPU {rel(b1, b0):.1e}")
if rel(w1, w0) > 1e-3:
    per_channel = [(w1[c] - w0[c]).norm().item() / w0[c].norm().item() for c in range(w0.size(0))]
    print("  weight.grad per output channel: " + " ".join(f"{v:.2f}" for v in per_channel))
    c = max(range(len(per_channel)), key=per_channel.__getitem__)
    print(f"  channel {c}, CPU:\n{w0[c, 0]}\n  channel {c}, neuron:\n{w1[c, 0]}")
bad = max(rel(y1, y0), rel(w1, w0), rel(b1, b0)) > 1e-3
print("RESULT:", "BUG REPRODUCED (eager gradient differs from CPU)" if bad else "matches CPU")
