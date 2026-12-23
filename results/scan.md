# Depthwise convolution in eager mode: where the result is wrong

`conv_probe.py` (`wide`, `scan`, `grid`): one `Conv2d` on a random input, loss `y.pow(2).mean()`, forward output and weight gradient compared with CPU. "Wrong" means a relative difference above 1e-3; correct cases are at 1e-6 or below.

- depthwise and grouped convolutions: 13,097 shapes run, 168 wrong, 16 stopped by a compiler error
- ordinary convolutions (`groups=1`): 210 shapes run, 0 wrong

A `*` after a map size means the forward output is wrong as well (measured only in the `wide` runs).

## Depthwise, stride 1, padding k//2

| kernel | channels | batch | map sizes (H = W) with a wrong result | weight gradient off by | map sizes tested |
|---|---|---|---|---|---|
| 3 | 3 | 2 | 29-31 (output too: 29-31) | 1.5% to 2.0% | 8-40 |
| 3 | 6 | 1 | 29-31 | 1.3% to 1.7% | 6-40 |
| 5 | 3 | 2 | 18-22 (output too: 18-22) | 1.8% to 2.7% | 8-40 |
| 5 | 3 | 3 | 18-21, 27 (output too: 18-21, 27) | 1.8% to 2.6% | 8-40 |
| 5 | 3 | 4 | 18-21 (output too: 18-21) | 1.6% to 2.2% | 8-40 |
| 5 | 4 | 2 | 26-27 (output too: 26-27) | 2.2% to 2.4% | 8-40 |
| 5 | 4 | 3 | 26-31 (output too: 26-31) | 1.5% to 2.2% | 8-40 |
| 5 | 5 | 2 | 11-12, 17-20 (output too: 11-12, 17-20) | 1.5% to 5.1% | 8-40 |
| 5 | 6 | 1 | 18-25 (output too: 18-25) | 2.0% to 3.4% | 6-40 |
| 5 | 6 | 2 | 18-21 (output too: 18-21) | 2.0% to 2.7% | 6-40 |
| 5 | 8 | 1 | 14-16, 21-25 (output too: 21-25) | 1.6% to 4.3% | 6-40 |
| 5 | 8 | 2 | 14-15 | 2.2% to 3.8% | 6-40 |
| 5 | 8 | 3 | 14-15 | 3.0% to 3.2% | 8-40 |
| 5 | 8 | 16 | 22-25 | 42% | 6-40 |
| 5 | 10 | 1 | 17-18 | 2.2% to 2.5% | 6-40 |
| 5 | 10 | 2 | 17-18 | 1.9% to 2.1% | 6-40 |
| 5 | 10 | 3 | 16-17 | 1.8% to 1.9% | 8-40 |
| 5 | 12 | 1 | 27-31 (output too: 27-31) | 1.5% to 2.4% | 6-40 |
| 5 | 16 | 1 | 23-25 | 1.7% to 1.9% | 6-40, 56, 112 |
| 5 | 16 | 8 | 22-24 | 40% | 6-40, 56, 112 |
| 5 | 16 | 16 | 22-25 | 40% to 41% | 6-40 |
| 5 | 18 | 1 | 26-28 | 1.9% to 2.1% | 8-40, 48, 56 |
| 5 | 18 | 8 | 26 | 50% | 8-40 |
| 5 | 18 | 16 | 26-27 | 50% | 8-40 |
| 5 | 24 | 1 | 31 | 1.6% | 6-40, 56, 112 |
| 5 | 24 | 8 | 31 | 51% | 7-40, 56, 112 |
| 7 | 6 | 1 | 18-19 | 3.9% to 4.4% | 6-40 |
| 7 | 8 | 1 | 21-24 | 1.8% to 2.8% | 6-40 |
| 7 | 10 | 1 | 23-27 | 1.3% to 2.5% | 6-40 |
| 7 | 12 | 1 | 27-31 | 2.0% to 2.9% | 6-40 |

### Coverage

| kernel | batch | shapes run | wrong | compiler error |
|---|---|---|---|---|
| 3 | 1 | 764 | 3 | 0 |
| 3 | 2 | 439 | 3 | 4 |
| 3 | 3 | 76 | 0 | 0 |
| 3 | 4 | 47 | 0 | 0 |
| 3 | 8 | 295 | 0 | 0 |
| 3 | 16 | 188 | 0 | 0 |
| 3 | 32 | 66 | 0 | 0 |
| 3 | 64 | 34 | 0 | 0 |
| 5 | 1 | 1304 | 30 | 0 |
| 5 | 2 | 1136 | 21 | 0 |
| 5 | 3 | 1107 | 15 | 0 |
| 5 | 4 | 1123 | 4 | 0 |
| 5 | 8 | 1136 | 5 | 1 |
| 5 | 16 | 1075 | 10 | 0 |
| 5 | 32 | 1074 | 0 | 0 |
| 5 | 64 | 1096 | 0 | 0 |
| 7 | 1 | 544 | 16 | 0 |
| 7 | 2 | 79 | 0 | 0 |
| 7 | 4 | 52 | 0 | 0 |
| 7 | 8 | 31 | 0 | 0 |
| 7 | 16 | 38 | 0 | 0 |
| 7 | 32 | 31 | 0 | 0 |
| 7 | 64 | 14 | 0 | 0 |
| 9 | 1 | 79 | 0 | 0 |
| 9 | 2 | 16 | 0 | 0 |
| 9 | 4 | 22 | 0 | 0 |
| 9 | 8 | 16 | 0 | 0 |
| 9 | 16 | 15 | 0 | 0 |
| 9 | 32 | 17 | 0 | 0 |
| 9 | 64 | 13 | 0 | 0 |

Channels run: 1-32, 36, 40, 48, 64, 72, 96, 120, 128, 144, 192, 240, 256, 384, 768. Map sizes run: 2-40, 44, 48, 52, 56, 64, 72, 80, 96, 112.

## Variants

| variant | kernel | channels | batch | map sizes with a wrong result | weight gradient off by | map sizes tested |
|---|---|---|---|---|---|---|
| 6→12 channels | 5 | 6 | 1 | 17-30 (output too: 17-30) | 1.8% to 3.8% | 12-32 |
| 8→16 channels | 5 | 8 | 1 | 24-26 (output too: 24-26) | 2.5% to 4.0% | 12-26 |
| H×(H+8) map | 5 | 6 | 1 | 18-23 (output too: 18-23) | 2.2% to 3.3% | 12-32 |
| H×(H+8) map | 5 | 8 | 1 | 13-23 (output too: 13-23) | 1.5% to 5.5% | 12-31 |
| H×(H+8) map | 5 | 16 | 1 | 21-23 | 1.5% to 2.4% | 12-32 |
| H×(H+8) map | 5 | 16 | 16 | 21-23 (output too: 21-23) | 40% to 41% | 12-32 |
| no bias | 5 | 6 | 1 | 18-22 (output too: 18-22) | 2.0% to 3.4% | 12-32 |
| no bias | 5 | 8 | 1 | 14-16, 21-25 (output too: 21-25) | 1.6% to 4.1% | 12-32 |
| no bias | 5 | 16 | 1 | 23-25 | 1.7% to 1.8% | 12-32 |
| no bias | 5 | 16 | 16 | 22-25 | 40% to 41% | 12-32 |
| stride=2 | 5 | 6 | 1 | 24 | 2.5% | 12-36 |

Shapes run per variant: 16→32 channels: 31; 6→12 channels: 42; 8→16 channels: 15; H×(H+8) map: 106; groups=2: 39; groups=4: 42; groups=8: 42; no bias: 108; padding=0: 147; stride=2: 703.

Variants with no wrong values: 16→32 channels; groups=2; groups=4; groups=8; padding=0.

## Compiler errors (eager mode, raised from the backward pass)

| variant | kernel | channels | batch | map sizes | message |
|---|---|---|---|---|---|
| stride 1 | 3 | 5 | 2 | 11-14 | `NCC_IBCG901: BIRCodeGenLoop assertion error: Too many strides! …` |
| stride 1 | 5 | 17 | 8 | 36 | `aten::convolution_backward: [F139] neuronx-cc terminated abnormally` |
| stride=2 | 3 | 6 | 1 | 38, 40, 42, 44 | `NCC_IBCG901: BIRCodeGenLoop assertion error: Too many strides! …` |
| stride=2 | 3 | 8 | 1 | 30, 32, 34, 36, 38, 40, 42 | `NCC_IBCG901: BIRCodeGenLoop assertion error: Too many strides! …` |
