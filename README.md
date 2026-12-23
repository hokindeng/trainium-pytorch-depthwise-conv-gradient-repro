# Depthwise conv with few channels: wrong weight gradient (for some shapes a wrong output too), no error

**Area:** eager and torch.compile · wrong result, no error · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** a few minutes

One `Conv2d(8, 8, 5, padding=2, groups=8)` on the device, loss `y.pow(2).mean()`, compared with CPU:

```
Conv2d(8, 8, 5, padding=2, groups=8), input 16x8x24x24, seed 0
  output        relative difference to CPU 1.2e-07
  weight.grad   relative difference to CPU 4.2e-01
  bias.grad     relative difference to CPU 2.7e-07

Conv2d(8, 8, 5, padding=2, groups=8), input 1x8x24x24, seed 0
  output        relative difference to CPU 6.7e-02
  weight.grad   relative difference to CPU 1.8e-02
  bias.grad     relative difference to CPU 2.1e-02
```

With batch 16 the output is right and the weight gradient is off by 42%. With batch 1 on the same map the forward output itself is off by 7%. A 26x26 map with batch 16, 7 channels instead of 8, or `groups=1` all match CPU to 1e-7. The wrong entries are a block of kernel positions in some of the channels (the script prints them). Nothing is raised.

This is eager mode. Wrapping the layer in `torch.compile(backend="neuron")` gives the same wrong numbers to three digits for the four shapes we tried, and `NEURON_COMPILER_OPT_LEVEL=-O2` / `-O3` does not change them.

A scan of 13,097 depthwise shapes (kernels 3, 5, 7, 9; 2 to 768 channels; maps up to 112; batch 1 to 64) found 168 with a wrong result, all with 3 to 24 channels and maps between 11 and 31, in bands that depend on the kernel, the channel count and the batch size ([table](https://github.com/hokindeng/trainium-pytorch-depthwise-conv-gradient-repro/blob/main/results/scan.md)). Some of them:

| kernel | channels | batch | maps (H = W) with a wrong gradient | relative difference |
|---|---|---|---|---|
| 5 | 8 | 1 | 14-16, 21-25 | 1.6% to 4.3% |
| 5 | 8 | 16 | 22-25 | 42% |
| 5 | 16 | 16 | 22-25 | 40% to 41% |
| 5 | 18 | 16 | 26-27 | 50% |
| 5 | 3 | 4 | 18-21 | 1.6% to 2.2% |
| 3 | 6 | 1 | 29-31 | 1.3% to 1.7% |
| 7 | 12 | 1 | 27-31 | 2.0% to 2.9% |

No shape with 32 or more channels and none of the 210 `groups=1` shapes was wrong. Three whole backbones from timm (`mobilenetv3_small_100`, `efficientnet_b0`, `convnext_atto`; batch 8, 224x224) match CPU. In the same scan a few neighbouring shapes stop with a compiler error in the backward pass instead; that is [aws-neuron/torch-neuronx#1080](https://github.com/aws-neuron/torch-neuronx/issues/1080).

## Expected

Output and gradients equal to CPU within float32 rounding (1e-6), as for the neighbouring shapes.

## Why it matters

Depthwise convolutions with few channels on small maps sit in the stems and early stages of small ConvNets and in ConvNeXt-style blocks at low resolution. The layer is trained with a wrong gradient, and for some shapes computes a wrong output, with no error in either mode.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py
python run.py 16 8 24
python run.py 8 16 23
python run.py 1 8 24
python run.py 4
python run.py 1 7
python run.py 1 8 16 5 1
python run.py 16 8 26
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (one layer, one shape, compared with CPU); `conv_probe.py` (the scanner that produced `results/scan.md`); [`results/scan.md`](results/scan.md) (the table referred to above).

## Output on trn2

```
$ python run.py 16 8 24
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(8, 8, 5, padding=2, groups=8), input 16x8x24x24, seed 0
  output        relative difference to CPU 1.2e-07
  weight.grad   relative difference to CPU 4.2e-01
  bias.grad     relative difference to CPU 2.7e-07
  weight.grad per output channel: 0.45 0.00 0.00 0.63 0.63 0.00 0.00 0.67
  channel 7, CPU:
tensor([[ 0.0252, -0.0059, -0.0205,  0.0320, -0.0318],
        [ 0.0047, -0.0087,  0.0335,  0.0137,  0.0202],
        [ 0.0151, -0.0118, -0.0117, -0.0400,  0.0219],
        [ 0.0355,  0.0307, -0.0320,  0.0004, -0.0286],
        [-0.0246, -0.0245,  0.0134, -0.0254, -0.0026]])
  channel 7, neuron:
tensor([[ 0.0252, -0.0059, -0.0205,  0.0000,  0.0000],
        [ 0.0047, -0.0087,  0.0335,  0.0000,  0.0000],
        [ 0.0151, -0.0118, -0.0117,  0.0000,  0.0000],
        [ 0.0355,  0.0307, -0.0320,  0.0000,  0.0000],
        [-0.0246, -0.0245,  0.0134,  0.0000,  0.0000]])
RESULT: BUG REPRODUCED (eager gradient differs from CPU)

$ python run.py 8 16 23
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(16, 16, 5, padding=2, groups=16), input 8x16x23x23, seed 0
  output        relative difference to CPU 1.1e-07
  weight.grad   relative difference to CPU 4.0e-01
  bias.grad     relative difference to CPU 2.8e-07
  weight.grad per output channel: 0.43 0.00 0.00 0.64 0.61 0.00 0.00 0.68 0.59 0.00 0.00 0.42 0.69 0.00 0.00 0.64
  channel 12, CPU:
tensor([[-0.0098,  0.0051, -0.0125,  0.0049,  0.0049],
        [-0.0171,  0.0032,  0.0121,  0.0085, -0.0034],
        [-0.0202, -0.0046,  0.0079, -0.0081,  0.0092],
        [ 0.0153, -0.0132, -0.0001,  0.0114, -0.0001],
        [ 0.0020,  0.0021, -0.0189,  0.0012,  0.0162]])
  channel 12, neuron:
tensor([[ 0.0000,  0.0000, -0.0125,  0.0049,  0.0049],
        [ 0.0000,  0.0000,  0.0121,  0.0085, -0.0034],
        [ 0.0000,  0.0000,  0.0079, -0.0081,  0.0092],
        [ 0.0000,  0.0000, -0.0001,  0.0114, -0.0001],
        [ 0.0000,  0.0000, -0.0189,  0.0012,  0.0162]])
RESULT: BUG REPRODUCED (eager gradient differs from CPU)

$ python run.py 1 8 24
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(8, 8, 5, padding=2, groups=8), input 1x8x24x24, seed 0
  output        relative difference to CPU 6.7e-02
  weight.grad   relative difference to CPU 1.8e-02
  bias.grad     relative difference to CPU 2.1e-02
  weight.grad per output channel: 0.01 0.00 0.00 0.03 0.03 0.00 0.00 0.03
  channel 7, CPU:
tensor([[ 0.0257, -0.0067, -0.0242,  0.0311, -0.0329],
        [ 0.0023, -0.0036,  0.0348,  0.0148,  0.0202],
        [ 0.0125, -0.0212, -0.0084, -0.0415,  0.0146],
        [ 0.0348,  0.0283, -0.0266,  0.0105, -0.0284],
        [-0.0255, -0.0214,  0.0053, -0.0222, -0.0012]])
  channel 7, neuron:
tensor([[ 0.0265, -0.0072, -0.0253,  0.0321, -0.0334],
        [ 0.0019, -0.0032,  0.0348,  0.0142,  0.0212],
        [ 0.0136, -0.0210, -0.0086, -0.0401,  0.0143],
        [ 0.0346,  0.0286, -0.0266,  0.0109, -0.0269],
        [-0.0252, -0.0210,  0.0059, -0.0210, -0.0006]])
RESULT: BUG REPRODUCED (eager gradient differs from CPU)

$ python run.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(8, 8, 5, padding=2, groups=8), input 1x8x16x16, seed 0
  output        relative difference to CPU 1.2e-07
  weight.grad   relative difference to CPU 4.3e-02
  bias.grad     relative difference to CPU 4.8e-08
  weight.grad per output channel: 0.04 0.00 0.00 0.09 0.02 0.00 0.00 0.04
  channel 3, CPU:
tensor([[ 0.0542,  0.0165, -0.0510,  0.0228, -0.0344],
        [-0.0536,  0.0613,  0.0353, -0.0486,  0.0116],
        [ 0.0066, -0.0412, -0.0182,  0.0179, -0.0478],
        [ 0.0201,  0.0451,  0.0151,  0.0243, -0.0374],
        [-0.0453,  0.0273,  0.0250, -0.0385, -0.0331]])
  channel 3, neuron:
tensor([[ 0.0542,  0.0165, -0.0510,  0.0228, -0.0344],
        [-0.0536,  0.0613,  0.0353, -0.0486,  0.0116],
        [ 0.0066, -0.0412, -0.0182,  0.0158, -0.0458],
        [ 0.0201,  0.0451,  0.0151,  0.0246, -0.0263],
        [-0.0453,  0.0273,  0.0250, -0.0322, -0.0243]])
RESULT: BUG REPRODUCED (eager gradient differs from CPU)

$ python run.py 4
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(8, 8, 5, padding=2, groups=8), input 4x8x16x16, seed 0
  output        relative difference to CPU 1.1e-07
  weight.grad   relative difference to CPU 6.1e-08
  bias.grad     relative difference to CPU 2.1e-07
RESULT: matches CPU

$ python run.py 1 7
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(7, 7, 5, padding=2, groups=7), input 1x7x16x16, seed 0
  output        relative difference to CPU 1.2e-07
  weight.grad   relative difference to CPU 7.3e-08
  bias.grad     relative difference to CPU 1.0e-07
RESULT: matches CPU

$ python run.py 1 8 16 5 1
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(8, 8, 5, padding=2, groups=1), input 1x8x16x16, seed 0
  output        relative difference to CPU 2.7e-07
  weight.grad   relative difference to CPU 3.2e-07
  bias.grad     relative difference to CPU 3.2e-07
RESULT: matches CPU

$ python run.py 16 8 26
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(8, 8, 5, padding=2, groups=8), input 16x8x26x26, seed 0
  output        relative difference to CPU 1.1e-07
  weight.grad   relative difference to CPU 8.4e-08
  bias.grad     relative difference to CPU 2.1e-07
RESULT: matches CPU
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1070](https://github.com/aws-neuron/torch-neuronx/issues/1070).

Author: Hokin Deng · License: Apache-2.0
