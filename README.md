# OverTorch

**OverTorch: Pattern-Aware Activation Management for Deep Learning Training on HPC Systems**<br>
**(Submitted CCGrid'27)**

## Overview

A single large input can generate more activations than a GPU can hold, even when the model parameters fit. OverTorch extends PyTorch 2.6.0 to manage the activations that autograd saves for the backward pass. It uses activation size to decide what to offload and the observed backward access order to decide what to keep or restore ahead of use.

## Key features

- **Selective activation offloading.** Small activations stay on the GPU. Eligible larger activations can move to host memory through reusable pinned buffers, with dedicated CUDA streams allowing copies to overlap computation.
- **Pattern-aware prefetching.** OverTorch records the order in which backward operators request activations during the first epoch. In later epochs, it uses this order to start restoring upcoming activations before their consumers need them.
- **GPU activation retention.** OverTorch keeps activations needed early in the backward pass in their original GPU storage. This avoids a host round trip at the forward–backward boundary, where little computation is available to hide a transfer.

## Evaluation

The paper evaluates Pangu-Weather on ERA5 weather data at 0.25° resolution (721 × 1440 grid points), using two NVIDIA A100 80 GB GPUs per node. The table reports the largest speedup over each baseline across 1–64 nodes (2–128 GPUs), measured by second-epoch runtime.

| Baseline | Maximum speedup |
| --- | ---: |
| PyTorch native activation offloading | 2.08× |
| PyTorch activation recomputation | 1.64× |
| TorchTitan activation recomputation component | 1.15× |
| CUDA Unified Virtual Memory | 9.01× |

## Installation

Build this repository on Linux with Python 3.9 or later, a C++17 compiler, and a CUDA toolkit and cuDNN compatible with PyTorch 2.6.0. From the repository root, run the following commands in a dedicated Python environment.

```bash
python -m pip install wheel -r requirements.txt
USE_CUDA=1 PYTORCH_BUILD_VERSION=2.6.0+overtorch PYTORCH_BUILD_NUMBER=1 \
  python -m pip install --no-build-isolation -v .
```

## Usage

In your PyTorch training script, wrap each complete training step in `overtorch.iteration`. The example assumes the model and batches are already on the GPU. Epoch indices start at zero. For distributed training, set the local CUDA device for each process before entering the loop.

```python
import overtorch

for epoch in range(num_epochs):
    for inputs, targets in train_loader:
        with overtorch.iteration(epoch):
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
```

Run your script from its own directory, outside the PyTorch source tree. Dynamic mode selects settings once per device after the first iteration, using the observed activation sizes and available memory.

```bash
overtorch --mode dynamic -- python train.py
```

For fixed settings, use manual mode. This example sets the minimum offload size to 96 MiB and the prefetch window to two backward requests. Memory options take integer bytes.

```bash
overtorch --mode manual --offload-threshold-bytes 100663296 --prefetch-window 2 -- python train.py
```

The [autograd implementation](torch/csrc/autograd/saved_variable.cpp) handles activation placement and transfers. The [Python runtime](overtorch/_runtime.py) exposes the training-step context, and the [configuration module](overtorch/_config.py) defines all six settings and their defaults.
