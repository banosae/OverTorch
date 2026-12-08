# OverTorch

**OverTorch: Pattern-Aware Activation Management for Deep Learning Training on HPC Systems**<br>
(Submitted CCGrid'27)

## Overview

OverTorch is an activation management framework for training with large input samples on HPC systems. A single input can generate more intermediate activations than the GPU can hold, even when the model parameters fit. OverTorch coordinates which activations to keep on the GPU, which to offload to host memory, and when to restore them for the backward pass.

OverTorch extends the C++ autograd engine of **PyTorch 2.6.0**. On Pangu-Weather with ERA5 inputs (0.25° resolution, 721 × 1440 grid points), we evaluate OverTorch on **1–64 nodes (2–128 NVIDIA A100 GPUs)**. Across these configurations, OverTorch achieves second-epoch speedups of up to **2.08×** over native PyTorch activation offloading, **1.15×** over TorchTitan's activation recomputation component, **1.64×** over PyTorch activation recomputation, and **9.01×** over CUDA Unified Virtual Memory.

## Key Features

- **Selective Activation Offloading** keeps small activations on the GPU and offloads eligible larger activations to host memory.
- **Asynchronous Transfers** use dedicated CUDA streams and reusable pinned host buffers to overlap copies with computation.
- **Pattern-Aware Activation Scheduling** uses the observed backward request order to prefetch offloaded activations and retain those needed early in the backward pass.
- **Dynamic Resource Control** selects settings after the first training iteration based on observed activation sizes and available memory.

## Modified Components

- **Memory–Transfer-Aware Selective Activation Offloading (§III-A)** applies a size threshold to individual saved activations during the forward pass.
- **Asynchronous Transfer Pipeline (§III-B)** coordinates device-to-host and host-to-device copies with CUDA events.
- **Pattern-Aware Activation Scheduling (§III-C)** records backward requests during the first epoch and reuses their order to schedule prefetches and keep selected activations in their original GPU storage.
- **Dynamic Resource Control (§III-D)** provides manual settings and a calibration mode for choosing memory budgets and prefetch settings.

## Modified Modules

- [`saved_variable.cpp`](torch/csrc/autograd/saved_variable.cpp) and [`saved_variable.h`](torch/csrc/autograd/saved_variable.h) extend the paths that save and restore activations.
- [`overtorch/_runtime.py`](overtorch/_runtime.py) provides the training-step context.
- [`overtorch/_config.py`](overtorch/_config.py) defines memory and prefetch settings.
- [`overtorch/cli.py`](overtorch/cli.py) provides the launcher for manual and dynamic modes.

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
