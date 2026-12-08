# OverTorch

**OverTorch: Pattern-Aware Activation Management for Deep Learning Training on HPC Systems**<br>
(Submitted CCGrid'27)

## Overview

OverTorch is a pattern-aware activation management framework built on **PyTorch 2.6.0** for deep learning training on HPC systems. A single large input can produce enough intermediate activations to exhaust GPU memory even when the model parameters fit on the device. Offloading these activations to host memory frees GPU space, but backward computation can stall while waiting for them to return. OverTorch uses the size of each saved activation and the order in which it will be reused to decide what to offload, what to retain on the GPU, and when to start each transfer.

We evaluated OverTorch by training **Pangu-Weather**, a global weather forecasting model, on high-resolution ERA5 reanalysis data across **1–64 nodes (2–128 NVIDIA A100 GPUs)**. In the second epoch, OverTorch achieved speedups of up to **2.08×** over PyTorch's native activation offloading and **1.15×** over TorchTitan's activation recomputation component.

## Key Features

- **Selective Activation Offloading.** OverTorch keeps small activations on the GPU and considers larger ones for offloading, avoiding frequent transfers that free little device memory.
- **Asynchronous Transfer Pipeline.** Dedicated CUDA streams and reusable pinned host buffers allow activation transfers to overlap independent GPU computation.
- **Pattern-Aware Activation Scheduling.** OverTorch records backward requests during the first epoch. In later epochs, it retains activations needed early in the backward pass and prefetches offloaded activations in the observed order.
- **Dynamic Resource Control.** After the first training iteration, OverTorch uses observed activation sizes and available memory to select the offload threshold, memory budgets, and prefetch settings.

## Modified Modules

| Module | Key Changes |
| --- | --- |
| [`saved_variable.cpp`](torch/csrc/autograd/saved_variable.cpp) | Activation offloading, retention, and prefetching |
| [`saved_variable.h`](torch/csrc/autograd/saved_variable.h) | Saved activation state in autograd |
| [`overtorch/_runtime.py`](overtorch/_runtime.py) | Training-step context and first-iteration profiling |
| [`overtorch/_config.py`](overtorch/_config.py) | Memory budgets, offload threshold, and prefetch settings |
| [`overtorch/cli.py`](overtorch/cli.py) | Command-line launcher for manual and dynamic modes |
