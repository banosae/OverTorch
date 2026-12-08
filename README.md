# OverTorch

**OverTorch: Pattern-Aware Activation Management for Deep Learning Training on HPC Systems**<br>
(Submitted CCGrid'27)

## Overview

OverTorch is a pattern-aware activation management framework for training deep learning models with large input samples on HPC systems. Even when the model parameters fit on a GPU, a single input can generate more activations than the device can hold. Offloading activations to host memory relieves this pressure, but restoring them on demand can stall the backward pass. OverTorch manages these transfers at the level of individual saved activations.

- **Selective offloading and asynchronous transfers** keep small activations on the GPU and move selected larger ones to host memory on a dedicated CUDA stream, overlapping transfers with computation.
- **Pattern-aware prefetching and GPU retention** use the recorded backward access order to keep activations needed first on the GPU and restore later activations ahead of use.
- **Dynamic resource control** uses activation sizes observed in the first training iteration and available memory to set the offload threshold and memory budgets.

We implemented OverTorch in the C++ autograd engine of **PyTorch 2.6.0**, modifying approximately **1,000 lines of code**. We evaluated it by training a **real-world scientific DL model** for global weather forecasting on ERA5 data using up to **128 GPUs** on a leadership-scale supercomputer. Across the evaluated node counts, OverTorch achieved second-epoch speedups of up to **2.08×** over PyTorch's native activation offloading and **1.15×** over TorchTitan's activation recomputation component.

## Key Features

- **Selective activation offloading (III-A)** exploits activation size heterogeneity to balance GPU memory reclamation against transfer costs by retaining small activations in GPU memory.
- **Asynchronous transfer pipeline (III-B)** uses a dedicated CUDA stream and reusable pinned host buffers to overlap activation transfers with independent GPU computation.
- **Pattern-aware prefetching (III-C)** exploits observed backward-pass access patterns to retain activations required early in the backward pass and prefetch offloaded activations ahead of demand.
- **Dynamic resource control (III-D)** automatically configures memory management parameters based on runtime execution traces, available hardware resources, and workload characteristics.

## Modified Modules

| Module | Key Changes |
| --- | --- |
| [`saved_variable.cpp`](torch/csrc/autograd/saved_variable.cpp) | Activation offloading, retention, and prefetching |
| [`saved_variable.h`](torch/csrc/autograd/saved_variable.h) | Saved activation state in autograd |
| [`overtorch/_runtime.py`](overtorch/_runtime.py) | Training-step context and first-iteration profiling |
| [`overtorch/_config.py`](overtorch/_config.py) | Memory budgets, offload threshold, and prefetch settings |
| [`overtorch/cli.py`](overtorch/cli.py) | Command-line launcher for manual and dynamic modes |
