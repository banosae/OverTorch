# OverTorch

**OverTorch: Pattern-Aware Activation Management for Deep Learning Training on HPC Systems**<br>
(Submitted CCGrid'27)

## Overview

Deep learning models increasingly train on larger input samples to capture finer details and broader context.
Processing these samples can generate enough intermediate activations to **exhaust GPU memory** even when the model parameters fit on the device.
Offloading activations to host memory frees GPU space, but frequent transfers and on-demand restoration can stall training.

To address this challenge, OverTorch introduces a **pattern-aware activation management framework** for deep learning training on HPC systems.
It uses activation sizes and observed backward access patterns to coordinate where activations are stored and when they are transferred.
This allows training to use host memory while reducing unnecessary transfers and the time the GPU spends waiting for activations.

We implemented OverTorch in the C++ autograd engine of **PyTorch 2.6.0**, modifying approximately **1,000 lines of code**.
We evaluated **real-world scientific DL models** using up to **128 GPUs** on a leadership-scale supercomputer.
Across the evaluated node counts, OverTorch achieved second-epoch speedups of up to **2.79×** over PyTorch's native activation offloading and **1.63×** over state-of-the-art activation recomputation baseline.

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
