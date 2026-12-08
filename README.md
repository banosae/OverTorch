# OverTorch

**OverTorch: Pattern-Aware Activation Management for Deep Learning Training on HPC Systems**<br>
(Submitted CCGrid'27)

## Overview

Deep learning (DL) models increasingly process large input samples to capture finer details and broader context, improving model accuracy. However, training on these inputs generates large intermediate activations that can exhaust GPU memory even when the model parameters fit on the device. Although offloading these activations to CPU memory relieves this pressure, frequent transfers and synchronization during the forward and backward passes can stall computation.

To address this challenge, we present OverTorch, a pattern-aware activation management framework for HPC systems. Specifically, OverTorch first selectively offloads large activations to host memory while overlapping transfers with computation. Second, OverTorch exploits the repeated backward activation access pattern to prefetch offloaded activations ahead of demand and retain early-accessed activations in GPU memory. Finally, OverTorch provides dynamic resource control to tailor activation management to the underlying hardware resources and workload characteristics.

We evaluate OverTorch on a real-world weather forecasting workload using up to 128 GPUs on a leadership-scale supercomputer. Our evaluation results show that OverTorch outperforms the native offloading mechanism of PyTorch and a state-of-the-art activation recomputation baseline by up to 2.08× and 1.15×, respectively.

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
