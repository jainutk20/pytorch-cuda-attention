# PyTorch Custom CUDA Extension: Attention-Style Operator

This project demonstrates how to extend PyTorch with a custom C++/CUDA operator implementing a simplified attention-style matrix operation. The goal is to explore framework-level GPU extensibility rather than outperform vendor-optimized libraries.

## Overview
Modern AI frameworks rely on custom GPU kernels for performance-critical operators such as attention, GEMM, and convolution. This project implements a naïve CUDA kernel for computing a Q × Kᵀ matrix operation and integrates it into PyTorch using the C++ extension API.

## What This Project Demonstrates
- Writing a custom CUDA kernel
- Integrating CUDA kernels into PyTorch via C++ extensions
- Launching GPU kernels from Python
- Validating numerical correctness against PyTorch baseline
- Benchmarking GPU execution latency

## Implementation Details
- CUDA kernel computes a matrix multiplication in a simple, unoptimized manner
- PyTorch C++ bindings expose the kernel as a callable operator
- Python wrapper integrates the operator into PyTorch workflows

## Limitations
- No shared memory or tiling optimizations
- Forward pass only (no backward kernel)
- Intended for educational and framework-internals exploration

## Future Work
- Tiled and shared-memory optimized kernels
- Backward pass implementation
- Half-precision support
- Triton-based implementation
- Kernel fusion and profiling

## Usage
```bash
python setup.py install
python benchmark.py
```

## Motivation

This project was built to understand how AI frameworks lower high-level tensor operations into GPU kernels and how custom operators can be integrated for performance experimentation.