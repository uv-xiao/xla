# Chapter 1: XLA Architecture Overview

XLA (Accelerated Linear Algebra) is a domain-specific compiler for linear algebra that targets CPUs, GPUs, and TPUs. This tutorial focuses on the GPU backend, but most of the concepts (HLO, Optimization, Scheduling) are backend-agnostic.

## The Compilation Pipeline

The XLA compilation process can be visualized as a pipeline that transforms high-level operations into executable machine code.

1.  **Frontend**: Frameworks (JAX, TF, PyTorch) generate **StableHLO** or **HLO**.
2.  **HLO Optimization (The "Middle-End")**:
    *   **Algebraic Simplification**: Reducing instruction count via math rules.
    *   **CSE/DCE**: Removing redundancy and dead code.
    *   **Fusion**: Grouping operations to minimize memory access.
    *   **Layout Assignment**: Determining physical memory layout (e.g., row-major).
3.  **Scheduling & Buffer Assignment**:
    *   **Scheduling**: Determining the linear order of execution for the graph. This is crucial for memory management.
    *   **Buffer Assignment**: Allocating memory for tensors based on the schedule and liveness analysis.
4.  **Backend (Code Generation)**:
    *   **Emitters**: Generating LLVM IR or PTX for the fused kernels.
    *   **LLVM Compilation**: Final optimization and machine code generation.

## Core Concepts

### HLO (High Level Operations)
HLO is the intermediate representation. It is a graph of instructions where nodes are operations (`Add`, `Dot`, `Convolution`) and edges represent data dependencies. HLO is **static-shaped**.

### Fusion
Fusion is the single most important optimization for performance. It combines multiple element-wise operations into a single kernel launch, keeping intermediate data in registers or shared memory instead of writing to slow global memory (HBM).

### Scheduling
Unlike imperative programs, a graph does not have a strict execution order. **Scheduling** linearizes the graph. The schedule determines:
*   **Peak Memory Usage**: Executing branches that free up large buffers early can reduce peak memory.
*   **Concurrency**: Identifying independent subgraphs that can run in parallel (streams).

In the next chapters, we will walk through each stage of this pipeline, starting with the HLO Optimization phase.
