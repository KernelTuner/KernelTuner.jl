<div align="center">
  <img width="500px" src="https://raw.githubusercontent.com/KernelTuner/KernelTuner.jl/main/docs/assets/logo.png"/>
</div>

---
[![Build Status](https://github.com/KernelTuner/kerneltuner.jl/actions/workflows/Test.yml/badge.svg)](https://github.com/KernelTuner/kerneltuner.jl/actions/workflows/Test.yml)<!-- [![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FKernelTuner&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/KernelTuner) -->
[![CodeCov Badge](https://codecov.io/gh/KernelTuner/kernel_tuner/branch/master/graph/badge.svg)](https://codecov.io/gh/KernelTuner/kernel_tuner)
[![SonarCloud Badge](https://sonarcloud.io/api/project_badges/measure?project=KernelTuner_kernel_tuner&metric=alert_status)](https://sonarcloud.io/dashboard?id=KernelTuner_kernel_tuner)
[![FairSoftware Badge](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8F-green)](https://fair-software.eu)
---

**KernelTuner.jl** brings Kernel Tuner's wide array of auto-tuning capabilities to the Julia ecosystem, providing the first full-fledged auto-tuning framework for Julia. 
As this is a wrapper around Kernel Tuner, versions numbers are not necesserily aligned with Kernel Tuner version numbers. 
For more information and [documentation](https://kerneltuner.github.io/kernel_tuner/stable/index.html), please see the [main Kernel Tuner repository](https://github.com/KernelTuner/kernel_tuner). 

> [!NOTE]
> This is a new package, please provide feedback through [discussions](https://github.com/KernelTuner/KernelTuner.jl/discussions) and [issues](https://github.com/KernelTuner/KernelTuner.jl/issues) to enhance the experience. Thank you for using KernelTuner.jl!

## Installation & Quick Start
To install, just run `] add KernelTuner` in a Julia >= 1.11 environment. You can then use KernelTuner with `using KernelTuner`, as seen in the [examples](#examples). 

## Table of Contents <!-- omit from toc -->
- [](#)
- [Installation \& Quick Start](#installation--quick-start)
- [Feature Status \& Support](#feature-status--support)
- [Examples](#examples)
- [Additional information](#additional-information)
  - [GPU kernel writing](#gpu-kernel-writing)
  - [Input parameters](#input-parameters)
  - [Visualizing results](#visualizing-results)
  - [Notes](#notes)
- [Development, Testing \& Contributing](#development-testing--contributing)
  - [Requirements](#requirements)


## Feature Status & Support

|                                           | CUDA.jl | AMDGPU.jl | Metal.jl | oneAPI.jl      |
|-------------------------------------------|---------|-----------|----------|----------------|
| Running & Tuning                          | ✅      | ✅        | ✅       | ✅             |
| Observers                                 | ✅      | ✅        | ✅       | ✅             |
| Optimization Algorithms                   | ✅      | ✅        | ✅       | ✅             |
| Energy measurements                       | ✅      | ✅        | ✅       | ⏳ coming soon |
| Fully tested (each minor version release) | ✅      | ✅        | ✅       | ⏳ pending     |

Each release is tested on the latest Ubuntu and macOS CI runners against all supported Julia versions, as well as on dedicated hardware with GPUs available against the current latest Julia version. Windows is currently not tested against. 

## Examples
Given the following simple example:

```
using KernelAbstractions

# Define the kernel
@kernel function vector_add!(C, A, B, n)
    i = @index(Global)
    if i <= n
        @inbounds C[i] = A[i] + B[i]
    end
end

# Set up the arguments for the kernel
backend = CPU()     # or your GPU backend of choice
size = Int32(10000000)
rsize = size ÷ 4  # Repeat the base array to reach the desired size
a = repeat(Float32[1, 2, 3, 4], outer=rsize)
b = repeat(Float32[10, 20, 30, 40], outer=rsize)
c = zeros(Float32, size)

# Run the kernel
kernel! = vector_add!(backend, 128)
kernel!(c, a, b, size, ndrange=size)
synchronize(backend)
println("Kernel completed. First 10 results: ", c[1:10])
```

It can also be run directly via Kernel Tuner as follows:
```
using KernelTuner

# Set up the arguments for the kernel
c = zeros(Float32, size)
arguments = [c, a, b, size]

# Run the kernel
results = KernelTuner.run_kernel(
    "vector_add!",
    kernel_code,    # can be either a string or the path to the file
    (size,),
    arguments,
    [],
    compiler_options=["CPU"],
)
println("Kernel completed. First 10 results: ", results[1][1:10])
```

The interesting part of course is tuning. 
This can be done as follows, assuming a `block_size_x` argument is added to the kernel:
```
tune_params = [
    ("block_size_x", [32, 64, 128, 256, 512])
]

# Tune the kernel
results = KernelTuner.tune_kernel(
    "vector_add!",
    kernel_code,
    (size,),
    [c, a, b, size],
    tune_params,
    block_size_names=["block_size_x"],
    compiler_options=["CPU"],
)
```

The real magic happens with tunable parameters that are part of the source code, as in the following example:
```
kernel_code = """
using KernelAbstractions

@kernel function vector_add!(C, A, B, n, block_size_x,
                        ::Val{WORK_PER_THREAD} = Val(1)) where {WORK_PER_THREAD}
    tid = @index(Global)
    first_i = (tid - 1) * WORK_PER_THREAD + 1

    for offset in 0:(WORK_PER_THREAD - 1)
        i = first_i + offset
        if i <= n
            @inbounds C[i] = A[i] + B[i]
        end
    end
end
"""

# Set up the arguments and tunable parameters
size = Int32(10000000)
rsize = size ÷ 4  # Repeat the base array to reach the desired size
a = repeat(Float32[1, 2, 3, 4], outer=rsize)
b = repeat(Float32[10, 20, 30, 40], outer=rsize)
c = zeros(Float32, size)
tune_params = [
    ("block_size_x", [32, 64, 128, 256, 512]),
    ("work_per_thread", [1, 2, 4, 8]),
]

# Tune the kernel
results = KernelTuner.tune_kernel(
    "vector_add!",
    kernel_code,
    (size,),
    [c, a, b, size],
    tune_params,
    grid_div_x=["block_size_x", "work_per_thread"],
    block_size_names=["block_size_x"],
    compiler_options=["CPU"],
)
```

This is a simple example, much more extensive functionality is available. 
For instance for the last example, you might want to add `answer=[repeat(Float32[11, 22, 33, 44], outer=rsize), nothing, nothing, nothing],` for output verification. 
Or use one of the many optimization algorithms available to search all possible combinations more intelligently. 
See the [Kernel Tuner documentation](https://kerneltuner.github.io/kernel_tuner/stable/index.html) for more information. 

## Additional information

### GPU kernel writing

Place any tunable parameters as final arguments in the kernel using the syntax: `::Val{TILE} = Val(16)`: see [`matmulkernel.jl`](examples/matmulkernel.jl) in [examples](examples). This ensures Kernel Tuner works while being minimally invasive and allows your kernel to be ran separately as well. 

As when you launch a KernelAbstractions kernel yourself, the kernel runs for an `ndrange` of the problem size: Kernel Tuner computes the number of workgroups from the problem size and the block size, and KernelAbstractions skips the work items of the last workgroups beyond the problem size. A kernel therefore needs no bounds check for those, as long as `problem_size` and `grid_div_x/y/z` describe the work items it needs. For example, with `grid_div_x=("block_size_x", "work_per_thread")` the `ndrange` is the problem size divided by `work_per_thread`. A kernel defined with `@kernel unsafe_indices=true` runs all work items of every workgroup, and must check its index itself: on the CPU backend, writing outside an array corrupts Julia's memory, after which Julia aborts with `GC error (probable corruption)`.

### Input parameters

As per [`example.jl`](examples/example.jl) in [examples](examples), the following input parameters need to be passed to `tune_kernel`:
- The kernel name, `"kernel!"` and its location "kernelfile.jl"
- Threadblock dimensions: each threadblock dimension is a parameter that can be tuned: `["BLOCKDIM_X", ]` 
- Grid dimensions: determines the number of blocks, e.g. `("BLOCKDIM_X*NUMBLOCKS_X",)` (combinations of parameters are allowed)
- Tunable parameters, e.g. `tune_params = [("BLOCKDIM_X", [16, 32]),("NUMBLOCKS_X", [16, 32])]`
- Optional: strings of restrictions on the tunable parameters, search strategies, and many more (see [Kernel Tuner documentation](https://kerneltuner.github.io/kernel_tuner/stable/index.html))

Then run the as follows: `tune_kernel("kernel!",kernelfile.jl", ["BLOCKDIM_X", ], ("BLOCKDIM_X*NUMBLOCKS_X",) , [("BLOCKDIM_X", [16, 32]),("NUMBLOCKS_X", [16, 32])])` 

### Types and names as tunable parameters

Tunable parameters are passed to the kernel as `Val` arguments, and their values can also be Julia types, for example
to tune the precision. Other strings are passed as Symbols, e.g. `"fast"` as `Val(:fast)`:

```julia
kernel_code = """
using KernelAbstractions
@kernel function scale!(C, @Const(A), ::Val{BX}, ::Val{T}, ::Val{OP}) where {BX, T, OP}
    i = @index(Global)
    x = T(A[i])                                  # T is the type, e.g. Float16
    @inbounds C[i] = OP === :add ? x + x : x * x
end
"""
tune_params = [("block_size_x", [32, 64]), ("T", [Float16, Float32]), ("OP", ["add", "mul"])]
output = Tunable("T", Dict(T => zeros(T, n) for T in (Float16, Float32)))   # an output array of type T
results, env = tune_kernel("scale!", kernel_code, (n,), [output, A], tune_params)
results[1]["T"]   # Float16, the type itself
```

Kernel Tuner itself is written in Python, which cannot hold Julia types, so types are passed through it by name: in
Kernel Tuner's output, cache files and restrictions they appear as strings, e.g. `"T == 'Float16'"` as a restriction.
The name is looked up in the module of the kernel, so a type from a package (such as `BFloat16` from BFloat16s.jl) is
found when the kernel code has `using BFloat16s`, or when the package is loaded. The results contain the types again.

### Visualizing results

KernelTuner.jl can plot tuning results once [Plots.jl](https://github.com/JuliaPlots/Plots.jl) is loaded (`using Plots`); Plots is an optional dependency.
- `plot_tuning_heatmap(results, "block_size_x", "block_size_y")`: heatmap of the objective over two tunable parameters (the best value over any other parameters).
- `plot_tuning_progress(cachefile)`: the objective of each configuration in order of evaluation, with the best so far.
- `plot_time_energy(cachefile; energy_key="energy")`: time versus energy, with the Pareto front.
- `with_live_tuning_plot(f, cachefile)`: redraws one of these plots while tuning. In a Jupyter notebook with Julia started with multiple threads (e.g. `--threads=auto`) the plot updates live, otherwise it is shown once tuning is done:

```julia
using KernelTuner, Plots
results, env = with_live_tuning_plot("cache.json") do
    tune_kernel("vector_add!", kernel_code, (size,), args, tune_params; cache="cache.json")
end
plot_tuning_heatmap(results, "block_size_x", "work_per_thread")
```

The plotting functions accept either a cache file or the `results` of `tune_kernel`, and return the plot. Without Plots, `read_tuning_cache(cachefile)` returns the tunable parameter names and the configurations evaluated so far (also during tuning), and `pareto_front(a, b)` the Pareto-optimal points.

### Notes
- The backend is chosen as with [GPUDiscovery.jl](https://github.com/fjwillemsen/GPUDiscovery.jl): the GPU on the machine is used by default, and the CPU backend if there is none. Choose another backend with `compiler_options`, by a GPUDiscovery.jl platform name (`"cuda"`, `"rocm"`, `"oneapi"`, `"metal"` or `"cpu"`, or an alias such as `"amd"`, case insensitive), e.g. `compiler_options=["cpu"]`, or by platform, e.g. `compiler_options=[detect()]` (with `using GPUDiscovery`), or for all tuning runs with the environment variable `GPUDISCOVERY_PLATFORM` (e.g. `"cpu"` or `"cuda"`) or `GPUDiscovery.set_platform!`. On a machine with GPUs of several vendors, one of these is required. 
- On AMD GPUs, AMDGPU.jl (from version 2.12) uses the ROCm it downloads, which fails to start (reporting "no device found") when the libraries of another ROCm are loaded too. This usually happens when `LD_LIBRARY_PATH` points to a ROCm, e.g. when a ROCm module is loaded on a cluster. Unset `LD_LIBRARY_PATH` before starting Julia, or use the local ROCm instead with `AMDGPU.set_rocm_version!(; local_rocm=true)` (once per environment, then restart Julia).
- Because the KernelAbstraction mixes arguments and tunable parameters, some argument checking may be skipped. 
- To have failed kernels error instead of produce warnings, add `raise_errors=True` to `compiler_options`. 

## Development, Testing & Contributing

To develop and test running the package locally, install the main Kernel Tuner repository alongside this one, create a Python environment, run `pip install -e .` in it, and run `pytest` to make sure it is installed correctly. 
Following this, `cd` to the local path of this repository, in `CondaPkg.toml` comment the version and set the correct local path instead.
Now enter into Julia interactive mode with `julia --project`, run `using Pkg; Pkg.instantiate()`, and if necessary add any packages you need (such as CUDA or other backends). 
Finally, run `julia --project test/runtests.jl` (optionally with a backend of your choice such as `--backend=CPU`) to test the installation. 

When contributing to KernelTuner.jl, always check the existing [issues](https://github.com/KernelTuner/KernelTuner.jl/issues) and [discussions](https://github.com/KernelTuner/KernelTuner.jl/discussions) before opening a new one. 
Before submitting a pull request, ensure all tests pass, and if necessary changes were made to Kernel Tuner, also ensure all tests pass there using `nox` (see the Kernel Tuner developer documentation for the options to use with `nox`, e.g. selecting which GPU platforms to test for). 

### Requirements

Running this package requires:
- Julia >= 1.11
- KernelAbstractions (most recently tested with latest master, #a8022b2)
- Either CUDA, AMDGPU, OneAPI or Metal packages
- PythonCall and CondaPkg
