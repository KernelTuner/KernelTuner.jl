# Change Log
All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](http://semver.org/).

## Unreleased

## [1.3.2] - 2026-12-10
- Improved compatibility with PyMOO, multi-objective tests

## [1.3.1] - 2026-12-09
- Added Python version restriction necessary due to lack of PyMOO wheels for Python 3.15.

## [1.3.0] - 2026-12-09
- Tunable parameter values can be Julia types, e.g. `("T", [Float16, Float32])`, which the kernel receives as `Val(Float16)`; the results contain the types. Other strings are passed to the kernel as Symbols. `Tunable` accepts types as keys. Updated Kernel Tuner dependency.
- GPUs are detected with GPUDiscovery.jl, as in Kernel Tuner, so that the platform can be chosen with the environment variable `GPUDISCOVERY_PLATFORM` or `GPUDiscovery.set_platform!`. `compiler_options` and `get_energy_observer_for_backend` accept a GPUDiscovery.jl platform, e.g. `compiler_options=[detect()]`. `get_energy_observer_for_backend()` errors instead of picking one when GPUs of several vendors are found. The backends are named as the GPUDiscovery.jl platforms ("cuda", "rocm", "oneapi", "metal", "cpu"), also by `detect_julia_gpu_backends`; `compiler_options` and `get_energy_observer_for_backend` accept these, the GPUDiscovery.jl aliases and the old names.
- Documented that AMDGPU.jl fails to start when `LD_LIBRARY_PATH` points to a ROCm (e.g. set by a ROCm module), and how to avoid it.
- Failed configurations have the name of their error as `"__error__"` (e.g. `"InvalidConfig"`) instead of an empty string, and `env["best_config"]` holds types as types, like the results.
- `restrictions` can be Julia functions that receive the configuration as a `Dict{String,Any}`, `objectives` (tuning for several objectives) is supported as a vector of pairs, and `strategy_options` can be a dictionary. A `Dict` as `tune_params` is refused with an explanation, as it has no order.
- `get_energy_observer_for_backend` also returns `energy_key`, the name of the energy in the results.
- Added `get_cell_by_tag`, for a kernel that is defined in a notebook cell, and `forward_python_output`, which shows what Kernel Tuner prints while it is tuning and is called automatically in a Jupyter notebook.

## [1.2.0] - 2026-11-25
- Added visualization of tuning results (heatmaps, tuning progress, time versus energy, live plotting during tuning) as an optional extension that loads with Plots.jl.
- Added `read_tuning_cache` and `pareto_front`.
- `tune_kernel` and `run_kernel` use `lang="Julia"` by default.
- Fixed passing `grid_div_x/y/z`, `block_size_names`, `restrictions` and `compiler_options` as Julia vectors or tuples.
- `get_energy_observer_for_backend`, `get_observer` and `Tunable` accept any string type (e.g. a `SubString`), and `get_energy_observer_for_backend()` uses the default backend.

## [1.1.0] - 2026-11-13
- Implemented Julia observers for Metal, Nvidia and AMD energy measurements.
- Extended observers in general. 
- Implemented automatic handling of floating point types.
- Improved timing stability. 

## [1.0.2] - 2026-10-25
- Improved and updated dependency management. No breaking changes.

## [1.0.1] - 2026-08-21
- Set to correct PyPI kernel-tuner reference. No breaking changes.

## [1.0.0] - 2026-08-21
- Full initial release. 
- No breaking changes compared to 0.0.4.

## [0.0.4] - 2026-08-21
- Improved handoff of libnvrtc between Python and Julia in underlying kernel_tuner (breaking changes).
- Minor QOL improvements.
- Gearing up towards initial full release.

## [0.0.3] - 2026-08-19
- Improved automatic conversion of outputs to Julia (breaking - changes).
- Expanded tests.
- Gearing up towards initial full release.

## [0.0.2] - 2026-08-19
- Included additional commonly used functions.
- Improved automatic conversion of Julia arrays (breaking changes).
- Expanded tests.
- Gearing up towards initial full release.

## [0.0.1] - 2026-08-01
- Initial alpha version.
