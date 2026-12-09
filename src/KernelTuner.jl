module KernelTuner

using PythonCall
using CondaPkg
using GPUDiscovery: GPUDiscovery

# Initialize a global reference for the Python module
const kt = Ref{Py}(Py(nothing))

function __init__()
    # This runs when the user types `using KernelTuner`
    Base.Experimental.register_error_hint(plotting_error_hint, MethodError)
    try
        kt[] = pyimport("kernel_tuner")
        # in a Jupyter notebook, show what Kernel Tuner prints while it is tuning, instead of when the cell is done
        in_ijulia() && forward_python_output()
    catch e
        sys = pyimport("sys")
        @info "Python Version" PythonCall.pystr(sys.version)
        @info "Python Executable" PythonCall.pystr(sys.executable)
        @info "Python Path" PythonCall.pystr(sys.path)
        @error "Failed to import the kernel_tuner Python module. Make sure it is installed in your Python environment and available in the Python path." exception = (e, catch_backtrace())
    end
end

# PythonCall converts Julia numbers to plain Python `int`/`float`, which come back into Julia as Int64/Float64
# (e.g. Float32 → float → Float64, which Metal cannot compile). Wrapping them as NumPy scalars of the matching
# width preserves the exact Julia type on its way through Kernel Tuner.
const numpy_scalar_types = Dict{DataType,String}(
    Float16 => "float16", Float32 => "float32", Float64 => "float64",
    Int8 => "int8", Int16 => "int16", Int32 => "int32", Int64 => "int64",
    UInt8 => "uint8", UInt16 => "uint16", UInt32 => "uint32", UInt64 => "uint64",
)  # Bool is left out on purpose: Python's `bool` already round-trips to Bool, `numpy.bool_` does not

to_numpy_scalar(x) = x
function to_numpy_scalar(x::Number)
    name = get(numpy_scalar_types, typeof(x), nothing)
    name === nothing && return x
    return getproperty(pyimport("numpy"), Symbol(name))(x)
end

# Apply `to_numpy_scalar` to the kernel arguments, passed either as 4th positional argument or as `arguments` keyword.
function convert_kernel_arguments(args, kwargs)
    if length(args) >= 4
        args = (args[1:3]..., map(to_numpy_scalar, args[4]), args[5:end]...)
    end
    if haskey(kwargs, :arguments)
        kwargs = merge(NamedTuple(kwargs), (arguments=map(to_numpy_scalar, kwargs[:arguments]),))
    end
    return args, convert_list_options(kwargs)
end

# Options that Kernel Tuner expects as Python lists. PythonCall passes a Julia vector as a wrapped Julia object, which
# Kernel Tuner does not always recognize (e.g. it takes a vector `grid_div_x` for a callable), and a tuple as a Python
# tuple, which cannot be appended to (e.g. `block_size_names`). Converting them to lists, including nested ones,
# makes vectors and tuples work for all of these options.
const list_options = (:grid_div_x, :grid_div_y, :grid_div_z, :block_size_names, :compiler_options)   # for `restrictions`, see `convert_restrictions`

to_python_list(x) = x
to_python_list(x::Union{AbstractVector,Tuple}) = pylist(Any[to_python_list(v) for v in x])
to_python_list(p::GPUDiscovery.Platform) = backend_name(p)   # e.g. `compiler_options=[detect()]`

function convert_list_options(kwargs)
    converted = (; (k => to_python_list(v) for (k, v) in pairs(kwargs) if k in list_options)...)
    return isempty(converted) ? kwargs : merge(NamedTuple(kwargs), converted)
end

# Julia types as tunable parameter values, e.g. `("T", [Float16, Float32])`. Python cannot hold Julia types, so they are
# passed through Kernel Tuner by name (e.g. "Float16"). Kernel Tuner's Julia backend looks the name up in the module of
# the kernel and passes the type itself to the kernel, as `Val(Float16)`; the results map the names back to the types.
param_to_python(x) = x
param_to_python(T::Type) = string(T)

# The types per tunable parameter, by name, to convert the names in the results back: Dict(param => Dict(name => type)).
const TypeParams = Dict{String,Dict{String,Type}}

# `tune_params` with every type replaced by its name, and the `TypeParams` to convert them back. Accepts a vector of
# `(name, values)` tuples or `name => values` pairs, which is returned unchanged when it holds no types, or an ordered
# dictionary (e.g. an `OrderedDict`), which becomes a vector of tuples. A `Dict` is refused: the tunable parameters are
# passed to the kernel in their order in `tune_params`, and a `Dict` has no defined order.
function convert_tune_params(tune_params)
    tune_params isa Union{Dict,IdDict} && throw(ArgumentError(
        "tune_params is a $(nameof(typeof(tune_params))), which does not keep the order of the tunable parameters. " *
        "Use a vector of (name, values) tuples instead, e.g. [(\"block_size_x\", [16, 32]), (\"P\", [1, 2])]."))
    entries = tune_params isa AbstractDict ? collect(pairs(tune_params)) : collect(tune_params)
    types = TypeParams()
    for (name, values) in entries, v in values
        v isa Type && (get!(Dict{String,Type}, types, string(name))[param_to_python(v)] = v)
    end
    isempty(types) && !(tune_params isa AbstractDict) && return tune_params, types
    return [(name, Any[param_to_python(v) for v in values]) for (name, values) in entries], types
end

# Replace the names of types by the types in the best configuration(s) of the environment returned by Kernel Tuner:
# a single configuration, or the configurations on the Pareto front when tuning for several `objectives`.
function best_config_types!(env::AbstractDict, types::TypeParams)
    best = get(env, "best_config", nothing)
    best isa AbstractDict && types_from_python!(best, types)
    best isa AbstractVector && foreach(c -> c isa AbstractDict && types_from_python!(c, types), best)
    return env
end

# Options that Kernel Tuner expects as `(name, value)` pairs (e.g. `strategy_options`), given as a vector of tuples or
# pairs, or as a dictionary: as a vector of tuples.
name_value_tuples(options) = options
name_value_tuples(options::Union{AbstractDict,AbstractVector,Tuple}) = [(string(first(o)), last(o)) for o in options]

"""
    convert_objectives(objectives)

Converts the objectives to tune for at the same time to the Python `dict` that Kernel Tuner expects. `objectives` maps
the name of each objective to whether higher is better, as a vector of pairs or a dictionary, e.g.
`["time" => false, "GFLOP/J" => true]`. With several objectives, `best_config` in the environment returned by
[`tune_kernel`](@ref) holds the configurations on the Pareto front.
"""
function convert_objectives(objectives::Union{AbstractVector,AbstractDict,Tuple})
    py_objectives = pydict()
    for o in objectives
        last(o) isa Bool || error("Objective \"$(first(o))\" should map to whether higher is better (true or false), got $(repr(last(o)))")
        py_objectives[string(first(o))] = last(o)
    end
    return py_objectives
end
convert_objectives(objectives) = objectives    # already a Python dict (or `nothing`)

# A Julia function as restriction is wrapped in a Python function, as Kernel Tuner inspects the signature of a
# restriction and calls it with the values of the tunable parameters, by position or by name. The Julia function
# receives the configuration as a `Dict{String,Any}`, like a metric, and returns whether the configuration is valid.
function python_restriction(f, names::Vector{String}, types::TypeParams)
    valid(params) = f(types_from_python!(params_to_julia(params), types))::Bool
    wrap = pyeval("lambda f, names: (lambda *args, **kwargs: bool(f({**dict(zip(names, args)), **kwargs})))", pydict())
    return wrap(valid, pylist(names))
end

"""
    convert_restrictions(restrictions, names, types=TypeParams())

Converts the restrictions on the search space to the Python list that Kernel Tuner expects. Each restriction is either
- a string expression in terms of the tunable parameters, e.g. `"32 <= block_size_x * block_size_y <= 1024"`, or
- a Julia function that takes the configuration as a `Dict{String,Any}` and returns whether it is valid,
  e.g. `p -> p["block_size_x"] >= p["block_size_y"]`.

A single restriction can be passed without a vector. `names` are the names of the tunable parameters, in order.
"""
function convert_restrictions(restrictions, names::Vector{String}, types::TypeParams=TypeParams())
    restrictions isa Union{Nothing,Py} && return restrictions
    restrictions isa Union{AbstractVector,Tuple} || (restrictions = [restrictions])
    return pylist(Any[r isa Function ? python_restriction(r, names, types) : r for r in restrictions])
end

# Replace the names of types in a configuration from Kernel Tuner by the types.
function types_from_python!(config::AbstractDict, types::TypeParams)
    for (name, by_name) in types
        value = get(config, name, nothing)
        value isa AbstractString && haskey(by_name, value) && (config[name] = by_name[value])
    end
    return config
end

# Convert a value coming from Python into its Julia counterpart (numbers, strings, arrays, wrapped Julia objects).
# PythonCall may already have wrapped the value (e.g. as `PyArray` or `PyDict`), so those are handled as well.
function from_python(x::Py)
    # A subclass of `str` is converted to what it prints as: Kernel Tuner marks a failed configuration with such an
    # object (e.g. `InvalidConfig`), an empty string that prints as its class name, which is also how it is cached.
    pyisinstance(x, pybuiltins.str) && return pyconvert(String, pystr(x))
    return from_python(pyconvert(Any, x))
end
from_python(x::PythonCall.PyArray) = Array(x)
from_python(x::PythonCall.PyList) = [from_python(v) for v in x]
from_python(x::PythonCall.PyDict) = params_to_julia(x)
from_python(x) = x

# A Python dict with string keys (e.g. the parameters and results of a configuration) as a Julia `Dict{String,Any}`.
# The values are converted one by one, as `pyconvert(Dict, ...)` would turn integer parameters into Float64.
params_to_julia(params) = Dict{String,Any}(pyconvert(String, pystr(k)) => from_python(v) for (k, v) in Py(params).items())

"""
    convert_metrics(metrics)

Converts Julia-style user-defined metrics to the ordered Python `dict` that Kernel Tuner expects.
`metrics` is a vector of `name => metric` pairs (or any other `AbstractDict`), where each metric is either
- a string expression in terms of the tunable parameters and earlier results, e.g. `"1e-6 * n / (time / 1e3)"`, or
- a Julia function that takes the configuration as a `Dict{String,Any}`, e.g. `p -> p["block_size_x"] * p["block_size_y"]`.

Metrics are computed in order, so later metrics can use earlier ones. Use a vector of pairs to keep that order,
as the order of a `Dict` is not defined.
"""
function convert_metrics(metrics::Union{AbstractVector{<:Pair},AbstractDict}, types::TypeParams=TypeParams())
    py_metrics = pydict()
    for (name, metric) in metrics
        if metric isa AbstractString
            py_metrics[string(name)] = metric
        elseif metric isa Base.Callable
            py_metrics[string(name)] = params -> metric(types_from_python!(params_to_julia(params), types))
        else
            error("Metric \"$name\" should be a string expression or a function, got $(typeof(metric))")
        end
    end
    return py_metrics
end
convert_metrics(metrics, types::TypeParams=TypeParams()) = metrics    # already a Python dict (or `nothing`)

# Kernel Tuner stops tuning with a KeyboardInterrupt when it is interrupted (e.g. Ctrl-C or interrupting a notebook cell),
# which is raised in Julia as an InterruptException, like any other interrupt.
is_keyboard_interrupt(e) = e isa PyException && pyissubclass(e.t, pybuiltins.KeyboardInterrupt)

function call_kernel_tuner(f, args...; kwargs...)
    try
        return f(args...; kwargs...)
    catch e
        is_keyboard_interrupt(e) && throw(InterruptException())
        rethrow()
    end
end

# Kernels tuned from Julia are Julia kernels unless the user says otherwise, so `lang` defaults to "Julia".
# `position` is the position of `lang` among the positional arguments of the Python function, as it may be passed there too.
function with_default_lang(args, kwargs, position::Int)
    (haskey(kwargs, :lang) || length(args) >= position) && return kwargs
    return merge(NamedTuple(kwargs), (lang="Julia",))
end

# The value of an option of the Python function, passed at `position` among the positional arguments or as keyword
# `name`, replaced by `convert(value)`. Returns the arguments and keyword arguments, unchanged if the option is not passed.
function convert_option(convert, args, kwargs, position::Int, name::Symbol)
    if length(args) >= position
        args = (args[1:position-1]..., convert(args[position]), args[position+1:end]...)
    elseif haskey(kwargs, name)
        kwargs = merge(NamedTuple(kwargs), NamedTuple{(name,)}((convert(kwargs[name]),)))
    end
    return args, kwargs
end

# wrap the Python functions
export tune_kernel
"""
    tune_kernel(kernel_name, kernel_source, problem_size, arguments, tune_params; kwargs...) -> (results, env)

Tunes the kernel `kernel_name` in `kernel_source` with Kernel Tuner, see the
[documentation of Kernel Tuner](https://kerneltuner.github.io/kernel_tuner/stable/user-api.html) for all options.
`tune_params` is a vector of `(name, values)` tuples: the tunable parameters are passed to the kernel as `Val`
arguments in this order, after `arguments`.

Returns `results`, a `Dict{String,Any}` per evaluated configuration, and `env`, a `Dict{String,Any}` describing the
tuning environment, with the best configuration as `env["best_config"]`. A configuration that failed has no
measurements (such as `"time"`), but an `"__error__"` that names why: `"InvalidConfig"`, `"CompilationFailedConfig"`
or `"RuntimeFailedConfig"`.

Compared to Python, the options take Julia values: `restrictions` and `metrics` can be Julia functions that receive the
configuration as a `Dict{String,Any}`, tunable parameter values can be types, and `strategy_options`, `metrics` and
`objectives` are vectors of pairs (or dictionaries, where the order does not matter).
"""
function tune_kernel(args...; kwargs...)
    args, kwargs = convert_kernel_arguments(args, kwargs)
    kwargs = with_default_lang(args, kwargs, 14)
    # tunable parameter values that are types, e.g. ("T", [Float16, Float32]), are passed by name (see `param_to_python`)
    types, names = TypeParams(), String[]
    args, kwargs = convert_option(args, kwargs, 5, :tune_params) do tune_params
        tune_params, types = convert_tune_params(tune_params)
        names = String[string(first(p)) for p in tune_params]
        return tune_params
    end
    args, kwargs = convert_option(r -> convert_restrictions(r, names, types), args, kwargs, 9, :restrictions)
    args, kwargs = convert_option(name_value_tuples, args, kwargs, 28, :strategy_options)
    args, kwargs = convert_option(m -> convert_metrics(m, types), args, kwargs, 30, :metrics)
    args, kwargs = convert_option(convert_objectives, args, kwargs, 36, :objectives)
    results, env = call_kernel_tuner(kt[].tune_kernel, args...; kwargs...)
    results = Dict{String,Any}[types_from_python!(params_to_julia(r), types) for r in results]
    return results, best_config_types!(params_to_julia(env), types)
end

export run_kernel
function run_kernel(args...; kwargs...)
    py_args, py_kwargs = convert_kernel_arguments(args, kwargs)
    # parameter values that are types are passed by name, as in `tune_kernel`; the container (list of pairs) is kept
    function to_python_params(params)
        any(p -> last(p) isa Type, params isa AbstractDict ? pairs(params) : params) || return params
        return [p isa Pair ? first(p) => param_to_python(last(p)) : (p[1], param_to_python(p[2])) for p in params]
    end
    if length(py_args) >= 5
        py_args = (py_args[1:4]..., to_python_params(py_args[5]), py_args[6:end]...)
    elseif haskey(py_kwargs, :params)
        py_kwargs = merge(NamedTuple(py_kwargs), (params=to_python_params(py_kwargs[:params]),))
    end
    py_kwargs = with_default_lang(py_args, py_kwargs, 9)
    result = call_kernel_tuner(kt[].run_kernel, py_args...; py_kwargs...)
    result_converted = Vector{Any}(undef, length(result))
    # convert the processed resulting arguments back to their Julia types
    for i in 1:length(result)
        try
            result_converted[i] = pyconvert(typeof(args[4][i]), result[i-1])
        catch e
            fallback = pyconvert(Any, result[i-1])
            if fallback isa PythonCall.PyArray
                result_converted[i] = pyconvert(Array, result[i-1])
            else
                result_converted[i] = fallback
            end
        end
    end
    return result_converted
end

"""
    backend_name(p::GPUDiscovery.Platform) -> String

The name of Kernel Tuner's Julia backend for the GPUDiscovery.jl platform `p`, which is the name of the platform:
"cuda", "rocm", "oneapi", "metal" or "cpu".
"""
backend_name(p::GPUDiscovery.Platform) = GPUDiscovery.platform_key(p)

export detect_julia_gpu_backends
"""
    detect_julia_gpu_backends() -> Vector{String}

The names of the Julia backends available on this machine: those of the GPUs that GPUDiscovery.jl detects
(`GPUDiscovery.detect_all()`, which loads no GPU package), followed by "cpu", which is always available.
Kernel Tuner detects the backends in the same way.
"""
detect_julia_gpu_backends() = [backend_name.(GPUDiscovery.detect_all()); "cpu"]

export Tunable, AccuracyObserver
"""
    Tunable(name, values)

An argument that depends on the value of the tunable parameter `name`: for each configuration, Kernel Tuner passes
`values[v]` to the kernel, where `v` is the value of `name`. `values` is a dictionary, e.g.
`Tunable("T", Dict(Float16 => Float16.(A), Float32 => Float32.(A)))` for a parameter `("T", [Float16, Float32])`.
"""
function Tunable(name::AbstractString, value)
    value isa AbstractDict && (value = Dict(param_to_python(k) => v for (k, v) in value))
    return kt[].accuracy.Tunable(name, value)
end

"""
    AccuracyObserver(metric="RMSE"; key="error", atol=1e-8)

Observer that compares the output of each configuration to the `answer` passed to `tune_kernel`, and stores
the largest error over all output arguments under `key` in the results. When this observer is used, the default
output verification is skipped, so configurations with a large error are recorded instead of stopping the tuning.

`metric` is either the name of an error metric known to Kernel Tuner (such as `"RMSE"`, `"MAE"`, `"absolute error"`
or `"relative error"`; `atol` prevents division by zero in relative metrics), or a Julia function
`(answer, output) -> error` that receives both as Julia arrays.
"""
function AccuracyObserver(metric::Union{AbstractString,Base.Callable}="RMSE"; key::AbstractString="error", atol::Real=1e-8)
    py_metric = metric isa AbstractString ? metric : (answer, output) -> metric(from_python(answer), from_python(output))
    return pyimport("kernel_tuner.accuracy").AccuracyObserver(py_metric, key; atol=atol)
end

export get_observer
function get_observer(observer_type::AbstractString, args...; kwargs...)
    local obs

    # lazy-load the observer class based on the observer_type
    if observer_type == "JuliaRuntimeObserver"
        obs = pyimport("kernel_tuner.observers.julia").JuliaRuntimeObserver
    elseif observer_type == "MetalObserver"
        obs = pyimport("kernel_tuner.observers.metal").MetalObserver
    elseif observer_type == "MetalContinuousObserver"
        obs = pyimport("kernel_tuner.observers.metal").MetalContinuousObserver
    elseif observer_type == "AMDSMIObserver"
        obs = pyimport("kernel_tuner.observers.amd").AMDSMIObserver
    elseif observer_type == "AMDSMIContinuousObserver"
        obs = pyimport("kernel_tuner.observers.amd").AMDSMIContinuousObserver
    elseif observer_type == "CompilerRuntimeObserver"
        obs = pyimport("kernel_tuner.observers.compiler").CompilerRuntimeObserver
    elseif observer_type == "CupyRuntimeObserver"
        obs = pyimport("kernel_tuner.observers.cupy").CupyRuntimeObserver
    elseif observer_type == "HipRuntimeObserver"
        obs = pyimport("kernel_tuner.observers.hip").HipRuntimeObserver
    elseif observer_type == "NCUObserver"
        obs = pyimport("kernel_tuner.observers.ncu").NCUObserver
    elseif observer_type == "NVMLObserver"
        obs = pyimport("kernel_tuner.observers.nvml").NVMLObserver
    elseif observer_type == "JuliaNVMLObserver"
        obs = pyimport("kernel_tuner.observers.julia_nvml").JuliaNVMLObserver
    elseif observer_type == "CudaRuntimeObserver"
        obs = pyimport("kernel_tuner.observers.nvcuda").CudaRuntimeObserver
    elseif observer_type == "OpenCLObserver"
        obs = pyimport("kernel_tuner.observers.opencl").OpenCLObserver
    elseif observer_type == "PMTObserver"
        obs = pyimport("kernel_tuner.observers.pmt").PMTObserver
    elseif observer_type == "PowerSensorObserver"
        obs = pyimport("kernel_tuner.observers.powersensor").PowerSensorObserver
    elseif observer_type == "PyCudaRuntimeObserver"
        obs = pyimport("kernel_tuner.observers.pycuda").PyCudaRuntimeObserver
    elseif observer_type == "RegisterObserver"
        obs = pyimport("kernel_tuner.observers.register").RegisterObserver
    elseif observer_type == "TegraObserver"
        obs = pyimport("kernel_tuner.observers.tegra").TegraObserver
    else
        error("Unknown observer type: $observer_type")
    end

    # instantiate the observer with the provided arguments
    return obs(args...; kwargs...)
end

export get_energy_observer_for_backend
"""
    get_energy_observer_for_backend(backend="default", args...; kwargs...) -> (; observer, observables, energy_key)

The Kernel Tuner observer that measures energy on `backend` (NVML on NVIDIA, AMD SMI on AMD, `powermetrics` on Apple),
the names of the `observables` it adds to the results, and `energy_key`, the name of the observable with the energy in
joules (e.g. `"energy"` or `"nvml_energy"`; `nothing` if energy is not among the observables), to use as `objective`:

```julia
energy = get_energy_observer_for_backend()
results, env = tune_kernel(...; observers=[energy.observer], objective=energy.energy_key, objective_higher_is_better=false)
```

`backend` is a GPUDiscovery.jl platform or its name (e.g. `"cuda"`, `"amd"`, `"metal"`), by default the detected GPU.
The other arguments are passed on to the observer. The result can also be destructured as `observer, observables = ...`.
"""
function get_energy_observer_for_backend(backend::Union{AbstractString,GPUDiscovery.Platform,Nothing}="default", args...; kwargs...)
    local obs
    # a GPUDiscovery.jl platform name or alias (e.g. "cuda", "amd", "metal"); by default the platform chosen with
    # GPUDiscovery.jl or the single GPU detected, CPU if there is no GPU, as Kernel Tuner does
    platform = backend isa GPUDiscovery.Platform ? backend :
               isnothing(backend) || lowercase(backend) == "default" ? GPUDiscovery.detect() : GPUDiscovery.platform(backend)
    backend = backend_name(platform)

    # get the correct observer based on the backend
    if backend == "metal"
        obs = get_observer("MetalObserver", args...; kwargs...)
    elseif backend == "rocm"
        obs = get_observer("AMDSMIObserver", args...; kwargs...)
    elseif backend == "cuda"
        if length(args) == 0 && !haskey(kwargs, :observables)
            # set default observables if none are provided
            args = [["power_readings", "nvml_power", "nvml_energy", "core_freq", "mem_freq", "temperature"]]
        end
        obs = get_observer("JuliaNVMLObserver", args...; kwargs...)
    else
        error("No energy observer available for backend $backend: energy can be measured on CUDA, AMD and Metal GPUs")
    end

    # get the selected observables from the observer
    observables = pyconvert(Vector{String}, obs.observables)
    # the NVML observers hand the power observables (e.g. "nvml_power") to their continuous observer,
    # and leave them out of their own observables, even though they are in the results
    if pyhasattr(obs, "continuous_observer") && pyhasattr(obs.continuous_observer, "observables")
        observables = unique([pyconvert(Vector{String}, obs.continuous_observer.observables); observables])
    end
    if hasproperty(obs, :prefix) && obs.prefix !== nothing
        prefix = pyconvert(Union{String,Nothing}, obs.prefix)
        if prefix !== nothing && prefix != ""
            observables = [prefix * "_" * ob for ob in observables]
        end
    end

    return (; observer=obs, observables, energy_key=energy_observable(observables))
end

# The name of the observable with the energy (e.g. "energy" or "nvml_energy") among the observables, `nothing` if none.
function energy_observable(observables)
    energy = findfirst(o -> o == "energy" || endswith(o, "_energy"), observables)
    return isnothing(energy) ? nothing : observables[energy]
end

include("visualization.jl")
include("notebook.jl")

end # module KernelTuner