using KernelTuner
using Test
using PythonCall    # for the first test
using KernelTuner: get_observer

# Uncomment for debugging
# using CondaPkg
# # Print the status to see if kernel-tuner is listed as 'installed'
# CondaPkg.status()
# # Manually force a resolution if it's empty
# CondaPkg.resolve()

# set default test arguments (override via command line argument)
config = Dict(
    :backend => "default", # choose from default (auto-detected), CPU, and the available GPU backends
    :optimization_algorithms => ["random_sample", "genetic_algorithm", "simulated_annealing"], # choose from `strategy_map` in interface.py
    :CI => false, # whether this test is running on the CI (skips heavy / GPU required tests)
    :minimal => false, # only runs the lightest tests (import, simple run_kernel, simple tune_kernel)
)
for arg in ARGS
    if startswith(arg, "--backend=")
        config[:backend] = split(arg, "=")[2]
    elseif arg == "--optalgs="
        config[:optimization_algorithms] = split(split(arg, "=")[2], ",")
    elseif arg == "--CI"
        config[:CI] = true
    elseif arg == "--minimal"
        config[:minimal] = true
    end
end
compiler_options=[]
if config[:backend] == "default"
    @info "Testing with default backend (auto-detected)"
else
    @info "Testing with backend: $(config[:backend])"
    compiler_options = [config[:backend]]
end

if count(f -> startswith(f, "temp_") && endswith(f, ".jl") && isfile(f), readdir()) > 0
    @warn "Found temporary files from a previous test run. Deleting now."
    rm.(filter(f -> startswith(f, "temp_") && endswith(f, ".jl") && isfile(f), readdir()); force=true)
end


@testset "KernelTuner.jl" begin

    @testset "Environment Setup" begin
        # Verify the Python module was actually loaded
        @test string(pytype(KernelTuner.kt[])) == "<class 'module'>"  # Check if it's a Python module
    end

    @testset "Basic API" begin
        # Test a simple function call
        ver = string(KernelTuner.kt[].__version__)
        @test ver isa String
    end

    @testset "Backend detection with GPUDiscovery.jl" begin
        GPUDiscovery = KernelTuner.GPUDiscovery
        backends = detect_julia_gpu_backends()
        @test last(backends) == "cpu"
        @test allunique(backends)
        # Kernel Tuner detects the backends in the same way
        @test backends == pyconvert(Vector{String}, pyimport("kernel_tuner.backends.julia").detect_julia_gpu_backends())
        @test KernelTuner.backend_name.([GPUDiscovery.CUDAPlatform(), GPUDiscovery.ROCmPlatform(), GPUDiscovery.oneAPIPlatform(),
            GPUDiscovery.MetalPlatform(), GPUDiscovery.CPUPlatform()]) == ["cuda", "rocm", "oneapi", "metal", "cpu"]
        # a platform can be passed in the compiler options
        options = KernelTuner.convert_list_options((compiler_options=[GPUDiscovery.MetalPlatform(), "raise_errors=True"],))
        @test pyconvert(Vector{String}, options.compiler_options) == ["metal", "raise_errors=True"]
    end

    @testset "Run a kernel" begin
        # Defining a simple vector add kernel
        kernel_code = """
        using KernelAbstractions

        @kernel function vector_add!(C, A, B, n)
            i = @index(Global)
            if i <= n
                @inbounds C[i] = A[i] + B[i]
            end
        end
        """

        # Verify the code string was created successfully
        @test !isempty(kernel_code)

        # Set up the arguments for the kernel
        size = Int32(10000000)
        rsize = size ÷ 4  # Repeat the base array to reach the desired size
        a = repeat(Float32[1, 2, 3, 4], outer=rsize)
        b = repeat(Float32[10, 20, 30, 40], outer=rsize)
        c = zeros(Float32, size)
        arguments = [c, a, b, size]

        # Run the kernel
        results = KernelTuner.run_kernel(
            "vector_add!",
            kernel_code,
            (size,),
            arguments,
            [],
            compiler_options=compiler_options,
        )

        # Verify the results
        answer = repeat(Float32[11, 22, 33, 44], outer=rsize)
        @test length(results) == length(arguments)
        @test results isa Vector
        @test results[1] isa Vector{Float32}
        @test length(results[1]) == length(arguments[1]) == length(answer)
        @test results[1] == answer
    end

    @testset "Tune a kernel" begin
        # Defining a simple vector add kernel
        kernel_code = """
        using KernelAbstractions

        @kernel function vector_add!(C, A, B, n, block_size_x)
            i = @index(Global)
            if i <= n
                @inbounds C[i] = A[i] + B[i]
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
            ("block_size_x", [32, 64, 128, 256])
        ]

        # Tune the kernel
        results = KernelTuner.tune_kernel(
            "vector_add!",
            kernel_code,
            (size,),
            [c, a, b, size],
            tune_params,
            block_size_names=["block_size_x"],
            answer=[repeat(Float32[11, 22, 33, 44], outer=rsize), nothing, nothing, nothing],
            compiler_options=compiler_options,
        )

        # Verify the results
        @test results[1] isa Vector
        @test length(results[1]) == length(tune_params[1][2])  # number of configurations tested
        @test results[1][1] isa Dict
        @test results[2] isa Dict
        @test "best_config" in keys(results[2])
    end

    @testset "Types and names as tunable parameters" begin
        # types are passed to Kernel Tuner by name, and converted back in the results
        tp, types = KernelTuner.convert_tune_params([("block_size_x", 32:32:64), ("T", [Float16, Float32])])
        @test tp == [("block_size_x", Any[32, 64]), ("T", Any["Float16", "Float32"])]
        @test KernelTuner.types_from_python!(Dict{String,Any}("T" => "Float32", "n" => 1), types) == Dict("T" => Float32, "n" => 1)
        @test KernelTuner.convert_tune_params([("block_size_x", [32, 64])]) == ([("block_size_x", [32, 64])], KernelTuner.TypeParams())
        # a Dict has no order, while the tunable parameters are passed to the kernel in order
        @test_throws ArgumentError KernelTuner.convert_tune_params(Dict("T" => [Float64]))
        @test_throws ArgumentError KernelTuner.tune_kernel("k!", "", (1,), [], Dict("block_size_x" => [32]))

        # the kernel receives the types as `Val{T}`, and other strings as `Val{:name}`
        kernel_code = """
        using KernelAbstractions

        @kernel function combine!(C, @Const(A), ::Val{BX}, ::Val{T}, ::Val{OP}) where {BX, T, OP}
            i = @index(Global)
            x = T(A[i])
            @inbounds C[i] = OP === :add ? x + x : x * x
        end
        """
        n = 4096
        a = Float32.(rand(1:8, n))
        output = Tunable("T", Dict(T => zeros(T, n) for T in (Int32, Float32)))   # an output array of type T
        tune_params = [("block_size_x", [32, 64]), ("T", [Int32, Float32]), ("OP", ["add"])]
        results, env = KernelTuner.tune_kernel(
            "combine!", kernel_code, (n,), [output, a], tune_params;
            answer=[2 .* a, nothing], compiler_options=compiler_options,
        )
        @test length(results) == 4
        @test Set(r["T"] for r in results) == Set([Int32, Float32])
        @test all(r -> r["OP"] == "add", results)
        # the best configuration holds the type as well, not its name
        @test env["best_config"]["T"] in (Int32, Float32)
        @test KernelTuner.best_config_types!(Dict{String,Any}("best_config" => Any[Dict{String,Any}("T" => "Int32")]), types) ==
              Dict("best_config" => [Dict("T" => "Int32")])   # "T" has no Int32 in `types` above, so it is left as is
        @test KernelTuner.best_config_types!(Dict{String,Any}("best_config" => Any[Dict{String,Any}("T" => "Float16")]), types) ==
              Dict("best_config" => [Dict("T" => Float16)])   # the configurations on a Pareto front

        # a Julia function as restriction receives the configuration, with the types
        results, _ = KernelTuner.tune_kernel(
            "combine!", kernel_code, (n,), [output, a], tune_params;
            restrictions=["block_size_x >= 32", p -> p["T"] === Float32 && p["block_size_x"] == 64], compiler_options=compiler_options,
        )
        @test [(r["block_size_x"], r["T"]) for r in results] == [(64, Float32)]
    end

    @testset "Julia-native options" begin
        # failed configurations are marked with the name of the error, as in the cache file
        util = pyimport("kernel_tuner.util")
        failed = KernelTuner.params_to_julia(pydict(Dict("block_size_x" => 32, "__error__" => util.InvalidConfig())))
        @test failed == Dict("block_size_x" => 32, "__error__" => "InvalidConfig")
        @test KernelTuner.from_python(util.RuntimeFailedConfig()) == "RuntimeFailedConfig"
        @test KernelTuner.from_python(Py("plain")) == "plain"

        # options given as pairs or as a dictionary
        @test KernelTuner.name_value_tuples(Dict("max_fevals" => 10)) == [("max_fevals", 10)]
        @test KernelTuner.name_value_tuples(["time_limit" => 30, ("popsize", 8)]) == [("time_limit", 30), ("popsize", 8)]
        objectives = KernelTuner.convert_objectives(["time" => false, "GFLOP/J" => true])
        @test pyisinstance(objectives, pybuiltins.dict)
        @test pyconvert(Vector{String}, pylist(objectives.keys())) == ["time", "GFLOP/J"]
        @test pyconvert(Vector{Bool}, pylist(objectives.values())) == [false, true]
        @test_throws ErrorException KernelTuner.convert_objectives(["time" => "min"])

        # restrictions: strings are kept, Julia functions are called with the configuration by position or by name
        names = ["block_size_x", "P"]
        restrictions = KernelTuner.convert_restrictions(["P > 1", p -> p["block_size_x"] > p["P"]], names)
        @test pyconvert(String, restrictions[0]) == "P > 1"
        @test pyconvert(Bool, restrictions[1](32, 2)) && !pyconvert(Bool, restrictions[1](2, 32))
        @test pyconvert(Bool, restrictions[1](; P=2, block_size_x=32))
        @test pyconvert(Bool, util.check_restrictions(restrictions, pydict(Dict("block_size_x" => 32, "P" => 2)), false))
        @test !pyconvert(Bool, util.check_restrictions(restrictions, pydict(Dict("block_size_x" => 32, "P" => 1)), false))
        @test pylen(KernelTuner.convert_restrictions(p -> true, names)) == 1   # a single restriction
        @test KernelTuner.convert_restrictions(nothing, names) === nothing

        # the name of the energy observable among the observables of an observer
        @test KernelTuner.energy_observable(["power", "nvml_energy", "temperature"]) == "nvml_energy"
        @test KernelTuner.energy_observable(["energy"]) == "energy"
        @test KernelTuner.energy_observable(["power"]) === nothing
    end

    @testset "Notebook helpers" begin
        # Python prints through Julia's stdout
        KernelTuner.forward_python_output()
        output = mktemp() do path, io
            redirect_stdout(io) do
                pyexec("print('printed by Python', flush=True)", pydict())
            end
            close(io)
            read(path, String)
        end
        @test output == "printed by Python\n"
        # no file descriptor, but an OSError as libraries such as alive_progress (pymoo's progress bar) expect
        let namespace = pydict()
            pyexec("""
            import sys
            try:
                sys.stdout.fileno()
                raised = False
            except OSError:
                raised = True
            """, namespace)
            @test pyconvert(Bool, namespace["raised"])
        end
        # printing from another Python thread (as alive_progress does) does not deadlock, and shows up in order
        output = mktemp() do path, io
            redirect_stdout(io) do
                pyexec("""
                import threading, sys
                t = threading.Thread(target=lambda: print('printed by a thread', flush=True))
                t.start()
                t.join()
                print('printed by the main thread', flush=True)
                """, pydict())
            end
            close(io)
            read(path, String)
        end
        @test output == "printed by a thread\nprinted by the main thread\n"
        KernelTuner.forward_python_output(false)
        @test !pyhasattr(pyimport("sys").stdout, "_kerneltuner_jl")

        # the source of a notebook cell by its tag
        mktempdir() do dir
            notebook = joinpath(dir, "notebook.ipynb")
            write(notebook, """
            {"cells": [
              {"cell_type": "markdown", "metadata": {}, "source": ["# Title"]},
              {"cell_type": "code", "metadata": {"tags": ["kernel", "other"]}, "source": ["@kernel function k!(A)\\n", "    A[1] = \\"x\\"\\n", "end"]},
              {"cell_type": "code", "metadata": {"tags": ["text"]}, "source": "a = 1"}
            ], "metadata": {}, "nbformat": 4, "nbformat_minor": 4}
            """)
            @test get_cell_by_tag("kernel"; notebook) == "@kernel function k!(A)\n    A[1] = \"x\"\nend"
            @test get_cell_by_tag("text"; notebook) == "a = 1"
            @test_throws ErrorException get_cell_by_tag("missing"; notebook)
            @test_throws ErrorException get_cell_by_tag("kernel"; notebook=joinpath(dir, "missing.ipynb"))
            @test cd(() -> get_cell_by_tag("text"), dir) == "a = 1"   # the only notebook in the working directory
        end
    end

    @testset "Interrupts" begin
        # Kernel Tuner stops with a KeyboardInterrupt when interrupted, which is raised as an InterruptException in Julia
        namespace = pydict()
        pyexec("""
        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt()
        def failed(*args, **kwargs):
            raise ValueError("not an interrupt")
        """, namespace)
        interrupted, failed = namespace["interrupted"], namespace["failed"]
        @test_throws InterruptException KernelTuner.call_kernel_tuner(interrupted, 1; a=2)
        @test_throws PyException KernelTuner.call_kernel_tuner(failed)
        @test pyconvert(Int, KernelTuner.call_kernel_tuner(pybuiltins.len, pylist([1, 2]))) == 2
    end

    @testset "Julia-native metrics and AccuracyObserver" begin
        # metrics are converted to an ordered Python dict, Julia functions receive a Julia Dict
        metrics = KernelTuner.convert_metrics([
            "GFLOP/s" => "1.0 / (time / 1e3)",
            "work-items" => p -> p["block_size_x"] * p["block_size_y"],
            "double" => p -> 2 * p["work-items"],
        ])
        @test pyconvert(Vector{String}, pylist(metrics.keys())) == ["GFLOP/s", "work-items", "double"]
        params = pydict(Dict("time" => 2.0, "block_size_x" => 32, "block_size_y" => 4, "times" => pylist([1.0, 3.0])))
        params = pyimport("kernel_tuner.util").process_metrics(params, metrics)
        @test pyconvert(Int, params["work-items"]) == 128
        @test pyconvert(Int, params["double"]) == 256
        @test pyconvert(Float64, params["GFLOP/s"]) ≈ 500.0
        @test KernelTuner.params_to_julia(params)["times"] == [1.0, 3.0]
        @test_throws ErrorException KernelTuner.convert_metrics(["bad" => 42])

        # AccuracyObserver with a named metric and with a Julia function
        np = pyimport("numpy")
        answers, outputs = pylist([np.array([1.0, 2.0]), nothing]), pylist([np.array([1.0, 4.0]), np.array([0.0, 0.0])])
        obs = AccuracyObserver("absolute error")
        obs.process_output(answers, outputs)
        @test pyconvert(Float64, obs.get_results()["error"]) ≈ 1.0   # mean absolute error of [0, 2]
        obs = AccuracyObserver((a, o) -> (@assert a isa Array && o isa Array; maximum(abs.(a .- o))); key="max_error")
        obs.process_output(answers, outputs)
        @test pyconvert(Float64, obs.get_results()["max_error"]) ≈ 2.0
    end

    if !config[:minimal]
        @testset "Tune a tunable kernel" begin
            # Defining a vector add kernel with work per thread parameter
            kernel_code = """
            using KernelAbstractions

            @kernel function vector_add!(C, A, B, n, block_size_x,
                                ::Val{WORK_PER_THREAD}) where {WORK_PER_THREAD}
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

            # set up cache
            cache_file = "julia_test_cache.json"
            cache_filepath = joinpath(pwd(), cache_file)
            rm(cache_filepath; force=true)  # clear cache to avoid using old results
            @test isfile(cache_filepath) == false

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

            # set up observers for energy measurement
            observers = []
            energy_observer_fields = []
            if uppercase(config[:backend]) == "CPU"
                @info "Skipping energy measurement, as there is no energy observer for the CPU backend"
            else
                try
                    energy_observer, energy_observer_fields = get_energy_observer_for_backend(config[:backend])
                    observers = [energy_observer]
                catch e
                    @error "Failed to create energy observer for backend $(config[:backend])" exception = e
                end
            end

            # Tune the kernel
            results = KernelTuner.tune_kernel(
                "vector_add!",
                kernel_code,
                (size,),
                [c, a, b, size],
                tune_params,
                observers=observers,
                grid_div_x=["block_size_x", "work_per_thread"],
                block_size_names=["block_size_x"],
                answer=[repeat(Float32[11, 22, 33, 44], outer=rsize), nothing, nothing, nothing],
                compiler_options=compiler_options,
                cache=cache_file,
            )

            # Verify the results
            @test results[1] isa Vector
            @test length(results[1]) == length(tune_params[1][2]) * length(tune_params[2][2])  # number of configurations tested
            @test results[1][1] isa Dict
            @test results[2] isa Dict
            @test "best_config" in keys(results[2])

            # Check the contents of the results
            for result in results[1]
                # check that the tunable parameter keys are present in the result
                for tp in tune_params
                    @test tp[1] in keys(result)
                    @test result[tp[1]] isa Int   # integer parameters stay integers on their way back from Python
                end
                @test result["times"] isa Vector{Float64}

                # check that the expected observer fields are present
                if haskey(result, "time") && result["time"] !== nothing
                    @test result["time"] > 0
                    @test result["time"] < Inf
                    for field in energy_observer_fields
                        @test field in keys(result)
                    end
                end
            end

            # check and delete the cachefile
            @test isfile(cache_filepath) == true
            rm(cache_filepath; force=true)
        end
    end

    if !config[:minimal]
        @testset "Test the optimization algorithms" begin
            for alg in config[:optimization_algorithms]
                @info "Testing optimization algorithm: $alg"

                # Defining a vector add kernel with work per thread parameter
                kernel_code = """
                using KernelAbstractions

                @kernel function vector_add!(C, A, B, n, block_size_x,
                                    ::Val{WORK_PER_THREAD}) where {WORK_PER_THREAD}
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
                max_fevals = (length(tune_params[1][2]) * length(tune_params[2][2])) - 1

                # Tune the kernel
                results = KernelTuner.tune_kernel(
                    "vector_add!",
                    kernel_code,
                    (size,),
                    [c, a, b, size],
                    tune_params,
                    grid_div_x=["block_size_x", "work_per_thread"],
                    block_size_names=["block_size_x"],
                    answer=[repeat(Float32[11, 22, 33, 44], outer=rsize), nothing, nothing, nothing],
                    compiler_options=compiler_options,
                    strategy=alg,
                    strategy_options=[("max_fevals", max_fevals)]
                )

                # Verify the results
                @test results[1] isa Vector
                @test length(results[1]) <= max_fevals # number of configurations tested
                @test results[1][1] isa Dict
                @test results[2] isa Dict
                @test "best_config" in keys(results[2])
            end
        end

        @testset "Multi-objective tuning with NSGA-II" begin
            kernel_code = """
            using KernelAbstractions

            @kernel function vector_add!(C, A, B, n, block_size_x,
                                ::Val{WORK_PER_THREAD}) where {WORK_PER_THREAD}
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

            size = Int32(1000000)
            rsize = size ÷ 4
            a = repeat(Float32[1, 2, 3, 4], outer=rsize)
            b = repeat(Float32[10, 20, 30, 40], outer=rsize)
            c = zeros(Float32, size)
            tune_params = [
                ("block_size_x", [32, 64, 128, 256, 512]),
                ("work_per_thread", [1, 2, 4, 8]),
            ]
            max_fevals = 12

            # with `verbose=true`, pymoo shows a progress bar (alive_progress), which needs the forwarded Python
            # output to behave like a stream without a file descriptor, as it is in a Jupyter notebook
            KernelTuner.forward_python_output()
            results, env = try
                KernelTuner.tune_kernel(
                    "vector_add!",
                    kernel_code,
                    (size,),
                    [c, a, b, size],
                    tune_params,
                    grid_div_x=["block_size_x", "work_per_thread"],
                    block_size_names=["block_size_x"],
                    compiler_options=compiler_options,
                    strategy="nsga2",
                    strategy_options=[("max_fevals", max_fevals), ("popsize", 4)],
                    # a second objective that needs no energy measurements, so that this also runs on the CPU and CI
                    metrics=["threads" => p -> size ÷ p["work_per_thread"]],
                    objectives=["time" => false, "threads" => false],
                    verbose=true,
                )
            finally
                KernelTuner.forward_python_output(false)
            end

            @test results isa Vector{Dict{String,Any}}
            @test 0 < length(results) <= max_fevals
            @test all(r -> haskey(r, "threads") || haskey(r, "__error__"), results)
            # with several objectives, the best configurations are the Pareto front
            pareto_front = env["best_config"]
            @test pareto_front isa AbstractVector
            @test !isempty(pareto_front)
            @test all(c -> c isa AbstractDict && haskey(c, "time") && haskey(c, "threads"), pareto_front)
            # no configuration on the front is dominated by another evaluated configuration
            valid = filter(r -> haskey(r, "time") && r["time"] isa Real, results)
            dominates(x, y) = x["time"] <= y["time"] && x["threads"] <= y["threads"] &&
                              (x["time"] < y["time"] || x["threads"] < y["threads"])
            @test all(c -> !any(r -> dominates(r, c), valid), pareto_front)
        end
    end

    # this is an intensive GPU test, don't run on CI or with CPU backend
    if !config[:minimal] && !config[:CI] && config[:backend] != "CPU"
        @testset "Full integration test with the unmqr_tsmqr kernel" begin
            include("integration_test.jl")
            run_integration_test(compiler_options)  # tunes with valid answers, then checks that invalid answers fail
        end
    end
end
