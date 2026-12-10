# Helpers for using KernelTuner.jl in a Jupyter notebook: live output while tuning, and the source code of a kernel that
# is defined in a notebook cell.

export forward_python_output, get_cell_by_tag

# Whether this is a running Jupyter notebook (IJulia)
in_ijulia() = isdefined(Main, :IJulia) && Main.IJulia isa Module && isdefined(Main.IJulia, :inited) && Main.IJulia.inited

const python_stdout = Ref{Py}()   # Python's own `sys.stdout`, while its output is forwarded to Julia

"""
    forward_python_output()

Lets Python print through Julia's `stdout`, so that what Kernel Tuner prints (e.g. each configuration with
`verbose=true`) is shown while it is tuning. Without it, Python buffers its output when it is not writing to a
terminal, so that in a Jupyter notebook the output only shows up once the cell is done, or later.

Called automatically when KernelTuner.jl is loaded in a Jupyter notebook (IJulia). Undo with
`forward_python_output(false)`.
"""
function forward_python_output(enable::Bool=true)
    sys = pyimport("sys")
    if !enable
        isassigned(python_stdout) && (sys.stdout = python_stdout[])
        return nothing
    end
    pyhasattr(sys.stdout, "_kerneltuner_jl") && return nothing   # forwarded already
    namespace = pydict()
    pyexec("""
    import io, threading
    class JuliaOutput:
        # Julia is only called from the main thread (the one Julia runs Python on): calling it from another Python
        # thread, e.g. the one alive_progress draws pymoo's progress bar with, deadlocks while the main thread waits
        # in Python. Text from other threads is kept until the main thread writes or flushes.
        encoding = "utf-8"
        errors = "replace"
        _kerneltuner_jl = True
        def __init__(self, write, flush):
            self._write, self._flush = write, flush
            self._pending, self._lock = [], threading.Lock()
        def _on_main_thread(self):
            return threading.current_thread() is threading.main_thread()
        def _write_pending(self):
            with self._lock:
                pending, self._pending = "".join(self._pending), []
            if pending:
                self._write(pending)
        def write(self, text):
            if not text:
                return 0
            if self._on_main_thread():
                self._write_pending()
                self._write(text)
            else:
                with self._lock:
                    self._pending.append(text)
            return len(text)
        def flush(self):
            if self._on_main_thread():
                self._write_pending()
                self._flush()
        def isatty(self):
            return False
        def fileno(self):
            # not backed by a file descriptor, like io.StringIO: libraries such as alive_progress (used by pymoo
            # for its progress bar) call this and expect an OSError when there is none
            raise io.UnsupportedOperation("fileno")
        def writable(self):
            return True
        def readable(self):
            return False
    """, namespace)
    python_stdout[] = sys.stdout
    # `stdout` is looked up on every call, as e.g. IJulia and `redirect_stdout` replace it
    sys.stdout = namespace["JuliaOutput"](text -> (print(stdout, text); nothing), () -> (flush(stdout); nothing))
    return nothing
end

# The notebook this session runs: Jupyter passes its path in `JPY_SESSION_NAME`, otherwise it is the notebook in the
# working directory, if there is exactly one.
function current_notebook()
    session = get(ENV, "JPY_SESSION_NAME", "")
    endswith(session, ".ipynb") && isfile(session) && return session
    notebooks = filter(f -> endswith(f, ".ipynb") && isfile(f), readdir())
    length(notebooks) == 1 && return only(notebooks)
    error("Could not tell which notebook this is ($(isempty(notebooks) ? "no" : "several") notebooks in $(pwd())): " *
          "pass it with the `notebook` keyword argument, e.g. get_cell_by_tag(tag; notebook=\"my_notebook.ipynb\")")
end

# The code that was run in this notebook session (IJulia's input history), `nothing` if it is not available.
function executed_cells()
    in_ijulia() || return nothing
    return try
        String[strip(code) for code in values(Main.IJulia.In)]
    catch
        nothing
    end
end

"""
    get_cell_by_tag(tag; notebook=<this notebook>) -> String

The source code of the cell with the tag `tag` in a Jupyter notebook, for example to pass a kernel that is defined in a
notebook cell to [`tune_kernel`](@ref), which needs the source code of the kernel:

```julia
results, env = tune_kernel("vector_add!", get_cell_by_tag("vector_add_kernel"), problem_size, arguments, tune_params)
```

A tag is added to a cell in the cell's metadata (in Jupyter: View → Right Sidebar → Show Notebook Tools → Common Tools → Cell Tags; in VS Code:
"Add Cell Tag" in the cell's menu). `notebook` is the path of the notebook file, by default the notebook that is
running, or the only notebook in the working directory.

The cell is read from the notebook file, so the notebook must be saved after changing the cell. In a Jupyter notebook,
a warning is shown when the saved cell is not what was last run in this session.
"""
function get_cell_by_tag(tag::AbstractString; notebook::Union{AbstractString,Nothing}=nothing)
    path = isnothing(notebook) ? current_notebook() : notebook   # only look for the notebook when none is given
    isfile(path) || error("Notebook not found: $path")
    cells = get(parse_json(read(path, String)), "cells", Any[])
    tagged = filter(cells) do cell
        metadata = get(cell, "metadata", nothing)
        metadata isa AbstractDict && tag in get(metadata, "tags", Any[])
    end
    isempty(tagged) && error("No cell with tag \"$tag\" in $path")
    length(tagged) > 1 && error("$(length(tagged)) cells have the tag \"$tag\" in $path, expected one")
    source = get(only(tagged), "source", "")
    source = source isa AbstractString ? String(source) : join(source)
    executed = executed_cells()
    if !isnothing(executed) && !isempty(executed) && strip(source) ∉ executed
        @warn "The cell with tag \"$tag\" in $path differs from what was run in this session: " *
              "save the notebook to use the cell as it is now (or run the cell if you have not yet)."
    end
    return source
end
