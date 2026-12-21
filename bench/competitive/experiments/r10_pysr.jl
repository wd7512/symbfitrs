# R10, third rival: the constant optimiser PySR runs on its candidates, called as PySR calls it
# (SymbolicRegression.jl `optimize_constants`), on the trees `r10_native_batched` exports.
#
#   julia --project=ENV -t 4 r10_pysr.jl DIR        # reads DIR/pysr_jobs.json
#
# `pysr_default` keeps PySR's defaults (BFGS with backtracking, 8 iterations, 2 restarts,
# finite differences). `pysr_exact` gives the same optimiser exact gradients (Zygote) and up to
# 1,000 iterations, the strongest setting within its own options. Both use Float64 (PySR's
# default is Float32) and stop at the 100 ms budget. A fit's clock starts at
# `optimize_constants`: building the dataset and tree is free, as they exist during a search.

using SymbolicRegression
using SymbolicRegression: Options, Dataset, PopMember, Expression, Node
using SymbolicRegression: neg, square
using DynamicExpressions: get_scalar_constants, set_scalar_constants!, eval_tree_array
using ADTypes: AutoZygote
using Zygote
using JSON3
using Random: MersenneTwister

const CO = SymbolicRegression.ConstantOptimizationModule
const BINARY = ["+", "-", "*", "/", "^"]
const UNARY = ["exp", "sin", "cos", "tanh", "neg", "square"]
const HISTORY_LIMIT = 100_000

# A parameter used twice in an expression is one optimised value in every place it appears.
# These are the hooks SymbolicRegression documents for choosing what gets optimised.
struct Shared{R}
    inner::R
    slots::Vector{Int}                               # parameter of each constant in the tree
    log::Vector{Tuple{UInt64,Vector{Float64}}}       # every point the optimiser evaluates
end

function CO.get_optimizable_parameters(ex::Expression, options::Options)
    values, inner = get_scalar_constants(ex)
    slots = task_local_storage(:slots)::Vector{Int}
    x0 = [values[findfirst(==(k), slots)] for k in 1:maximum(slots)]
    log = Tuple{UInt64,Vector{Float64}}[]
    task_local_storage(:log, log)
    return x0, Shared(inner, slots, log)
end

function CO.set_optimizable_parameters!(ex::Expression, x, refs::Shared)
    length(refs.log) < HISTORY_LIMIT && push!(refs.log, (time_ns(), collect(Float64, x)))
    set_scalar_constants!(ex, x[refs.slots], refs.inner)
    return nothing
end

function CO.extract_optimizable_gradient(grad, ex::Expression, refs::Shared)
    full = CO.extract_gradient_for_optimization(grad, ex)
    out = zeros(eltype(full), maximum(refs.slots))
    for (value, k) in zip(full, refs.slots)
        out[k] += value
    end
    return out
end

function node(t)
    head = String(t[1])
    head == "p" && return Node{Float64}(; val=Float64(Int(t[2]) + 1))  # marker: parameter index
    head == "x" && return Node{Float64}(; feature=Int(t[2]) + 1)
    if length(t) == 2
        return Node{Float64}(; op=findfirst(==(head), UNARY), l=node(t[2]))
    end
    return Node{Float64}(; op=findfirst(==(head), BINARY), l=node(t[2]), r=node(t[3]))
end

options_for(backend, iterations, budget_ms) = Options(;
    binary_operators=[+, -, *, /, ^],
    unary_operators=[exp, sin, cos, tanh, neg, square],
    autodiff_backend=backend,
    optimizer_iterations=iterations,
    optimizer_nrestarts=2,
    optimizer_options=(time_limit=budget_ms / 1000,),
    save_to_file=false,
)

struct Case
    job::Any
    tree::Any
    dataset::Any
    slots::Vector{Int}
end

function Case(job, options)
    rows = [Float64.(column) for column in job.features]
    X = permutedims(reduce(hcat, rows))
    y = Float64.(job.y)
    ex = Expression(
        node(job.tree); operators=options.operators, variable_names=["x$i" for i in 1:size(X, 1)]
    )
    markers, refs = get_scalar_constants(ex)
    slots = round.(Int, markers)
    set_scalar_constants!(ex, Float64.(job.p0)[slots], refs)
    return Case(job, ex, Dataset(X, y), slots)
end

mean_square(ex, dataset) = begin
    out, ok = eval_tree_array(ex, dataset.X)
    ok ? sum(abs2, out .- dataset.y) / length(out) : Inf
end

# Returns the evaluated points and the start and end times; losses are computed afterwards.
function fit(problem, options)
    ex = copy(problem.tree)
    task_local_storage(:slots, problem.slots)
    member = PopMember(problem.dataset, ex, options; deterministic=false)
    t0 = time_ns()
    CO.optimize_constants(problem.dataset, member, options; rng=MersenneTwister(42))
    t1 = time_ns()
    return task_local_storage(:log), t0, t1
end

function history(problem, log, t0, t1)
    ex = copy(problem.tree)
    _, refs = get_scalar_constants(ex)
    times, losses, best = Float64[], Float64[], Inf
    for (i, (_, x)) in enumerate(log)
        set_scalar_constants!(ex, x[problem.slots], refs)
        loss = mean_square(ex, problem.dataset) / problem.job.denom
        if loss < best
            best = loss
            done = i < length(log) ? log[i + 1][1] : t1  # when that evaluation had finished
            push!(times, (done - t0) / 1e6)
            push!(losses, loss)
        end
    end
    return times, losses
end

function queue(problems, options, workers)
    results = Vector{Any}(undef, length(problems))
    next = Threads.Atomic{Int}(1)
    wall = @elapsed @sync for _ in 1:workers
        Threads.@spawn while true
            i = Threads.atomic_add!(next, 1)
            i > length(problems) && break
            results[i] = fit(problems[i], options)
        end
    end
    return wall, results
end

function main(dir)
    spec = JSON3.read(read(joinpath(dir, "pysr_jobs.json"), String))
    budget = Float64(spec.budget_ms)
    variants = [
        ("pysr_default", options_for(nothing, 8, budget)),
        ("pysr_exact", options_for(AutoZygote(), 1000, budget)),
    ]
    queued = [i for (i, j) in enumerate(spec.jobs) if j.grid == "queue"]
    fits, queues = Any[], Any[]
    for (name, options) in variants
        problems = [Case(job, options) for job in spec.jobs]
        seen = Set{String}()
        for p in problems  # compile every expression once, off the clock
            p.job.model in seen || (push!(seen, p.job.model); fit(p, options))
        end
        for p in problems
            fit(p, options)
            log, t0, t1 = fit(p, options)
            t, loss = history(p, log, t0, t1)
            push!(fits, (; p.job.pid, p.job.start, solver=name, t, loss))
        end
        for workers in (1, 2, 4)
            workers <= Threads.nthreads() || continue
            runs = [queue(problems[queued], options, workers) for _ in 1:3]
            wall, results = sort(runs; by=first)[2]
            losses = map(problems[queued], results) do p, (log, t0, t1)
                _, loss = history(p, log, t0, t1)
                isempty(loss) ? nothing : minimum(loss)
            end
            push!(queues, (; solver=name, workers, mode="amortised", wall_s=wall, losses))
            println(name, " workers=", workers, " wall_s=", wall)
        end
    end
    meta = (;
        julia=string(VERSION),
        symbolic_regression=string(pkgversion(SymbolicRegression)),
        optim=string(pkgversion(CO.Optim)),
        note="JIT compilation is warmed off the clock; queue rows are amortised only",
    )
    open(joinpath(dir, "pysr_results.json"), "w") do io
        JSON3.write(io, (; meta, fits, queue=queues); allow_inf=true)
    end
end

main(ARGS[1])
