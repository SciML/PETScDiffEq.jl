using PrecompileTools: @compile_workload, @setup_workload

function _wl_decay!(du, u, p, t)
    for i in eachindex(u)
        du[i] = -u[i] + (i > 1 ? u[i - 1] : zero(eltype(u)))
    end
    return nothing
end

function _wl_stiff!(du, u, p, t)
    du[1] = -p[1] * u[1] + p[2] * u[2]
    du[2] = p[1] * u[1] - p[2] * u[2] - u[2]^2
    return nothing
end

_wl_oop(u, p, t) = -u
_wl_cost!(out, u, p, t, i) = (out .= u; nothing)
_wl_residual!(r, du, u, p, t) = (r .= du .+ u; nothing)
_wl_cond(u, t, integ) = u[1] - 0.75
_wl_affect!(integ) = (integ.u[1] = 1.0; nothing)
_wl_when(u, t, integ) = t > 0.5

# Under mpiexec or srun, MPI_Init in the precompiling process aborts it.
_under_mpi_launcher() = any(
    k -> startswith(k, "PMI_") || startswith(k, "PMIX_") || startswith(k, "OMPI_COMM_WORLD_"),
    keys(ENV),
)

# Saved in the package image: whether a launcher kept the workload out of it.
const WORKLOAD_SKIPPED = Ref(false)

# Outside a launcher the image can be rebuilt, so that is where a session is told.
function _note_skipped_workload()
    WORKLOAD_SKIPPED[] && ccall(:jl_generating_output, Cint, ()) == 0 &&
        !_under_mpi_launcher() || return nothing
    @info "PETScDiffEq was precompiled under an MPI launcher, which leaves out its " *
        "precompile workload, so the first solves of each session compile more. To " *
        "rebuild it with the workload, run `Base.compilecache(Base.PkgId(PETScDiffEq))` " *
        "in a session started without the launcher, such as this one, and restart Julia."
    return nothing
end

function _run_workload()
    WORKLOAD_SKIPPED[] = _under_mpi_launcher()
    WORKLOAD_SKIPPED[] && return nothing
    builds = _loaded_builds()
    if Float64 in builds
        u0, tspan = [1.0, 0.5], (0.0, 1.0)
        prob = SciMLBase.ODEProblem(_wl_decay!, u0, tspan)
        pprob = SciMLBase.ODEProblem(_wl_stiff!, u0, tspan, [2.0, 1.0])
        SciMLBase.solve(prob, TSRK())
        SciMLBase.solve(prob, TSRK(); abstol = 1.0e-8, reltol = 1.0e-8)
        SciMLBase.solve(prob, TSRK("4"); dt = 0.1, saveat = 0.5)
        SciMLBase.solve(pprob, TSRK())
        for p in (SciMLBase.NullParameters(), [1.0])
            oop = SciMLBase.ODEProblem(_wl_oop, u0, tspan, p)
            SciMLBase.solve(oop, TSRK())
            SciMLBase.solve(oop, TSRosW())
        end
        SciMLBase.solve(pprob, TSRosW())
        SciMLBase.solve(pprob, TSImplicit("bdf"))
        # Most problems carry no parameters, which specializes differently from pprob.
        SciMLBase.solve(prob, TSRosW())
        SciMLBase.solve(prob, TSImplicit("bdf"))
        SciMLBase.solve(prob, TSRK(); saveat = 0.1)
        SciMLBase.solve(prob, TSRK(); callback = SciMLBase.ContinuousCallback(_wl_cond, _wl_affect!))
        SciMLBase.solve(prob, TSRK(); callback = SciMLBase.DiscreteCallback(_wl_when, _wl_affect!))
        mm_f = SciMLBase.ODEFunction(_wl_decay!; mass_matrix = [1.0 0.0; 0.0 1.0])
        SciMLBase.solve(SciMLBase.ODEProblem(mm_f, u0, tspan), TSImplicit("bdf"))
        SciMLBase.solve(
            SciMLBase.DAEProblem(_wl_residual!, -u0, u0, tspan; differential_vars = [true, true]),
            TSDAE(),
        )
        SciMLBase.solve(
            SciMLBase.DAEProblem(
                _wl_residual!, -u0, u0, tspan, [1.0]; differential_vars = [true, true],
            ), TSDAE(),
        )
        sparse_f = SciMLBase.ODEFunction(
            _wl_decay!; jac_prototype = SparseArrays.sparse([1, 2, 2], [1, 1, 2], ones(3)),
        )
        SciMLBase.solve(SciMLBase.ODEProblem(sparse_f, u0, tspan), TSImplicit("bdf"))
        integ = SciMLBase.init(prob, TSRK())
        SciMLBase.step!(integ)
        integ((integ.tprev + integ.t) / 2)
        SciMLBase.solve!(integ)
        _discrete_adjoint(
            pprob, TSRK("4"), PETScAdjoint(); t = [0.0, 1.0], dgdu_discrete = _wl_cost!,
            dt = 0.1, adaptive = false,
        )
    end
    Float32 in builds && SciMLBase.solve(
        SciMLBase.ODEProblem(_wl_decay!, Float32[1, 0.5], (0.0f0, 1.0f0)), TSRK();
        dt = 0.1f0,
    )
    ComplexF64 in builds &&
        SciMLBase.solve(SciMLBase.ODEProblem(_wl_decay!, ComplexF64[1, 0.5im], (0.0, 1.0)), TSRK())
    return nothing
end

@setup_workload begin
    @compile_workload begin
        __init__()
        try
            _run_workload()
        catch
            # A PETSc that cannot run here must leave the package loadable.
        end
    end
    # A finished integrator keeps its TS, whose finalizer would look up symbols after this.
    foreach(_destroy!, collect(keys(LIVE_HANDLES)))
    # The workload's pointers and handles belong to the precompiling process.
    empty!(CALLBACKS)
    empty!(PETSC_SYMBOLS)
    empty!(EXIT_CLEANUP_ARMED)
    empty!(LIVE_HANDLES)
    empty!(COLORINGS)
end
