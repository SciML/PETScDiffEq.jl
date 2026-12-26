module PETScDiffEq

using ADTypes: ADTypes, AutoFiniteDiff, AutoForwardDiff
using ConstructionBase: ConstructionBase
using DiffEqBase: DiffEqBase
using DifferentiationInterface: DifferentiationInterface as DI
using ForwardDiff: ForwardDiff
using FunctionWrappers: FunctionWrappers
using LinearAlgebra: LinearAlgebra, mul!
using MPI: MPI
using PETSc: PETSc
using Libdl: Libdl
using PETSc.LibPETSc: LibPETSc
using SciMLBase: SciMLBase
using SciMLLogging: SciMLLogging
using SciMLOperators: SciMLOperators
using SparseArrays: SparseArrays, SparseMatrixCSC, findnz, nonzeros, nzrange, rowvals,
    sparse
using SparseMatrixColorings: SparseMatrixColorings
using SymbolicIndexingInterface: SymbolicIndexingInterface as SII

include("petsc_compat.jl")

export TSRK, TSRosW, TSImplicit, TSIRK, TSARKIMEX, TSDAE, TSMPRK, TSGeneric,
    TSBasicSymplectic, TSAlpha2, PETScIntegrator, PETScAdjoint, set_stencil_values!

abstract type PETScTSAlgorithm <: SciMLBase.AbstractODEAlgorithm end
abstract type PETScTSDAEAlgorithm <: SciMLBase.AbstractDAEAlgorithm end

const AnyPETScTS = Union{PETScTSAlgorithm, PETScTSDAEAlgorithm}

"""
    TSRK(subtype = "5dp", petsc_options = String[]; comm = MPI.COMM_SELF, dm = nothing)

Explicit Runge-Kutta from PETSc's `TSRK`. `subtype` is a PETSc `TSRKType`
without its prefix, such as `"3bs"`, `"5dp"`, `"5f"` or `"5bs"`.

Adapts on its embedded error estimate, so `reltol` and `abstol` apply. PETSc
gives `"1fe"`, `"2b"`, `"3"` and `"4"` no such estimate, so those step at the
`dt` you give and warn if you pass a tolerance. Being explicit it never forms
a Jacobian and ignores an `ODEFunction`'s `jac`, and it cannot carry a mass
matrix.

`petsc_options` are command-line style tokens passed to PETSc for this solve,
for example `["-ts_adapt_type", "none"]`. They are parsed after the options
this package sets, so they win, except for the few the solvers page lists as refused.

A `comm` other than `MPI.COMM_SELF` runs the solve distributed over it, with `u0`
holding this rank's rows; see the MPI section of the documentation. A `dm`, a DMDA, DMStag
or DMPlex from PETSc.jl, runs it on the DM's communicator and gives `f` the state ghosted from
the DM, as that section describes.
"""
struct TSRK <: PETScTSAlgorithm
    subtype::String
    petsc_options::Vector{String}
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}
end

TSRK(
    subtype::AbstractString = "5dp",
    petsc_options::AbstractVector{<:AbstractString} = String[];
    comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
) = TSRK(
    _check_subtype("TSRK", subtype, _RK_ORDER), _petsc_tokens(petsc_options),
    _alg_comm(comm, dm), dm,
)

"""
    TSRosW(subtype = "ra34pw2", petsc_options = String[]; autodiff = AutoForwardDiff(), comm = MPI.COMM_SELF, dm = nothing)

Rosenbrock-W from PETSc's `TSROSW`. `subtype` is a PETSc `TSRosWType` without
its prefix, such as `"2m"`, `"ra34pw2"` or `"r34prw"`.

Adapts on its embedded error estimate, except for `"theta1"` and `"theta2"`,
which PETSc gives none, so they step at the `dt` you give and warn if you pass
a tolerance. Linearly implicit, so it uses an `ODEFunction`'s `jac`, and it
accepts a mass matrix.

Without a `jac` the Jacobian comes from `autodiff`: ForwardDiff by default, colouring a
sparse `jac_prototype`, or `AutoFiniteDiff()` to have PETSc difference the step's own
equations, colouring a sparse prototype too. For a complex state `f` has to be holomorphic,
and one that is not is refused under ForwardDiff.

PETSc's implementation assumes a right-hand side that does not depend on `t`.
When it does, `"2p"`, `"2m"`, `"ra3pw"`, `"ra34pw2"`, `"r34prw"` and `"assp3p3s1c"`
keep their order, and every other type, including all the fourth-order ones,
converges at first order with or without a `jac`. Carrying `t` as an extra state
whose derivative is 1 restores their order.

On a linear right-hand side that does not depend on `t`, `"ra3pw"`'s embedded error
estimate is zero with an exact Jacobian and far too small with a differenced one, so an adaptive solve
reports success with an error well above the tolerance. Step it with a fixed `dt` on
such problems.

`"assp3p3s1c"` needs a Jacobian, which `AutoFiniteDiff()` does not give it, and cannot
take a mass matrix, which PETSc leaves out of its explicit first stage. `"lassp3p4s2c"`, `"llssp3p4s2c"` and `"ark3"` are refused.
They end on an explicit stage: without a Jacobian PETSc stops and asks for one, and with
one it does not restore its Jacobian lag after that stage, so an adaptive solve fails
within its first two steps and a fixed-step solve diverges.

A `comm` other than `MPI.COMM_SELF` runs the solve distributed over it, as for [`TSRK`](@ref).
There `autodiff` defaults to `AutoFiniteDiff()`, `AutoForwardDiff()` colours the whole pattern of
a sparse `jac_prototype` holding this rank's rows with global columns, and a `jac` fills those
rows; see the MPI section of the documentation.
With a `dm` the Jacobian is the DM's own matrix, with the pattern of its stencil, which a
`jac` fills through PETSc's matrix API from the ghosted `u`. Without one `autodiff` defaults
there to `AutoFiniteDiff()`, PETSc colouring the matrix and differencing `f` into it, and on a
DMDA `AutoForwardDiff()` fills it from `f` run on dual numbers, seeded by the same colours.
"""
struct TSRosW <: PETScTSAlgorithm
    subtype::String
    petsc_options::Vector{String}
    autodiff::ADTypes.AbstractADType
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}
end

TSRosW(
    subtype::AbstractString = "ra34pw2",
    petsc_options::AbstractVector{<:AbstractString} = String[];
    comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
    autodiff = _default_autodiff(comm, dm),
) = TSRosW(
    _check_subtype("TSRosW", subtype, _ROSW_ORDER), _petsc_tokens(petsc_options),
    _check_autodiff(autodiff),
    _alg_comm(comm, dm), dm,
)

"""
    TSImplicit(subtype = "beuler"; order = nothing, autodiff = AutoForwardDiff(), comm = MPI.COMM_SELF, dm = nothing)
    TSImplicit(subtype, theta; ...)
    TSImplicit(subtype, [theta,] petsc_options; ...)

Fully implicit methods from PETSc: `"beuler"`, `"cn"`, `"theta"` and `"bdf"`. The types
[`TSGeneric`](@ref) refuses, such as `"alpha2"` or `"discgrad"`, are refused here too.
`theta` sets the parameter of the theta method, where `0.5` is Crank-Nicolson
and `1.0` is backward Euler.

`order` sets the BDF order, 1 through 6. PETSc's own default is 2, which on a
stiff problem can cost an order of magnitude in steps against a higher-order
method, so raise it when comparing against one.

Only `"bdf"` carries an embedded error estimate and adapts; the others step at
the `dt` you give and warn if you pass a tolerance. All of them use an
`ODEFunction`'s `jac` and accept a mass matrix, which makes a singular mass
matrix an index-1 differential-algebraic problem.

Without a `jac` the Jacobian comes from `autodiff`: ForwardDiff by default, colouring a
sparse `jac_prototype`, or `AutoFiniteDiff()` to have PETSc difference the step's own
equations, colouring a sparse prototype too. For a complex state `f` has to be holomorphic,
since PETSc's Newton iteration takes a complex Jacobian, and one that is not is refused
under ForwardDiff.

A `comm` other than `MPI.COMM_SELF` runs the solve distributed over it, as for [`TSRK`](@ref).
There `autodiff` defaults to `AutoFiniteDiff()`, `AutoForwardDiff()` colours the whole pattern of
a sparse `jac_prototype` holding this rank's rows with global columns, and a `jac` fills those
rows; see the MPI section of the documentation.
With a `dm` the Jacobian is the DM's own matrix, with the pattern of its stencil, which a
`jac` fills through PETSc's matrix API from the ghosted `u`. Without one `autodiff` defaults
there to `AutoFiniteDiff()`, PETSc colouring the matrix and differencing `f` into it, and on a
DMDA `AutoForwardDiff()` fills it from `f` run on dual numbers, seeded by the same colours.
"""
struct TSImplicit <: PETScTSAlgorithm
    subtype::String
    theta::Union{Nothing, Float64}
    order::Union{Nothing, Int}
    petsc_options::Vector{String}
    autodiff::ADTypes.AbstractADType
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}
end

function _bdf_order(subtype, order)
    order === nothing && return nothing
    subtype == "bdf" ||
        throw(ArgumentError("`order` applies to TSImplicit(\"bdf\"), not \"$subtype\""))
    order isa Real && isinteger(order) && 1 <= order <= 6 ||
        throw(ArgumentError("PETSc supports BDF orders 1 through 6, got $order"))
    return Int(order)
end

function _theta(subtype, theta)
    subtype == "theta" ||
        throw(ArgumentError("`theta` applies to TSImplicit(\"theta\"), not \"$subtype\""))
    0 < theta <= 1 || throw(ArgumentError("PETSc takes `theta` in (0, 1], got $theta"))
    return Float64(theta)
end

TSImplicit(
    subtype::AbstractString = "beuler"; order = nothing,
    comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
    autodiff = _default_autodiff(comm, dm),
) = TSImplicit(
    _drivable(subtype), nothing, _bdf_order(subtype, order), String[], _check_autodiff(autodiff),
    _alg_comm(comm, dm), dm,
)
TSImplicit(
    subtype::AbstractString, theta::Real; order = nothing,
    comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
    autodiff = _default_autodiff(comm, dm),
) = TSImplicit(
    _drivable(subtype), _theta(subtype, theta), _bdf_order(subtype, order), String[],
    _check_autodiff(autodiff), _alg_comm(comm, dm), dm,
)
TSImplicit(
    subtype::AbstractString, petsc_options::AbstractVector{<:AbstractString};
    order = nothing, comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
    autodiff = _default_autodiff(comm, dm),
) = TSImplicit(
    _drivable(subtype), nothing, _bdf_order(subtype, order),
    _petsc_tokens(petsc_options), _check_autodiff(autodiff),
    _alg_comm(comm, dm), dm,
)
TSImplicit(
    subtype::AbstractString, theta::Real,
    petsc_options::AbstractVector{<:AbstractString}; order = nothing,
    comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
    autodiff = _default_autodiff(comm, dm),
) = TSImplicit(
    _drivable(subtype), _theta(subtype, theta), _bdf_order(subtype, order),
    _petsc_tokens(petsc_options), _check_autodiff(autodiff),
    _alg_comm(comm, dm), dm,
)

"""
    TSIRK(nstages = 3, petsc_options = String[]; autodiff = AutoForwardDiff(), comm = MPI.COMM_SELF, dm = nothing)

Gauss-Legendre implicit Runge-Kutta from PETSc's `TSIRK`, of order `2 *
nstages`: one stage is the implicit midpoint rule at order 2, two stages give
order 4 and three give order 6. Measured at each of those.

Fixed step: PETSc gives this family no embedded error estimate, so it steps at
the `dt` you give and warns if you pass a tolerance.

Needs a Jacobian, from the `ODEFunction`'s `jac` or from `autodiff`, and refuses
`AutoFiniteDiff()` rather than letting PETSc fail, since it solves all stages as
one coupled system whose matrix it cannot build from finite differences. That coupled matrix is a Kronecker product with the
Jacobian, which has no LU factorisation, so this algorithm defaults to
`-pc_type pbjacobi` unless your own `petsc_options` set a `-pc_type`. So does `"irk"`
picked by [`TSGeneric`](@ref) or by `-ts_type`.

A wrong Jacobian is not caught here. Where the other implicit families fail to
converge, this one reports success and returns a wrong answer, so check a
hand-written `jac` against a solve without one before trusting it.

A mass matrix is rejected. PETSc's coupled-stage matrix assumes `dF/du̇ = I`,
and with a non-identity mass matrix the answer drifts further from the true one
as `dt` shrinks instead of failing, which is worse than an error.

A `comm` other than `MPI.COMM_SELF` runs the solve distributed over it, as for [`TSRK`](@ref).
There it needs a `jac` or `autodiff = AutoForwardDiff()`, with a sparse `jac_prototype` holding
this rank's rows with global columns. Any split of the state works: PETSc lays out its stage
vector by its own even split, so on any other the solve runs on that one and moves the state to
and from each rank's block around every call to `f` and `jac`; see the MPI section of the
documentation. A `dm` runs it as well, with `autodiff` defaulting to `AutoForwardDiff()`, which
needs a DMDA; on a DMStag or a DMPlex give it a `jac`. PETSc also strides the stage vector by
the state's block size, which only a block size of 1 gets right, so the solve runs on a plain
vector, on PETSc's split when the DM's is another, with the DM's matrix copied to that split at
every Jacobian.
"""
struct TSIRK <: PETScTSAlgorithm
    nstages::Int
    petsc_options::Vector{String}
    autodiff::ADTypes.AbstractADType
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}
end

TSIRK(
    nstages::Integer = 3, petsc_options::AbstractVector{<:AbstractString} = String[];
    comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
    autodiff = dm === nothing ? _default_autodiff(comm, dm) : AutoForwardDiff(),
) = TSIRK(
    nstages >= 1 ? Int(nstages) :
        throw(ArgumentError("`nstages` must be at least 1, got $nstages")),
    _petsc_tokens(petsc_options), _check_autodiff(autodiff),
    _alg_comm(comm, dm), dm,
)

"""
    TSDAE(subtype = "bdf", petsc_options = String[]; order = nothing, autodiff = AutoForwardDiff(), comm = MPI.COMM_SELF, dm = nothing)

Fully implicit methods applied to a `DAEProblem`, whose residual `G(t, u, u') = 0`
is exactly the form PETSc's `IFunction` takes. `subtype` is `"beuler"`, `"cn"`,
`"theta"` or `"bdf"`, and the types [`TSGeneric`](@ref) refuses are refused here too. There is no `theta` argument as [`TSImplicit`](@ref) has: `"theta"`
runs PETSc's default of 0.5, and `petsc_options` such as `["-ts_theta_theta", "1.0"]` set
another.

A `DAEFunction`'s `jac(J, du, u, p, gamma, t)` is `gamma * dG/du' + dG/du`,
which is what PETSc's `IJacobian` wants whole, so it is passed straight through
and `gamma` is PETSc's shift. Without one the Jacobian comes from `autodiff`, as for
[`TSImplicit`](@ref).

`order` sets the BDF order, 1 through 6, and carries the same warning as
[`TSImplicit`](@ref): PETSc's own default is 2.

Only `"bdf"` adapts; the others step at the `dt` you give. PETSc derives the initial
derivative itself, so `du0` is used only to check and solve for a consistent start, as
`initializealg` asks; see the DAE initialization section of the documentation.

A `comm` other than `MPI.COMM_SELF` runs the solve distributed over it, as for [`TSRK`](@ref).
There `autodiff` defaults to `AutoFiniteDiff()`, `AutoForwardDiff()` colours the whole pattern of
a sparse `jac_prototype` holding this rank's rows with global columns, and a `jac` fills those
rows; see the MPI section of the documentation.
With a `dm` the Jacobian is the DM's own matrix, with the pattern of its stencil, which a
`jac` fills through PETSc's matrix API from the ghosted `u`, or which PETSc colours and
differences `f` into when there is none, with `autodiff` then at its default there,
`AutoFiniteDiff()`.
"""
struct TSDAE <: PETScTSDAEAlgorithm
    subtype::String
    order::Union{Nothing, Int}
    petsc_options::Vector{String}
    autodiff::ADTypes.AbstractADType
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}
end

TSDAE(
    subtype::AbstractString = "bdf",
    petsc_options::AbstractVector{<:AbstractString} = String[];
    order = nothing, comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
    autodiff = _default_autodiff(comm, dm),
) = TSDAE(
    _drivable(subtype), _bdf_order(subtype, order), _petsc_tokens(petsc_options),
    _check_autodiff(autodiff), _alg_comm(comm, dm), dm,
)

"""
    TSARKIMEX(subtype = "3", petsc_options = String[]; autodiff = AutoForwardDiff(), comm = MPI.COMM_SELF, dm = nothing)

Additive Runge-Kutta IMEX from PETSc's `TSARKIMEX`. `subtype` is a PETSc
`TSARKIMEXType` without its prefix, such as `"2e"`, `"3"`, `"4"` or `"5"`.

Takes a `SplitODEProblem` whose `f1` is integrated implicitly and whose `f2`
is integrated explicitly, and uses `f1`'s Jacobian when the problem carries
one. Without one, `f1`'s Jacobian comes from `autodiff`, as for
[`TSImplicit`](@ref). A plain `ODEProblem` is treated as fully implicit with the explicit part
left at zero, which is PETSc's own default. Adapts on its embedded error
estimate, except for `"prssp2"`, `"ars443"` and `"bpr3"`, which PETSc gives
none, so they step at the `dt` you give and warn if you pass a tolerance.

`"ars122"` needs a `SplitODEProblem`: it has an explicit first stage and is not stiffly
accurate, so PETSc cannot evaluate its first-stage slope when the whole problem is
implicit. A mass matrix is taken on a plain `ODEProblem`, not on a `SplitODEProblem`.

`"bpr3"` is refused on a `SplitODEProblem`, where it converges at first order. On a
plain `ODEProblem` PETSc does not use its explicit tableau, and it keeps order 3.

PETSc's DIRK tableaux, such as `"es213sal"`, have no explicit part, so they take a
`SplitODEProblem`'s `f2` implicitly along with `f1`.

A `comm` other than `MPI.COMM_SELF` runs the solve distributed over it, as for [`TSRK`](@ref).
There `autodiff` defaults to `AutoFiniteDiff()`, `AutoForwardDiff()` colours the whole pattern of
a sparse `jac_prototype` holding this rank's rows with global columns, and a `jac` fills those
rows; see the MPI section of the documentation.
With a `dm` the Jacobian is the DM's own matrix, with the pattern of its stencil, which a
`jac` fills through PETSc's matrix API from the ghosted `u`. Without one `autodiff` defaults
there to `AutoFiniteDiff()`, PETSc colouring the matrix and differencing `f` into it, and on a
DMDA `AutoForwardDiff()` fills it from `f` run on dual numbers, seeded by the same colours.
"""
struct TSARKIMEX <: PETScTSAlgorithm
    subtype::String
    petsc_options::Vector{String}
    autodiff::ADTypes.AbstractADType
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}
end

TSARKIMEX(
    subtype::AbstractString = "3",
    petsc_options::AbstractVector{<:AbstractString} = String[];
    comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
    autodiff = _default_autodiff(comm, dm),
) = TSARKIMEX(
    _check_subtype("TSARKIMEX", subtype, _ARKIMEX_ORDER, _ARKIMEX_DIRK),
    _petsc_tokens(petsc_options), _check_autodiff(autodiff),
    _alg_comm(comm, dm), dm,
)

const _MPRK_TWO_WAY = ("2a22", "2a32", "p2", "p3")
const _MPRK_THREE_WAY = ("2a23", "2a33")

function _check_mprk(slow, medium, subtype, distributed)
    _check_subtype("TSMPRK", subtype, _MPRK_ORDER)
    for (name, v) in (("slow", slow), ("medium", medium))
        all(i -> i >= 1, v) || throw(ArgumentError("`$name` indices start at 1"))
        length(unique(v)) == length(v) || throw(ArgumentError("`$name` repeats an index"))
    end
    isempty(intersect(slow, medium)) ||
        throw(ArgumentError("`slow` and `medium` share an index"))
    three = !isempty(medium) || distributed && subtype in _MPRK_THREE_WAY
    subtype in (three ? _MPRK_THREE_WAY : _MPRK_TWO_WAY) || throw(
        ArgumentError(
            !three ?
                "`$subtype` needs a `medium` split as well; without one use " *
                join(map(t -> "\"$t\"", _MPRK_TWO_WAY), ", ") :
                "`$subtype` takes only two splits, so leave `medium` out; with " *
                "one use " * join(map(t -> "\"$t\"", _MPRK_THREE_WAY), " or "),
        ),
    )
    return nothing
end

"""
    TSMPRK(slow, subtype = "p2", petsc_options = String[]; comm = MPI.COMM_SELF, dm = nothing)
    TSMPRK(slow, medium, subtype = "2a23", petsc_options = String[]; comm = MPI.COMM_SELF, dm = nothing)

PETSc's multirate partitioned Runge-Kutta. `slow` lists the indices of the state
that are integrated with the outer step; everything else is advanced on a smaller
one. Both parts come from the problem's own `f`, which is evaluated in full and
then read row by row, so nothing beyond the index list is asked of the caller.

Passing a `medium` set as well splits the state three ways, which is what PETSc's
`"2a23"` and `"2a33"` want. Whatever neither set names is the fast part.

Explicit, so a mass matrix is refused and a `jac` is ignored. Without a
`medium` set `subtype` is one of `"2a22"`, `"2a32"`, `"p2"` or `"p3"`; with one it
is `"2a23"` or `"2a33"`.

The fast part is stepped on a shorter clock, so the step this tolerates is larger
than an explicit single-rate method's: on `u' = [-u1, -100u2]` with only the first
component slow, `"p3"` holds to `dt = 0.0425` against `TSRK("5dp")`'s `0.03`. The
ratio is fixed by the tableau rather than by the stiffness, so a separation much
wider than that is not something these methods can absorb.

A `comm` other than `MPI.COMM_SELF` runs the solve distributed over it, as for [`TSRK`](@ref).
There `slow` and `medium` index this rank's rows and may be empty on some ranks, as long as
some rank names a slow row and, for `"2a23"` and `"2a33"`, a medium one. A `dm` is refused.
"""
struct TSMPRK <: PETScTSAlgorithm
    slow::Vector{Int}
    medium::Vector{Int}
    subtype::String
    petsc_options::Vector{String}
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}

    function TSMPRK(
            slow::Vector{Int}, medium::Vector{Int}, subtype::String,
            petsc_options::Vector{String}, comm::MPI.Comm, dm,
        )
        if comm == MPI.COMM_SELF
            isempty(slow) && throw(ArgumentError("`slow` needs at least one index"))
            _check_mprk(slow, medium, subtype, false)
        end
        return new(sort(slow), sort(medium), subtype, petsc_options, comm, dm)
    end
end

TSMPRK(
    slow::AbstractVector{<:Integer},
    subtype::AbstractString = "p2",
    petsc_options::AbstractVector{<:AbstractString} = String[];
    comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
) = TSMPRK(
    Vector{Int}(slow), Int[], String(subtype),
    _petsc_tokens(petsc_options), _alg_comm(comm, dm), dm,
)

TSMPRK(
    slow::AbstractVector{<:Integer},
    medium::AbstractVector{<:Integer},
    subtype::AbstractString = "2a23",
    petsc_options::AbstractVector{<:AbstractString} = String[];
    comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
) = TSMPRK(
    Vector{Int}(slow), Vector{Int}(medium), String(subtype),
    _petsc_tokens(petsc_options), _alg_comm(comm, dm), dm,
)

const _SYMPLECTIC_TYPES = Dict(
    "sieuler" => "1", "velverlet" => "2", "1" => "1", "2" => "2", "3" => "3", "4" => "4",
)

"""
    TSBasicSymplectic(subtype = "velverlet", petsc_options = String[]; comm = MPI.COMM_SELF, dm = nothing)

PETSc's basic symplectic integrators, `TSBASICSYMPLECTIC`, for a `DynamicalODEProblem`
or a `SecondOrderODEProblem`. `subtype` is `"sieuler"` (or `"1"`), semi-implicit Euler of
order 1, `"velverlet"` (or `"2"`), velocity Verlet of order 2, `"3"`, Ruth's method of
order 3, or `"4"`, Forest and Ruth's method of order 4.

PETSc steps the two parts in turn, the velocity `v` with `f1(dv, v, u, p, t)` at the
current positions and the position `u` with `f2(du, v, u, p, t)` at the current velocities,
so, as for OrdinaryDiffEq's symplectic methods, `f1` must not depend on `v` nor `f2` on
`u`. On such a separable problem the energy error stays bounded over long times instead of
drifting. `f1` is given the time of the positions it is evaluated at, so a force that depends
on `t` keeps the method's order.

Fixed step: these methods have no error estimate, so they step at the `dt` you give and warn
if you pass a tolerance. Being explicit they ignore a `jac` and refuse a mass matrix.

A `comm` other than `MPI.COMM_SELF` runs the solve distributed over it: the initial `v` and
`u` hold this rank's blocks of the velocity and the position, and `f1` and `f2` see only those
blocks and are collective, as `f` is for [`TSRK`](@ref); see the MPI section of the
documentation. A `dm` runs it on a PETSc DM: `v` and `u` are each the block of the grid this rank
owns, and `f1`, and a `DynamicalODEProblem`'s `f2`, get both of them ghosted through the DM, as
`f` gets `u` for `TSRK`.
"""
struct TSBasicSymplectic <: PETScTSAlgorithm
    subtype::String
    petsc_options::Vector{String}
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}
end

function TSBasicSymplectic(
        subtype::AbstractString = "velverlet",
        petsc_options::AbstractVector{<:AbstractString} = String[];
        comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
    )
    name = get(_SYMPLECTIC_TYPES, String(subtype), nothing)
    name === nothing && throw(
        ArgumentError(
            "TSBasicSymplectic has no subtype \"$subtype\"; use \"sieuler\", " *
                "\"velverlet\", \"3\" or \"4\"",
        ),
    )
    return TSBasicSymplectic(
        name, _petsc_tokens(petsc_options), _alg_comm(comm, dm), dm,
    )
end

"""
    TSAlpha2(petsc_options = String[]; radius = nothing, autodiff = AutoForwardDiff(), comm = MPI.COMM_SELF, dm = nothing)

PETSc's generalized-alpha method for second-order systems, `TSALPHA2`, for a
`SecondOrderODEProblem` `u'' = f(u', u, p, t)`. Implicit and of order 2. `radius` is the
spectral radius at an infinite step, from 0 to 1: PETSc's default, 1, damps nothing, and a
smaller one damps the highest frequencies more.

Adapts on PETSc's error estimate for the method, which PETSc leaves off unless asked, so
`reltol` and `abstol` apply. PETSc weighs the velocity and the position with one tolerance
per component of the position, so a vector tolerance on the state `[v; u]` takes the smaller
of each velocity and position pair. `adaptive = false` steps at the `dt` you give, unless
`petsc_options` pick an adaptive `-ts_adapt_type`, which wins. PETSc
forms the velocity and the acceleration from the step's change in position, so an adaptive
solve ends with `Unstable` when a component's change falls below the position's floating
point spacing while the velocity it would carry exceeds the tolerance. A tight tolerance
such as `1e-9` in `Float32` does this, and so can the automatic first step of a `Float32`
body starting from rest at default tolerances; pass `dt` there.

Each step solves for the position, with the Jacobian of `f` in `u` and `u'`. That comes
from a `jac`, which is the Jacobian of the first-order system `[v; u]' = [f(v, u, p, t); v]`,
`2n` by `2n` in the order of the state, as OrdinaryDiffEq's implicit methods take it, or
without one from `autodiff`, as for [`TSImplicit`](@ref). A sparse `jac_prototype` of that
system keeps the `n` by `n` matrix PETSc factors sparse: a `jac` fills the prototype's
structure, and without one the Jacobian is coloured, by SparseMatrixColorings under AD or by
PETSc under `AutoFiniteDiff`, as for `TSImplicit`. A mass matrix is refused, and so is
`-snes_type ksponly`, since PETSc forms each step's velocity while evaluating the residual,
which ksponly never does at its solution. Until
SciMLBase's `DynamicalODEFunction` can be rebuilt with a `jac_prototype`, `solve` and `init`
fail on one before reaching this package, so give such a problem to `SciMLBase.__solve` or
`SciMLBase.__init`.

A reversed `tspan` is supported. PETSc only steps forward, so the solve runs in `s = -t` on
`w(s) = u(-s)`, whose velocity is `-u'` and whose acceleration is `f(-w', w, p, -s)`. The
states, the saved velocities, `jac` and the callbacks stay those of the problem as written.

A `comm` other than `MPI.COMM_SELF` runs the solve distributed over it, as for
[`TSBasicSymplectic`](@ref), with this rank's velocity and position of the same length. There
`autodiff` defaults to `AutoFiniteDiff()`, and a `jac` or `AutoForwardDiff()` fills this rank's
rows of a sparse `jac_prototype` of the first-order system, whose columns number the whole
`[v; u]`; see the MPI section of the documentation. A `dm` runs it on a PETSc DM, which lays out
the position, the velocity and the acceleration alike: `f` gets `u'` and `u` ghosted, and PETSc
colours the DM's matrix for the matrix it factors, so `autodiff` stays at its default there,
`AutoFiniteDiff()`, and a `jac` is refused.
"""
struct TSAlpha2 <: PETScTSAlgorithm
    radius::Union{Nothing, Float64}
    petsc_options::Vector{String}
    autodiff::ADTypes.AbstractADType
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}
end

function TSAlpha2(
        petsc_options::AbstractVector{<:AbstractString} = String[];
        radius = nothing, comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
        autodiff = _default_autodiff(comm, dm),
    )
    radius === nothing || 0 <= radius <= 1 ||
        throw(ArgumentError("`radius` must be between 0 and 1, got $radius"))
    return TSAlpha2(
        radius === nothing ? nothing : Float64(radius),
        _petsc_tokens(petsc_options), _check_autodiff(autodiff),
        _alg_comm(comm, dm), dm,
    )
end

"""
    TSGeneric(ts_type, petsc_options = String[]; explicit = false, autodiff = AutoForwardDiff(), comm = MPI.COMM_SELF, dm = nothing)

Any other PETSc `TSType` by name. An implicit one such as `"alpha"` works with
the default; an explicit one such as `"euler"` or `"ssp"` needs
`explicit = true`, since PETSc then wants the right-hand side rather than the
implicit residual. The constructor refuses a type given the wrong `explicit`.
An explicit type also ignores a `jac` and rejects a mass matrix. An implicit one without
a `jac` gets its Jacobian from `autodiff`, as for [`TSImplicit`](@ref).

A type another constructor covers, such as `"bdf"` or `"beuler"`, is treated as that
constructor treats it. Whether any other type adapts is not known here, so it needs `dt`
and gets no tolerance warning. Only `"euler"` and `"alpha"` have been run through this
package's own convergence tests. `"alpha"` refuses `-snes_type ksponly`, as
[`TSAlpha2`](@ref) does. `"eimex"` refuses `explicit = true`, since from the right-hand side
alone it integrates to zero.

`"discgrad"`, `"mimex"` and `"mprk"` are refused: each is driven through a
PETSc setup call this package does not make, and without it they crash or integrate to
zero rather than saying anything. `"alpha2"` and `"basicsymplectic"` are refused too, since
they need a second-order or partitioned problem; use [`TSAlpha2`](@ref) or
[`TSBasicSymplectic`](@ref). So is `"pseudo"`, which runs past the final time toward a steady
state. PETSc runs `"glle"` only as a whole solve, with no single step
and no stop between steps. So `init` refuses it, and so does a solve with a callback, `tstops`,
`d_discontinuities`, `isoutofdomain`, `unstable_check`, an adaptive `dtmin` or a Float32
clock. `"glee"` steps from vectors of its own that PETSc sets from the state only when the
solve starts, so it refuses to go on from any other state: a change to `u` from a callback,
`set_u!` or `u_modified!`, a `ContinuousCallback`'s event, a step `isoutofdomain` rejects,
or `change_t_via_interpolation!`. `reinit!` starts it again.

A `comm` other than `MPI.COMM_SELF` runs an explicit type as [`TSRK`](@ref) runs, and an
implicit `"beuler"`, `"cn"`, `"theta"`, `"bdf"`, `"rosw"`, `"arkimex"`, `"irk"`, `"alpha"` or
`"dirk"` as [`TSImplicit`](@ref) runs, with `autodiff` defaulting to `AutoFiniteDiff()`. Other
implicit types are refused there: `"glle"`'s step control follows the round-off of the
distributed linear solve, so it takes other steps than a serial solve and ends with another
error, larger or smaller. A `dm` runs an explicit type as it runs [`TSRK`](@ref) and the same
implicit types, `"irk"` as [`TSIRK`](@ref) runs and the others as [`TSImplicit`](@ref) runs.
"""
struct TSGeneric <: PETScTSAlgorithm
    ts_type::String
    explicit::Bool
    petsc_options::Vector{String}
    autodiff::ADTypes.AbstractADType
    comm::MPI.Comm
    dm::Union{Nothing, LibPETSc.AbstractPetscDM}
end

const _NEEDS_OTHER_SETUP = Dict(
    "alpha2" => "is for a SecondOrderODEProblem; use TSAlpha2",
    "basicsymplectic" => "is for a DynamicalODEProblem or SecondOrderODEProblem; use TSBasicSymplectic",
    "discgrad" => "needs TSDiscGradSetFormulation",
    "mimex" => "needs TSRHSSplit to declare its slow and fast parts",
    "mprk" => "needs TSRHSSplit to declare its slow and fast parts",
    "pseudo" => "is pseudo-transient continuation toward a steady state and runs past the final time",
)

function _drivable(ts_type)
    t = String(ts_type)
    haskey(_NEEDS_OTHER_SETUP, t) && throw(
        ArgumentError("PETScDiffEq cannot drive `$t`, which $(_NEEDS_OTHER_SETUP[t])"),
    )
    return t
end

const _ADAPT_NEEDS_SETUP = Dict(
    "cfl" => "needs TSSetCFLTimeLocal",
    "history" => "needs TSAdaptHistorySetHistory",
)

const _EXPLICIT_ONLY = ("euler", "glee", "rk", "ssp")

const _ROSW_NO_STEP = ("lassp3p4s2c", "llssp3p4s2c", "ark3")

function TSGeneric(
        ts_type::AbstractString,
        petsc_options::AbstractVector{<:AbstractString} = String[];
        explicit::Bool = false, comm::Union{Nothing, MPI.Comm} = nothing, dm = nothing,
        autodiff = _default_autodiff(comm, dm),
    )
    t = _drivable(ts_type)
    !explicit && t in _EXPLICIT_ONLY && throw(
        ArgumentError("`$t` is an explicit PETSc type, so it needs `explicit = true`"),
    )
    explicit && !(t in _EXPLICIT_ONLY) && throw(
        ArgumentError("`$t` is an implicit PETSc type, so it cannot take `explicit = true`"),
    )
    return TSGeneric(
        t, explicit, _petsc_tokens(petsc_options), _check_autodiff(autodiff),
        _alg_comm(comm, dm), dm,
    )
end

_uses_ifunction(::TSRK) = false
_uses_ifunction(::TSRosW) = true
_uses_ifunction(::TSImplicit) = true
_uses_ifunction(::TSIRK) = true
_uses_ifunction(::TSDAE) = true
_uses_ifunction(::TSARKIMEX) = true
_uses_ifunction(::TSMPRK) = false
_uses_ifunction(::TSBasicSymplectic) = false
_uses_ifunction(::TSAlpha2) = true
_uses_ifunction(alg::TSGeneric) = !alg.explicit

const _RK_NO_ESTIMATE = ("1fe", "2b", "3", "4")
const _ROSW_NO_ESTIMATE = ("theta1", "theta2")
const _ARKIMEX_NO_ESTIMATE = ("prssp2", "ars443", "bpr3")

function _adapts(name::AbstractString)
    type, sub = first(split(name)), last(split(name))
    type == "rk" && return !(sub in _RK_NO_ESTIMATE)
    type == "rosw" && return !(sub in _ROSW_NO_ESTIMATE)
    type == "arkimex" && return !(sub in _ARKIMEX_NO_ESTIMATE)
    type in ("bdf", "alpha2") && return true
    type in ("beuler", "cn", "theta", "irk", "mprk", "basicsymplectic") && return false
    return nothing
end

const _RK_CUBIC_INTERP = ("5dp",)
const _ROSW_CUBIC_INTERP = ("ra34pw2", "lassp3p4s2c", "llssp3p4s2c", "ark3")
const _ARKIMEX_CUBIC_INTERP = ("4", "5")
const _ROSW_NO_INTERP = (
    "r34prw", "r3prl2", "rodas3", "rodaspr", "rodaspr2", "grk4t", "shamp4", "veldd4", "4l",
)
const _ARKIMEX_NO_INTERP = ("prssp2", "ars443", "bpr3")
# PETSc's ARKIMEX interpolant starts from the first stage, which these tableaux solve for, so
# it misses the step's start.
const _IMPLICIT_FIRST_STAGE = (
    "1bee", "l2", "s212", "657a", "658a", "s659a", "7510sal", "759a", "s7511sal", "8614a",
    "8616sal",
)

_petsc_interpolant(alg::TSRK) = alg.subtype in _RK_CUBIC_INTERP
_petsc_interpolant(alg::TSRosW) = alg.subtype in _ROSW_CUBIC_INTERP
_petsc_interpolant(alg::TSARKIMEX) = alg.subtype in _ARKIMEX_CUBIC_INTERP
_petsc_interpolant(alg::Union{TSImplicit, TSDAE}) = alg.subtype == "bdf"
_petsc_interpolant(::Union{TSIRK, TSMPRK, TSGeneric, TSBasicSymplectic, TSAlpha2}) = false

# TSIRK's TSInterpolate leaves the output untouched instead of failing.
_interpolates(::TSRK) = true
_interpolates(alg::TSRosW) = !(alg.subtype in _ROSW_NO_INTERP)
_interpolates(alg::TSARKIMEX) = !(alg.subtype in _ARKIMEX_NO_INTERP)
_interpolates(::Union{TSImplicit, TSDAE}) = true
_interpolates(::Union{TSIRK, TSMPRK, TSBasicSymplectic, TSAlpha2}) = false
_interpolates(::TSGeneric) = nothing

_tableau_name(pl, ts, name) = name == "dirk" ? "dirk $(LibPETSc.TSDIRKGetType(pl, ts))" : name

_implicit_first_stage(name) =
    first(split(name)) in ("arkimex", "dirk") && last(split(name)) in _IMPLICIT_FIRST_STAGE

const _RK_ORDER = Dict(
    "1fe" => 1, "2a" => 2, "2b" => 2, "3" => 3, "3bs" => 3, "4" => 4,
    "5f" => 5, "5dp" => 5, "5bs" => 5, "6vr" => 6, "7vr" => 7, "8vr" => 8,
)
const _ROSW_ORDER = Dict(
    "theta1" => 1, "theta2" => 2, "2p" => 2, "2m" => 2, "ra3pw" => 3, "ra34pw2" => 3,
    "r34prw" => 3, "r3prl2" => 3, "rodas3" => 3, "rodaspr" => 4, "rodaspr2" => 4,
    "sandu3" => 3, "assp3p3s1c" => 3, "lassp3p4s2c" => 3, "llssp3p4s2c" => 3, "ark3" => 3,
    "grk4t" => 4, "shamp4" => 4, "veldd4" => 4, "4l" => 4,
)
# PETSc registers `1bee` at 2, but it is backward Euler.
const _ARKIMEX_ORDER = Dict(
    "1bee" => 1, "ars122" => 2, "a2" => 2, "l2" => 2, "2c" => 2, "2d" => 2, "2e" => 2,
    "prssp2" => 2, "3" => 3, "ars443" => 3, "bpr3" => 3, "4" => 4, "5" => 5,
)
const _MPRK_ORDER = Dict(
    "2a22" => 2, "2a23" => 2, "2a32" => 2, "2a33" => 2, "p2" => 2, "p3" => 3,
)

# TSARKIMEXSetType also takes PETSc's TSDIRK tableaux.
const _ARKIMEX_DIRK = (
    "s212", "es122sal", "es213sal", "es324sal", "es325sal", "657a", "es648sa", "658a",
    "s659a", "7510sal", "es7510sa", "759a", "s7511sal", "8614a", "8616sal", "es8516sal",
)

# PETSc takes a token as a name only when a letter follows its dash, so "-2" after a name is
# its value. PETSc.parse_options would read it as a name, so it is joined to the name here.
function _petsc_tokens(opts)
    tokens = String[]
    for o in opts
        o = String(o)
        if !isempty(tokens) && _petsc_name(tokens[end]) && !occursin("=", tokens[end]) &&
                startswith(o, "-") && !_petsc_name(o)
            tokens[end] *= "=" * o
        else
            push!(tokens, o)
        end
    end
    return tokens
end

function _petsc_name(o)
    startswith(o, "-") || return false
    s = chopprefix(chopprefix(o, "-"), "-")
    return !isempty(s) && isletter(first(s))
end

function _check_subtype(family, subtype, table, extra = ())
    t = String(subtype)
    haskey(table, t) || t in extra || throw(
        ArgumentError(
            "$family has no subtype \"$t\"; PETSc's are " *
                join(map(n -> "\"$n\"", [sort!(collect(keys(table))); extra...]), ", "),
        ),
    )
    return t
end

function _order(table, family, subtype)
    haskey(table, subtype) ||
        throw(ArgumentError("no order is known for $family subtype \"$subtype\""))
    return table[subtype]
end

# A DIRK tableau's name starts with its order, after any letters.
_arkimex_order(subtype) = subtype in _ARKIMEX_DIRK ?
    parse(Int, first(filter(isdigit, subtype))) :
    _order(_ARKIMEX_ORDER, "TSARKIMEX", subtype)

SciMLBase.alg_order(alg::TSRK) = _order(_RK_ORDER, "TSRK", alg.subtype)
SciMLBase.alg_order(alg::TSRosW) = _order(_ROSW_ORDER, "TSRosW", alg.subtype)
SciMLBase.alg_order(alg::TSARKIMEX) = _arkimex_order(alg.subtype)
SciMLBase.alg_order(alg::TSMPRK) = _order(_MPRK_ORDER, "TSMPRK", alg.subtype)
SciMLBase.alg_order(alg::TSIRK) =
    2 * something(_option_parse(Int, alg.petsc_options, "ts_irk_nstages"), alg.nstages)
SciMLBase.alg_order(alg::TSBasicSymplectic) = parse(Int, alg.subtype)
SciMLBase.alg_order(::TSAlpha2) = 2
SciMLBase.alg_order(alg::TSImplicit) = _option_order(alg, alg.theta)
SciMLBase.alg_order(alg::TSDAE) = _option_order(alg, nothing)

# The options are read after the keywords, so a theta or BDF order they set is the one run.
function _option_order(alg, theta)
    set_theta = _option_parse(Float64, alg.petsc_options, "ts_theta_theta")
    set_order = _option_parse(Int, alg.petsc_options, "ts_bdf_order")
    return _implicit_order(
        alg.subtype, set_theta === nothing ? theta : set_theta,
        set_order === nothing ? alg.order : set_order,
    )
end

_option_parse(T, opts, name) =
    (v = _option_value(opts, name); v === nothing ? nothing : tryparse(T, v))

# The subtype comes from the options, with PETSc's default when they do not set it.
function SciMLBase.alg_order(alg::TSGeneric)
    t = alg.ts_type
    value(name, default) = something(_option_value(alg.petsc_options, name), default)
    t == "rk" && return _order(_RK_ORDER, "TSRK", value("ts_rk_type", "3bs"))
    t == "rosw" && return _order(_ROSW_ORDER, "TSRosW", value("ts_rosw_type", "ra34pw2"))
    t == "arkimex" && return _arkimex_order(value("ts_arkimex_type", "3"))
    t == "irk" && return 2 * parse(Int, value("ts_irk_nstages", "3"))
    t == "bdf" && return parse(Int, value("ts_bdf_order", "2"))
    t == "theta" && return parse(Float64, value("ts_theta_theta", "0.5")) == 0.5 ? 2 : 1
    t in ("beuler", "cn") && return _implicit_order(t, nothing, nothing)
    throw(ArgumentError("no order is known for PETSc's `$t`"))
end

SciMLBase.allowscomplex(::AnyPETScTS) = true
SciMLBase.allows_late_binding_tstops(::AnyPETScTS) = true

SciMLBase.isadaptive(alg::AnyPETScTS) = _adapts(_warn_name(alg)) === true


function _implicit_order(subtype, theta, order)
    subtype == "beuler" && return 1
    subtype == "cn" && return 2
    subtype == "theta" && return theta === nothing || theta == 0.5 ? 2 : 1
    subtype == "bdf" && return something(order, 2)
    throw(ArgumentError("no order is known for implicit subtype \"$subtype\""))
end

struct COOJacobian{S}
    src::Vector{Int}
    mass::Vector{S}
    vals::Vector{S}
end

# A TSRK tableau and the fractions of a step at which the interpolant takes it.
struct Restep{R}
    A::Matrix{R}
    b::Vector{R}
    c::Vector{R}
    nodes::Vector{R}
end

mutable struct TSContext{R, S, A, F, F2, JAC, JBUF, P, L, V}
    petsclib::L
    f!::F
    f2!::F2
    jac!::JAC
    p::P
    du::Vector{S}
    u::Vector{S}
    mudot::Vector{S}
    resid::Vector{S}
    M::Union{
        Nothing, Matrix{S}, LinearAlgebra.Diagonal{S, Vector{S}}, SparseMatrixCSC{S, Int},
    }
    dae::Bool
    missing_diag::Vector{Int}
    W::Matrix{S}
    idx0::Vector{LibPETSc.PetscInt}
    row_ptr::Vector{LibPETSc.PetscInt}
    row_cols0::Vector{LibPETSc.PetscInt}
    row_src::Vector{Int}
    row_src2::Vector{Int}
    row_buf::Vector{S}
    J::JBUF
    ts::Vector{R}
    us::Vector{A}
    dus::Vector{A}
    user_ts::Union{Nothing, Vector{R}}
    user_dus::Union{Nothing, Vector{A}}
    saveat::Vector{R}
    saveat_idx::Int
    save_everystep::Bool
    save_start::Bool
    dense::Bool
    save_idxs::Union{Nothing, Vector{Int}}
    work::V
    hermite::Bool
    interpolates::Union{Nothing, Bool}
    alg_name::String
    step_t::R
    step_u::Vector{S}
    end_s::R
    end_u::Vector{S}
    fstart::Union{Nothing, Vector{S}}
    fend::Union{Nothing, Vector{S}}
    pdirty::Bool
    slow_idxs::Vector{Int}
    medium_idxs::Vector{Int}
    fast_idxs::Vector{Int}
    part_t::R
    part_u::Vector{S}
    part_valid::Bool
    dtmin::R
    dt_too_small::Bool
    unstable::Any
    unstable_hit::Bool
    tdir::R
    domain::Any
    nf::Int
    nf2::Int
    njacs::Int
    err::Union{Nothing, Any}
    comm::Union{Nothing, MPI.Comm}
    retry_fp::Bool
    workvec::Ptr{Cvoid}
    nreject::Int
    halt_nonfinite::Bool
    coo::Union{Nothing, COOJacobian{S}}
    flat_vec::Any
    wrapped_u::Any
    forced::Bool
    stuck::Union{Nothing, Pair{Symbol, String}}
    nfail::Int
    nits::Int
    tbound::R
    halt_stalled::Bool
    stalled::Bool
    maxiters::Int
    linear::Bool
    mass_mat::Any
    relayout::Any
    nsolve::Int
    ncondition::Int
    own_matchstep::Bool
    shape::Union{Nothing, Dims}
    restep::Union{Nothing, Restep{R}}
    inner::Any
    mass_slope::Bool
    tend::R
    attempt_margin::Int
    trial::Int
    adapts::Union{Nothing, Bool}
    kept::Int
    loose::Int
end

_distributed(alg::AnyPETScTS) = alg.comm != MPI.COMM_SELF
_alg_dm(alg) = hasproperty(alg, :dm) ? alg.dm : nothing

function _reduction_comm(alg)
    _distributed(alg) || return nothing
    # The first reduction over `comm` runs before PETSc.initialize would start MPI.
    MPI.Initialized() || MPI.Init()
    return alg.comm
end

_everywhere(::Nothing, b::Bool) = b
_everywhere(comm::MPI.Comm, b::Bool) = MPI.Allreduce(b, &, comm)
_anywhere(::Nothing, b::Bool) = b
_anywhere(comm::MPI.Comm, b::Bool) = MPI.Allreduce(b, |, comm)

_remote_error() = ErrorException("the solve raised an error on another rank of its communicator")

function _throw_anywhere(comm, err)
    _anywhere(comm, err !== nothing) && throw(something(err, _remote_error()))
    return nothing
end

function _threw!(ctx::TSContext)
    _anywhere(ctx.comm, ctx.err !== nothing) || return false
    ctx.err === nothing && (ctx.err = _remote_error())
    return true
end

function _throw_if_threw!(ctx::TSContext)
    _threw!(ctx) && throw(ctx.err)
    return nothing
end

# A rank whose `f` throws keeps making the collective calls, returning NaN until the ranks agree.
function _call!(f, ctx::TSContext, out, args...)
    ctx.comm === nothing && return f(out, args...)
    try
        f(out, args...)
    catch e
        ctx.err === nothing && (ctx.err = e)
        fill!(out, NaN)
    end
    return nothing
end

_call_f!(ctx::TSContext, du, u, t) = _call!(ctx.f!, ctx, du, u, ctx.p, t)

# PETSc sums some tableaus' stage fractions to just over 1, putting a stage past the span.
_in_span(ctx::TSContext, t) = ctx.tend < t <= ctx.tend + 64 * eps(ctx.tbound) ? ctx.tend : t

_guard_f(f, ::Nothing, _) = f
_guard_f(f, ::MPI.Comm, box) = function (du, args...)
    try
        f(du, args...)
    catch e
        box[] === nothing && (box[] = e)
        fill!(du, NaN)
    end
    return nothing
end

function _asked(f, ctx::TSContext)
    try
        return f()::Bool
    catch e
        ctx.err === nothing && (ctx.err = e)
        return false
    end
end

_predicate(f, ctx::TSContext) = ctx.comm === nothing ? f() : _anywhere(ctx.comm, _asked(f, ctx))

function _checked_everywhere(f, comm)
    comm === nothing && return f()
    value = err = nothing
    try
        value = f()
    catch e
        err = e
    end
    _throw_anywhere(comm, err)
    return value
end

function _checked_anywhere(f, comm)
    comm === nothing && return f()
    value, err = false, nothing
    try
        value = f()::Bool
    catch e
        err = e
    end
    threw, value = MPI.Allreduce([err !== nothing, value], |, comm)
    threw && throw(something(err, _remote_error()))
    return value
end

_smallest(::Nothing, x) = x
_smallest(comm::MPI.Comm, x) = MPI.Allreduce(x, min, comm)

_dm_lib(::LibPETSc.AbstractPetscDM{L}) where {L} = PETSc.getlib(L)

function _dm_comm(dm)
    comm = Ref{MPI.API.MPI_Comm}()
    _check_code(
        ccall(
            _symbol(_dm_lib(dm), :PetscObjectGetComm), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{MPI.API.MPI_Comm}), dm.ptr, comm,
        ),
    )
    return MPI.Comm(comm[])
end

function _alg_comm(comm, dm)
    dm === nothing && return something(comm, MPI.COMM_SELF)
    dm isa LibPETSc.AbstractPetscDM || throw(
        ArgumentError(
            "`dm` takes a PETSc DM, such as a DMDA from PETSc.jl, not a $(typeof(dm))",
        ),
    )
    own = _dm_comm(dm)
    comm === nothing && return MPI.Comm_size(own) == 1 ? MPI.COMM_SELF : own
    MPI.Comm_compare(comm, own) in (MPI.IDENT, MPI.CONGRUENT) || throw(
        ArgumentError(
            "the `dm` lives on other ranks than `comm`; leave `comm` out to run on the " *
                "DM's own",
        ),
    )
    return comm
end

function _dm_vec!(pl, name, dm, v = Ref{Ptr{Cvoid}}(C_NULL))
    _check_code(
        ccall(
            _symbol(pl, name), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}), dm, v,
        ),
    )
    return v
end

function _dm_type(pl, dm)
    name = Ref{Ptr{Cchar}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :DMGetType), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Ptr{Ptr{Cchar}}),
            dm.ptr, name,
        ),
    )
    return name[] == C_NULL ? "" : unsafe_string(name[])
end

function _dm_local_size(pl, dm)
    v = _dm_vec!(pl, :DMGetGlobalVector, dm.ptr)
    try
        n = Ref{LibPETSc.PetscInt}(0)
        _check_code(
            ccall(
                _symbol(pl, :VecGetLocalSize), LibPETSc.PetscErrorCode,
                (Ptr{Cvoid}, Ptr{LibPETSc.PetscInt}), v[], n,
            ),
        )
        return Int(n[])
    finally
        _dm_vec!(pl, :DMRestoreGlobalVector, dm.ptr, v)
    end
end

_clone_dm(pl, dm) = _clone_dm(pl, dm.ptr)

# DMClone does not carry a DMPlex's local section over.
function _clone_dm(pl, dm::Ptr{Cvoid})
    clone = LibPETSc.PetscDM(_dm_vec!(pl, :DMClone, dm)[], pl)
    _is_plex(pl, dm) && _check_code(
        ccall(
            _symbol(pl, :DMSetLocalSection), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Ptr{Cvoid}),
            clone.ptr, _section(pl, :DMGetLocalSection, dm),
        ),
    )
    return clone
end

function _referenced(pl, obj)
    _check_code(
        ccall(_symbol(pl, :PetscObjectReference), LibPETSc.PetscErrorCode, (Ptr{Cvoid},), obj),
    )
    return obj
end

function _scatter!(pl, dm, u, loc)
    glob = _dm_vec!(pl, :DMGetGlobalVector, dm)
    try
        _writevec!(pl, PETScCompat.VecPtr(pl, glob[]), u)
        _check_code(
            ccall(_symbol(pl, :VecZeroEntries), LibPETSc.PetscErrorCode, (Ptr{Cvoid},), loc),
        )
        for name in (:DMGlobalToLocalBegin, :DMGlobalToLocalEnd)
            _check_code(
                ccall(
                    _symbol(pl, name), LibPETSc.PetscErrorCode,
                    (Ptr{Cvoid}, Ptr{Cvoid}, Cint, Ptr{Cvoid}),
                    dm, glob[], Cint(LibPETSc.INSERT_VALUES), loc,
                ),
            )
        end
    finally
        _dm_vec!(pl, :DMRestoreGlobalVector, dm, glob)
    end
    return nothing
end

struct Ghosted{F, L}
    f::F
    petsclib::L
    dm::Ptr{Cvoid}
end

# A part of a DynamicalODEProblem, which gets the velocity and the position both ghosted.
struct GhostedPart{F, L}
    f::F
    petsclib::L
    dm::Ptr{Cvoid}
end

function _ghosted(call, g::Union{Ghosted, GhostedPart}, u)
    pl, dm = g.petsclib, g.dm
    loc = _dm_vec!(pl, :DMGetLocalVector, dm)
    try
        _scatter!(pl, dm, u, loc[])
        v = PETScCompat.VecPtr(pl, loc[])
        a = LibPETSc.VecGetArrayRead(pl, v)
        try
            call(a)
        finally
            LibPETSc.VecRestoreArrayRead(pl, v, a)
        end
    finally
        _dm_vec!(pl, :DMRestoreLocalVector, dm, loc)
    end
    return nothing
end

(g::Ghosted)(du, u, p, t) = _ghosted(a -> g.f(du, a, p, t), g, u)
(g::Ghosted)(r, du, u, p, t) = _ghosted(a -> g.f(r, du, a, p, t), g, u)
(g::Ghosted)(J, du, u, p, gamma, t) = _ghosted(a -> g.f(J, du, a, p, gamma, t), g, u)

(g::GhostedPart)(d, v, u, p, t) =
    _ghosted(a -> _ghosted(b -> g.f(d, a, b, p, t), g, u), g, v)

"""
    PETScDiffEq.reshape_local_array(x, dm)

This rank's part of a vector on the DMDA, DMStag or DMPlex `dm`, indexed by grid or mesh point.
`x` can be the ghosted array `f` receives or the block of the state the rank owns,
such as `du`, `u0` or a saved state, told apart by their lengths, and `a` shares its memory.

On a DMDA it is `a[c, i]` on a 1-D grid and `a[c, i, j]` on a 2-D one, where `c` runs over the
degrees of freedom at each point. This is PETSc.jl's `reshape_local_array`, which PETSc.jl 0.4
calls `reshapelocalarray` and pads to three grid axes.

On a DMStag it is `a[loc, c, i]`, `a[loc, c, i, j]` or `a[loc, c, i, j, k]`, component `c` at
location `loc` of element `(i, j, k)`, where `loc` is a `LibPETSc.DMStagStencilLocation` such as
`DMSTAG_ELEMENT`, `DMSTAG_LEFT` or `DMSTAG_DOWN_LEFT`, and `c` and the elements count from 1,
where PETSc counts from 0. On the ghosted array this is the slot `DMStagGetLocationSlot` gives
within the element. A point on an element's upper side, such as `DMSTAG_RIGHT` or
`DMSTAG_UP_RIGHT`, is the lower one of the next element, so on a grid of `N` elements
`a[DMSTAG_RIGHT, c, N]` and `a[DMSTAG_LEFT, c, N + 1]` are both the last vertex. `axes(a, d)`
is the range of elements along grid axis `d` whose points `a` holds. On the ghosted array it
takes in the ghost elements, and on the owned block of the last rank along an axis that is not
periodic it ends at element `N + 1`, which holds only the points on that boundary. Reading or
writing any other point throws an `ArgumentError`, unless `@inbounds` skips the check.

On a DMPlex it is `a[c, p]`, component `c` of mesh point `p`, where `p` is PETSc's own point
number, counted from 0, as `DMPlexGetDepthStratum`, `DMPlexGetHeightStratum`, `DMPlexGetCone`
and `DMPlexGetSupport` give it, and `c` counts from 1 over the degrees of freedom the DM's local
section gives the point. The ghosted array holds every point of this rank's part of the mesh,
the owned block only the points the rank owns, and `checkbounds(Bool, a, c, p)` tells whether
`a` holds component `c` of `p`. The ghosted array is laid out by the local section and the
owned block by the global section, which PETSc builds collectively the first time it is asked
for, as a solve does on every rank before it calls `f`. Any other index throws an
`ArgumentError`, unless `@inbounds` skips the check of `c`. The section has to be point-major,
without a permutation or constrained degrees of freedom.
"""
function reshape_local_array(x, dm)
    pl = _dm_lib(dm)
    _is_stag(pl, dm.ptr) && return _stag_array(x, dm)
    _is_plex(pl, dm.ptr) && return _plex_array(x, dm)
    return PETScCompat.reshape_local_array(x, dm)
end
@static if PETScCompat.V05
    reshape_local_array(x, dm::PETSc.DMDA) = PETScCompat.reshape_local_array(x, dm)
    reshape_local_array(x, dm::PETSc.DMStag) = _stag_array(x, dm)
    reshape_local_array(x, dm::PETSc.DMPlex) = _plex_array(x, dm)
end

# LibPETSc.PetscInt is a non-constant global, slow to convert to in a hot ccall.
const _PetscInt = LibPETSc.PetscInt

# PETSc's MatStencil, in its field order.
struct _Stencil
    k::_PetscInt
    j::_PetscInt
    i::_PetscInt
    c::_PetscInt
end

const _GRID_INDEX = "a grid index is `(c, i)`, `(c, i, j)` or `(c, i, j, k)`, as " *
    "`reshape_local_array` indexes the grid"

_stencil(I::CartesianIndex) = _stencil(Tuple(I))
function _stencil(I::Tuple)
    2 <= length(I) <= 4 && all(x -> x isa Integer, I) ||
        throw(ArgumentError("$_GRID_INDEX; got $(repr(I))"))
    c, i, j, k = (I..., 1, 1)
    return _Stencil(k - 1, j - 1, i - 1, c - 1)
end
_stencil(I) = throw(ArgumentError("$_GRID_INDEX; got $(repr(I))"))
_stencil(I::Tuple{LibPETSc.DMStagStencilLocation, Vararg}) = throw(
    ArgumentError("$(repr(I)) is a point of a DMStag, but this matrix is not a DMStag's"),
)

# PETSc's DMStagStencil, in its field order.
struct _StagStencil
    loc::Cint
    i::_PetscInt
    j::_PetscInt
    k::_PetscInt
    c::_PetscInt
end

function _is_stag(pl, dm, flag = Ref{Cint}(0))
    _check_code(
        ccall(
            _symbol(pl, Val(:PetscObjectTypeCompare)), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Cstring, Ptr{Cint}), dm, "stag", flag,
        ),
    )
    return flag[] != 0
end

# Elements an array holds, 0-based; `sz` counts the owned block's element past a closed end.
struct _StagBox
    dim::Int
    dof::NTuple{4, Int}
    lo::NTuple{3, Int}
    sz::NTuple{3, Int}
    n::NTuple{3, Int}
end

const _Err = LibPETSc.PetscErrorCode
const _P = Ptr{_PetscInt}

function _stag_box!(ints, pl, dm, owned)
    GC.@preserve ints begin
        p, s = pointer(ints), sizeof(_PetscInt)
        _check_code(ccall(_symbol(pl, :DMGetDimension), _Err, (Ptr{Cvoid}, _P), dm, p))
        _check_code(
            ccall(
                _symbol(pl, :DMStagGetDOF), _Err, (Ptr{Cvoid}, _P, _P, _P, _P),
                dm, p + s, p + 2s, p + 3s, p + 4s,
            ),
        )
        if owned
            _check_code(
                ccall(
                    _symbol(pl, :DMStagGetCorners), _Err,
                    (Ptr{Cvoid}, _P, _P, _P, _P, _P, _P, _P, _P, _P),
                    dm, p + 5s, p + 6s, p + 7s, p + 8s, p + 9s, p + 10s, p + 11s, p + 12s, p + 13s,
                ),
            )
        else
            _check_code(
                ccall(
                    _symbol(pl, :DMStagGetGhostCorners), _Err, (Ptr{Cvoid}, _P, _P, _P, _P, _P, _P),
                    dm, p + 5s, p + 6s, p + 7s, p + 8s, p + 9s, p + 10s,
                ),
            )
        end
    end
    dim = Int(ints[1])
    on(k, x, y) = k <= dim ? Int(x) : y
    n = ntuple(k -> on(k, ints[8 + k], 1), Val(3))
    extra = owned ? ntuple(k -> on(k, ints[11 + k], 0), Val(3)) : (0, 0, 0)
    return _StagBox(
        dim, ntuple(k -> Int(ints[1 + k]), Val(4)), ntuple(k -> on(k, ints[5 + k], 0), Val(3)),
        n .+ extra, n,
    )
end

# Locations count from 1 in base 3, axis 1 fastest: 0 below, 1 within, 2 above.
@inline function _stag_point(box::_StagBox, loc, I)
    v = Int(loc) - 1
    d = (v % 3, (v ÷ 3) % 3, v ÷ 9)
    l = ntuple(k -> (k <= length(I) ? Int(I[k]) : 1) - 1 + (d[k] == 2) - box.lo[k], Val(3))
    b = ((d[1] == 1) + 2 * (d[2] == 1) + 4 * (d[3] == 1)) & ((1 << box.dim) - 1)
    m = (l[1] == box.n[1]) + 2 * (l[2] == box.n[2]) + 4 * (l[3] == box.n[3])
    return v, d, l, b, m
end

@inline _stag_holds(box::_StagBox, v, d, c, I, l, b, m) =
    length(I) == box.dim && 0 <= v <= 26 && (box.dim >= 2 || d[2] == 1) &&
    (box.dim >= 3 || d[3] == 1) && 1 <= c <= box.dof[count_ones(b) + 1] &&
    0 <= l[1] < box.sz[1] && 0 <= l[2] < box.sz[2] && 0 <= l[3] < box.sz[3] && b & m == 0

@noinline function _stag_refuse(box::_StagBox, holder, loc, c, I, v, d, l, b, m)
    dim = box.dim
    length(I) == dim ||
        throw(ArgumentError("a $dim-D DMStag takes $dim element indices, not $(length(I))"))
    0 <= v <= 26 && (dim >= 2 || d[2] == 1) && (dim >= 3 || d[3] == 1) ||
        throw(ArgumentError("`$loc` is not a location on a $dim-D DMStag"))
    k = box.dof[count_ones(b) + 1]
    1 <= c <= k || throw(
        ArgumentError(
            "`$loc` has $k components on this DMStag, counted from 1, so no component $c",
        ),
    )
    elements = join(((box.lo[a] + 1):(box.lo[a] + box.sz[a]) for a in 1:dim), " x ")
    all(a -> 0 <= l[a] < box.sz[a], 1:3) || throw(
        ArgumentError(
            "$holder holds the points of elements $elements, so not `$loc` of element " *
                "$(Tuple(I))",
        ),
    )
    throw(
        ArgumentError(
            "$holder holds only the lower points of an element past the end of the grid, so " *
                "not `$loc` of element $(Tuple(I))",
        ),
    )
end

"""
    PETScDiffEq.StagArray

What `PETScDiffEq.reshape_local_array` returns for a DMStag; see its docstring.
"""
struct StagArray{A <: AbstractVector}
    x::A
    box::_StagBox
    cnt::NTuple{8, Int}
    row::NTuple{4, Int}
    layer::Int
    offset::NTuple{64, Int}
end

function _stag_count(pl, name, dm)
    n = Ref{_PetscInt}(0)
    _check_code(ccall(_symbol(pl, name), _Err, (Ptr{Cvoid}, _P), dm, n))
    return Int(n[])
end

function _stag_slot(pl, dm, b, dim)
    loc = 1 + sum((k > dim || isodd(b >> (k - 1)) ? 1 : 0) * 3^(k - 1) for k in 1:3)
    slot = Ref{_PetscInt}(0)
    _check_code(
        ccall(
            _symbol(pl, :DMStagGetLocationSlot), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Cint, _PetscInt, Ptr{_PetscInt}), dm, loc, 0, slot,
        ),
    )
    return Int(slot[])
end

# PETSc orders the owned block element by element, axis 1 fastest, leaving out absent points.
function _stag_array(x::AbstractVector, dm)
    pl, ptr = _dm_lib(dm), dm.ptr
    ints = zeros(_PetscInt, 14)
    ghost = _stag_box!(ints, pl, ptr, false)
    dim, dof = ghost.dim, ghost.dof
    epe = _stag_count(pl, :DMStagGetEntriesPerElement, ptr)
    codes = 0:((1 << dim) - 1)
    if length(x) == prod(ghost.sz) * epe
        box = ghost
        slot = ntuple(Val(8)) do i
            b = i - 1
            return b in codes && dof[count_ones(b) + 1] > 0 ? _stag_slot(pl, ptr, b, dim) : 0
        end
        cnt = ntuple(_ -> epe, Val(8))
        offset = ntuple(i -> slot[(i - 1) % 8 + 1], Val(64))
    elseif length(x) == _stag_count(pl, :DMStagGetEntries, ptr)
        box = _stag_box!(ints, pl, ptr, true)
        held(m, below) = sum(a -> a < below && a & m == 0 ? dof[count_ones(a) + 1] : 0, codes)
        cnt = ntuple(m -> held(m - 1, 8), Val(8))
        offset = ntuple(i -> held(divrem(i - 1, 8)...), Val(64))
    else
        throw(
            DimensionMismatch(
                "the array has $(length(x)) entries, but this rank's ghosted points of the " *
                    "DMStag have $(prod(ghost.sz) * epe) and its own " *
                    "$(_stag_count(pl, :DMStagGetEntries, ptr))",
            ),
        )
    end
    extra = box.sz .- box.n
    row = ntuple(r -> box.n[1] * cnt[2r - 1] + extra[1] * cnt[2r], Val(4))
    return StagArray(x, box, cnt, row, box.n[2] * row[1] + extra[2] * row[2], offset)
end

@inline function _stag_index(a::StagArray, loc, c, I)
    v, d, l, b, m = _stag_point(a.box, loc, I)
    @boundscheck _stag_holds(a.box, v, d, c, I, l, b, m) ||
        _stag_refuse(a.box, "this array", loc, c, I, v, d, l, b, m)
    return l[3] * a.layer + l[2] * a.row[((m & 4) >> 1) + 1] + l[1] * a.cnt[(m & 6) + 1] +
        a.offset[8m + b + 1] + Int(c)
end

const _Location = LibPETSc.DMStagStencilLocation

Base.@propagate_inbounds Base.getindex(a::StagArray, loc::_Location, c::Integer, I::Integer...) =
    a.x[_stag_index(a, loc, c, I)]
Base.@propagate_inbounds Base.getindex(
    a::StagArray, loc::_Location, c::Integer, I::CartesianIndex,
) = a[loc, c, Tuple(I)...]
Base.@propagate_inbounds function Base.setindex!(
        a::StagArray, v, loc::_Location, c::Integer, I::Integer...,
    )
    a.x[_stag_index(a, loc, c, I)] = v
    return a
end
Base.@propagate_inbounds Base.setindex!(
    a::StagArray, v, loc::_Location, c::Integer, I::CartesianIndex,
) = setindex!(a, v, loc, c, Tuple(I)...)
Base.axes(a::StagArray, d::Integer) = (a.box.lo[d] + 1):(a.box.lo[d] + a.box.sz[d])
Base.axes(a::StagArray) = ntuple(d -> axes(a, d), a.box.dim)

function _stag_stencil(I::Tuple{_Location, Integer, Vararg{Integer}}, box::_StagBox)
    loc, c, e = I[1], I[2], Base.tail(Base.tail(I))
    v, d, l, b, m = _stag_point(box, loc, e)
    _stag_holds(box, v, d, c, e, l, b, m) ||
        _stag_refuse(box, "this rank's ghosted region", loc, c, e, v, d, l, b, m)
    at(k) = k <= length(e) ? e[k] - 1 : 0
    return _StagStencil(Cint(Int(loc)), at(1), at(2), at(3), c - 1)
end
_stag_stencil(I, box) = throw(
    ArgumentError(
        "a DMStag's matrix takes points `(loc, c, i)`, `(loc, c, i, j)` or " *
            "`(loc, c, i, j, k)`, as `reshape_local_array` indexes it; got $(repr(I))",
    ),
)

const _OnePoint = Union{CartesianIndex, Tuple{Vararg{Integer}}, Tuple{_Location, Vararg}}

function _stag_stencils!(buf, I::_OnePoint, box)
    resize!(buf, 1)
    buf[1] = _stag_stencil(I, box)
    return 1
end
function _stag_stencils!(buf, Is, box)
    n = length(Is)
    resize!(buf, n)
    for (k, I) in enumerate(Is)
        buf[k] = _stag_stencil(I, box)
    end
    return n
end

function _is_plex(pl, dm, flag = Ref{Cint}(0))
    _check_code(
        ccall(
            _symbol(pl, Val(:PetscObjectTypeCompare)), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Cstring, Ptr{Cint}), dm, "plex", flag,
        ),
    )
    return flag[] != 0
end

function _section(pl, name, obj)
    s = Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(ccall(_symbol(pl, name), _Err, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}), obj, s))
    return s[]
end

function _section_int(pl, name, s)
    n = Ref{_PetscInt}(0)
    _check_code(ccall(_symbol(pl, name), _Err, (Ptr{Cvoid}, _P), s, n))
    return Int(n[])
end

function _section_flag(pl, name, s)
    b = Ref{Cint}(0)
    _check_code(ccall(_symbol(pl, name), _Err, (Ptr{Cvoid}, Ptr{Cint}), s, b))
    return b[] != 0
end

function _section_chart(pl, s)
    lo, hi = Ref{_PetscInt}(0), Ref{_PetscInt}(0)
    _check_code(
        ccall(_symbol(pl, :PetscSectionGetChart), _Err, (Ptr{Cvoid}, _P, _P), s, lo, hi),
    )
    return Int(lo[]):(Int(hi[]) - 1)
end

@inline function _section_at(fn, s, p)
    v = Ref{_PetscInt}(0)
    _check_code(ccall(fn, _Err, (Ptr{Cvoid}, _PetscInt, _P), s, p, v))
    return Int(v[])
end

const _SECTION_HELP = "build one with PetscSectionCreate, PetscSectionSetChart, " *
    "PetscSectionSetDof and PetscSectionSetUp and give it to DMSetLocalSection"

function _plex_layout(pl, s)
    !_section_flag(pl, :PetscSectionHasConstraints, s) &&
        _section_flag(pl, :PetscSectionGetPointMajor, s) &&
        _section(pl, :PetscSectionGetPermutation, s) == C_NULL || throw(
        ArgumentError(
            "PETScDiffEq takes a DMPlex whose local section is point-major, with no " *
                "permutation and no constrained degrees of freedom; leave boundary values " *
                "to `f`",
        ),
    )
    return nothing
end

# PETSc has no getter for whether a section is set up, so its offsets are checked.
function _check_plex_section(pl, dm)
    s = _section(pl, :DMGetLocalSection, dm)
    s == C_NULL && throw(ArgumentError("the DMPlex `dm` has no local section; $_SECTION_HELP"))
    _plex_layout(pl, s)
    n = _section_int(pl, :PetscSectionGetStorageSize, s)
    seen = falses(n)
    getdof, getoff = _symbol(pl, :PetscSectionGetDof), _symbol(pl, :PetscSectionGetOffset)
    for p in _section_chart(pl, s)
        dof = _section_at(getdof, s, p)
        dof > 0 || continue
        off = _section_at(getoff, s, p)
        0 <= off && off + dof <= n && !any(view(seen, (off + 1):(off + dof))) || throw(
            ArgumentError(
                "the local section of the DMPlex `dm` is not set up; call " *
                    "PetscSectionSetUp on it before DMSetLocalSection",
            ),
        )
        seen[(off + 1):(off + dof)] .= true
    end
    return n
end

# The owned block's first offset and length, kept on the global section while it lives.
function _plex_owned(pl, g, getdof, getoff)
    key = "PETScDiffEq_owned"
    is = Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :PetscObjectQuery), _Err, (Ptr{Cvoid}, Cstring, Ptr{Ptr{Cvoid}}),
            g, key, is,
        ),
    )
    if is[] != C_NULL
        first, step = Ref{_PetscInt}(0), Ref{_PetscInt}(0)
        _check_code(
            ccall(_symbol(pl, :ISStrideGetInfo), _Err, (Ptr{Cvoid}, _P, _P), is[], first, step),
        )
        return Int(first[]), _section_int(pl, :ISGetLocalSize, is[])
    end
    start, n = typemax(Int), 0
    for p in _section_chart(pl, g)
        dof = _section_at(getdof, g, p)
        dof > 0 || continue
        start = min(start, _section_at(getoff, g, p))
        n += dof
    end
    start = n == 0 ? 0 : start
    _check_code(
        ccall(
            _symbol(pl, :ISCreateStride), _Err,
            (MPI.API.MPI_Comm, _PetscInt, _PetscInt, _PetscInt, Ptr{Ptr{Cvoid}}),
            MPI.COMM_SELF, n, start, 1, is,
        ),
    )
    try
        _check_code(
            ccall(
                _symbol(pl, :PetscObjectCompose), _Err, (Ptr{Cvoid}, Cstring, Ptr{Cvoid}),
                g, key, is[],
            ),
        )
    finally
        _check_code(ccall(_symbol(pl, :ISDestroy), _Err, (Ptr{Ptr{Cvoid}},), is))
    end
    return start, n
end

"""
    PETScDiffEq.PlexArray

What `PETScDiffEq.reshape_local_array` returns for a DMPlex; see its docstring.
"""
struct PlexArray{A <: AbstractVector}
    x::A
    section::Ptr{Cvoid}
    getdof::Ptr{Cvoid}
    getoff::Ptr{Cvoid}
    chart::UnitRange{Int}
    start::Int
end

function _plex_array(x::AbstractVector, dm)
    pl, ptr = _dm_lib(dm), dm.ptr
    s = _section(pl, :DMGetLocalSection, ptr)
    s == C_NULL && throw(ArgumentError("the DMPlex has no local section; $_SECTION_HELP"))
    _plex_layout(pl, s)
    getdof, getoff = _symbol(pl, :PetscSectionGetDof), _symbol(pl, :PetscSectionGetOffset)
    chart = _section_chart(pl, s)
    nlocal = _section_int(pl, :PetscSectionGetStorageSize, s)
    length(x) == nlocal && return PlexArray(x, s, getdof, getoff, chart, 0)
    g = _section(pl, :DMGetGlobalSection, ptr)
    start, n = _plex_owned(pl, g, getdof, getoff)
    length(x) == n || throw(
        DimensionMismatch(
            "the array has $(length(x)) entries, but this rank's ghosted points of the " *
                "DMPlex have $nlocal and its own $n",
        ),
    )
    return PlexArray(x, g, getdof, getoff, chart, start)
end

@noinline function _plex_refuse(a::PlexArray, c, p)
    p in a.chart || throw(
        ArgumentError("point $p is outside this rank's points $(a.chart) of the DMPlex"),
    )
    dof = _section_at(a.getdof, a.section, p)
    dof < 0 && throw(
        ArgumentError(
            "point $p is a ghost on this rank, which the ghosted array holds but the owned " *
                "block does not",
        ),
    )
    throw(
        ArgumentError(
            "point $p has $dof degrees of freedom, counted from 1, so no component $c",
        ),
    )
end

@inline function _plex_index(a::PlexArray, c, p)
    p in a.chart || _plex_refuse(a, c, p)
    @boundscheck 1 <= c <= _section_at(a.getdof, a.section, p) || _plex_refuse(a, c, p)
    return _section_at(a.getoff, a.section, p) - a.start + Int(c)
end

Base.@propagate_inbounds Base.getindex(a::PlexArray, c::Integer, p::Integer) =
    a.x[_plex_index(a, c, p)]
Base.@propagate_inbounds function Base.setindex!(a::PlexArray, v, c::Integer, p::Integer)
    a.x[_plex_index(a, c, p)] = v
    return a
end
Base.checkbounds(::Type{Bool}, a::PlexArray, c::Integer, p::Integer) =
    p in a.chart && 1 <= c <= _section_at(a.getdof, a.section, p)

# A ghost point's dof count and offset are stored as -(x + 1).
function _plex_global(I::Tuple{Integer, Integer}, g, chart, getdof, getoff)
    c, p = I
    p in chart ||
        throw(ArgumentError("point $p is outside this rank's points $chart of the DMPlex"))
    dof, off = _section_at(getdof, g, p), _section_at(getoff, g, p)
    dof < 0 && ((dof, off) = (-(dof + 1), -(off + 1)))
    1 <= c <= dof || throw(
        ArgumentError(
            "point $p has $dof degrees of freedom, counted from 1, so no component $c",
        ),
    )
    return _PetscInt(off + c - 1)
end
_plex_global(I::CartesianIndex{2}, g, chart, getdof, getoff) =
    _plex_global(Tuple(I), g, chart, getdof, getoff)
_plex_global(I, g, chart, getdof, getoff) = throw(
    ArgumentError(
        "a DMPlex's matrix takes points `(c, p)`, component `c` of point `p`, as " *
            "`reshape_local_array` indexes it; got $(repr(I))",
    ),
)

function _plex_globals!(buf, I::_OnePoint, args...)
    resize!(buf, 1)
    buf[1] = _plex_global(I, args...)
    return 1
end
function _plex_globals!(buf, Is, args...)
    n = length(Is)
    resize!(buf, n)
    for (k, I) in enumerate(Is)
        buf[k] = _plex_global(I, args...)
    end
    return n
end

function _set_plex_values!(b, pl, dm, J, rows, cols, vals, mode)
    g = _section(pl, :DMGetGlobalSection, dm)
    args = (
        g, _section_chart(pl, g), _symbol(pl, :PetscSectionGetDof),
        _symbol(pl, :PetscSectionGetOffset),
    )
    m, n = _plex_globals!(b.plex_rows, rows, args...), _plex_globals!(b.plex_cols, cols, args...)
    _row_major!(b.vals, vals, m, n)
    _mat_set_values!(pl, J, b.plex_rows, b.plex_cols, b.vals, mode)
    return nothing
end

function _mat_set_values!(pl, J, r, c, v::Vector{S}, mode) where {S}
    _check_code(
        ccall(
            _symbol(pl, :MatSetValues), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, _PetscInt, _P, _PetscInt, _P, Ptr{S}, Cint),
            J.ptr, length(r), r, length(c), c, v, Cint(mode),
        ),
    )
    return nothing
end

struct _StencilBuffers{S}
    rows::Vector{_Stencil}
    cols::Vector{_Stencil}
    vals::Vector{S}
    stag_rows::Vector{_StagStencil}
    stag_cols::Vector{_StagStencil}
    plex_rows::Vector{_PetscInt}
    plex_cols::Vector{_PetscInt}
    ints::Vector{_PetscInt}
    dm::Vector{Ptr{Cvoid}}
    flag::Vector{Cint}
end

function _stencil_buffers(::Type{S}) where {S}
    tls = task_local_storage()
    b = get(tls, _StencilBuffers{S}, nothing)
    b === nothing || return b::_StencilBuffers{S}
    return tls[_StencilBuffers{S}] = _StencilBuffers{S}(
        _Stencil[], _Stencil[], S[], _StagStencil[], _StagStencil[], _PetscInt[], _PetscInt[],
        zeros(_PetscInt, 14), [C_NULL], Cint[0],
    )
end

function _stencils!(buf, I::_OnePoint)
    resize!(buf, 1)
    buf[1] = _stencil(I)
    return 1
end
function _stencils!(buf, Is)
    n = length(Is)
    resize!(buf, n)
    for (k, I) in enumerate(Is)
        buf[k] = _stencil(I)
    end
    return n
end

# MatSetValuesStencil reads the block row-major.
function _row_major!(buf, vals::AbstractMatrix, m, n)
    size(vals) == (m, n) || throw(
        DimensionMismatch(
            "`vals` is $(join(size(vals), " x ")) for $m rows and $n columns",
        ),
    )
    resize!(buf, m * n)
    k = 0
    for r in axes(vals, 1), s in axes(vals, 2)
        buf[k += 1] = vals[r, s]
    end
    return buf
end
function _row_major!(buf, vals::Union{AbstractVector, Tuple}, m, n)
    (m == 1 || n == 1) && length(vals) == m * n || throw(
        DimensionMismatch(
            "`vals` has $(length(vals)) entries for $m rows and $n columns; give a matrix",
        ),
    )
    resize!(buf, m * n)
    for (k, v) in enumerate(vals)
        buf[k] = v
    end
    return buf
end
function _row_major!(buf, val::Number, m, n)
    m == n == 1 ||
        throw(DimensionMismatch("one value for $m rows and $n columns; give a matrix"))
    resize!(buf, 1)
    buf[1] = val
    return buf
end

"""
    set_stencil_values!(J, rows, cols, vals; add = false)

Write a block of the DM's matrix `J`, as a `jac` gets it in a solve with a `dm`, through
PETSc's `MatSetValuesStencil`. `rows` and `cols` are grid indices, or vectors or tuples of
them, in the numbering `PETScDiffEq.reshape_local_array` uses: `(c, i)` on a 1-D grid,
`(c, i, j)` on a 2-D one and `(c, i, j, k)` on a 3-D one, as tuples or `CartesianIndex`es,
global and 1-based, with `c` the degree of freedom at the point. `vals[r, s]` is the entry at
`rows[r]` and `cols[s]`, a vector or tuple when either side is a single index and a number when
both are. The rows are this rank's own and the columns lie within its ghost region; PETSc
drops an index past a ghosted edge, which has no global entry, and refuses an entry outside
the DM's stencil. `add = true` adds to the entries instead of setting them, and PETSc wants a
`PETSc.assemble!(J)` between a set and an add. It allocates nothing once warm, so with tuples
for `cols` and `vals` a `jac` can call it at every grid point without allocating.

On a DMStag's matrix the indices are points `(loc, c, i)`, `(loc, c, i, j)` or
`(loc, c, i, j, k)`, as `reshape_local_array` indexes a DMStag, and the block goes through
`DMStagMatSetValuesStencil`. A point outside this rank's ghosted region throws an
`ArgumentError`, and one past a ghosted edge, which has no global entry, is dropped.

On a DMPlex's matrix the indices are points `(c, p)`, component `c` of mesh point `p`, as
`reshape_local_array` indexes a DMPlex, and the block goes through `MatSetValues` at the
global indices the DM's global section gives them, a ghost point's included. A point outside
this rank's part of the mesh throws an `ArgumentError`, and PETSc refuses an entry outside the
pattern `DMCreateMatrix` gives from the DM's adjacency.
"""
function set_stencil_values!(
        J::LibPETSc.AbstractPetscMat{L}, rows, cols, vals; add::Bool = false,
    ) where {L}
    pl = PETSc.getlib(L)
    b = _stencil_buffers(PETSc.scalartype(pl))
    mode = add ? LibPETSc.ADD_VALUES : LibPETSc.INSERT_VALUES
    dm = _mat_dm!(b.dm, pl, J)
    if dm != C_NULL && _is_stag(pl, dm, b.flag)
        box = _stag_box!(b.ints, pl, dm, false)
        m, n = _stag_stencils!(b.stag_rows, rows, box), _stag_stencils!(b.stag_cols, cols, box)
        _row_major!(b.vals, vals, m, n)
        _set_stag_stencil!(pl, dm, J, b.stag_rows, b.stag_cols, b.vals, mode)
        return J
    end
    if dm != C_NULL && _is_plex(pl, dm, b.flag)
        _set_plex_values!(b, pl, dm, J, rows, cols, vals, mode)
        return J
    end
    m, n = _stencils!(b.rows, rows), _stencils!(b.cols, cols)
    _row_major!(b.vals, vals, m, n)
    _set_stencil!(pl, J, b.rows, b.cols, b.vals, mode)
    return J
end

function _mat_dm!(buf, pl, J)
    _check_code(
        ccall(
            _symbol(pl, :MatGetDM), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}),
            J.ptr, buf,
        ),
    )
    return buf[]
end

function _set_stag_stencil!(pl, dm, J, r, c, v::Vector{S}, mode) where {S}
    _check_code(
        ccall(
            _symbol(pl, :DMStagMatSetValuesStencil), LibPETSc.PetscErrorCode,
            (
                Ptr{Cvoid}, Ptr{Cvoid}, _PetscInt, Ptr{_StagStencil}, _PetscInt,
                Ptr{_StagStencil}, Ptr{S}, Cint,
            ),
            dm, J.ptr, length(r), r, length(c), c, v, Cint(mode),
        ),
    )
    return nothing
end

function _set_stencil!(pl, J, r, c, v::Vector{S}, mode) where {S}
    _check_code(
        ccall(
            _symbol(pl, :MatSetValuesStencil), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, _PetscInt, Ptr{_Stencil}, _PetscInt, Ptr{_Stencil}, Ptr{S}, Cint),
            J.ptr, length(r), r, length(c), c, v, Cint(mode),
        ),
    )
    return nothing
end

function _mat_zero!(pl, A)
    _check_code(
        ccall(_symbol(pl, :MatZeroEntries), LibPETSc.PetscErrorCode, (Ptr{Cvoid},), A.ptr),
    )
    return nothing
end

for S in (Float32, Float64, ComplexF32, ComplexF64)
    @eval function _mat_op!(pl, name, A, a::$S)
        _check_code(
            ccall(_symbol(pl, name), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, $S), A.ptr, a),
        )
        return nothing
    end
end

function _mat_mult!(pl, A, x, y)
    _check_code(
        ccall(
            _symbol(pl, :MatMult), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), A.ptr, x, y,
        ),
    )
    return nothing
end

function _mat_add_diagonal!(pl, A, d)
    v = Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :MatCreateVecs), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}}), A.ptr, C_NULL, v,
        ),
    )
    try
        _writevec!(pl, PETScCompat.VecPtr(pl, v[]), d)
        _check_code(
            ccall(
                _symbol(pl, :MatDiagonalSet), LibPETSc.PetscErrorCode,
                (Ptr{Cvoid}, Ptr{Cvoid}, Cint), A.ptr, v[], Cint(LibPETSc.ADD_VALUES),
            ),
        )
    finally
        _check_code(
            ccall(_symbol(pl, :VecDestroy), LibPETSc.PetscErrorCode, (Ptr{Ptr{Cvoid}},), v),
        )
    end
    return nothing
end

# Multiplies A's rows by `l` and its columns by `r`, this rank's entries of each or `nothing`.
function _mat_diagonal_scale!(pl, A, l, r)
    right, left = Ref{Ptr{Cvoid}}(C_NULL), Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :MatCreateVecs), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}}), A.ptr, right, left,
        ),
    )
    try
        l === nothing || _writevec!(pl, PETScCompat.VecPtr(pl, left[]), l)
        r === nothing || _writevec!(pl, PETScCompat.VecPtr(pl, right[]), r)
        _check_code(
            ccall(
                _symbol(pl, :MatDiagonalScale), LibPETSc.PetscErrorCode,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), A.ptr,
                l === nothing ? C_NULL : left[], r === nothing ? C_NULL : right[],
            ),
        )
    finally
        for v in (right, left)
            _check_code(
                ccall(_symbol(pl, :VecDestroy), LibPETSc.PetscErrorCode, (Ptr{Ptr{Cvoid}},), v),
            )
        end
    end
    return nothing
end

# Y += a * X for matrices of one pattern, as two from the same DM are.
for S in (Float32, Float64, ComplexF32, ComplexF64)
    @eval function _mat_axpy!(pl, Y, a::$S, X)
        _check_code(
            ccall(
                _symbol(pl, :MatAXPY), LibPETSc.PetscErrorCode,
                (Ptr{Cvoid}, $S, Ptr{Cvoid}, Cint), Y.ptr, a, X.ptr,
                Cint(LibPETSc.SAME_NONZERO_PATTERN),
            ),
        )
        return nothing
    end
end

function _record!(ctx::TSContext{R, S}, t, x, du = nothing) where {R, S}
    idxs = ctx.save_idxs
    push!(ctx.ts, R(t))
    ctx.user_ts === nothing || push!(ctx.user_ts, _user_t(ctx.tdir, R(t)))
    if !ctx.dense
        push!(ctx.us, _kept(ctx, _copied(S, x, idxs)))
        return du
    end
    full = Vector{S}(vec(x))
    du === nothing && (du = _derivative(ctx, R(t), full))
    push!(ctx.dus, _kept(ctx, _select(du, idxs)))
    ctx.user_dus === nothing || push!(ctx.user_dus, -ctx.dus[end])
    push!(ctx.us, _kept(ctx, _select(full, idxs)))
    return du
end

_copied(S, x, ::Nothing) = Vector{S}(vec(x))
_copied(S, x, idxs::Vector{Int}) = Vector{S}(view(vec(x), idxs))

_kept(ctx::TSContext{R, S, A}, x) where {R, S, A} = A <: Number ? only(x) :
    A <: Vector ? x :
    A <: Array ? reshape(x, ctx.shape) : _partition(ctx.wrapped_u, x, eltype(A))

function _record_end!(ctx, t, x)
    du = _record!(ctx, t, x, ctx.fend)
    ctx.hermite && (ctx.fend = du)
    return nothing
end

# TSStep_IRK takes a step whose Newton solve failed.
function _undo_failed_irk!(ctx, pl, ts_ptr)
    ctx.alg_name == "irk" && _snes_failed(pl, ts_ptr) !== nothing || return false
    code = ccall(_symbol(pl, :TSRollBack), LibPETSc.PetscErrorCode, (LibPETSc.CTS,), ts_ptr)
    code == 0 || throw(LibPETSc.PetscError(code))
    ctx.nfail += 1
    LibPETSc.TSSetConvergedReason(
        pl, LibPETSc.TS(ts_ptr, pl), LibPETSc.TS_DIVERGED_NONLINEAR_SOLVE,
    )
    return true
end

# PETSc's `dt_min` clamps and takes the step whatever its error, so check the floor here.
_post_step!(ts_ptr::Ptr{C}) where {C <: TSContext} = _post_step!(_hooked(ts_ptr)...)

function _post_step!(ts_ptr::LibPETSc.CTS)
    ctx, ts = POST_STEP_CTX[ts_ptr]::Tuple
    return _post_step!(ctx, ts)
end

function _post_step!(ctx, ts)::LibPETSc.PetscErrorCode
    ctx.comm === nothing || return _post_step_collective!(ctx, ts.ptr)
    return _post_step_serial!(ctx, ts)
end

function _post_step_serial!(ctx, ts)
    ctx.err === nothing || return LibPETSc.PetscErrorCode(0)
    try
        pl = ctx.petsclib
        _undo_failed_irk!(ctx, pl, ts.ptr) && return LibPETSc.PetscErrorCode(0)
        reason = Int(LibPETSc.TSGetConvergedReason(pl, ts))
        reason < 0 && return LibPETSc.PetscErrorCode(0)
        ctx.own_matchstep && _matchstep!(pl, ts)
        s = LibPETSc.TSGetTime(pl, ts)
        smax = LibPETSc.TSGetMaxTime(pl, ts)
        if s >= smax - _near(smax, ctx.tbound)
            # The adjoint lands in its post-evaluate, before its trajectory records the step.
            ctx.halt_stalled && reason == 0 && _land_on_max_time!(pl, ts, s, smax)
            return LibPETSc.PetscErrorCode(0)
        end
        hnext = LibPETSc.TSGetTimeStep(pl, ts)
        stop = false
        if ctx.halt_stalled && reason == 0 && s <= LibPETSc.TSGetPrevTime(pl, ts)
            ctx.stalled = stop = true
        elseif ctx.dtmin > 0 && hnext < ctx.dtmin &&
                s + hnext < smax - _near(smax, ctx.tbound)
            ctx.dt_too_small = stop = true
        end
        if !stop && (ctx.unstable !== nothing || ctx.halt_nonfinite)
            x = Ref{LibPETSc.CVec}(C_NULL)
            _check_code(
                ccall(
                    _symbol(pl, :TSGetSolution), LibPETSc.PetscErrorCode,
                    (LibPETSc.CTS, Ptr{LibPETSc.CVec}), ts, x,
                ),
            )
            flat = ctx.flat_vec === nothing ? PETScCompat.VecPtr(pl, x[]) : ctx.flat_vec
            u = _read_state!(ctx.u, ctx, flat)
            ctx.unstable !== nothing &&
                ctx.unstable(ctx.tdir * hnext, _as_u0(ctx, u), ctx.p, _user_t(ctx.tdir, s)) &&
                (ctx.unstable_hit = stop = true; _unstable_check_hit!(ctx, s))
            ctx.halt_nonfinite && !all(isfinite, u) && (stop = true)
        end
        stop && LibPETSc.TSSetConvergedReason(pl, ts, LibPETSc.TS_CONVERGED_USER)
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

# A step that rounds to just short of the max time ends the solve there, as the integrator
# does, rather than leaving PETSc a step of a few ulps.
function _land_on_max_time!(pl, ts, s, smax)
    s < smax || return nothing
    LibPETSc.TSSetTime(pl, ts, smax)
    LibPETSc.TSSetConvergedReason(pl, ts, LibPETSc.TS_CONVERGED_TIME)
    return nothing
end

_unstable_check_hit!(ctx, s) = ctx.stuck === nothing &&
    (ctx.stuck = :instability => "`unstable_check` returned true at t = $(_user_t(ctx.tdir, s))")

# Reduces on every rank after every step, so no early return may skip it.
function _post_step_collective!(ctx, ts_ptr)
    pl = ctx.petsclib
    try
        ts = LibPETSc.TS(ts_ptr, pl)
        _undo_failed_irk!(ctx, pl, ts_ptr)
        small = unstable = nonfinite = false
        s = LibPETSc.TSGetTime(pl, ts)
        smax = LibPETSc.TSGetMaxTime(pl, ts)
        accepted = Int(LibPETSc.TSGetConvergedReason(pl, ts)) >= 0
        ctx.own_matchstep && accepted && _matchstep!(pl, ts)
        if accepted && s < smax - _near(smax, ctx.tbound)
            hnext = LibPETSc.TSGetTimeStep(pl, ts)
            small = ctx.dtmin > 0 && hnext < ctx.dtmin &&
                s + hnext < smax - _near(smax, ctx.tbound)
            if !small && (ctx.unstable !== nothing || ctx.halt_nonfinite)
                x = Ref{LibPETSc.CVec}(C_NULL)
                _check_code(
                    ccall(
                        _symbol(pl, :TSGetSolution), LibPETSc.PetscErrorCode,
                        (LibPETSc.CTS, Ptr{LibPETSc.CVec}), ts_ptr, x,
                    ),
                )
                flat = ctx.flat_vec === nothing ? PETScCompat.VecPtr(pl, x[]) : ctx.flat_vec
                u = _read_state!(ctx.u, ctx, flat)
                ctx.wrapped_u === nothing || (u = _load!(ctx.wrapped_u, u))
                if ctx.unstable !== nothing
                    unstable = _asked(ctx) do
                        ctx.unstable(ctx.tdir * hnext, u, ctx.p, _user_t(ctx.tdir, s))
                    end
                end
                nonfinite = ctx.halt_nonfinite && !all(isfinite, u)
            end
        end
        threw, unstable, nonfinite =
            MPI.Allreduce([ctx.err !== nothing, unstable, nonfinite], |, ctx.comm)
        threw && ctx.err === nothing && (ctx.err = _remote_error())
        ctx.dt_too_small |= small
        ctx.unstable_hit |= unstable
        unstable && _unstable_check_hit!(ctx, s)
        (threw || small || unstable || nonfinite) &&
            LibPETSc.TSSetConvergedReason(pl, ts, LibPETSc.TS_CONVERGED_USER)
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

# The post-step and domain-error callbacks get no context, and asking the TS may use another
# build's symbol.
const POST_STEP_CTX = Dict{LibPETSc.CTS, Any}()

_lib_type(::Type{<:TSContext{R, S, A, F, F2, J, B, P, L}}) where {R, S, A, F, F2, J, B, P, L} = L

_hooked(ts_ptr::Ptr{C}) where {C <: TSContext} =
    POST_STEP_CTX[LibPETSc.CTS(ts_ptr)]::Tuple{C, LibPETSc.TS{_lib_type(C)}}
_hooked(ts_ptr::LibPETSc.CTS) = POST_STEP_CTX[ts_ptr]::Tuple

function _set_post_step!(pl, ts, ctx)
    POST_STEP_CTX[ts.ptr] = (ctx, ts)
    _check_code(
        ccall(
            _symbol(pl, :TSSetPostStep), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{Cvoid}), ts, _callbacks(ctx).post_step,
        ),
    )
    return nothing
end

const PETSC_SYMBOLS = Dict{Tuple{String, Symbol}, Ptr{Cvoid}}()

_symbol(petsclib, name::Symbol) = get!(PETSC_SYMBOLS, (petsclib.petsc_library, name)) do
    Libdl.dlsym(Libdl.dlopen(petsclib.petsc_library), name)
end

# Looked up every stage; the per-library methods below bind each one once.
const _STEP_SYMBOLS = (
    :TSGetSNES, :SNESGetConvergedReason, :SNESSetConvergedReason, :SNESGetSolution,
    :SNESGetLagJacobian, :SNESSetLagJacobian, :TSGetStages, :PetscObjectGetReference,
    :PetscObjectTypeCompare, :MatDenseGetLDA, :MatDenseGetArray, :MatDenseRestoreArray,
    :MatDenseGetArrayRead, :MatDenseRestoreArrayRead, :PCGetOperators, :PCSetFailedReason,
    :VecGetArrayRead, :VecRestoreArrayRead, :VecGetArrayWrite, :VecRestoreArrayWrite,
    :PetscError, :PetscPushErrorHandler, :PetscPopErrorHandler, :PetscTraceBackErrorHandler,
)

_symbol(petsclib, ::Val{name}) where {name} = _symbol(petsclib, name)

const PETSC_VERSIONS = Dict{String, VersionNumber}()

_petsc_version(petsclib) = get!(PETSC_VERSIONS, petsclib.petsc_library) do
    I = PETSc.inttype(petsclib)
    major, minor, sub = Ref{I}(0), Ref{I}(0), Ref{I}(0)
    _check_code(
        ccall(
            _symbol(petsclib, :PetscGetVersionNumber), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), major, minor, sub, C_NULL,
        ),
    )
    VersionNumber(major[], minor[], sub[])
end

# PETSc 3.25 renames these options and still reads the old names, the only ones 3.22 reads.
const _RENAMED_OPTIONS = (ts_dt = "ts_time_step", ts_max_reject = "ts_max_step_rejections")

function _names_petsc_option(petsclib, opt, name)
    _names_option(opt, name) && return true
    new = get(_RENAMED_OPTIONS, Symbol(name), nothing)
    return new !== nothing && _petsc_version(petsclib) >= v"3.25" && _names_option(opt, new)
end

# OrdinaryDiffEq applies dtmin only when adaptive. `force_dtmin` hands it to PETSc.
_floor(R, dtmin, force_dtmin, adaptive) =
    force_dtmin || !adaptive || dtmin === nothing ? zero(R) : abs(R(dtmin))

# Floored at `bound`, the span's largest |t|, below 1, so a span near 0 keeps its own scale.
# Finite at an infinite end, so `tf - _near(tf, bound)` stays infinite rather than NaN.
_near(t::Float64, bound) = 100 * eps(clamp(abs(t), min(1.0, bound), floatmax(t)))
_near(t::Float32, bound) = 4 * eps(min(abs(t), floatmax(t)))

# PETSc divides by zero on a step of a few ulps. Float64 already has a one-ulp floor.
_min_step(t::Float64) = zero(t)
_min_step(t::Float32) = 4 * eps(abs(t))

# The stops the step reached or passed go. A step that ends just short of a stop counts as
# landing on it, but a stop just past one the step landed on stays, as in OrdinaryDiffEq.
function _pop_reached_tstops!(integ, ctx, landed = true)
    t, stops = integ.tdir * integ.t, integ.tstops
    reached = false
    while !isempty(stops) && stops[1] <= t
        popfirst!(stops)
        reached = true
    end
    landed && !reached && !isempty(stops) && stops[1] <= t + _near(integ.t, ctx.tbound) &&
        popfirst!(stops)
    return nothing
end

# Exact equality: accepted steps near a singularity can be closer than any tolerance.
_last_recorded(ctx, t) = !isempty(ctx.ts) && ctx.ts[end] == t

_select(u, ::Nothing) = u
_select(u, idxs::Vector{Int}) = u[idxs]

function _derivative(ctx::TSContext{R, S}, t, u) where {R, S}
    u = convert(Vector{S}, vec(u))
    du = similar(u)
    t = _in_span(ctx, t)
    _call_f!(ctx, du, u, t)
    if ctx.f2! !== nothing
        _call!(ctx.f2!, ctx, ctx.du, u, ctx.p, t)
        du .+= ctx.du
    end
    ctx.nf += 1
    ctx.f2! === nothing || (ctx.nf2 += 1)
    return du
end

_saved(ctx::TSContext{R, S, A}, u) where {R, S, A} = ctx.save_idxs === nothing ?
    _kept(ctx, Vector{eltype(A)}(vec(u))) : _kept(ctx, eltype(A)[u[i] for i in ctx.save_idxs])

_given_idxs(ctx::TSContext{R, S, A}) where {R, S, A} =
    A <: Number ? only(ctx.save_idxs) : ctx.save_idxs

_interp(ctx, ts, dus) = SciMLBase.BasicInterpolation(ts, ctx.us, dus, ctx.dense)

function _hermite!(out, ctx, s, s0, u0, s1, u1, ::Type{Val{N}} = Val{0}) where {N}
    ctx.fstart === nothing && (ctx.fstart = _derivative(ctx, s0, u0))
    ctx.fend === nothing && (ctx.fend = _derivative(ctx, s1, u1))
    ctx.restep === nothing ||
        return _restepped!(vec(out), ctx, s, s0, vec(u0), s1, vec(u1), Val{N})
    _hermite_flat!(
        vec(out), ctx.fstart, ctx.fend, ctx.tdir, s, s0, vec(u0), s1, vec(u1), Val{N},
    )
    return out
end

# The Hermite interpolant through the step's ends and the points `_inner_points!` adds.
function _restepped!(out, ctx, s, s0, u0, s1, u1, ::Type{Val{N}}) where {N}
    us, fs = _inner_points!(ctx, s0, u0, s1)
    h = s1 - s0
    θ = (s - s0) / h
    return _restepped_sum!(
        out, ctx.tdir, θ, h, ctx.restep.nodes, u0, us, u1, ctx.fstart, fs, ctx.fend, Val{N},
    )
end

function _restepped_sum!(
        out, tdir, θ, h, nodes, u0, us, u1, f0, fs, f1, ::Type{Val{N}},
    ) where {N}
    xs, vs, ds = _ends(zero(θ), nodes, one(θ)), _ends(u0, us, u1), _ends(f0, fs, f1)
    fill!(out, 0)
    for j in eachindex(xs)
        l, dl, w = _lagrange(xs, j, θ)
        x = θ - xs[j]
        a, b = N == 0 ? ((1 - 2w * x) * l^2, h * x * l^2) :
            ((2l * dl * (1 - 2w * x) - 2w * l^2) / h, l^2 + 2x * l * dl)
        out .+= a .* vs[j] .+ b .* ds[j]
    end
    N == 0 || (out .*= tdir)
    return out
end

function _ends(a, mid, b)
    v = Vector{promote_type(typeof(a), eltype(mid), typeof(b))}(undef, length(mid) + 2)
    v[1], v[end] = a, b
    copyto!(v, 2, mid, 1, length(mid))
    return v
end

# `xs[j]`'s Lagrange basis polynomial and its slope at θ, and its slope at `xs[j]` itself.
function _lagrange(xs, j, θ)
    l, dl, w = one(θ), zero(θ), zero(θ)
    for i in eachindex(xs)
        i == j && continue
        d = xs[j] - xs[i]
        dl = dl * (θ - xs[i]) / d + l / d
        l *= (θ - xs[i]) / d
        w += 1 / d
    end
    return l, dl, w
end

# States and slopes at the tableau's fractions of the step, each from the method's own step.
function _inner_points!(ctx, s0, u0, s1)
    inner = ctx.inner
    if inner !== nothing
        k = inner[1]
        a, b = k[1], k[2]
        a isa typeof(s0) && a === s0 && b isa typeof(s1) && b === s1 &&
            k[3] === ctx.fstart && k[4] === ctx.fend && return inner[2], inner[3]
    end
    key = (s0, s1, ctx.fstart, ctx.fend)
    rs, h = ctx.restep, s1 - s0
    us = [_restep(ctx, rs, s0, u0, θ * h) for θ in rs.nodes]
    fs = [_derivative(ctx, s0 + rs.nodes[i] * h, us[i]) for i in eachindex(us)]
    ctx.inner = (key, us, fs)
    return us, fs
end

function _restep(ctx, rs::Restep, s0, u0, h)
    k = [ctx.fstart]
    y = similar(u0)
    for i in 2:length(rs.b)
        copyto!(y, u0)
        for j in 1:(i - 1)
            iszero(rs.A[i, j]) || (y .+= (h * rs.A[i, j]) .* k[j])
        end
        push!(k, _derivative(ctx, s0 + rs.c[i] * h, y))
    end
    u = copy(u0)
    for i in eachindex(k)
        iszero(rs.b[i]) || (u .+= (h * rs.b[i]) .* k[i])
    end
    return u
end

function _hermite_flat!(out, f0, f1, tdir, s, s0, u0, s1, u1, ::Type{Val{N}}) where {N}
    dt = s1 - s0
    Θ = (s - s0) / dt
    if N == 0
        @. out = (1 - Θ) * u0 + Θ * u1 +
            Θ * (Θ - 1) * ((1 - 2Θ) * (u1 - u0) + (Θ - 1) * dt * f0 + Θ * dt * f1)
    elseif s == s0
        @. out = tdir * f0
    elseif s == s1
        @. out = tdir * f1
    else
        @. out = tdir * (
            f0 + Θ * (
                -4dt * f0 - 2dt * f1 - 6u0 + Θ * (3dt * f0 + 3dt * f1 + 6u0 - 6u1) + 6u1
            ) / dt
        )
    end
    return out
end

function _no_interpolant(ctx, ts)
    name = _tableau_name(ctx.petsclib, ts, ctx.alg_name)
    first_stage = _implicit_first_stage(name) ?
        " that starts at the step's start, as its first stage is implicit" : ""
    return ArgumentError(
        "`$name` has no interpolant in PETSc$first_stage, and a mass matrix or a " *
            "DAEProblem gives no derivative to build one from, so it has no state between " *
            "step ends for saveat, a ContinuousCallback or integrator(t); use a type that " *
            "interpolates, such as BDF, or keep saveat times on step ends and pass " *
            "`rootfind = NoRootFind`",
    )
end

_no_du() = ArgumentError(
    "a DAEProblem gives no derivative to evaluate, so `get_du` has only the one its " *
        "initialization or PETSc's last step paired with the state, which has changed " *
        "since; take a step first",
)

_no_mass_du(ctx) = ArgumentError(
    "`get_du` cannot solve M du = f(u) with a mass matrix that has a zero row, or a sparse " *
        "one split over a communicator, so it has only " * (
        ctx.alg_name in ("bdf", "beuler") ?
            "the slope PETSc's last step solved for at its end, which the state has left " *
            "since; take a step first" :
            "a slope PETSc solves for at a step's end, which `$(ctx.alg_name)` has none " *
            "of; use TSImplicit(\"bdf\") or TSImplicit(\"beuler\")"
    ),
)

_no_slope(ctx) = ArgumentError(
    "a mass matrix or a DAEProblem gives no derivative to build a Hermite interpolant " *
        "from, so `$(ctx.alg_name)` has no slope for integrator(t, Val{1})",
)

_unsupported_deriv(deriv) = ArgumentError(
    "PETScDiffEq's interpolant gives the state and its first derivative, Val{0} and " *
        "Val{1}, but $deriv was asked for",
)

const PETSC_ERR_SUP = 56
const PETSC_ERR_MAT_LU_ZRPVT = 71
const PETSC_ERR_FP = 72
const PETSC_ERR_USER = 83
const PETSC_ERR_MISSING_FACTOR = 92
const CALLBACK_THREW = 1

# Dense LU raises on a zero pivot whatever -ts_error_if_step_fails says.
_failed_step(e, h) =
    e isa LibPETSc.PetscError && !h.pivot_raises &&
    (e.code == PETSC_ERR_MAT_LU_ZRPVT || e.code == PETSC_ERR_FP)

_verbosity(v::SciMLLogging.AbstractVerbosityPreset) = DiffEqBase.DEVerbosity(v)
_verbosity(v) = v

# The interpolant is built from the saved points alone, as OrdinaryDiffEq warns.
_warn_dense_saveat(verbose) = SciMLLogging.@SciMLMessage(
    "Dense output is incompatible with saveat. Please use the SavingCallback from the " *
        "Callback Library to mix the two behaviors.",
    _verbosity(verbose), :dense_output_saveat,
)

# The toggles are DEVerbosity's, as OrdinaryDiffEq's check_error uses them.
function _ends_early(alg, why, verbose, toggle = :instability)
    SciMLLogging.@SciMLMessage(
        "`$(_warn_name(alg))` ends here because $why", _verbosity(verbose), toggle,
    )
    return nothing
end

_warn_failed_step(alg, code, verbose) = _ends_early(
    alg,
    code == PETSC_ERR_FP ?
        "PETSc hit a floating point exception, an overflow or a NaN in the step or in " *
        "its error estimate" :
        "the LU factorization of its Newton matrix hit a zero pivot",
    verbose,
)

function _ts_dm(pl, ts)
    dm = Ref{Ptr{Cvoid}}(C_NULL)
    code = ccall(
        _symbol(pl, :TSGetDM), LibPETSc.PetscErrorCode, (LibPETSc.CTS, Ptr{Ptr{Cvoid}}), ts, dm,
    )
    code == 0 || throw(LibPETSc.PetscError(code))
    return dm[]
end

# SNESSolve hands its vector to the TS's DMShell, which empties the DM's work-vector cache
# unless that vector already carries the DM. The TS duplicates its stage vectors from the
# state, so the state carries the DM and a separate template stays the DMShell's vector.
function _share_dm!(pl, ts, u)
    dm, template = _ts_dm(pl, ts), Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :VecDuplicate), LibPETSc.PetscErrorCode,
            (LibPETSc.CVec, Ptr{Ptr{Cvoid}}), u, template,
        ),
    )
    code = ccall(
        _symbol(pl, :DMShellSetGlobalVector), LibPETSc.PetscErrorCode,
        (Ptr{Cvoid}, Ptr{Cvoid}), dm, template[],
    )
    _check_code(
        ccall(_symbol(pl, :VecDestroy), LibPETSc.PetscErrorCode, (Ptr{Ptr{Cvoid}},), template),
    )
    _check_code(code)
    _check_code(
        ccall(
            _symbol(pl, :VecSetDM), LibPETSc.PetscErrorCode, (LibPETSc.CVec, Ptr{Cvoid}), u, dm,
        ),
    )
    return nothing
end

# TSAdapt raises PETSC_ERR_FP with its DM work vector still out, which pins the DM and fails
# its next DMClearGlobalVectors. Holding the vector the DM hands out first lets it go back.
function _hold_work_vec!(ctx, ts)
    pl = ctx.petsclib
    dm, v = _ts_dm(pl, ts), Ref{Ptr{Cvoid}}(C_NULL)
    code = ccall(
        _symbol(pl, :DMGetGlobalVector), LibPETSc.PetscErrorCode,
        (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}), dm, v,
    )
    code == 0 || throw(LibPETSc.PetscError(code))
    _check_code(
        ccall(_symbol(pl, :PetscObjectReference), LibPETSc.PetscErrorCode, (Ptr{Cvoid},), v[]),
    )
    ctx.workvec = v[]
    _check_code(
        ccall(
            _symbol(pl, :DMRestoreGlobalVector), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}), dm, v,
        ),
    )
    return nothing
end

# Each SNESSolve empties the DM's cache, dropping the held vector to our one reference.
function _rehold_work_vec!(ctx, ts)
    if ctx.workvec != C_NULL
        refs = Ref{PETSc.inttype(ctx.petsclib)}(0)
        _check_code(
            ccall(
                _symbol(ctx.petsclib, Val(:PetscObjectGetReference)), LibPETSc.PetscErrorCode,
                (Ptr{Cvoid}, Ptr{Cvoid}), ctx.workvec, refs,
            ),
        )
        refs[] > 1 && return nothing
        _release_work_vec!(ctx)
    end
    return _hold_work_vec!(ctx, ts)
end

function _return_work_vec!(ctx, ts)
    ctx.workvec == C_NULL && return false
    pl = ctx.petsclib
    dm, owner = _ts_dm(pl, ts), Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :VecGetDM), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}),
            ctx.workvec, owner,
        ),
    )
    owner[] == dm || return false
    return ccall(
        _symbol(pl, :DMRestoreGlobalVector), LibPETSc.PetscErrorCode,
        (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}), dm, Ref(ctx.workvec),
    ) == 0
end

function _release_work_vec!(ctx)
    ctx.workvec == C_NULL && return nothing
    _check_code(
        ccall(
            _symbol(ctx.petsclib, :VecDestroy), LibPETSc.PetscErrorCode, (Ptr{Ptr{Cvoid}},),
            Ref(ctx.workvec),
        ),
    )
    ctx.workvec = C_NULL
    return nothing
end

function _retry_step(h, s, taken, floor, forced, code)
    ctx = h.ctx
    pivot, failed = code == PETSC_ERR_MAT_LU_ZRPVT, code != 0
    pivot ? (ctx.nfail += 1) : (ctx.nreject += 1)
    smaller = taken / (
        pivot ? inv(_adapt_real(h.petsclib, h.ts.ptr, :TSAdaptGetScaleSolveFailed, typeof(taken))) :
            5
    )
    if forced && smaller < floor
        failed && taken <= floor || return min(floor, taken), true
        ctx.unstable_hit = true
        return nothing, false
    end
    below_floor = ctx.dtmin > 0 && smaller < ctx.dtmin
    if below_floor || smaller < 100 * eps(max(abs(s), abs(h.t0), abs(h.tf)))
        below_floor ? (ctx.dt_too_small = true) : (ctx.unstable_hit = true)
        return nothing, false
    end
    return smaller, false
end

function _snes(pl, ts_ptr)
    snes = Ref{LibPETSc.CSNES}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, Val(:TSGetSNES)), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{LibPETSc.CSNES}), ts_ptr, snes,
        ),
    )
    return snes[]
end

function _snes_type(pl, ts_ptr)
    name = Ref{Ptr{Cchar}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :SNESGetType), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{Ptr{Cchar}}), _snes(pl, ts_ptr), name,
        ),
    )
    return name[] == C_NULL ? "" : unsafe_string(name[])
end

function _snes_failed(pl, ts_ptr)
    snes, reason = _snes(pl, ts_ptr), Ref{Cint}(0)
    _check_code(
        ccall(
            _symbol(pl, Val(:SNESGetConvergedReason)), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{Cint}), snes, reason,
        ),
    )
    return reason[] < 0 ? snes : nothing
end

# An explicit RosW stage runs no SNESSolve, so it still sees the last attempt's failed reason.
function _stale_failure!(pl, snes, y)
    x = Ref{LibPETSc.CVec}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, Val(:SNESGetSolution)), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{LibPETSc.CVec}), snes, x,
        ),
    )
    x[] == y && return false
    _check_code(
        ccall(
            _symbol(pl, Val(:SNESSetConvergedReason)), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Cint), snes, 0,
        ),
    )
    return true
end

function _jacobian_lag(pl, snes)
    lag = Ref{PETSc.inttype(pl)}(0)
    _check_code(
        ccall(
            _symbol(pl, Val(:SNESGetLagJacobian)), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{Cvoid}), snes, lag,
        ),
    )
    return lag[]
end

_set_jacobian_lag!(pl, snes, lag) = _check_code(
    ccall(
        _symbol(pl, Val(:SNESSetLagJacobian)), LibPETSc.PetscErrorCode,
        (LibPETSc.CSNES, LibPETSc.PetscInt), snes, LibPETSc.PetscInt(lag),
    ),
)

# TSStep_RosW lifts its Jacobian lag only after its last stage, so a failed stage leaves it frozen.
function _unfreeze_jacobian!(pl, snes)
    _jacobian_lag(pl, snes) < 0 && _set_jacobian_lag!(pl, snes, 1)
    return nothing
end

# TSAdaptChoose takes its DM work vector after the last stage, and BDF and theta take none.
function _last_stage(ctx, pl, ts_ptr, y)
    name = ctx.alg_name
    (name == "bdf" || name == "theta" || name == "beuler" || name == "cn") && return false
    startswith(ctx.alg_name, "rosw") && return _jacobian_lag(pl, _snes(pl, ts_ptr)) >= 0
    ns, stages = Ref{PETSc.inttype(pl)}(0), Ref{Ptr{LibPETSc.CVec}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, Val(:TSGetStages)), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{Cvoid}, Ptr{Ptr{LibPETSc.CVec}}), ts_ptr, ns, stages,
        ),
    )
    return ns[] == 0 || unsafe_load(stages[], ns[]) == y
end

function _adapt_real(pl, ts_ptr, name, ::Type{R}) where {R}
    adapt, lo, hi = Ref{Ptr{Cvoid}}(C_NULL), Ref{R}(0), Ref{R}(0)
    _check_code(
        ccall(
            _symbol(pl, :TSGetAdapt), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{Ptr{Cvoid}}), ts_ptr, adapt,
        ),
    )
    if name === :TSAdaptGetStepLimits
        _check_code(
            ccall(
                _symbol(pl, name), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Ptr{R}, Ptr{R}),
                adapt[], lo, hi,
            ),
        )
    else
        _check_code(
            ccall(_symbol(pl, name), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Ptr{R}), adapt[], lo),
        )
    end
    return lo[]
end

function _array_read(pl, v, ::Type{S}) where {S}
    v == C_NULL && return Ptr{S}(C_NULL)
    a = Ref{Ptr{S}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :VecGetArrayRead), LibPETSc.PetscErrorCode,
            (LibPETSc.CVec, Ptr{Ptr{S}}), v, a,
        ),
    )
    return a[]
end

function _array_restore(pl, v, a::Ptr{S}) where {S}
    v == C_NULL && return nothing
    _check_code(
        ccall(
            _symbol(pl, :VecRestoreArrayRead), LibPETSc.PetscErrorCode,
            (LibPETSc.CVec, Ptr{Ptr{S}}), v, Ref(a),
        ),
    )
    return nothing
end

# A component an SNORM stop left unmoved loses gamma / (beta dt) times its update in velocity.
function _lost_update(ctx, pl, ts, ::Type{R}) where {R}
    snes, reason = _snes(pl, ts.ptr), Ref{Cint}(0)
    _check_code(
        ccall(
            _symbol(pl, Val(:SNESGetConvergedReason)), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{Cint}), snes, reason,
        ),
    )
    reason[] == Cint(LibPETSc.SNES_CONVERGED_SNORM_RELATIVE) || return false
    x, dx = Ref{LibPETSc.CVec}(C_NULL), Ref{LibPETSc.CVec}(C_NULL)
    for (getter, vec) in ((:SNESGetSolution, x), (:SNESGetSolutionUpdate, dx))
        _check_code(
            ccall(
                _symbol(pl, getter), LibPETSc.PetscErrorCode,
                (LibPETSc.CSNES, Ptr{LibPETSc.CVec}), snes, vec,
            ),
        )
    end
    x0, v0 = Ref{LibPETSc.CVec}(C_NULL), Ref{LibPETSc.CVec}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :TS2GetSolution), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{LibPETSc.CVec}, Ptr{LibPETSc.CVec}), ts.ptr, x0, v0,
        ),
    )
    alpha_m, alpha_f, gamma, beta = Ref{R}(0), Ref{R}(0), Ref{R}(0), Ref{R}(0)
    _check_code(
        ccall(
            _symbol(pl, :TSAlpha2GetParams), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{R}, Ptr{R}, Ptr{R}, Ptr{R}), ts.ptr, alpha_m, alpha_f, gamma,
            beta,
        ),
    )
    atol, rtol = Ref{R}(0), Ref{R}(0)
    vatol, vrtol = Ref{LibPETSc.CVec}(C_NULL), Ref{LibPETSc.CVec}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :TSGetTolerances), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{R}, Ptr{LibPETSc.CVec}, Ptr{R}, Ptr{LibPETSc.CVec}),
            ts.ptr, atol, vatol, rtol, vrtol,
        ),
    )
    n = Ref{PETSc.inttype(pl)}(0)
    _check_code(
        ccall(
            _symbol(pl, :VecGetLocalSize), LibPETSc.PetscErrorCode,
            (LibPETSc.CVec, Ptr{Cvoid}), x[], n,
        ),
    )
    shift = gamma[] / (beta[] * LibPETSc.TSGetTimeStep(pl, ts))
    S = PETSc.scalartype(pl)
    vecs = (x[], x0[], dx[], v0[], vatol[], vrtol[])
    ptrs = map(v -> _array_read(pl, v, S), vecs)
    lost = false
    try
        px, px0, pdx, pv0, patol, prtol = ptrs
        for i in 1:n[]
            unsafe_load(px, i) == unsafe_load(px0, i) || continue
            ai = patol == C_NULL ? atol[] : real(unsafe_load(patol, i))
            ri = prtol == C_NULL ? rtol[] : real(unsafe_load(prtol, i))
            tol = ai + ri * abs(unsafe_load(pv0, i))
            # PETSc's error norm skips a component with no tolerance.
            lost |= tol > 0 && shift * abs(unsafe_load(pdx, i)) > tol
        end
    finally
        foreach((v, a) -> _array_restore(pl, v, a), vecs, ptrs)
    end
    return ctx.comm === nothing ? lost : MPI.Allreduce(lost, |, ctx.comm)
end

function _lost_update_message(R, t)
    why = "its Newton update fell below the floating point spacing of the position at " *
        "t = $t, so the step's velocity and acceleration are lost; loosen `abstol` and " *
        "`reltol`"
    R === Float32 || return why
    return why * ", or give the problem a Float64 span to solve it in double precision"
end

# TSAdaptCheckStage calls this before reading the SNES reason and skips its shrink once a
# reason is set.
function _check_stage!(
        ts_ptr::Ptr, t, y::LibPETSc.CVec, accept::Ptr{Cvoid},
    )::LibPETSc.PetscErrorCode
    ctx, ts = _hooked(ts_ptr)
    return _check_stage_body!(ctx, ts, t, y, accept)
end

function _check_stage_body!(ctx, ts, t::R, y, accept) where {R}
    ctx.comm === nothing && ctx.err !== nothing && return LibPETSc.PetscErrorCode(0)
    ts_ptr = ts.ptr
    try
        pl = ctx.petsclib
        ctx.retry_fp && _last_stage(ctx, pl, ts_ptr, y) && _rehold_work_vec!(ctx, ts_ptr)
        _out_of_attempts!(ctx, pl, ts, accept) && return LibPETSc.PetscErrorCode(0)
        h, s = LibPETSc.TSGetTimeStep(pl, ts), LibPETSc.TSGetTime(pl, ts)
        snes = _snes_failed(pl, ts_ptr)
        # TSAlpha and TSAlpha2 solve for X1 but check Xa, and solve before every check.
        snes === nothing || ctx.alg_name == "alpha" || ctx.alg_name == "alpha2" ||
            _stale_failure!(pl, snes, y) && (snes = nothing)
        if snes === nothing
            lost = ctx.alg_name == "alpha2" && _lost_update(ctx, pl, ts, R)
            lost || s + h == s || return LibPETSc.PetscErrorCode(0)
            # PetscBool is 4 bytes before PETSc 3.24 and 1 after, and PETSc set it true.
            unsafe_store!(Ptr{UInt8}(accept), 0x00)
            ctx.unstable_hit = true
            ctx.stuck = lost ? :instability => _lost_update_message(R, _user_t(ctx.tdir, s)) :
                :dt_epsilon => "its step fell below the floating point spacing at t = " *
                "$(_user_t(ctx.tdir, s))"
            LibPETSc.TSSetConvergedReason(pl, ts, LibPETSc.TS_DIVERGED_STEP_REJECTED)
            return LibPETSc.PetscErrorCode(0)
        end
        if _threw!(ctx)
            LibPETSc.TSSetConvergedReason(pl, ts, LibPETSc.TS_DIVERGED_NONLINEAR_SOLVE)
            return LibPETSc.PetscErrorCode(0)
        end
        startswith(ctx.alg_name, "rosw") && _unfreeze_jacobian!(pl, snes)
        if _attempts(ctx, pl, ts) + 1 >= ctx.maxiters
            LibPETSc.TSSetConvergedReason(pl, ts, LibPETSc.TS_DIVERGED_STEP_REJECTED)
            return LibPETSc.PetscErrorCode(0)
        end
        scale = _adapt_real(pl, ts_ptr, :TSAdaptGetScaleSolveFailed, R)
        next = h * scale
        floor = ctx.forced ? _adapt_real(pl, ts_ptr, :TSAdaptGetStepLimits, R) : zero(R)
        if next < floor
            if h > floor * (1 + sqrt(eps(R)))
                LibPETSc.TSSetTimeStep(pl, ts, floor / scale)
                return LibPETSc.PetscErrorCode(0)
            end
            ctx.unstable_hit = true
        elseif ctx.dtmin > 0 && next < ctx.dtmin
            ctx.dt_too_small = true
        elseif next < 100 * eps(max(abs(s), ctx.tbound))
            ctx.unstable_hit = true
        elseif next < h
            return LibPETSc.PetscErrorCode(0)
        end
        ctx.stuck = :instability => "its nonlinear solve failed at every step size tried"
        LibPETSc.TSSetConvergedReason(
            pl, ts, next < h ? LibPETSc.TS_DIVERGED_STEP_REJECTED :
                LibPETSc.TS_DIVERGED_NONLINEAR_SOLVE,
        )
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _out_of_attempts!(ctx, pl, ts, accept)
    left = ctx.maxiters - _attempts(ctx, pl, ts)
    if left == 1
        last = LibPETSc.TSGetStepNumber(pl, ts) + 1
        last < LibPETSc.TSGetMaxSteps(pl, ts) &&
            LibPETSc.TSSetMaxSteps(pl, ts, LibPETSc.PetscInt(last))
    end
    left > 0 && return false
    unsafe_store!(Ptr{UInt8}(accept), 0x00)
    # PETSc counts this attempt, stopped before it ran, as a rejected step.
    ctx.nreject -= 1
    LibPETSc.TSSetConvergedReason(pl, ts, LibPETSc.TS_DIVERGED_STEP_REJECTED)
    return true
end

function _check_attempts!(
        ts_ptr::Ptr, t, y::LibPETSc.CVec, accept::Ptr{Cvoid},
    )::LibPETSc.PetscErrorCode
    ctx, ts = _hooked(ts_ptr)
    # Every stage asks, so the common case skips the `try`; a failed count falls through.
    code, taken = _taken(ctx.petsclib, ts.ptr)
    code == 0 && ctx.maxiters - (taken + ctx.nreject + ctx.nfail) > 1 &&
        return LibPETSc.PetscErrorCode(0)
    try
        _out_of_attempts!(ctx, ctx.petsclib, ts, accept)
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

# TSRollBack_RK's subtraction can cancel the state, so the trial after a rejection starts
# from the first stage vector, which still holds the step's start.
function _restart_trial!(ts_ptr::Ptr{C}, t)::LibPETSc.PetscErrorCode where {C <: TSContext}
    _at_step_start(_lib_type(C), ts_ptr, t) || return LibPETSc.PetscErrorCode(0)
    return _restart_trial_body!(_hooked(ts_ptr)...)
end

# The untyped entry point, for code another package precompiles.
_restart_trial!(ts_ptr::LibPETSc.CTS, t)::LibPETSc.PetscErrorCode =
    _restart_trial_body!(_hooked(ts_ptr)...)

function _restart_trial_body!(ctx, ts)::LibPETSc.PetscErrorCode
    code, rejected = _rejected(ctx.petsclib, ts.ptr)
    code == 0 && 0 <= ctx.trial < rejected || return LibPETSc.PetscErrorCode(0)
    ctx.trial = rejected
    try
        pl = ctx.petsclib
        ns, stages = Ref{PETSc.inttype(pl)}(0), Ref{Ptr{LibPETSc.CVec}}(C_NULL)
        x = Ref{LibPETSc.CVec}(C_NULL)
        _check_code(
            ccall(
                _symbol(pl, Val(:TSGetStages)), _Err,
                (LibPETSc.CTS, Ptr{Cvoid}, Ptr{Ptr{LibPETSc.CVec}}), ts, ns, stages,
            ),
        )
        _check_code(
            ccall(
                _symbol(pl, :TSGetSolution), _Err, (LibPETSc.CTS, Ptr{LibPETSc.CVec}), ts, x,
            ),
        )
        _check_code(
            ccall(
                _symbol(pl, :VecCopy), _Err, (LibPETSc.CVec, LibPETSc.CVec),
                unsafe_load(stages[]), x[],
            ),
        )
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _mark_trial!(ctx, ts_ptr)
    ctx.trial < 0 && return nothing
    code, rejected = _rejected(ctx.petsclib, ts_ptr)
    code == 0 && (ctx.trial = rejected)
    return nothing
end

# Runs at every stage, so only an adaptive TSRK has it.
function _set_trial_restart!(pl, ts, ctx, on::Bool)
    POST_STEP_CTX[ts.ptr] = (ctx, ts)
    ctx.trial = on ? 0 : -1
    _check_code(
        ccall(
            _symbol(pl, :TSSetPreStage), LibPETSc.PetscErrorCode, (LibPETSc.CTS, Ptr{Cvoid}),
            ts, on ? _callbacks(ctx).restart_trial : C_NULL,
        ),
    )
    return nothing
end

const _MAX_REJECT_OPTIONS = ("ts_max_reject", "ts_max_step_rejections")

function _arm_attempts!(ctx, ts_ptr)
    ctx.attempt_margin < 0 && return nothing
    pl = ctx.petsclib
    code, taken = _taken(pl, ts_ptr)
    _check_code(code)
    ctx.maxiters - (taken + ctx.nreject + ctx.nfail) > ctx.attempt_margin && return nothing
    ctx.attempt_margin = -1
    _set_stage_check!(pl, LibPETSc.TS(ts_ptr, pl), ctx, _callbacks(ctx).attempt_check)
    return nothing
end

function _set_stage_check!(pl, ts, ctx, ptr)
    POST_STEP_CTX[ts.ptr] = (ctx, ts)
    _check_code(
        ccall(
            _symbol(pl, :TSSetFunctionDomainError), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{Cvoid}), ts, ptr,
        ),
    )
    return nothing
end

# TSCreate allows 1 failed solve and 10 rejections, which a fixed step puts back.
function _retry_failed_solves!(pl, ts, ctx, ptr, opts, fails = -1, rejects = -1)
    for (name, setter, n) in (
            ("ts_max_snes_failures", :TSSetMaxSNESFailures, fails),
            ("ts_max_reject", :TSSetMaxStepRejections, rejects),
        )
        any(o -> _names_petsc_option(pl, o, name), opts) && continue
        _check_code(
            ccall(
                _symbol(pl, setter), LibPETSc.PetscErrorCode, (LibPETSc.CTS, LibPETSc.PetscInt),
                ts, LibPETSc.PetscInt(n),
            ),
        )
    end
    _set_stage_check!(pl, ts, ctx, ptr)
    return nothing
end

function _pivot_raises(pl, ts)
    snes, ksp = Ref{LibPETSc.CSNES}(C_NULL), Ref{LibPETSc.CKSP}(C_NULL)
    raises = Ref{LibPETSc.PetscBool}(LibPETSc.PETSC_FALSE)
    snes_raises = Ref{LibPETSc.PetscBool}(LibPETSc.PETSC_FALSE)
    _check_code(
        ccall(
            _symbol(pl, Val(:TSGetSNES)), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{LibPETSc.CSNES}), ts, snes,
        ),
    )
    _check_code(
        ccall(
            _symbol(pl, :SNESGetKSP), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{LibPETSc.CKSP}), snes[], ksp,
        ),
    )
    _check_code(
        ccall(
            _symbol(pl, :KSPGetErrorIfNotConverged), LibPETSc.PetscErrorCode,
            (LibPETSc.CKSP, Ptr{LibPETSc.PetscBool}), ksp[], raises,
        ),
    )
    _check_code(
        ccall(
            _symbol(pl, :SNESGetErrorIfNotConverged), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{LibPETSc.PetscBool}), snes[], snes_raises,
        ),
    )
    return raises[] == LibPETSc.PETSC_TRUE || snes_raises[] == LibPETSc.PETSC_TRUE
end

function _pre_solve!(
        ::LibPETSc.CKSP, ::LibPETSc.CVec, ::LibPETSc.CVec, ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    ctx.nsolve += 1
    return LibPETSc.PetscErrorCode(0)
end

const _KSP_SOLVERS = ("", "newtonls", "newtontr", "ksponly", "ksptransposeonly")

# KSPSolve calls the hook once. Other SNES types may solve elsewhere, and PETSc's
# Eisenstat-Walker tolerances run in this hook, so those go uncounted.
function _count_solves!(pl, ts, ctx, ctxptr)
    snes, ksp = _snes(pl, ts), Ref{LibPETSc.CKSP}(C_NULL)
    if !(_snes_type(pl, ts) in _KSP_SOLVERS) || _petsc_flag(pl, :SNESHasNPC, snes) ||
            _petsc_flag(pl, :SNESKSPGetUseEW, snes)
        ctx.nsolve = -1
        return nothing
    end
    _check_code(
        ccall(
            _symbol(pl, :SNESGetKSP), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{LibPETSc.CKSP}), snes, ksp,
        ),
    )
    _check_code(
        ccall(
            _symbol(pl, :KSPSetPreSolve), LibPETSc.PetscErrorCode,
            (LibPETSc.CKSP, Ptr{Cvoid}, Ptr{Cvoid}), ksp[], _callbacks(ctx).pre_solve, ctxptr,
        ),
    )
    return nothing
end

function _set_pc_type!(pl, ts, type)
    snes, ksp = Ref{LibPETSc.CSNES}(C_NULL), Ref{LibPETSc.CKSP}(C_NULL)
    pc = Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, Val(:TSGetSNES)), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{LibPETSc.CSNES}), ts, snes,
        ),
    )
    _check_code(
        ccall(
            _symbol(pl, :SNESGetKSP), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{LibPETSc.CKSP}), snes[], ksp,
        ),
    )
    _check_code(
        ccall(
            _symbol(pl, :KSPGetPC), LibPETSc.PetscErrorCode,
            (LibPETSc.CKSP, Ptr{Ptr{Cvoid}}), ksp[], pc,
        ),
    )
    code = ccall(
        _symbol(pl, :PCSetType), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Cstring), pc[], type,
    )
    code == 0 || throw(LibPETSc.PetscError(code))
    return pc[]
end

function _set_ksp_type!(pl, ts, type)
    ksp = Ref{LibPETSc.CKSP}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :SNESGetKSP), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{LibPETSc.CKSP}), _snes(pl, ts), ksp,
        ),
    )
    _check_code(
        ccall(_symbol(pl, :KSPSetType), LibPETSc.PetscErrorCode, (LibPETSc.CKSP, Cstring), ksp[], type),
    )
    return nothing
end

# At these sizes PETSc's dense LU spends longer in its own calls than in the factorization,
# so a serial dense W is factored in Julia behind a shell preconditioner instead.
const _SMALL_LU = 64

mutable struct _SmallLU{S, L}
    petsclib::L
    F::Matrix{S}
    ipiv::Vector{Int}
    work::Vector{S}
    nan_check::Bool
    ctx::Any
end

# LAPACK picks a complex pivot by |re| + |im|.
_pivot_size(x::Real) = abs(x)
_pivot_size(x::Complex) = abs(real(x)) + abs(imag(x))

# Returns the first exactly zero pivot, where PETSc's dense LU raises, or 0.
function _lu!(F, ipiv)
    n = size(F, 1)
    @inbounds for k in 1:n
        p, amax = k, _pivot_size(F[k, k])
        for i in (k + 1):n
            a = _pivot_size(F[i, k])
            a > amax && ((p, amax) = (i, a))
        end
        ipiv[k] = p
        if p != k
            for j in 1:n
                F[k, j], F[p, j] = F[p, j], F[k, j]
            end
        end
        iszero(F[k, k]) && return k
        r = inv(F[k, k])
        for i in (k + 1):n
            F[i, k] *= r
        end
        for j in (k + 1):n
            f = F[k, j]
            for i in (k + 1):n
                F[i, j] = muladd(-F[i, k], f, F[i, j])
            end
        end
    end
    return 0
end

function _lu_solve!(x, F, ipiv)
    n = length(x)
    @inbounds for k in 1:n
        p = ipiv[k]
        p == k || ((x[k], x[p]) = (x[p], x[k]))
    end
    @inbounds for j in 1:n
        xj = x[j]
        for i in (j + 1):n
            x[i] = muladd(-F[i, j], xj, x[i])
        end
    end
    @inbounds for j in n:-1:1
        xj = x[j] / F[j, j]
        x[j] = xj
        for i in 1:(j - 1)
            x[i] = muladd(-F[i, j], xj, x[i])
        end
    end
    return x
end

# PETSc's transposed solve is with A^T, not the conjugate transpose.
function _lu_solve_transpose!(x, F, ipiv)
    n = length(x)
    @inbounds for j in 1:n
        s = x[j]
        for i in 1:(j - 1)
            s = muladd(-F[i, j], x[i], s)
        end
        x[j] = s / F[j, j]
    end
    @inbounds for j in n:-1:1
        s = x[j]
        for i in (j + 1):n
            s = muladd(-F[i, j], x[i], s)
        end
        x[j] = s
    end
    @inbounds for k in n:-1:1
        p = ipiv[k]
        p == k || ((x[k], x[p]) = (x[p], x[k]))
    end
    return x
end

function _lu_setup!(lu::_SmallLU{S}, pc) where {S}
    pl = lu.petsclib
    mat, pmat = Ref{Ptr{Cvoid}}(C_NULL), Ref{Ptr{Cvoid}}(C_NULL)
    code = ccall(
        _symbol(pl, Val(:PCGetOperators)), _Err, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}}),
        pc, mat, pmat,
    )
    code == 0 || return code
    lda, a = Ref{PETSc.inttype(pl)}(0), Ref{Ptr{S}}(C_NULL)
    code = ccall(_symbol(pl, Val(:MatDenseGetLDA)), _Err, (Ptr{Cvoid}, Ptr{Cvoid}), pmat[], lda)
    code == 0 || return code
    code = ccall(
        _symbol(pl, Val(:MatDenseGetArrayRead)), _Err, (Ptr{Cvoid}, Ptr{Ptr{S}}), pmat[], a,
    )
    code == 0 || return code
    F, ld = lu.F, Int(lda[])
    @inbounds for j in axes(F, 2), i in axes(F, 1)
        F[i, j] = unsafe_load(a[], i + (j - 1) * ld)
    end
    code = ccall(
        _symbol(pl, Val(:MatDenseRestoreArrayRead)), _Err, (Ptr{Cvoid}, Ptr{Ptr{S}}),
        pmat[], a,
    )
    code == 0 || return code
    _lu!(F, lu.ipiv) == 0 && return _Err(0)
    return ccall(
        _symbol(pl, Val(:PetscError)), _Err,
        (MPI.API.MPI_Comm, Cint, Cstring, Cstring, _Err, LibPETSc.PetscErrorType, Cstring),
        MPI.COMM_SELF, @__LINE__, "PCSetUp_Shell", @__FILE__, PETSC_ERR_MAT_LU_ZRPVT,
        LibPETSc.PETSC_ERROR_INITIAL, "Zero pivot in LU factorization",
    )
end

function _lu_apply!(lu::_SmallLU{S}, pc, b, x, transposed) where {S}
    pl, w = lu.petsclib, lu.work
    a = Ref{Ptr{S}}(C_NULL)
    code = ccall(_symbol(pl, Val(:VecGetArrayRead)), _Err, (LibPETSc.CVec, Ptr{Ptr{S}}), b, a)
    code == 0 || return code
    GC.@preserve w unsafe_copyto!(pointer(w), a[], length(w))
    code = ccall(_symbol(pl, Val(:VecRestoreArrayRead)), _Err, (LibPETSc.CVec, Ptr{Ptr{S}}), b, a)
    code == 0 || return code
    transposed ? _lu_solve_transpose!(w, lu.F, lu.ipiv) : _lu_solve!(w, lu.F, lu.ipiv)
    code = ccall(_symbol(pl, Val(:VecGetArrayWrite)), _Err, (LibPETSc.CVec, Ptr{Ptr{S}}), x, a)
    code == 0 || return code
    GC.@preserve w unsafe_copyto!(a[], pointer(w), length(w))
    code = ccall(_symbol(pl, Val(:VecRestoreArrayWrite)), _Err, (LibPETSc.CVec, Ptr{Ptr{S}}), x, a)
    code == 0 || return code
    lu.nan_check || return _Err(0)
    # A ksponly SNES takes no residual norm, so a non-finite solve has to fail here for the
    # step to be retried smaller.
    return ccall(
        _symbol(pl, Val(:PCSetFailedReason)), _Err, (Ptr{Cvoid}, LibPETSc.PCFailedReason), pc,
        all(isfinite, w) ? LibPETSc.PC_NOERROR : LibPETSc.PC_FACTOR_OTHER,
    )
end

function _lu_guarded(f::F, lu, args::Vararg{Any, N}) where {F, N}
    try
        return f(lu, args...)
    catch e
        lu.ctx.err = e
        return _Err(CALLBACK_THREW)
    end
end

# A shell preconditioner hands back only the PC, whose context holds the factors.
for pl in PETSc.petsclibs
    L, S, lib = typeof(pl), PETSc.scalartype(pl), pl.petsc_library
    P = Ptr{_SmallLU{S, L}}
    @eval begin
        function _lu_context(pc::$P)
            c = Ref{Ptr{Cvoid}}(C_NULL)
            code = ccall((:PCShellGetContext, $lib), _Err, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}), pc, c)
            return code, code == 0 ? unsafe_pointer_to_objref(c[])::_SmallLU{$S, $L} : nothing
        end

        function _lu_setup_cb(pc::$P)
            code, lu = _lu_context(pc)
            return lu === nothing ? code : _lu_guarded(_lu_setup!, lu, pc)
        end

        function _lu_apply_cb(pc::$P, b::LibPETSc.CVec, x::LibPETSc.CVec)
            code, lu = _lu_context(pc)
            return lu === nothing ? code : _lu_guarded(_lu_apply!, lu, pc, b, x, false)
        end

        function _lu_apply_transpose_cb(pc::$P, b::LibPETSc.CVec, x::LibPETSc.CVec)
            code, lu = _lu_context(pc)
            return lu === nothing ? code : _lu_guarded(_lu_apply!, lu, pc, b, x, true)
        end

        _lu_callbacks(::$L) = (
            @cfunction(_lu_setup_cb, _Err, ($P,)),
            @cfunction(_lu_apply_cb, _Err, ($P, LibPETSc.CVec, LibPETSc.CVec)),
            @cfunction(_lu_apply_transpose_cb, _Err, ($P, LibPETSc.CVec, LibPETSc.CVec)),
        )
    end
end

_small_lu(h, alg, comm, clone, sparse_jac, dm_jac, n) =
    comm === nothing && clone === nothing && _uses_ifunction(alg) && h.jac_mat !== nothing &&
    !sparse_jac && !dm_jac && !(_ts_type(alg) in ("irk", "alpha2")) && n <= _SMALL_LU

function _use_small_lu!(h, n, nan_check)
    pl, ts = h.petsclib, h.ts
    S = PETSc.scalartype(pl)
    lu = _SmallLU(pl, zeros(S, n, n), zeros(Int, n), zeros(S, n), nan_check, h.ctx)
    h.lu = lu
    _set_ksp_type!(pl, ts, "preonly")
    pc = _set_pc_type!(pl, ts, "shell")
    setup, apply, apply_transpose = _lu_callbacks(pl)
    for (name, arg) in (
            (:PCShellSetContext, pointer_from_objref(lu)), (:PCShellSetSetUp, setup),
            (:PCShellSetApply, apply), (:PCShellSetApplyTranspose, apply_transpose),
        )
        _check_code(ccall(_symbol(pl, name), _Err, (Ptr{Cvoid}, Ptr{Cvoid}), pc, arg))
    end
    _check_code(ccall(_symbol(pl, :PCShellSetName), _Err, (Ptr{Cvoid}, Cstring), pc, "dense LU"))
    return nothing
end

# The SNES's matrix is dense when it is the package's own n-by-n block or PETSc's
# differencing matrix, which PETSc makes dense. Rosenbrock-W keeps GMRES, as any ksponly
# solve does below, without setting LU first only to undo it.
_dense_jacobian(h, alg, comm, clone, sparse_jac, dm_jac) =
    comm === nothing && clone === nothing && _uses_ifunction(alg) &&
    !(_ts_type(alg) in ("irk", "alpha2", "rosw")) &&
    (h.jac_mat === nothing ? h.fd_mat === nothing : !sparse_jac && !dm_jac)

# In the natural order a narrow band factors with no fill outside it, faster than GMRES with
# ILU(0) takes to converge; the band of a 2-D grid is already too wide.
const _BANDED_LU_WIDTH = 4

# The bandwidth of a serial solve's sparse Jacobian, when the package picks its linear solver.
function _sparse_bandwidth(h, alg, comm, clone, prob, M)
    comm === nothing && clone === nothing && _uses_ifunction(alg) || return nothing
    _ts_type(alg) in ("irk", "alpha2") && return nothing
    P = prob.f.jac_prototype
    P isa SparseArrays.AbstractSparseMatrix || return nothing
    h.jac_mat !== nothing || h.fd_mat !== nothing || return nothing
    return _bandwidth(SparseMatrixCSC(P), M)
end

function _bandwidth(P::SparseMatrixCSC, M)
    w = 0
    for j in axes(P, 2), k in nzrange(P, j)
        w = max(w, abs(rowvals(P)[k] - j))
    end
    M === nothing || for ij in _mass_nonzeros(M)
        w = max(w, abs(ij[1] - ij[2]))
    end
    return w
end

# A KSP or PC option in the user's list tunes the default solver, which then stays. Viewers,
# monitors and reasons only observe, so they leave the default as it is.
_tunes_linear_solver(opts) = _names_linear_solver(opts) || any(_tunes_ksp_or_pc, opts)

function _tunes_ksp_or_pc(opt)
    startswith(opt, "-") || return false
    name = lowercase(first(split(opt[2:end], "=")))
    startswith(name, "ksp_") || startswith(name, "pc_") || return false
    return !any(w -> occursin(w, name), ("view", "monitor", "converged_reason"))
end

# Whether the user's options make the SNES a single linear solve.
function _linear_snes(opts)
    i = findlast(o -> _names_option(o, "snes_type"), opts)
    i === nothing && return false
    value = occursin("=", opts[i]) ? last(split(opts[i], "="; limit = 2)) :
        i < length(opts) ? opts[i + 1] : ""
    return lowercase(value) in ("ksponly", "ksptransposeonly")
end

_names_linear_solver(opts) = any(
    o -> any(n -> _names_option(o, n), ("ksp_type", "pc_type", "snes_mf", "snes_mf_operator")),
    opts,
)

# PETSc's DMDA colouring refuses a periodic axis whose size its colour count does not divide.
_dm_colours(pl, dm) = _dm_colours(Returns(nothing), pl, dm)

function _dm_colours(read, pl, dm)
    coloring = Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, Val(:PetscPushErrorHandler)), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Cvoid}), _symbol(pl, :PetscReturnErrorHandler), C_NULL,
        ),
    )
    code = ccall(
        _symbol(pl, :DMCreateColoring), LibPETSc.PetscErrorCode,
        (Ptr{Cvoid}, Cint, Ptr{Ptr{Cvoid}}), dm, Cint(LibPETSc.IS_COLORING_GLOBAL), coloring,
    )
    _check_code(ccall(_symbol(pl, Val(:PetscPopErrorHandler)), LibPETSc.PetscErrorCode, ()))
    code == 0 || return false
    try
        read(coloring[])
    finally
        _check_code(
            ccall(
                _symbol(pl, :ISColoringDestroy), LibPETSc.PetscErrorCode, (Ptr{Ptr{Cvoid}},),
                coloring,
            ),
        )
    end
    return true
end

const COLOUR_JACOBIAN_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const DENSE_JACOBIAN_PTR = Ref{Ptr{Cvoid}}(C_NULL)

function _counted_jacobian(routine, snes, x, A, B, ctx_ptr)
    ctx = unsafe_pointer_to_objref(ctx_ptr)::TSContext
    # PETSc reads a non-null context as its MatFDColoring.
    code = ccall(
        _symbol(ctx.petsclib, routine), LibPETSc.PetscErrorCode,
        (LibPETSc.CSNES, LibPETSc.CVec, LibPETSc.CMat, LibPETSc.CMat, Ptr{Cvoid}),
        snes, x, A, B, C_NULL,
    )
    code == 0 && (ctx.njacs += 1)
    return code
end

_colour_jacobian_cb(
    snes::LibPETSc.CSNES, x::LibPETSc.CVec, A::LibPETSc.CMat, B::LibPETSc.CMat,
    ctx_ptr::Ptr{Cvoid},
)::LibPETSc.PetscErrorCode =
    _counted_jacobian(:SNESComputeJacobianDefaultColor, snes, x, A, B, ctx_ptr)

_dense_jacobian_cb(
    snes::LibPETSc.CSNES, x::LibPETSc.CVec, A::LibPETSc.CMat, B::LibPETSc.CMat,
    ctx_ptr::Ptr{Cvoid},
)::LibPETSc.PetscErrorCode = _counted_jacobian(:SNESComputeJacobianDefault, snes, x, A, B, ctx_ptr)

# Without a matrix PETSc makes a dense one for the SNES, which it differences column by column.
function _difference_jacobian!(pl, ts, mat, ctxptr)
    snes = Ref{LibPETSc.CSNES}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, Val(:TSGetSNES)), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{LibPETSc.CSNES}), ts, snes,
        ),
    )
    code = ccall(
        _symbol(pl, :SNESSetJacobian), LibPETSc.PetscErrorCode,
        (LibPETSc.CSNES, LibPETSc.CMat, LibPETSc.CMat, Ptr{Cvoid}, Ptr{Cvoid}),
        snes[], something(mat, C_NULL), something(mat, C_NULL),
        mat === nothing ? DENSE_JACOBIAN_PTR[] : COLOUR_JACOBIAN_PTR[], ctxptr,
    )
    code == 0 || throw(LibPETSc.PetscError(code))
    return nothing
end

_fd_pattern(jac_prototype, M, n) = _jacobian_pattern(SparseMatrixCSC(jac_prototype), n, M)

# PETSc 3.22 has no getter for this, so the options are parsed as PETSc would.
function _option_flag(opts, name)
    value = false
    for (i, opt) in enumerate(opts)
        _names_option(opt, name) || continue
        setting = occursin("=", opt) ? last(split(opt, "="; limit = 2)) :
            i < length(opts) && !startswith(opts[i + 1], "-") ? opts[i + 1] : "true"
        value = lowercase(setting) in ("", "1", "true", "yes", "on")
    end
    return value
end

function _option_value(opts, name)
    i = findlast(o -> _names_option(o, name), opts)
    i === nothing && return nothing
    occursin("=", opts[i]) && return last(split(opts[i], "="; limit = 2))
    return i < length(opts) && !startswith(opts[i + 1], "-") ? opts[i + 1] : nothing
end

# PETSc names are case-insensitive and the last setting wins; parse_options keys by spelling.
function _last_spellings(opts)
    startswith(first(opts), "-") || return opts
    starts = findall(o -> startswith(o, "-"), opts)
    ends = [starts[2:end] .- 1; lastindex(opts)]
    keep = [
        all(j -> _option_name(opts[j]) != _option_name(opts[s]), starts[(k + 1):end])
            for (k, s) in enumerate(starts)
    ]
    return reduce(vcat, [opts[starts[k]:ends[k]] for k in eachindex(starts) if keep[k]])
end

# PETSc 3.22 reorders for a nonzero diagonal even when the factorization orders itself, as
# MUMPS, UMFPACK and KLU do, and crashes on the ordering it never made. They pivot anyway.
function _own_factor(opts, name)
    i = findlast(o -> _names_option(o, name), opts)
    i === nothing && return true
    value = occursin("=", opts[i]) ? last(split(opts[i], "="; limit = 2)) :
        i < length(opts) && !startswith(opts[i + 1], "-") ? opts[i + 1] : ""
    return lowercase(value) in ("", "petsc")
end

# PETSc refuses a negative, infinite or NaN value itself, so `tol` stays for those.
function _option_tol(opts, name, tol)
    i = findlast(o -> _names_option(o, name), opts)
    i === nothing && return tol
    value = occursin("=", opts[i]) ? last(split(opts[i], "="; limit = 2)) :
        i < length(opts) && !startswith(opts[i + 1], "-") ? opts[i + 1] : ""
    x = tryparse(Float64, value)
    return x !== nothing && 0 <= x < Inf ? x : tol
end

const QUIET_FAILED_STEPS = Ref(true)

# Printing nothing also stops PETSc treating the next traceback as part of this one.
function _zero_pivot_handler(
        comm::MPI.API.MPI_Comm, line::Cint, fun::Ptr{Cchar}, file::Ptr{Cchar},
        n::LibPETSc.PetscErrorCode, p::Cint, mess::Ptr{Cchar}, traceback::Ptr{Cvoid},
    )::LibPETSc.PetscErrorCode
    n == CALLBACK_THREW && return n
    QUIET_FAILED_STEPS[] && (n == PETSC_ERR_MAT_LU_ZRPVT || n == PETSC_ERR_FP) && return n
    return ccall(
        traceback, LibPETSc.PetscErrorCode,
        (
            MPI.API.MPI_Comm, Cint, Ptr{Cchar}, Ptr{Cchar}, LibPETSc.PetscErrorCode, Cint,
            Ptr{Cchar}, Ptr{Cvoid},
        ),
        comm, line, fun, file, n, p, mess, C_NULL,
    )
end

const ZERO_PIVOT_HANDLER_PTR = Ref{Ptr{Cvoid}}(C_NULL)

_quiet_errors(f::F, h) where {F} = _quiet_errors(f, h.petsclib, h.pivot_raises)

function _quiet_errors(f::F, pl, raises::Bool) where {F}
    QUIET_FAILED_STEPS[] = !raises
    _check_code(
        ccall(
            _symbol(pl, Val(:PetscPushErrorHandler)), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Cvoid}), ZERO_PIVOT_HANDLER_PTR[],
            _symbol(pl, Val(:PetscTraceBackErrorHandler)),
        ),
    )
    try
        return f()
    finally
        _check_code(ccall(_symbol(pl, Val(:PetscPopErrorHandler)), LibPETSc.PetscErrorCode, ()))
    end
end

function _petsc_interpolate!(ctx, ts, s)
    pl = ctx.petsclib
    ctx.interpolates === false && return nothing
    ctx.interpolates === true && (LibPETSc.TSInterpolate(pl, ts, s, ctx.work); return ctx.work)
    # PETSc prints a traceback before refusing, so ask with printing off. Some types
    # register an interpolant that writes nothing, so prefill NaN to catch that.
    PETScCompat.with_local_array!(w -> fill!(w, NaN), ctx.work; read = false, write = true)
    _check_code(
        ccall(
            _symbol(pl, Val(:PetscPushErrorHandler)), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Cvoid}), _symbol(pl, :PetscReturnErrorHandler), C_NULL,
        ),
    )
    try
        LibPETSc.TSInterpolate(pl, ts, s, ctx.work)
    catch e
        e isa LibPETSc.PetscError && e.code == PETSC_ERR_SUP || rethrow()
        ctx.interpolates = false
        return nothing
    finally
        _check_code(ccall(_symbol(pl, Val(:PetscPopErrorHandler)), LibPETSc.PetscErrorCode, ()))
    end
    written = _anywhere(
        ctx.comm,
        PETScCompat.with_local_array!(w -> any(!isnan, w), ctx.work; read = true, write = false),
    )
    ctx.interpolates = written
    return written ? ctx.work : nothing
end

_mass(ctx::TSContext{R, S}, i, j) where {R, S} =
    ctx.M === nothing ? (i == j ? one(S) : zero(S)) : ctx.M[i, j]

# A DAE jac is already PETSc's whole `shift * dG/du_dot + dG/du`.
# An ODE's J is turned into `shift * M - J` by the callers.
function _call_jac!(ctx, xdot_ptr, shift, t)
    if ctx.dae
        _readvec!(ctx.mudot, ctx.petsclib, _lent(ctx.petsclib, xdot_ptr))
        ctx.jac!(ctx.J, ctx.mudot, ctx.u, ctx.p, shift, t)
    else
        ctx.jac!(ctx.J, ctx.u, ctx.p, t)
    end
    return nothing
end

# Writes `shift * M - J` straight into SeqAIJ's values, rows by ascending column.
function _shifted_rows!(vals, ptr, cols0, src, J::Vector{S}, M, dae, shift, n) where {S}
    @inbounds for i in 1:n, k in (ptr[i] + 1):ptr[i + 1]
        jv = src[k] == 0 ? zero(S) : J[src[k]]
        vals[k] = dae ? jv : shift * _mass_at(S, M, i, Int(cols0[k]) + 1) - jv
    end
    return nothing
end

_mass_at(::Type{S}, ::Nothing, i, j) where {S} = i == j ? one(S) : zero(S)
_mass_at(::Type{S}, M::LinearAlgebra.Diagonal, i, j) where {S} = i == j ? S(M.diag[i]) : zero(S)
_mass_at(::Type{S}, M, i, j) where {S} = S(M[i, j])

# This rank's rows of M, with global columns; a Diagonal or identity block sits on its own.
function _distributed_mass(::Type{S}, mass, n, N, comm) where {S}
    # Collective, so every rank takes part whatever it gives.
    rstart = MPI.Scan(n, +, comm) - n
    mass isa SparseArrays.AbstractSparseMatrix && return SparseMatrixCSC{S, Int}(mass)
    d = mass === nothing ? ones(S, n) : Vector{S}(mass.diag)
    return sparse(1:n, rstart .+ (1:n), d, n, N)
end

# Takes a multiple of I (a ScalarOperator too) or a constant SciMLOperator as its matrix.
function _mass_of(prob)
    M = prob.f.mass_matrix
    if M isa SciMLOperators.AbstractSciMLOperator
        M isa SciMLOperators.FunctionOperator && !SciMLOperators.isconvertible(M) && throw(
            ArgumentError(
                "PETScDiffEq needs the entries of the mass matrix, which this matrix-free " *
                    "`FunctionOperator` does not give; pass the matrix itself",
            ),
        )
        SciMLOperators.isconstant(M) || throw(
            ArgumentError(
                "PETScDiffEq takes a mass matrix that does not change with u, p or t, and " *
                    "`SciMLOperators.isconstant` is false for this `$(nameof(typeof(M)))`; " *
                    "pass its matrix if that does not change",
            ),
        )
        M = M isa SciMLOperators.AbstractSciMLScalarOperator ?
            convert(Number, M) * LinearAlgebra.I : convert(AbstractMatrix, M)
    end
    M isa LinearAlgebra.UniformScaling && M != LinearAlgebra.I &&
        return LinearAlgebra.Diagonal(fill(M.λ, length(prob.u0)))
    return M
end

# A serial solve keeps a copy of a Diagonal or sparse M as that; any other kind is made dense.
_serial_mass(::Type{S}, M::LinearAlgebra.Diagonal) where {S} =
    LinearAlgebra.Diagonal(Vector{S}(M.diag))
_serial_mass(::Type{S}, M::SparseArrays.AbstractSparseMatrix) where {S} =
    SparseArrays.dropzeros(SparseMatrixCSC{S, Int}(M))
_serial_mass(::Type{S}, M) where {S} = Matrix{S}(M)

# `findall` would visit all n^2 entries of a Diagonal.
_mass_nonzeros(M::LinearAlgebra.Diagonal) =
    [CartesianIndex(i, i) for i in eachindex(M.diag) if !iszero(M.diag[i])]
_mass_nonzeros(M) = findall(!iszero, M)

# Relies on SeqAIJ storing rows by ascending column, the order `_row_structure` builds.
function _setrows!(ctx, A)
    vals = LibPETSc.MatSeqAIJGetArray(ctx.petsclib, A)
    try
        copyto!(vals, ctx.row_buf)
    finally
        LibPETSc.MatSeqAIJRestoreArray(ctx.petsclib, A, vals)
    end
    return nothing
end

# 0-based CSR rows, as SeqAIJ stores them. The shift lands on the diagonal and M's
# nonzeros, so those always get a slot (src 0).
function _row_structure(J::SparseMatrixCSC, n, M = nothing, rstart = 0, colmap = nothing)
    rowval = J.rowval
    mass = M === nothing ? CartesianIndex{2}[] : sort!(_mass_nonzeros(M); by = ij -> ij[1])
    # Room for each row's entries of J, its diagonal and its entries of M.
    start = ones(Int, n + 1)
    @inbounds for k in 1:(J.colptr[end] - 1)
        start[rowval[k] + 1] += 1
    end
    @inbounds for ij in mass
        start[ij[1] + 1] += 1
    end
    start[1] = 1
    cumsum!(start, start)
    next = start[1:n]
    cols0 = Vector{_PetscInt}(undef, start[end] - 1)
    src = Vector{Int}(undef, length(cols0))
    @inbounds for j in axes(J, 2), k in nzrange(J, j)
        i = rowval[k]
        cols0[next[i]], src[next[i]] = (colmap === nothing ? j : colmap[j]) - 1, k
        next[i] += 1
    end
    ptr = Vector{_PetscInt}(undef, n + 1)
    ptr[1] = 0
    q, m = 0, 1
    @inbounds for i in 1:n
        lo, hi = start[i], next[i] - 1
        hi = _slot!(cols0, src, lo, hi, rstart + i - 1)
        while m <= length(mass) && mass[m][1] == i
            hi = _slot!(cols0, src, lo, hi, mass[m][2] - 1)
            m += 1
        end
        r = lo:hi
        if !issorted(view(cols0, r))
            perm = sortperm(view(cols0, r))
            cols0[r] = cols0[r][perm]
            src[r] = src[r][perm]
        end
        for k in r
            q += 1
            cols0[q], src[q] = cols0[k], src[k]
        end
        ptr[i + 1] = q
    end
    resize!(cols0, q)
    resize!(src, q)
    return ptr, cols0, src, zeros(eltype(J), q)
end

function _slot!(cols0, src, lo, hi, c)
    @inbounds for k in lo:hi
        cols0[k] == c && return hi
    end
    @inbounds cols0[hi + 1], src[hi + 1] = c, 0
    return hi + 1
end

# (i, j) of df/dv and (i, NV + j) of df/du share a slot, as does the diagonal for shift_a.
function _second_order_rows(J::SparseMatrixCSC, nv, NV = nv, rstart = 0)
    cv, kv, cu, ku = ([Int[] for _ in 1:nv] for _ in 1:4)
    for c in axes(J, 2), k in nzrange(J, c)
        i = J.rowval[k]
        i <= nv || continue
        c <= NV ? (push!(cv[i], c); push!(kv[i], k)) : (push!(cu[i], c - NV); push!(ku[i], k))
    end
    at(cs, ks, j) = (s = searchsortedfirst(cs, j); s <= length(cs) && cs[s] == j ? ks[s] : 0)
    cols = [sort!(unique!(vcat(cv[i], cu[i], rstart + i))) for i in 1:nv]
    ptr = _PetscInt[0; cumsum(length.(cols))]
    cols0 = _PetscInt[j - 1 for i in 1:nv for j in cols[i]]
    src_v = [at(cv[i], kv[i], j) for i in 1:nv for j in cols[i]]
    src_u = [at(cu[i], ku[i], j) for i in 1:nv for j in cols[i]]
    return ptr, cols0, src_v, src_u, zeros(eltype(J), length(cols0))
end

# The entries of row i in flat CSR arrays whose 0-based row offsets are `ptr`.
_row(ptr, i) = (ptr[i] + 1):ptr[i + 1]
_row_ids(ptr) = [i for i in 1:(length(ptr) - 1) for _ in _row(ptr, i)]

# A sparse M holds this rank's rows with global columns, as J does; `c` is 0-based.
_mass_entry(::Type{S}, M::SparseMatrixCSC, i, c, rstart) where {S} = S(M[i, c + 1])
_mass_entry(::Type{S}, M, i, c, rstart) where {S} =
    c == rstart + i - 1 ? (M === nothing ? one(S) : S(M.diag[i])) : zero(S)

function _coo_structure(J::SparseMatrixCSC{S}, rstart, M, colmap = nothing) where {S}
    n = size(J, 1)
    ptr, cols, src, _ = _row_structure(J, n, M isa SparseMatrixCSC ? M : nothing, rstart, colmap)
    ids = _row_ids(ptr)
    rows = _PetscInt[rstart + i - 1 for i in ids]
    mass = S[_mass_entry(S, M, ids[k], cols[k], rstart) for k in eachindex(cols)]
    coo = COOJacobian(src, mass, zeros(S, length(rows)))
    return rows, cols, coo
end

function _mass_matrix!(ctx, petsclib, comm, M, rstart, N)
    ctx.mass_mat = LibPETSc.MatCreate(petsclib, comm)
    _fill_mass!(ctx.mass_mat, petsclib, M, rstart, N)
    return nothing
end

function _fill_mass!(A, petsclib, M, rstart, N)
    I, J, V = findnz(M)
    _coo_matrix!(
        A, petsclib, size(M, 1), N, LibPETSc.PetscInt.(rstart .+ I .- 1),
        LibPETSc.PetscInt.(J .- 1),
    )
    LibPETSc.MatSetValuesCOO(petsclib, A, V, LibPETSc.INSERT_VALUES)
    PETSc.assemble!(A)
    return nothing
end

function _coo_matrix!(A, petsclib, n, N, rows, cols)
    LibPETSc.MatSetSizes(
        petsclib, A, LibPETSc.PetscInt(n), LibPETSc.PetscInt(n), LibPETSc.PetscInt(N),
        LibPETSc.PetscInt(N),
    )
    LibPETSc.MatSetType(petsclib, A, "aij")
    # MatSetPreallocationCOO reorders the indices it is given, and TSIRK's matrix reuses them.
    LibPETSc.MatSetPreallocationCOO(
        petsclib, A, LibPETSc.PetscCount(length(rows)), copy(rows), copy(cols),
    )
    return A
end

function _coo_values!(ctx, xdot_ptr, shift, t)
    coo = ctx.coo
    try
        _call_jac!(ctx, xdot_ptr, shift, t)
        J = ctx.J.nzval
        @inbounds for k in eachindex(coo.vals)
            jv = coo.src[k] == 0 ? zero(eltype(J)) : J[coo.src[k]]
            coo.vals[k] = ctx.dae ? jv : shift * coo.mass[k] - jv
        end
    catch e
        ctx.err === nothing && (ctx.err = e)
        fill!(coo.vals, NaN)
    end
    return coo.vals
end

function _setblock!(ctx, A, n)
    return LibPETSc.MatSetValues(
        ctx.petsclib, A, LibPETSc.PetscInt(n), ctx.idx0,
        LibPETSc.PetscInt(n), ctx.idx0, vec(ctx.W), LibPETSc.INSERT_VALUES,
    )
end

_stored(A::SparseMatrixCSC, i, j) = any(==(i), @view A.rowval[A.colptr[j]:(A.colptr[j + 1] - 1)])

# The broadcast below would spread a number, or a one-entry array, over the whole state.
function _checked_rhs(r, n)
    r isa AbstractArray && length(r) == n && return r
    throw(
        ArgumentError(
            "an out-of-place right-hand side returned $(summary(r)), where an array of " *
                "length $n is expected",
        ),
    )
end

function _checked_jac(A, J)
    A isa AbstractMatrix && size(A) == size(J) && return A
    throw(
        ArgumentError(
            "an out-of-place `jac` returned $(summary(A)), where a " *
                "$(join(size(J), " x ")) matrix is expected",
        ),
    )
end

# Another AbstractODEFunction, such as SciMLSensitivity's forward sensitivity one, is called whole.
_rhs(f::Union{SciMLBase.ODEFunction, SciMLBase.DAEFunction}) = f.f
_rhs(f) = f

_as_inplace(f, iip::Bool) = iip ? f :
    (du, u, p, t) -> (du .= _checked_rhs(f(u, p, t), length(du)); nothing)
_as_inplace_jac(j, iip::Bool) = iip ? j :
    (J, u, p, t) -> (_copy_jac!(J, _checked_jac(j(u, p, t), J)); nothing)

# An array-shaped state is stepped as PETSc's flat vector, which `f` and `jac` get reshaped.
_shaped(f, ::Nothing) = f
_shaped(::Nothing, ::Dims) = nothing
_shaped(::Nothing, ::AbstractArray) = nothing
_shaped(f, shape::Dims) = (du, u, p, t) -> f(reshape(du, shape), reshape(u, shape), p, t)
_shaped(f, like::AbstractArray) = Wrapped(f, _buffer(like), similar(like))
_shaped_jac(j, ::Nothing) = j
_shaped_jac(j, shape::Dims) = (J, u, p, t) -> j(J, reshape(u, shape), p, t)
function _shaped_jac(j, like::AbstractArray)
    u = _buffer(like)
    return (J, x, p, t) -> j(J, _load!(u, x), p, t)
end

# A state of another array type is copied into arrays like `u0`; dual numbers get their own.
# An immutable `u0`, an SVector, has no buffer to fill: the StaticArrays extension rebuilds it.
_buffer(like) = similar(like)
_load!(buf, x) = copyto!(buf, x)
_input(buf, x, same) = copyto!(same ? buf : similar(buf, eltype(x)), x)
_state_type(like, U) = typeof(similar(like, U))
_static(x) = false
_user_state(like, u) = u

struct Wrapped{F, U, D}
    f::F
    u::U
    du::D
end

function (w::Wrapped)(dx, x, p, t)
    same = eltype(x) === eltype(w.u) && eltype(dx) === eltype(w.du)
    du = same ? w.du : similar(w.du, eltype(dx))
    w.f(du, _input(w.u, x, same), p, t)
    copyto!(dx, du)
    return nothing
end

# `f`, the integrator and `sol` see the state as `similar(u0)` makes it, unless an Array.
function _wraps(prob, alg)
    prob.f isa SciMLBase.DynamicalODEFunction && return true
    prob.u0 isa AbstractArray && !(prob.u0 isa Array) || return false
    flat = prob isa SciMLBase.AbstractDAEProblem || _distributed(alg) ||
        _alg_dm(alg) !== nothing
    return !flat && !(similar(prob.u0) isa Array)
end

_as_u0(ctx, u) = ctx.wrapped_u !== nothing ? _load!(ctx.wrapped_u, u) :
    ctx.shape === nothing ? u : reshape(u, ctx.shape)

# A reshaped state, or a wrapped one such as a ComponentArray, is never `==` a flat vector.
_same_entries(a, b) = length(a) == length(b) && all(splat(==), zip(a, b))

function _refuse_shaped(is_dae, comm, dm)
    is_dae || dm !== nothing || comm !== nothing || return nothing
    throw(
        ArgumentError(
            "PETScDiffEq takes an array-shaped `u0` for an ODEProblem or a SplitODEProblem " *
                "on MPI.COMM_SELF, not " * (
                is_dae ? "for a DAEProblem; pass `vec(u0)` and `vec(du0)` and reshape them " *
                    "inside the residual" :
                    dm !== nothing ? "$_WITH_DM; pass `vec(u0)` and index the grid with " *
                    "`PETScDiffEq.reshape_local_array`" :
                    "$_NOT_SELF; pass `vec(u0)`, this rank's rows, and reshape it inside `f`"
            ),
        ),
    )
end

# A tolerance per component is a vector in `vec(u0)`'s order or an array of `u0`'s shape.
function _flat_tol(tol, dims::Dims, name)
    tol isa AbstractArray && !(tol isa AbstractVector) || return tol
    size(tol) == dims || throw(
        ArgumentError(
            "`$name` is an array of size $(size(tol)), but a tolerance for each component " *
                "has to be a vector of the state's length or an array of its size, $dims",
        ),
    )
    return vec(tol)
end

# `save_idxs` as linear indices into the state: a CartesianIndex by its axes, a symbol through
# the problem's system.
_save_index(u0, i) = Int(i)
function _save_index(u0, I::CartesianIndex)
    checkbounds(Bool, u0, I) || throw(
        ArgumentError(
            "`save_idxs` has the index $(Tuple(I)), outside a state of size $(size(u0))",
        ),
    )
    return LinearIndices(u0)[I]
end

_listed(idxs) =
    idxs isa Colon || idxs isa AbstractArray && SII.symbolic_type(idxs) == SII.NotSymbolic()

function _save_idxs(prob, idxs)
    # A Colon saves every component as a flat vector, as `u[:]` does in OrdinaryDiffEq.
    idxs isa Colon && return collect(1:length(prob.u0))
    _listed(idxs) || return _state_indices!(Int[], prob, idxs)
    v = Int[]
    for i in idxs
        _state_indices!(v, prob, i)
    end
    return v
end

_state_indices!(v, prob, i::Union{Integer, CartesianIndex}) = push!(v, _save_index(prob.u0, i))
function _state_indices!(v, prob, sym)
    i = SII.variable_index(prob, sym)
    i === nothing && throw(
        ArgumentError(
            "`save_idxs` names $sym, which is not a state of the problem's system; " *
                "only states can be saved",
        ),
    )
    return append!(v, i)
end

# The integer `save_idxs` method keeps the order the states are saved in.
_saved_subsystem(prob, ctx) =
    last(SciMLBase.get_save_idxs_and_saved_subsystem(prob, ctx.save_idxs))

function _buffer!(box, like)
    buf = box[]
    buf isa typeof(like) && axes(buf) == axes(like) && return buf
    return box[] = similar(like)
end

# The second part runs even when the first throws, since on a communicator either may
# communicate.
function _sum_rhs(f1, f2, iip::Bool)
    if !iip
        return function (u, p, t)
            local a, b
            try
                a = f1(u, p, t)
            finally
                b = f2(u, p, t)
            end
            return a + b
        end
    end
    box = Ref{Any}(nothing)
    return function (du, u, p, t)
        tmp = _buffer!(box, du)
        try
            f1(du, u, p, t)
        finally
            f2(tmp, u, p, t)
        end
        du .+= tmp
        return nothing
    end
end

_jac_part(J, proto) =
    proto isa SparseMatrixCSC ? _structure(eltype(J), proto) : zeros(eltype(J), size(J))

# Each in-place `jac` fills a matrix of its own pattern, as it would on its own.
function _sum_jac(j1, j2, proto1, proto2, iip::Bool)
    iip || return (u, p, t) -> j1(u, p, t) + j2(u, p, t)
    parts = Ref{Any}(nothing)
    return function (J, u, p, t)
        parts[] === nothing && (parts[] = (_jac_part(J, proto1), _jac_part(J, proto2)))
        A, B = parts[]
        j1(A, u, p, t)
        j2(B, u, p, t)
        _copy_jac!(J, A + B)
        return nothing
    end
end

function _pattern_union(P1, P2)
    size(P1) == size(P2) || throw(
        ArgumentError(
            "the `jac_prototype`s of a SplitODEProblem's two parts are " *
                "$(join(size(P1), " x ")) and $(join(size(P2), " x ")), but the Jacobian " *
                "of their sum takes the entries of both, so they have to be one size",
        ),
    )
    rows1, cols1, _ = findnz(SparseMatrixCSC(P1))
    rows2, cols2, _ = findnz(SparseMatrixCSC(P2))
    rows, cols = vcat(rows1, rows2), vcat(cols1, cols2)
    return sparse(rows, cols, ones(length(rows)), size(P1)...)
end

# An AutoSpecialize ODEFunction or DAEFunction, a Vector{Float64} state and a Float64 time span.
_wraps_functions(prob) =
    prob.u0 isa Vector{Float64} && prob.tspan isa Tuple{Float64, Float64} &&
    prob.f isa Union{
    SciMLBase.ODEFunction{IIP, SciMLBase.AutoSpecialize} where {IIP},
    SciMLBase.DAEFunction{IIP, SciMLBase.AutoSpecialize} where {IIP},
}

_wrapped_jac(j, ::P) where {P} = FunctionWrappers.FunctionWrapper{
    Nothing, Tuple{Matrix{Float64}, Vector{Float64}, P, Float64},
}(j)
_wrapped_dae_jac(j, ::P) where {P} = FunctionWrappers.FunctionWrapper{
    Nothing, Tuple{Matrix{Float64}, Vector{Float64}, Vector{Float64}, P, Float64, Float64},
}(j)

# A user's `f` behind one signature, which keeps its type out of the solver's. Only a solve
# that hands its problem to no user code holds one. The assertion stops `fw` from converting
# an argument, which would write to a copy.
struct FixedF{A <: Tuple}
    fw::FunctionWrappers.FunctionWrapper{Nothing, A}
    f::Any
end

(w::FixedF{A})(args...) where {A} = w.fw((args::A)...)
SciMLBase.unwrapped_f(w::FixedF) = SciMLBase.unwrapped_f(w.f)

_fixed_f(prob) = nothing
function _fixed_f(prob::SciMLBase.DAEProblem)
    SciMLBase.isinplace(prob) || return nothing
    V, f = Vector{Float64}, prob.f.f
    return FixedF{Tuple{V, V, V, typeof(prob.p), Float64}}(f, f)
end

# The solver calls an out-of-place `f` in place, as any other.
function _fixed_f(prob::SciMLBase.ODEProblem)
    SciMLBase.isinplace(prob) && return nothing
    V, f = Vector{Float64}, prob.f.f
    return FixedF{Tuple{V, V, typeof(prob.p), Float64}}(_as_inplace(f, false), f)
end
_as_inplace(w::FixedF, iip::Bool) = w

# Integrators and initialization hooks are handed the problem, so those solves keep it.
function _with_fixed_f(prob, alg; kwargs...)
    _wraps_functions(prob) && !_distributed(alg) && _alg_dm(alg) === nothing &&
        !(prob.f.f isa SciMLOperators.AbstractSciMLOperator) &&
        !SciMLBase.has_initialization_data(prob.f) &&
        !_solves_by_integrator(prob, alg; kwargs...) || return prob
    w = _fixed_f(prob)
    w === nothing && return prob
    # Without the barrier the solve is inferred again for what `remake` infers to.
    set = Base.inferencebarrier(ConstructionBase.setproperties)
    return set(prob, (; f = SciMLBase.remake(prob.f; f = w)))
end

# PETSc only steps forward, so a reversed span runs in s = -t: dv/ds = -f(v, p, -s)
# and G(t, u, u') becomes G(-s, v, -dv/ds). `dv` is negated in place and restored.
_reverse_rhs(f) = (du, u, p, s) -> (f(du, u, p, _user_t(-one(s), s)); du .*= -1; nothing)
_reverse_jac(j) =
    (J, u, p, s) -> (j(J, u, p, _user_t(-one(s), s)); LinearAlgebra.rmul!(J, -1); nothing)
# The dm and alpha2 Jacobian callbacks apply ctx.tdir themselves.
_reverse_dm_jac(j) = (J, u, p, s) -> (j(J, u, p, _user_t(-one(s), s)); nothing)
_reverse_residual(g) =
    (r, dv, u, p, s) -> (dv .*= -1; g(r, dv, u, p, _user_t(-one(s), s)); dv .*= -1; nothing)
_reverse_dae_jac(j) =
    (J, dv, u, p, gamma, s) -> (dv .*= -1; j(J, dv, u, p, -gamma, _user_t(-one(s), s)); dv .*= -1; nothing)

# A DynamicalODEProblem's state is ArrayPartition(v, u), stepped here as the flat [v; u].
struct Partitioned{F1, F2}
    f1::F1
    f2::F2
    nv::Int
    kicks::Vector{Float64}
    kick::Base.RefValue{Int}
    # The last kick's time, state and force, which the next kick reuses if they still hold.
    last_kick::Base.RefValue{Any}
end

Partitioned(f1, f2, nv) = Partitioned(f1, f2, nv, Float64[], Ref(0), Ref{Any}(nothing))

function (d::Partitioned)(dx, x, p, t)
    n = length(x)
    v, u = view(x, 1:d.nv), view(x, (d.nv + 1):n)
    d.f1(view(dx, 1:d.nv), v, u, p, t)
    d.f2(view(dx, (d.nv + 1):n), v, u, p, t)
    return nothing
end

# On a communicator both parts run even when the first throws, since either may communicate.
function _call!(d::Partitioned, ctx::TSContext, dx, x, p, t)
    ctx.comm === nothing && return d(dx, x, p, t)
    n = length(x)
    v, u = view(x, 1:d.nv), view(x, (d.nv + 1):n)
    _call!(d.f1, ctx, view(dx, 1:d.nv), v, u, p, t)
    _call!(d.f2, ctx, view(dx, (d.nv + 1):n), v, u, p, t)
    return nothing
end

_guard_f(d::Partitioned, comm::MPI.Comm, box) =
    Partitioned(_guard_f(d.f1, comm, box), _guard_f(d.f2, comm, box), d.nv)

# Columns number the whole [v; u], every velocity first; PETSc's state runs rank by rank.
function _flat_columns(nv, n, comm)
    sizes = MPI.Allgather([nv, n - nv], comm)
    nvs, nus = sizes[1:2:end], sizes[2:2:end]
    starts = cumsum(nvs .+ nus) .- nvs .- nus
    return vcat(
        [starts[q] + j for q in eachindex(nvs) for j in 1:nvs[q]],
        [starts[q] + nvs[q] + j for q in eachindex(nus) for j in 1:nus[q]],
    )
end

_as_inplace_part(f, iip::Bool) = iip ? f :
    (d, v, u, p, t) -> (d .= _checked_rhs(f(v, u, p, t), length(d)); nothing)

_partitioned(f, iip, nv) = Partitioned(
    _as_inplace_part(SciMLBase.unwrapped_f(f.f1.f), iip),
    _as_inplace_part(SciMLBase.unwrapped_f(f.f2.f), iip), nv,
)

_reverse_part(f) = (d, v, u, p, s) -> (f(d, v, u, p, _user_t(-one(s), s)); d .*= -1; nothing)
_reverse_rhs(d::Partitioned) =
    Partitioned(_reverse_part(d.f1), _reverse_part(d.f2), d.nv, d.kicks, d.kick, d.last_kick)

const _CBRT2 = cbrt(2.0)
const _FR = 1 / (2 - _CBRT2)
const _SYMPLECTIC_TABLES = Dict(
    "1" => ([1.0], [1.0]),
    "2" => ([0.0, 1.0], [0.5, 0.5]),
    "3" => ([1.0, -2 / 3, 2 / 3], [-1 / 24, 3 / 4, 7 / 24]),
    "4" => (
        [_FR / 2, (1 - _CBRT2) * _FR / 2, (1 - _CBRT2) * _FR / 2, _FR / 2],
        [_FR, -_CBRT2 * _FR, _FR, 0.0],
    ),
)

# PETSc advances the time of a kick by the kick coefficients, not the drifts that moved the
# positions, so each kick's time is rescaled to the positions' own.
function _set_kicks!(d::Partitioned, type)
    c, k = _SYMPLECTIC_TABLES[type]
    empty!(d.kicks)
    for i in eachindex(k)
        iszero(k[i]) || push!(d.kicks, sum(c[1:i]) / sum(k[1:i]))
    end
    d.kick[] = 0
    d.last_kick[] = nothing
    return nothing
end

# Velocity Verlet ends a step with the kick that starts the next, as OrdinaryDiffEq's
# VelocityVerlet reuses, so a kick at the time and state of the last one takes its force.
function _kick!(d::Partitioned, out, v, u, ctx, t)
    last, x = d.last_kick[], ctx.u
    # PETSc sums the step's end time differently from the next step's start, by an ulp.
    if last !== nothing && abs(t - last[1]) <= 4 * eps(max(abs(t), abs(last[1]))) &&
            _everywhere(ctx.comm, last[2] == x)
        copyto!(out, last[3])
        return false
    end
    _call!(d.f1, ctx, out, v, u, ctx.p, t)
    d.last_kick[] = last === nothing || length(last[2]) != length(x) ?
        (t, copy(x), copy(out)) : (t, copyto!(last[2], x), copyto!(last[3], out))
    return true
end

_forget_kick!(d::Partitioned) = (d.last_kick[] = nothing; nothing)
_forget_kick!(d) = nothing

# Anything that sets `pdirty` may have changed `p` or the state behind the solver's back.
_dirty!(ctx) = (ctx.pdirty = true; _forget_kick!(ctx.f!); nothing)

function _kick_time(d::Partitioned, sub_ts, pl, t)
    isempty(d.kicks) && return t
    i = d.kick[] % length(d.kicks) + 1
    d.kick[] = i
    t0 = LibPETSc.TSGetTime(pl, LibPETSc.TS(sub_ts, pl))
    return t0 + (t - t0) * oftype(t, d.kicks[i])
end

_partition(template, x, T = eltype(x)) = copyto!(similar(template, T), x)

function _partitioned_jac(jac, template, iip)
    iip && return (J, x, p, t) -> jac(J, _partition(template, x), p, t)
    return function (J, x, p, t)
        _copy_jac!(J, _checked_jac(jac(_partition(template, x), p, t), J))
        return nothing
    end
end

# `+ zero(s)` turns -0.0 into 0.0, which `isless` would otherwise put before 0.0.
_user_t(tdir, s) = tdir * s + zero(s)

_copy_jac!(J::AbstractMatrix, A) = (copyto!(J, A); nothing)

function _setstored!(J::SparseMatrixCSC, i, j, v)
    r = J.colptr[j]:(J.colptr[j + 1] - 1)
    k = findfirst(==(i), @view J.rowval[r])
    k === nothing && throw(
        ArgumentError(
            "the Jacobian has an entry at ($i, $j) that the jac_prototype does not " *
                "declare; add it to the prototype",
        ),
    )
    J.nzval[first(r) + k - 1] = v
    return nothing
end

# Rows ascend within a column, so `k` walks column j once; the search handles any other order.
function _setstored!(J::SparseMatrixCSC, k, i, j, v)
    stop = J.colptr[j + 1]
    while k < stop && J.rowval[k] < i
        k += 1
    end
    k < stop && J.rowval[k] == i ? (J.nzval[k] = v) : _setstored!(J, i, j, v)
    return k
end

# A hand-built CSC may repeat a row in a column; the walk writes its last value to the first slot.
function _ascending_rows(A::SparseMatrixCSC)
    rows = rowvals(A)
    @inbounds for j in axes(A, 2), k in (A.colptr[j] + 1):(A.colptr[j + 1] - 1)
        rows[k - 1] < rows[k] || return false
    end
    return true
end

function _copy_jac!(J::SparseMatrixCSC, A::SparseMatrixCSC)
    n = SparseArrays.nnz(A)
    if J.colptr == A.colptr && view(J.rowval, 1:n) == view(A.rowval, 1:n) &&
            _ascending_rows(A)
        copyto!(J.nzval, 1, A.nzval, 1, n)
        return nothing
    end
    rows, vals = rowvals(A), A.nzval === J.nzval ? copy(A.nzval) : nonzeros(A)
    fill!(J.nzval, 0.0)
    @inbounds for j in axes(A, 2)
        p = J.colptr[j]
        for k in nzrange(A, j)
            p = _setstored!(J, p, rows[k], j, vals[k])
        end
    end
    return nothing
end

function _copy_jac!(J::SparseMatrixCSC, A::AbstractMatrix)
    fill!(J.nzval, 0.0)
    @inbounds for j in axes(A, 2), i in axes(A, 1)
        iszero(A[i, j]) || _setstored!(J, i, j, A[i, j])
    end
    return nothing
end

# LinearAlgebra's banded matrices. As a `jac_prototype` each is solved as its sparse pattern,
# and a `jac` fills one of the prototype's type, as OrdinaryDiffEq's FBDF hands it.
const _Banded = Union{
    LinearAlgebra.Diagonal, LinearAlgebra.Bidiagonal, LinearAlgebra.Tridiagonal,
    LinearAlgebra.SymTridiagonal,
}

# Without its stored zeros, as the dense method skips zeros, so a sparser prototype still fits.
_copy_jac!(J::SparseMatrixCSC, A::_Banded) =
    _copy_jac!(J, SparseArrays.dropzeros!(SparseMatrixCSC(A)))

struct BandedJac{F, B}
    jac::F
    B::B
end

(j::BandedJac)(J, u, p, t) = (j.jac(j.B, u, p, t); _copy_band!(J, j.B))
(j::BandedJac)(J, du, u, p, gamma, t) = (j.jac(j.B, du, u, p, gamma, t); _copy_band!(J, j.B))

_copy_band!(J, B) = (copyto!(J, B); nothing)
# J has B's pattern, so B holds nothing outside it.
function _copy_band!(J::SparseMatrixCSC, B)
    rows, vals = rowvals(J), nonzeros(J)
    @inbounds for j in axes(J, 2), k in nzrange(J, j)
        vals[k] = B[rows[k], j]
    end
    return nothing
end

_banded_as_sparse(prob, S) = prob
function _banded_as_sparse(
        prob::Union{SciMLBase.AbstractODEProblem, SciMLBase.AbstractDAEProblem}, S,
    )
    f = prob.f
    f isa Union{SciMLBase.ODEFunction, SciMLBase.DAEFunction} && f.jac_prototype isa _Banded ||
        return prob
    P = f.jac_prototype
    jac = f.jac === nothing || !SciMLBase.isinplace(prob) ? f.jac :
        BandedJac(f.jac, fill!(similar(P, S), zero(S)))
    pattern = SparseMatrixCSC(LinearAlgebra.fillstored!(similar(P, Float64), 1))
    return _rebuilt(prob, SciMLBase.remake(f; jac, jac_prototype = pattern), prob.p)
end

# PETSc.jl's array accessor allocates on every call.
function _readvec!(dest, pl, v)
    a = LibPETSc.VecGetArrayRead(pl, v)
    try
        copyto!(dest, a)
    finally
        LibPETSc.VecRestoreArrayRead(pl, v, a)
    end
    return dest
end

function _writevec!(pl, v, src)
    a = LibPETSc.VecGetArrayWrite(pl, v)
    try
        copyto!(a, src)
    finally
        LibPETSc.VecRestoreArrayWrite(pl, v, a)
    end
    return nothing
end

# A Vec lent to a callback, without `PETSc.VecPtr`'s allocation and communicator query.
@static if PETScCompat.V06
    struct _Lent{L, T} <: LibPETSc.AbstractPetscVec{L, T}
        ptr::LibPETSc.CVec
        age::Int
        own::Bool
    end

    _lent(pl::L, ptr::LibPETSc.CVec) where {L} =
        _Lent{L, PETSc.scalartype(pl)}(ptr, pl.age, false)
else
    struct _Lent{L} <: LibPETSc.AbstractPetscVec{L}
        ptr::LibPETSc.CVec
    end

    _lent(::L, ptr::LibPETSc.CVec) where {L} = _Lent{L}(ptr)
end

for pl in PETSc.petsclibs
    L, lib, T, I = typeof(pl), pl.petsc_library, PETSc.scalartype(pl), PETSc.inttype(pl)
    for name in _STEP_SYMBOLS
        @eval _symbol(::$L, ::Val{$(QuoteNode(name))}) = cglobal(($(QuoteNode(name)), $lib))
    end
    @eval begin
        function _taken(::$L, ts)
            n, r = Ref{$I}(0), Ref{$I}(0)
            code = ccall((:TSGetStepNumber, $lib), _Err, (Ptr{Cvoid}, Ptr{$I}), ts, n)
            code == 0 || return code, 0
            code = ccall((:TSGetStepRejections, $lib), _Err, (Ptr{Cvoid}, Ptr{$I}), ts, r)
            return code, Int(n[]) + Int(r[])
        end

        function _rejected(::$L, ts)
            r = Ref{$I}(0)
            code = ccall((:TSGetStepRejections, $lib), _Err, (Ptr{Cvoid}, Ptr{$I}), ts, r)
            return code, Int(r[])
        end

        function _at_step_start(::Type{$L}, ts, t)
            s = Ref{$(real(T))}(0)
            code = ccall((:TSGetTime, $lib), _Err, (Ptr{Cvoid}, Ptr{$(real(T))}), ts, s)
            return code != 0 || s[] == t
        end

        function _local_size(::$L, v)
            n = Ref{$I}(0)
            _check_code(ccall((:VecGetLocalSize, $lib), _Err, (LibPETSc.CVec, Ptr{$I}), v, n))
            return Int(n[])
        end

        function _readvec!(dest::Vector{$T}, pl::$L, v)
            n, a = _local_size(pl, v), Ref{Ptr{$T}}(C_NULL)
            n <= length(dest) || throw(BoundsError(dest, n))
            _check_code(ccall((:VecGetArrayRead, $lib), _Err, (LibPETSc.CVec, Ptr{Ptr{$T}}), v, a))
            GC.@preserve dest unsafe_copyto!(pointer(dest), a[], n)
            _check_code(
                ccall((:VecRestoreArrayRead, $lib), _Err, (LibPETSc.CVec, Ptr{Ptr{$T}}), v, a),
            )
            return dest
        end

        function _writevec!(pl::$L, v, src::Vector{$T})
            n, a = length(src), Ref{Ptr{$T}}(C_NULL)
            n <= _local_size(pl, v) || throw(BoundsError(1:_local_size(pl, v), n))
            _check_code(ccall((:VecGetArrayWrite, $lib), _Err, (LibPETSc.CVec, Ptr{Ptr{$T}}), v, a))
            GC.@preserve src unsafe_copyto!(a[], pointer(src), n)
            _check_code(
                ccall((:VecRestoreArrayWrite, $lib), _Err, (LibPETSc.CVec, Ptr{Ptr{$T}}), v, a),
            )
            return nothing
        end
    end
end

function _relayout!(ctx, from, to, mode)
    for call in (:VecScatterBegin, :VecScatterEnd)
        _check_code(
            ccall(
                _symbol(ctx.petsclib, call), LibPETSc.PetscErrorCode,
                (
                    Ptr{Cvoid}, LibPETSc.CVec, LibPETSc.CVec, LibPETSc.InsertMode,
                    LibPETSc.ScatterMode,
                ),
                ctx.relayout.scatter, from, to, LibPETSc.INSERT_VALUES, mode,
            ),
        )
    end
    return to
end

_own_block(ctx, x) = ctx.relayout === nothing ? x :
    _relayout!(ctx, x, ctx.relayout.vec, LibPETSc.SCATTER_REVERSE)

# `relayout` is untyped, so the plain case is kept off `_own_block`'s result.
function _read_block!(dest, ctx, x)
    if ctx.relayout === nothing
        _readvec!(dest, ctx.petsclib, x)
    else
        _readvec!(dest, ctx.petsclib, _own_block(ctx, x))
    end
    return dest
end

function _write_block!(ctx, x, src)
    ctx.relayout === nothing && return _writevec!(ctx.petsclib, x, src)
    _writevec!(ctx.petsclib, ctx.relayout.vec, src)
    _relayout!(ctx, ctx.relayout.vec, x, LibPETSc.SCATTER_FORWARD)
    return nothing
end

function _rhs!(
        ::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        f_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _rhs_body!(ctx, t, x_ptr, f_ptr)
end

function _rhs_body!(ctx, t, x_ptr, f_ptr)
    pl = ctx.petsclib
    try
        _readvec!(ctx.u, pl, _lent(pl, x_ptr))
        _call_f!(ctx, ctx.du, ctx.u, _in_span(ctx, t))
        _writevec!(pl, _lent(pl, f_ptr), ctx.du)
        ctx.nf += 1
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _split_rhs!(
        ::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        f_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _split_rhs_body!(ctx, t, x_ptr, f_ptr)
end

function _split_rhs_body!(ctx, t, x_ptr, f_ptr)
    pl = ctx.petsclib
    try
        _readvec!(ctx.u, pl, _lent(pl, x_ptr))
        _call!(ctx.f2!, ctx, ctx.du, ctx.u, ctx.p, _in_span(ctx, t))
        _writevec!(pl, _lent(pl, f_ptr), ctx.du)
        ctx.nf2 += 1
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

# PETSc solves for arkimex's first-stage slope, never into a stage vector, at a stale time.
function _stage_time(ctx, ts, t)
    startswith(ctx.alg_name, "arkimex") || ctx.alg_name == "dirk" || return t
    pl = ctx.petsclib
    x = Ref{LibPETSc.CVec}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, Val(:SNESGetSolution)), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, Ptr{LibPETSc.CVec}), _snes(pl, ts), x,
        ),
    )
    x[] == C_NULL && return t
    ns, stages = Ref{PETSc.inttype(pl)}(0), Ref{Ptr{LibPETSc.CVec}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, Val(:TSGetStages)), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{Cvoid}, Ptr{Ptr{LibPETSc.CVec}}), ts, ns, stages,
        ),
    )
    for i in 1:ns[]
        unsafe_load(stages[], i) == x[] && return t
    end
    return LibPETSc.TSGetTime(pl, LibPETSc.TS(ts, pl))
end

function _ifunction!(
        ts::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        xdot_ptr::LibPETSc.CVec,
        f_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _ifunction_body!(ctx, ts, t, x_ptr, xdot_ptr, f_ptr)
end

function _ifunction_body!(ctx, ts, t, x_ptr, xdot_ptr, f_ptr)
    pl = ctx.petsclib
    try
        t = _in_span(ctx, _stage_time(ctx, ts, t))
        _read_block!(ctx.u, ctx, _lent(pl, x_ptr))
        udot = _read_block!(ctx.mudot, ctx, _lent(pl, xdot_ptr))
        if ctx.dae
            _call!(ctx.f!, ctx, ctx.resid, udot, ctx.u, ctx.p, t)
        else
            _call_f!(ctx, ctx.du, ctx.u, t)
            if ctx.M === nothing
                @. ctx.resid = udot - ctx.du
            elseif ctx.mass_mat === nothing
                mul!(ctx.resid, ctx.M, udot)
                @. ctx.resid = ctx.resid - ctx.du
            else
                # This rank's rows of M reach other ranks' entries of udot.
                _mat_mult!(pl, ctx.mass_mat, xdot_ptr, f_ptr)
                _readvec!(ctx.resid, pl, _lent(pl, f_ptr))
                @. ctx.resid = ctx.resid - ctx.du
            end
        end
        _write_block!(ctx, _lent(pl, f_ptr), ctx.resid)
        ctx.nf += 1
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _mprk_part!(ctx, t, x_ptr, f_ptr, idxs)
    pl = ctx.petsclib
    try
        _readvec!(ctx.u, pl, PETScCompat.VecPtr(pl, x_ptr))
        if !_everywhere(ctx.comm, ctx.part_valid && ctx.part_t == t && ctx.part_u == ctx.u)
            _call_f!(ctx, ctx.du, ctx.u, t)
            ctx.nf += 1
            ctx.part_t = t
            copyto!(ctx.part_u, ctx.u)
            ctx.part_valid = true
        end
        sub = PETScCompat.VecPtr(pl, f_ptr)
        vals = LibPETSc.VecGetArrayWrite(pl, sub)
        try
            @inbounds for (k, i) in enumerate(idxs)
                vals[k] = ctx.du[i]
            end
        finally
            LibPETSc.VecRestoreArrayWrite(pl, sub, vals)
        end
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _mprk_slow!(
        ::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        f_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _mprk_part!(ctx, t, x_ptr, f_ptr, ctx.slow_idxs)
end

function _mprk_medium!(
        ::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        f_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _mprk_part!(ctx, t, x_ptr, f_ptr, ctx.medium_idxs)
end

function _mprk_fast!(
        ::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        f_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _mprk_part!(ctx, t, x_ptr, f_ptr, ctx.fast_idxs)
end

# PETSc hands each part only the other part's values, so ctx.u keeps the latest of both.
function _symplectic_part!(ctx, sub_ts, t, x_ptr, f_ptr, momentum::Bool)
    pl = ctx.petsclib
    try
        d, n = ctx.f!, length(ctx.u)
        momentum && (t = _kick_time(d, sub_ts, pl, t))
        v, u = view(ctx.u, 1:d.nv), view(ctx.u, (d.nv + 1):n)
        _readvec!(momentum ? u : v, pl, PETScCompat.VecPtr(pl, x_ptr))
        out = momentum ? view(ctx.du, 1:d.nv) : view(ctx.du, (d.nv + 1):n)
        if momentum
            _kick!(d, out, v, u, ctx, t) && (ctx.nf += 1)
        else
            _call!(d.f2, ctx, out, v, u, ctx.p, t)
            ctx.nf2 += 1
        end
        _writevec!(pl, PETScCompat.VecPtr(pl, f_ptr), out)
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _momentum!(
        sub_ts::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        f_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _symplectic_part!(ctx, sub_ts, t, x_ptr, f_ptr, true)
end

function _position!(
        sub_ts::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        f_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _symplectic_part!(ctx, sub_ts, t, x_ptr, f_ptr, false)
end

function _read_second_order!(ctx, u_ptr, v_ptr)
    pl, nv = ctx.petsclib, ctx.f!.nv
    _readvec!(view(ctx.u, 1:nv), pl, PETScCompat.VecPtr(pl, v_ptr))
    _readvec!(view(ctx.u, (nv + 1):length(ctx.u)), pl, PETScCompat.VecPtr(pl, u_ptr))
    _flip_velocity!(ctx, ctx.u)
    return nv
end

# Reversed, alpha2 steps w(s) = u(-s), so PETSc's velocity, the first half of `h.u`, is -v.
function _flip_velocity!(ctx, x)
    ctx.flat_vec === nothing || ctx.tdir > 0 || LinearAlgebra.rmul!(view(x, 1:ctx.f!.nv), -1)
    return x
end

_read_state!(dest, ctx, x) = _flip_velocity!(ctx, _read_block!(dest, ctx, x))

function _write_state!(h, x)
    h.ctx.relayout === nothing || return _write_block!(h.ctx, h.u, x)
    return PETScCompat.with_local_array!(
        ua -> _flip_velocity!(h.ctx, copyto!(ua, x)), h.u; read = false, write = true,
    )
end

function _i2function!(
        ::LibPETSc.CTS,
        t,
        u_ptr::LibPETSc.CVec,
        v_ptr::LibPETSc.CVec,
        a_ptr::LibPETSc.CVec,
        f_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _i2function_body!(ctx, t, u_ptr, v_ptr, a_ptr, f_ptr)
end

function _i2function_body!(ctx, t, u_ptr, v_ptr, a_ptr, f_ptr)
    pl = ctx.petsclib
    try
        nv = _read_second_order!(ctx, u_ptr, v_ptr)
        a = _readvec!(view(ctx.mudot, 1:nv), pl, PETScCompat.VecPtr(pl, a_ptr))
        acc, r = view(ctx.du, 1:nv), view(ctx.resid, 1:nv)
        v, u = view(ctx.u, 1:nv), view(ctx.u, (nv + 1):length(ctx.u))
        _call!(ctx.f!.f1, ctx, acc, v, u, ctx.p, t)
        # Reversed, f1 returns -f, while w'' = f(-w', w, p, -s) keeps its sign.
        tdir = ctx.tdir
        @. r = a - tdir * acc
        _writevec!(pl, PETScCompat.VecPtr(pl, f_ptr), r)
        ctx.nf += 1
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _i2jacobian!(
        ::LibPETSc.CTS,
        t,
        u_ptr::LibPETSc.CVec,
        v_ptr::LibPETSc.CVec,
        a_ptr::LibPETSc.CVec,
        shift_v,
        shift_a,
        A_ptr::LibPETSc.CMat,
        B_ptr::LibPETSc.CMat,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _i2jacobian_body!(ctx, t, u_ptr, v_ptr, shift_v, shift_a, A_ptr, B_ptr)
end

# Rows 1:nv of the flat Jacobian hold df/dv in columns 1:nv and df/du in columns nv+1:end.
function _set_i2block!(ctx, J::Matrix, B, shift_v, shift_a, nv)
    @inbounds for j in 1:nv, i in 1:nv
        ctx.W[j, i] = shift_a * (i == j) - shift_v * J[i, j] - J[i, nv + j]
    end
    return _setblock!(ctx, B, nv)
end

function _set_i2block!(ctx, J::SparseMatrixCSC, B, shift_v, shift_a, nv)
    vals = J.nzval
    z = zero(eltype(vals))
    r0 = ctx.coo === nothing ? 0 : Int(first(LibPETSc.MatGetOwnershipRange(ctx.petsclib, B)))
    cols, sv, su, buf = ctx.row_cols0, ctx.row_src, ctx.row_src2, ctx.row_buf
    @inbounds for i in 1:nv, k in _row(ctx.row_ptr, i)
        jv = sv[k] == 0 ? z : vals[sv[k]]
        ju = su[k] == 0 ? z : vals[su[k]]
        buf[k] = shift_a * (Int(cols[k]) + 1 == r0 + i) - shift_v * jv - ju
    end
    ctx.coo === nothing && return _setrows!(ctx, B)
    copyto!(ctx.coo.vals, buf)
    return LibPETSc.MatSetValuesCOO(ctx.petsclib, B, ctx.coo.vals, LibPETSc.INSERT_VALUES)
end

function _i2jacobian_body!(ctx, t, u_ptr, v_ptr, shift_v, shift_a, A_ptr, B_ptr)
    A = LibPETSc.PetscMat(A_ptr, ctx.petsclib)
    B = LibPETSc.PetscMat(B_ptr, ctx.petsclib)
    try
        nv = _read_second_order!(ctx, u_ptr, v_ptr)
        try
            ctx.jac!(ctx.J, ctx.u, ctx.p, t)
        catch e
            ctx.comm === nothing && rethrow()
            # Assembly is collective, so a rank whose jac threw goes on with NaN.
            ctx.err === nothing && (ctx.err = e)
            fill!(ctx.J.nzval, NaN)
        end
        ctx.njacs += 1
        _set_i2block!(ctx, ctx.J, B, ctx.tdir * shift_v, shift_a, nv)
        PETSc.assemble!(B)
        B.ptr == A.ptr || PETSc.assemble!(A)
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _ijacobian!(
        ts::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        xdot_ptr::LibPETSc.CVec,
        shift,
        A_ptr::LibPETSc.CMat,
        B_ptr::LibPETSc.CMat,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _ijacobian_body!(ctx, ts, t, x_ptr, xdot_ptr, shift, A_ptr, B_ptr)
end

# MatSetValues reads the block row-major, hence W[j, i].
function _dense_block!(W::Matrix{S}, J, M, shift, n, dae) where {S}
    @inbounds for j in 1:n, i in 1:n
        W[j, i] = dae ? J[i, j] : shift * _mass_at(S, M, i, j) - J[i, j]
    end
    return nothing
end

# `W[j, i] = shift * M[i, j] - J[i, j]` without searching M for each of the n^2 entries.
function _sparse_mass_block!(W, J, M::SparseMatrixCSC, shift, n)
    unset = shift * zero(eltype(M))
    @inbounds for j in 1:n, i in 1:n
        W[j, i] = unset - J[i, j]
    end
    rows, vals = rowvals(M), nonzeros(M)
    @inbounds for j in 1:n, k in nzrange(M, j)
        i = rows[k]
        W[j, i] = shift * vals[k] - J[i, j]
    end
    return nothing
end

function _is_seqdense(pl, A)
    flag = Ref{LibPETSc.PetscBool}(LibPETSc.PETSC_FALSE)
    _check_code(
        ccall(
            _symbol(pl, Val(:PetscObjectTypeCompare)), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Cstring, Ptr{LibPETSc.PetscBool}), A.ptr, "seqdense", flag,
        ),
    )
    return flag[] == LibPETSc.PETSC_TRUE
end

# PETSc's dense storage is column-major with leading dimension `lda`, as Julia's is.
function _set_dense_block!(pl, B, J::Matrix{S}, M, dae, shift, n) where {S}
    data, lda = Ref{Ptr{S}}(C_NULL), Ref{PETSc.inttype(pl)}(0)
    _check_code(
        ccall(
            _symbol(pl, Val(:MatDenseGetLDA)), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Ptr{Cvoid}),
            B.ptr, lda,
        ),
    )
    _check_code(
        ccall(
            _symbol(pl, Val(:MatDenseGetArray)), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Ptr{Ptr{S}}),
            B.ptr, data,
        ),
    )
    try
        if !dae && M === nothing
            _shifted_at!(data[], Int(lda[]), J, S(shift), n)
        else
            W = view(unsafe_wrap(Array, data[], (Int(lda[]), n)), 1:n, 1:n)
            dae ? copyto!(W, J) : _shifted!(W, J, M, S(shift))
        end
    finally
        _check_code(
            ccall(
                _symbol(pl, Val(:MatDenseRestoreArray)), LibPETSc.PetscErrorCode,
                (Ptr{Cvoid}, Ptr{Ptr{S}}), B.ptr, data,
            ),
        )
    end
    return nothing
end

# `_shifted!` with no mass, written through the pointer, as `unsafe_wrap` allocates.
function _shifted_at!(p::Ptr{S}, ld, J, shift, n) where {S}
    @inbounds for j in 1:n, i in 1:n
        w = -J[i, j]
        i == j && (w += shift)
        unsafe_store!(p, w, i + (j - 1) * ld)
    end
    return nothing
end

function _shifted!(W, J, M, shift)
    W .= .-J
    _add_mass!(W, M, shift)
    return nothing
end

function _add_mass!(W, ::Nothing, shift)
    @inbounds for i in axes(W, 1)
        W[i, i] += shift
    end
    return nothing
end
function _add_mass!(W, M::LinearAlgebra.Diagonal, shift)
    @inbounds for i in axes(W, 1)
        W[i, i] += shift * M.diag[i]
    end
    return nothing
end
_add_mass!(W, M::Matrix, shift) = (W .+= shift .* M; nothing)
function _add_mass!(W, M::SparseMatrixCSC, shift)
    rows, vals = rowvals(M), nonzeros(M)
    @inbounds for j in axes(M, 2), k in nzrange(M, j)
        W[rows[k], j] += shift * vals[k]
    end
    return nothing
end

function _ijacobian_body!(ctx, ts, t, x_ptr, xdot_ptr, shift, A_ptr, B_ptr)
    x = _lent(ctx.petsclib, x_ptr)
    A = LibPETSc.PetscMat(A_ptr, ctx.petsclib)
    B = LibPETSc.PetscMat(B_ptr, ctx.petsclib)
    try
        t = _in_span(ctx, _stage_time(ctx, ts, t))
        _readvec!(ctx.u, ctx.petsclib, x)
        _call_jac!(ctx, xdot_ptr, shift, t)
        ctx.njacs += 1
        n = length(ctx.u)
        M = ctx.M
        if _is_seqdense(ctx.petsclib, B)
            _set_dense_block!(ctx.petsclib, B, ctx.J, M, ctx.dae, shift, n)
        else
            if M isa SparseMatrixCSC
                _sparse_mass_block!(ctx.W, ctx.J, M, shift, n)
            else
                _dense_block!(ctx.W, ctx.J, M, shift, n, ctx.dae)
            end
            _setblock!(ctx, B, n)
        end
        PETSc.assemble!(B)
        # Under -snes_mf_operator A is matrix-free and assembled only to pick up the state.
        B.ptr == A.ptr || PETSc.assemble!(A)
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _dm_ijacobian!(
        ts::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        xdot_ptr::LibPETSc.CVec,
        shift,
        A_ptr::LibPETSc.CMat,
        B_ptr::LibPETSc.CMat,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _dm_ijacobian_body!(ctx, ts, t, x_ptr, xdot_ptr, shift, A_ptr, B_ptr)
end

# The user fills J = df/du in the DM's matrix, which becomes `shift * M - J` here.
function _dm_ijacobian_body!(ctx, ts, t, x_ptr, xdot_ptr, shift, A_ptr, B_ptr)
    pl = ctx.petsclib
    A = LibPETSc.PetscMat(A_ptr, pl)
    B = LibPETSc.PetscMat(B_ptr, pl)
    # Off the DM's split the DM's own matrix is filled, then copied to PETSc's split.
    moved = ctx.relayout === nothing ? nothing : ctx.relayout.mat
    J = something(moved, B)
    try
        t = _in_span(ctx, _stage_time(ctx, ts, t))
        _read_block!(ctx.u, ctx, _lent(pl, x_ptr))
        _mat_zero!(pl, J)
        err = nothing
        try
            if ctx.dae
                _readvec!(ctx.mudot, pl, PETScCompat.VecPtr(pl, xdot_ptr))
                ctx.jac!(J, ctx.mudot, ctx.u, ctx.p, shift, t)
            else
                ctx.jac!(J, ctx.u, ctx.p, t)
            end
        catch e
            ctx.comm === nothing && rethrow()
            err = e
        end
        # Assembly is collective, so every rank skips it once any rank's jac threw.
        if _anywhere(ctx.comm, err !== nothing)
            ctx.err = something(err, _remote_error())
            return LibPETSc.PetscErrorCode(CALLBACK_THREW)
        end
        ctx.njacs += 1
        PETSc.assemble!(J)
        if !ctx.dae
            S = PETSc.scalartype(pl)
            ctx.tdir > 0 && _mat_op!(pl, :MatScale, J, -one(S))
            ctx.M === nothing ? _mat_op!(pl, :MatShift, J, S(shift)) :
                _mat_add_diagonal!(pl, J, S(shift) .* ctx.M.diag)
        end
        moved === nothing || _check_code(
            ccall(
                _symbol(pl, :MatCreateSubMatrix), LibPETSc.PetscErrorCode,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Cint, Ptr{Ptr{Cvoid}}),
                J.ptr, ctx.relayout.rows, ctx.relayout.rows, Cint(LibPETSc.MAT_REUSE_MATRIX),
                Ref(B.ptr),
            ),
        )
        B.ptr == A.ptr || PETSc.assemble!(A)
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _sparse_ijacobian!(
        ts::LibPETSc.CTS,
        t,
        x_ptr::LibPETSc.CVec,
        xdot_ptr::LibPETSc.CVec,
        shift,
        A_ptr::LibPETSc.CMat,
        B_ptr::LibPETSc.CMat,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _sparse_ijacobian_body!(ctx, ts, t, x_ptr, xdot_ptr, shift, A_ptr, B_ptr)
end

function _sparse_ijacobian_body!(ctx, ts, t, x_ptr, xdot_ptr, shift, A_ptr, B_ptr)
    x = PETScCompat.VecPtr(ctx.petsclib, x_ptr)
    A = LibPETSc.PetscMat(A_ptr, ctx.petsclib)
    B = LibPETSc.PetscMat(B_ptr, ctx.petsclib)
    try
        t = _in_span(ctx, _stage_time(ctx, ts, t))
        _read_block!(ctx.u, ctx, x)
        if ctx.coo === nothing
            _call_jac!(ctx, xdot_ptr, shift, t)
            ctx.njacs += 1
            n = length(ctx.u)
            vals = LibPETSc.MatSeqAIJGetArray(ctx.petsclib, B)
            try
                _shifted_rows!(
                    vals, ctx.row_ptr, ctx.row_cols0, ctx.row_src, ctx.J.nzval, ctx.M, ctx.dae,
                    shift, n,
                )
            finally
                LibPETSc.MatSeqAIJRestoreArray(ctx.petsclib, B, vals)
            end
        else
            vals = _coo_values!(ctx, xdot_ptr, shift, t)
            ctx.njacs += 1
            LibPETSc.MatSetValuesCOO(ctx.petsclib, B, vals, LibPETSc.INSERT_VALUES)
        end
        PETSc.assemble!(B)
        B.ptr == A.ptr || PETSc.assemble!(A)
    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

function _monitor!(
        ts_ptr::LibPETSc.CTS,
        step::LibPETSc.PetscInt,
        t,
        x_ptr::LibPETSc.CVec,
        ctx::TSContext,
    )::LibPETSc.PetscErrorCode
    return _monitor_body!(ctx, ts_ptr, step, t, x_ptr)
end

function _monitor_body!(ctx, ts_ptr, step, t, x_ptr)
    ctx.err === nothing || return LibPETSc.PetscErrorCode(0)
    ctx.flat_vec === nothing &&
        return _monitor_at!(ctx, ts_ptr, step, t, _lent(ctx.petsclib, x_ptr))
    return _monitor_at!(ctx, ts_ptr, step, t, ctx.flat_vec)
end

function _monitor_at!(ctx, ts_ptr, step, t, x)
    try
        _arm_attempts!(ctx, ts_ptr)
        _mark_trial!(ctx, ts_ptr)
        (ctx.retry_fp || ctx.comm !== nothing) && ctx.workvec == C_NULL &&
            _hold_work_vec!(ctx, ts_ptr)
        tol = _near(t, ctx.tbound)
        landed = false
        while ctx.saveat_idx <= length(ctx.saveat) && ctx.saveat[ctx.saveat_idx] <= t + tol
            want = ctx.saveat[ctx.saveat_idx]
            if step == 0 || abs(want - t) <= tol
                _record_end!(ctx, want, _read_state!(ctx.u, ctx, x))
                landed = true
            elseif ctx.hermite
                # -ts_exact_final_time interpolate steps past tf and reports tf later.
                tmax = LibPETSc.TSGetMaxTime(ctx.petsclib, LibPETSc.TS(ts_ptr, ctx.petsclib))
                want >= tmax - tol && t > tmax + tol && break
                u1 = _read_state!(ctx.u, ctx, x)
                _record!(
                    ctx, want, _hermite!(similar(u1), ctx, want, ctx.step_t, ctx.step_u, t, u1),
                )
            elseif _petsc_interpolate!(ctx, LibPETSc.TS(ts_ptr, ctx.petsclib), want) === nothing
                ctx.err = _no_interpolant(ctx, LibPETSc.TS(ts_ptr, ctx.petsclib))
                # A failing monitor makes PETSc print a traceback, so stop a step later.
                LibPETSc.TSSetMaxSteps(ctx.petsclib, LibPETSc.TS(ts_ptr, ctx.petsclib), step + 1)
                return LibPETSc.PetscErrorCode(0)
            else
                _record!(ctx, want, _readvec!(ctx.u, ctx.petsclib, ctx.work))
            end
            ctx.saveat_idx += 1
        end
        # A failed step calls the monitor again at the last reported time.
        if (step == 0 ? ctx.save_start : ctx.save_everystep) && !landed &&
                !_last_recorded(ctx, t)
            _record!(ctx, t, _read_state!(ctx.u, ctx, x))
        end
        if ctx.hermite && ctx.saveat_idx <= length(ctx.saveat)
            ctx.step_t = t
            _read_state!(ctx.step_u, ctx, x)
            ctx.fstart = ctx.pdirty ? nothing : ctx.fend
            ctx.fend = nothing
            ctx.pdirty = false
        end
        # Steps below the spacing of t still change the state, so keep the first one at t.
        if step == 0 || t != ctx.end_s
            ctx.end_s = t
            _read_state!(ctx.end_u, ctx, x)
        end

    catch e
        ctx.err = e
        return LibPETSc.PetscErrorCode(CALLBACK_THREW)
    end
    return LibPETSc.PetscErrorCode(0)
end

# PETSc hands the context back as a `Ref{C}`, so each callback is compiled for its type.
struct Callbacks{C} end

_callbacks(::C) where {C <: TSContext} = Callbacks{C}()

Base.getproperty(::Callbacks{C}, name::Symbol) where {C} = _callback(name, C)

# Hooks that get no context take the TS pointer as a `Ptr{C}`, which carries the type.
const _CALLBACK_SIGNATURES = (
    rhs = (:_rhs!, (:CTS, :R, :CVec, :CVec, :RefC)),
    split_rhs = (:_split_rhs!, (:CTS, :R, :CVec, :CVec, :RefC)),
    mprk_slow = (:_mprk_slow!, (:CTS, :R, :CVec, :CVec, :RefC)),
    mprk_medium = (:_mprk_medium!, (:CTS, :R, :CVec, :CVec, :RefC)),
    mprk_fast = (:_mprk_fast!, (:CTS, :R, :CVec, :CVec, :RefC)),
    momentum = (:_momentum!, (:CTS, :R, :CVec, :CVec, :RefC)),
    position = (:_position!, (:CTS, :R, :CVec, :CVec, :RefC)),
    monitor = (:_monitor!, (:CTS, :PetscInt, :R, :CVec, :RefC)),
    ifunction = (:_ifunction!, (:CTS, :R, :CVec, :CVec, :CVec, :RefC)),
    ijacobian = (:_ijacobian!, (:CTS, :R, :CVec, :CVec, :R, :CMat, :CMat, :RefC)),
    sparse_ijacobian = (:_sparse_ijacobian!, (:CTS, :R, :CVec, :CVec, :R, :CMat, :CMat, :RefC)),
    dm_ijacobian = (:_dm_ijacobian!, (:CTS, :R, :CVec, :CVec, :R, :CMat, :CMat, :RefC)),
    i2function = (:_i2function!, (:CTS, :R, :CVec, :CVec, :CVec, :CVec, :RefC)),
    i2jacobian = (
        :_i2jacobian!, (:CTS, :R, :CVec, :CVec, :CVec, :R, :R, :CMat, :CMat, :RefC),
    ),
    pre_solve = (:_pre_solve!, (:CKSP, :CVec, :CVec, :RefC)),
    post_step = (:_post_step!, (:PtrC,)),
    stage_check = (:_check_stage!, (:PtrC, :R, :CVec, :Ptr)),
    attempt_check = (:_check_attempts!, (:PtrC, :R, :CVec, :Ptr)),
    restart_trial = (:_restart_trial!, (:PtrC, :R)),
)

_callback_type(a, R, C) = a === :R ? R : a === :RefC ? Ref{C} : a === :PtrC ? Ptr{C} :
    a === :Ptr ? Ptr{Cvoid} : a === :PetscInt ? LibPETSc.PetscInt : getfield(LibPETSc, a)

# The untyped entry points, for code another package precompiles.
for (f, args) in values(_CALLBACK_SIGNATURES)
    last(args) === :RefC || continue
    xs = [Symbol(:x, i) for i in 1:(length(args) - 1)]
    @eval $f($(xs...), ctx::Ptr{Cvoid}) = $f($(xs...), unsafe_pointer_to_objref(ctx)::TSContext)
end
for R in (Float32, Float64), (name, (f, args)) in pairs(_CALLBACK_SIGNATURES)
    types = map(a -> a === :RefC ? Ptr{Cvoid} : _callback_type(a, R, Cvoid), args)
    @eval _untyped_callback(::Val{$(QuoteNode(name))}, ::Type{$R}) =
        @cfunction($f, _Err, ($(types...),))
end

const CALLBACKS = Dict{Tuple{Symbol, DataType}, Ptr{Cvoid}}()
const CALLBACKS_LOCK = ReentrantLock()

# A package image's `@cfunction` calls through dynamic dispatch and loses a static parameter
# in its signature, so these are compiled at run time. Another package's precompilation
# cannot evaluate here, so it takes the untyped entry points.
function _callback(name::Symbol, ::Type{C}) where {R, C <: TSContext{R}}
    return lock(CALLBACKS_LOCK) do
        haskey(CALLBACKS, (name, C)) && return CALLBACKS[(name, C)]
        f, args = _CALLBACK_SIGNATURES[name]
        types = map(a -> _callback_type(a, R, C), args)
        ptr = try
            Core.eval(@__MODULE__, :(@cfunction($f, $_Err, ($(types...),))))
        catch
            ccall(:jl_generating_output, Cint, ()) == 1 || rethrow()
            return _untyped_callback(Val(name), R)
        end
        return CALLBACKS[(name, C)] = ptr
    end
end

# `@cfunction` pointers do not survive precompilation.
function __init__()
    COLOUR_JACOBIAN_PTR[] = @cfunction(
        _colour_jacobian_cb, LibPETSc.PetscErrorCode,
        (LibPETSc.CSNES, LibPETSc.CVec, LibPETSc.CMat, LibPETSc.CMat, Ptr{Cvoid})
    )
    DENSE_JACOBIAN_PTR[] = @cfunction(
        _dense_jacobian_cb, LibPETSc.PetscErrorCode,
        (LibPETSc.CSNES, LibPETSc.CVec, LibPETSc.CMat, LibPETSc.CMat, Ptr{Cvoid})
    )
    ZERO_PIVOT_HANDLER_PTR[] = @cfunction(
        _zero_pivot_handler,
        LibPETSc.PetscErrorCode,
        (
            MPI.API.MPI_Comm, Cint, Ptr{Cchar}, Ptr{Cchar}, LibPETSc.PetscErrorCode, Cint,
            Ptr{Cchar}, Ptr{Cvoid},
        )
    )
    _init_adjoint_pointers!()
    _init_initialization_pointers!()
    _BUILDS[] = nothing
    _note_skipped_workload()
    return nothing
end

# PETSc.jl's `TSRHSSplitSetRHSFunction` wrapper takes no context, so ccall it.
function _set_split!(petsclib, ts, name, idxs, fptr, ctxptr, comm = MPI.COMM_SELF, rstart = 0)
    n = LibPETSc.PetscInt(length(idxs))
    is = LibPETSc.ISCreateGeneral(
        petsclib, comm, n,
        LibPETSc.PetscInt[rstart + i - 1 for i in idxs], LibPETSc.PETSC_COPY_VALUES,
    )
    LibPETSc.TSRHSSplitSetIS(petsclib, ts, name, is)
    code = ccall(
        _symbol(petsclib, :TSRHSSplitSetRHSFunction), LibPETSc.PetscErrorCode,
        (LibPETSc.CTS, Cstring, LibPETSc.CVec, Ptr{Cvoid}, Ptr{Cvoid}),
        ts, name, C_NULL, fptr, ctxptr,
    )
    iszero(code) ||
        throw(ErrorException("TSRHSSplitSetRHSFunction(\"$name\") failed with $code"))
    return nothing
end

_check_code(code) = iszero(code) ? nothing : throw(LibPETSc.PetscError(code))

# PETSc.jl fixes `LibPETSc.PetscInt` at Int64 whatever the loaded library uses.
function _check_inttype(petsclib)
    PETSc.inttype(petsclib) === LibPETSc.PetscInt || error(
        "PETScDiffEq needs a PETSc built with $(LibPETSc.PetscInt) indices, but the " *
            "library it loaded uses $(PETSc.inttype(petsclib))",
    )
    return nothing
end

const PETSC_WITHOUT_MPI = Dict{String, Bool}()

# Only a PETSc built without MPI exports MPIUNI_Memcpy, as PETSc_jll's Windows builds before
# 3.25 do. On Windows PETSc.jl fails to create any PETSc object with such a build.
_without_mpi(petsclib) = get!(PETSC_WITHOUT_MPI, petsclib.petsc_library) do
    Libdl.dlsym_e(Libdl.dlopen(petsclib.petsc_library), :MPIUNI_Memcpy) != C_NULL
end

function _check_windows_mpi(petsclib)
    Sys.iswindows() && _without_mpi(petsclib) || return nothing
    throw(
        ArgumentError(
            "PETSc $(_petsc_version(petsclib)) is built without MPI, as Windows PETSc_jll " *
                "is before 3.25, and on Windows PETSc.jl fails to create any PETSc object " *
                "with it; PETSc_jll 3.25, the first Windows build with MPI, needs Julia 1.12 " *
                "or newer",
        ),
    )
end

# TSSetMaxSteps reads -1 as PETSC_DETERMINE and refuses anything lower.
# No limit has to be PETSc's own largest count, which is wider than `Int` on 32-bit.
_maxsteps(maxiters) = maxiters == typemax(Int) ? typemax(LibPETSc.PetscInt) :
    LibPETSc.PetscInt(clamp(maxiters, 0, typemax(LibPETSc.PetscInt)))

# OrdinaryDiffEq stops once `iter > maxiters`, so a fraction counts as its floor and `Inf`
# never stops, as `typemax(Int)` never does here.
function _step_limit(maxiters::Real)
    isnan(maxiters) && throw(ArgumentError("`maxiters` is NaN; pass `Inf` for no limit"))
    maxiters >= typemax(Int) && return typemax(Int)
    maxiters <= typemin(Int) && return typemin(Int)
    return floor(Int, maxiters)
end

# PETSc refuses an infinite max time.
_max_time(s) = min(s, floatmax(s))
# A first step that scales with the span takes an infinite one as one.
_span(t0, tf) = isinf(tf) ? one(tf) : abs(tf - t0)

function _jacobian_pattern(jac_prototype::SparseMatrixCSC, n::Integer, M = nothing)
    rows, cols, _ = findnz(jac_prototype)
    all_rows = vcat(rows, 1:n)
    all_cols = vcat(cols, 1:n)
    if M !== nothing
        for ij in _mass_nonzeros(M)
            push!(all_rows, ij[1])
            push!(all_cols, ij[2])
        end
    end
    return sparse(all_rows, all_cols, ones(length(all_rows)), n, n)
end

_ts_type(::TSRK) = "rk"
_ts_type(::TSRosW) = "rosw"
_ts_type(alg::TSImplicit) = alg.subtype
_ts_type(::TSIRK) = "irk"
_ts_type(alg::TSDAE) = alg.subtype
_ts_type(::TSARKIMEX) = "arkimex"
_ts_type(::TSMPRK) = "mprk"
_ts_type(::TSBasicSymplectic) = "basicsymplectic"
_ts_type(::TSAlpha2) = "alpha2"
_ts_type(alg::TSGeneric) = alg.ts_type

_warn_name(alg::Union{TSRK, TSRosW, TSARKIMEX}) = "$(_ts_type(alg)) $(alg.subtype)"
_warn_name(alg) = _ts_type(alg)

function _running_name(petsclib, ts)
    type = LibPETSc.TSGetType(petsclib, ts)
    type == "rk" && return "rk $(LibPETSc.TSRKGetType(petsclib, ts))"
    type == "rosw" && return "rosw $(LibPETSc.TSRosWGetType(petsclib, ts))"
    type == "arkimex" && return "arkimex $(LibPETSc.TSARKIMEXGetType(petsclib, ts))"
    return type
end

# PETSc's own interpolant for these is linear, and the cubic Hermite is below their order.
function _restep_tableau(pl, ts, running)
    type, sub = first(split(running)), last(split(running))
    type == "rk" && get(_RK_ORDER, sub, 0) >= 5 && !(sub in _RK_CUBIC_INTERP) ||
        return nothing
    R = pl.PetscReal
    n = Ref{LibPETSc.PetscInt}()
    A, b, c = Ref{Ptr{Cvoid}}(), Ref{Ptr{Cvoid}}(), Ref{Ptr{Cvoid}}()
    _check_code(
        ccall(
            _symbol(pl, :TSRKGetTableau), LibPETSc.PetscErrorCode,
            (
                LibPETSc.CTS, Ptr{LibPETSc.PetscInt}, Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}},
                Ptr{Ptr{Cvoid}}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid},
            ),
            ts, n, A, b, c, C_NULL, C_NULL, C_NULL, C_NULL,
        ),
    )
    s = Int(n[])
    # A quintic or a septic, of at least the method's order less one.
    nodes = _RK_ORDER[sub] >= 7 ? R[1 // 3, 2 // 3] : R[1 // 2]
    copied(p, dims) = copy(unsafe_wrap(Array, Ptr{R}(p[]), dims))
    return Restep(permutedims(copied(A, (s, s))), copied(b, s), copied(c, s), nodes)
end

function _irk_stages(pl, ts)
    n = Ref{LibPETSc.PetscInt}()
    _check_code(
        ccall(
            _symbol(pl, :TSIRKGetNumStages), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{LibPETSc.PetscInt}), ts, n,
        ),
    )
    return Int(n[])
end

function _running_order(pl, ts, name)
    type, sub = first(split(name)), last(split(name))
    type == "rk" && return _order(_RK_ORDER, "TSRK", sub)
    type == "rosw" && return _order(_ROSW_ORDER, "TSRosW", sub)
    type == "arkimex" && return _arkimex_order(sub)
    type == "bdf" && return Int(LibPETSc.TSBDFGetOrder(pl, ts))
    type == "beuler" && return 1
    type in ("cn", "alpha2") && return 2
    type == "theta" && return LibPETSc.TSThetaGetTheta(pl, ts) == 0.5 ? 2 : 1
    type == "irk" && return 2 * _irk_stages(pl, ts)
    type == "mprk" && return _order(_MPRK_ORDER, "TSMPRK", LibPETSc.TSMPRKGetType(pl, ts))
    type == "basicsymplectic" && return parse(Int, _symplectic_type(pl, ts))
    throw(
        ArgumentError(
            "the first step is estimated from the method's order, which is not known for " *
                "`$name`; set the step with set_proposed_dt! instead",
        ),
    )
end

function _refuse_method(name, has_mass, has_jac, is_split, is_dae)
    if name == "irk" && has_mass
        throw(
            ArgumentError(
                "PETScDiffEq does not support a mass matrix with TSIRK; PETSc's " *
                    "coupled-stage matrix assumes dF/du_dot = I, and the answer drifts " *
                    "further from the true one as dt shrinks rather than failing",
            ),
        )
    end
    if name == "irk" && is_dae
        throw(
            ArgumentError(
                "PETScDiffEq does not support a DAEProblem with TSIRK, whose " *
                    "stage matrix in PETSc assumes dG/du' = I",
            ),
        )
    end
    if name == "irk" && !has_jac
        throw(
            ArgumentError(
                "TSIRK needs a Jacobian; give the ODEFunction a `jac` or leave `autodiff` " *
                    "at a backend other than `AutoFiniteDiff()`, since PETSc builds its " *
                    "coupled-stage matrix from one and has no finite-difference fallback for it",
            ),
        )
    end
    sub = last(split(name))
    if startswith(name, "rosw ") && sub in _ROSW_NO_STEP
        throw(
            ArgumentError(
                "TSRosW(\"$sub\") cannot be used: without a `jac` PETSc stops " *
                    "and asks for one, and with one it does not restore its Jacobian lag " *
                    "after the explicit last stage, so an adaptive solve fails within its " *
                    "first two steps and a fixed-step solve diverges; use another TSRosW type",
            ),
        )
    end
    if name == "rosw assp3p3s1c" && has_mass
        throw(
            ArgumentError(
                "TSRosW(\"assp3p3s1c\") cannot take a mass matrix; PETSc leaves the mass " *
                    "matrix out of its explicit first stage, so the solve reports success " *
                    "with an error that does not shrink with dt",
            ),
        )
    end
    if name == "rosw assp3p3s1c" && !has_jac
        throw(
            ArgumentError(
                "TSRosW(\"assp3p3s1c\") needs a Jacobian; give the ODEFunction a `jac` " *
                    "or leave `autodiff` at a backend other than `AutoFiniteDiff()`, since " *
                    "PETSc asks for one at the start of every step and has no " *
                    "finite-difference fallback there",
            ),
        )
    end
    if name == "arkimex ars122" && !is_split
        throw(
            ArgumentError(
                "TSARKIMEX(\"ars122\") needs a SplitODEProblem; it has an explicit first " *
                    "stage and is not stiffly accurate, so PETSc cannot evaluate its " *
                    "first-stage slope when the whole problem is implicit",
            ),
        )
    end
    if name == "arkimex bpr3" && is_split
        throw(
            ArgumentError(
                "TSARKIMEX(\"bpr3\") converges at first order on a SplitODEProblem; solve " *
                    "a plain ODEProblem with it, or use another TSARKIMEX type",
            ),
        )
    end
    return nothing
end

# PETSc registers some TS types only when it is built with the package behind them.
function _check_ts_type(pl, t)
    list = unsafe_load(Ptr{Ptr{Cvoid}}(_symbol(pl, :TSList)))
    names, n = Ref{Ptr{Cstring}}(C_NULL), Ref{Cint}(0)
    _check_code(
        ccall(
            _symbol(pl, :PetscFunctionListGet), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Ptr{Cstring}}, Ptr{Cint}), list, names, n,
        ),
        "PetscFunctionListGet",
    )
    types = [unsafe_string(unsafe_load(names[], i)) for i in 1:n[]]
    free = unsafe_load(Ptr{Ptr{Cvoid}}(_symbol(pl, :PetscTrFree)))
    _check_code(
        ccall(
            free, LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Cint, Cstring, Cstring),
            names[], 0, "_check_ts_type", "PETScDiffEq.jl",
        ),
        "PetscFree",
    )
    t in types || throw(
        ArgumentError(
            "PETSc has no TS type \"$t\"; its types are " *
                join(map(n -> "\"$n\"", sort!(types)), ", "),
        ),
    )
    return nothing
end

_set_subtype!(petsclib, ts, alg::TSRK) =
    PETScCompat.TSRKSetType(petsclib, ts, alg.subtype)
_set_subtype!(petsclib, ts, alg::TSRosW) =
    PETScCompat.TSRosWSetType(petsclib, ts, alg.subtype)
function _set_subtype!(petsclib, ts, alg::TSImplicit)
    if alg.subtype == "theta" && alg.theta !== nothing
        LibPETSc.TSThetaSetTheta(petsclib, ts, petsclib.PetscReal(alg.theta))
    end
    if alg.order !== nothing
        LibPETSc.TSBDFSetOrder(petsclib, ts, LibPETSc.PetscInt(alg.order))
    end
    return nothing
end
function _set_subtype!(petsclib, ts, alg::TSIRK)
    LibPETSc.TSIRKSetNumStages(petsclib, ts, LibPETSc.PetscInt(alg.nstages))
    # Set the type after the stage count: PETSc builds the tableau from it.
    PETScCompat.TSIRKSetType(petsclib, ts, "gauss")
    return nothing
end
_set_subtype!(petsclib, ts, alg::TSARKIMEX) =
    PETScCompat.TSARKIMEXSetType(petsclib, ts, alg.subtype)
function _set_subtype!(petsclib, ts, alg::TSDAE)
    if alg.order !== nothing
        LibPETSc.TSBDFSetOrder(petsclib, ts, LibPETSc.PetscInt(alg.order))
    end
    return nothing
end
_set_subtype!(petsclib, ts, ::TSMPRK) = nothing
_set_subtype!(petsclib, ts, ::TSBasicSymplectic) = nothing
function _set_subtype!(petsclib, ts, alg::TSAlpha2)
    alg.radius === nothing ||
        LibPETSc.TSAlpha2SetRadius(petsclib, ts, petsclib.PetscReal(alg.radius))
    return nothing
end
_set_subtype!(petsclib, ts, ::TSGeneric) = nothing

_default_options(::AnyPETScTS) = String[]
# Without -ts_use_splitrhsfunction PETSc never calls the per-part functions.
_default_options(alg::TSMPRK) =
    ["-ts_mprk_type", alg.subtype, "-ts_use_splitrhsfunction", "true"]
_default_options(alg::TSBasicSymplectic) = ["-ts_basicsymplectic_type", alg.subtype]
# A DIRK tableau has no explicit part, so PETSc would drop a split problem's f2.
_default_options(alg::TSARKIMEX) =
    alg.subtype in _ARKIMEX_DIRK ? ["-ts_arkimex_fully_implicit"] : String[]
# PETSc estimates alpha2's error but leaves its adaptor off unless asked.
_default_options(::TSAlpha2) = ["-ts_adapt_type", "basic"]

const UNSUPPORTED_KWARGS = (
    :internalnorm, :calck, :alias_u0,
    :controller, :qmax, :qmin, :gamma, :beta1, :beta2, :failfactor,
    :step_limiter, :stage_limiter,
)
const UNSUPPORTED_SWITCHES = (:progress, :advance_to_tstop, :stop_at_next_tstop)
const UNSUPPORTED_UNLESS_NOTHING = (:maxtime, :rng)

# An alias specifier permits aliasing, so only one asking for `u0` or `du0` goes unmet.
_asks_alias(alias) = alias === true || any((:alias_u0, :alias_du0)) do k
    hasfield(typeof(alias), k) && getfield(alias, k) === true
end

_drops(key, value) = key in UNSUPPORTED_KWARGS ||
    key in UNSUPPORTED_SWITCHES && value === true ||
    key in UNSUPPORTED_UNLESS_NOTHING && value !== nothing ||
    key === :alias && _asks_alias(value)

# `h.u` is untyped; a serial solve holds a PetscVec, which this hands on concretely typed.
@static if PETScCompat.V06
    function _with_u(f::F, h) where {F}
        u = h.u
        return u isa LibPETSc.PetscVec{typeof(h.petsclib), PETSc.scalartype(h.petsclib)} ?
            f(u) : f(u)
    end
else
    _with_u(f::F, h) where {F} =
        (u = h.u; u isa LibPETSc.PetscVec{typeof(h.petsclib)} ? f(u) : f(u))
end

mutable struct TSHandles{CTX, L, R, S}
    ctx::CTX
    petsclib::L
    ts::LibPETSc.TS{L}
    u::Any
    jac_mat::Any
    fd_mat::Any
    ad_calls::Union{Nothing, Base.RefValue{Int}}
    opts::Any
    t0::R
    tf::R
    tdir::R
    u0::Vector{S}
    save_start::Bool
    save_end::Bool
    end_saveat::Union{Nothing, Vector{R}}
    pivot_raises::Bool
    stopped::Int
    matches::Bool
    fixed::Bool
    tolvecs::Vector{Any}
    tolbufs::Vector{Union{Nothing, Vector{S}}}
    destroyed::Bool
    solution::Any
    dms::Vector{Ptr{Cvoid}}
    init_failed::Bool
    f_init::Any
    jac_init::Any
    abstol::Any
    reltol::Any
    again::Any
    fresh::Any
    lu::Any
    quiet::Bool
    alg::Any
    user_options::Vector{String}
    switched::Bool
    checks::Union{Nothing, Bool}
    rows::Union{Nothing, BitVector}
    moved::Bool
end

# Finalizers run after atexit hooks, when freeing aborts, so exit frees live handles.
const LIVE_HANDLES = WeakKeyDict{Any, Int}()
const HANDLES_MADE = Ref(0)
# Freeing on a parallel comm is collective, so those handles are never left to the GC.
const PARALLEL_HANDLES = IdDict{Any, Nothing}()
const EXIT_CLEANUP_ARMED = Set{String}()

# atexit runs newest first, so arming after init puts this ahead of the build's teardown.
function _arm_exit_cleanup!(petsclib)
    lib = petsclib.petsc_library
    lib in EXIT_CLEANUP_ARMED && return nothing
    push!(EXIT_CLEANUP_ARMED, lib)
    atexit(() -> _destroy_live_handles!(lib))
    return nothing
end

# Creation order, so every rank frees its parallel handles in the same order.
function _destroy_live_handles!(lib)
    for (h, _) in sort!(collect(LIVE_HANDLES); by = last)
        h.petsclib.petsc_library == lib && _destroy!(h)
    end
    return nothing
end

const PETSC_LOCK = ReentrantLock()
_locked(f::F) where {F} = lock(f, PETSC_LOCK)

# A finalizer must not block on a lock, so it re-registers and retries later.
function _finalize!(h::TSHandles)
    if islocked(PETSC_LOCK) || !trylock(PETSC_LOCK)
        finalizer(_finalize!, h)
        return nothing
    end
    try
        _destroy!(h)
    finally
        unlock(PETSC_LOCK)
    end
    return nothing
end

function _destroy!(h::TSHandles)
    h.destroyed && return nothing
    h.destroyed = true
    delete!(PARALLEL_HANDLES, h)
    h.ts.ptr == C_NULL || delete!(POST_STEP_CTX, h.ts.ptr)
    (PETScCompat.isfinalized(h.petsclib) || MPI.Finalized()) && return nothing
    h.opts === nothing || PETScCompat.destroy!(h.opts)
    h.jac_mat === nothing || PETScCompat.destroy!(h.jac_mat)
    h.fd_mat === nothing || PETScCompat.destroy!(h.fd_mat)
    h.ctx.mass_mat === nothing || PETScCompat.destroy!(h.ctx.mass_mat)
    for v in h.tolvecs
        v.ptr == C_NULL || PETScCompat.destroy!(v)
    end
    h.ctx.work.ptr == C_NULL || PETScCompat.destroy!(h.ctx.work)
    h.u === nothing || PETScCompat.destroy!(h.u)
    relayout = h.ctx.relayout
    if relayout !== nothing
        PETScCompat.destroy!(relayout.vec)
        relayout.mat === nothing || PETScCompat.destroy!(relayout.mat)
        for (name, obj) in ((:VecScatterDestroy, relayout.scatter), (:ISDestroy, relayout.rows))
            _check_code(
                ccall(
                    _symbol(h.petsclib, name), LibPETSc.PetscErrorCode, (Ptr{Ptr{Cvoid}},),
                    Ref(obj),
                ),
            )
        end
    end
    h.ts.ptr == C_NULL || _return_work_vec!(h.ctx, h.ts)
    _release_work_vec!(h.ctx)
    h.ts.ptr == C_NULL || LibPETSc.TSDestroy(h.petsclib, h.ts)
    for dm in h.dms
        _check_code(
            ccall(
                _symbol(h.petsclib, :DMDestroy), LibPETSc.PetscErrorCode, (Ptr{Ptr{Cvoid}},),
                Ref(dm),
            ),
        )
    end
    return nothing
end

_tolscalar(R, tol, default) =
    R(tol === nothing || tol isa AbstractVector ? default : tol)

function _check_real(x, name; accept = v -> v isa Real)
    x === nothing || all(accept, x) || throw(
        ArgumentError("`$name` must be real, even for a complex state; got $(repr(x))"),
    )
    return nothing
end

_check_real_tol(tol, name) = _check_real(tol, name; accept = isreal)

function _check_tol(tol, n, name)
    _check_real_tol(tol, name)
    # TSSetTolerances reads -1 and -2 as PETSC_DETERMINE and PETSC_CURRENT.
    tol isa Number && isnan(tol) && throw(ArgumentError("`$name` is NaN"))
    tol isa Number && real(tol) < 0 && throw(ArgumentError("`$name` is negative"))
    tol isa Number && isinf(tol) &&
        throw(ArgumentError("`$name` is infinite; give a finite tolerance"))
    tol isa AbstractVector || return nothing
    length(tol) == n ||
        throw(ArgumentError("`$name` has length $(length(tol)), but the state has $n"))
    any(isnan, tol) && throw(ArgumentError("`$name` has a NaN entry"))
    all(t -> real(t) >= 0, tol) || throw(ArgumentError("`$name` has a negative entry"))
    return nothing
end

# PETSc's error norm leaves out a component whose tolerances are both zero, so every step passes.
function _check_tol_pair(abstol, reltol)
    (abstol === nothing || reltol === nothing) && return nothing
    any(iszero, abstol .+ reltol) && throw(
        ArgumentError(
            "`abstol` and `reltol` are both zero" *
                (abstol isa Number && reltol isa Number ? "" : " for a component") *
                ", which turns off error control; give a positive tolerance",
        ),
    )
    return nothing
end

function _set_tolerances!(h::TSHandles{<:Any, <:Any, R}, abstol, reltol) where {R}
    pl, n = h.petsclib, length(h.u0)
    if h.solution !== nothing
        n ÷= 2
        abstol, reltol = _fold_second_order(abstol, n), _fold_second_order(reltol, n)
    end
    novec = LibPETSc.PetscVec{typeof(pl)}()
    avec = _tolvec(h, pl, 1, abstol, n)
    rvec = _tolvec(h, pl, 2, reltol, n)
    LibPETSc.TSSetTolerances(
        pl, h.ts, _tolscalar(R, abstol, 1.0e-6), avec === nothing ? novec : avec,
        _tolscalar(R, reltol, 1.0e-3), rvec === nothing ? novec : rvec,
    )
    return nothing
end

# PETSc keeps a tolerance vector once set and reads its buffer every step, so write there.
function _tolvec(h::TSHandles{<:Any, <:Any, R, S}, petsclib, slot, tol, n) where {R, S}
    buf = h.tolbufs[slot]
    if buf !== nothing
        tol isa AbstractVector ? copyto!(buf, tol) : fill!(buf, tol)
        return nothing
    end
    tol isa AbstractVector || return nothing
    buf = h.tolbufs[slot] = Vector{S}(collect(tol))
    comm = h.ctx.comm
    v = comm === nothing ? PETScCompat.PetscVec(petsclib, buf) :
        LibPETSc.VecCreateMPIWithArray(
            petsclib, comm, LibPETSc.PetscInt(1), LibPETSc.PetscInt(n),
            LibPETSc.PetscInt(LibPETSc.PETSC_DECIDE), buf,
        )
    push!(h.tolvecs, v)
    return v
end

# PETSc's GEMV VecMDot groups vectors by address, so Krylov sums would follow the heap layout.
function _plain_mdot(f, petsclib)
    opts = PETScCompat.PetscOptions(petsclib; vec_mdot_use_gemv = "0")
    push!(opts)
    try
        return f()
    finally
        pop!(opts)
        PETScCompat.destroy!(opts)
    end
end

_state_vec(petsclib, ::Nothing, n) =
    _plain_mdot(() -> PETScCompat.PetscVec(petsclib, n), petsclib)
_state_vec(petsclib, comm::MPI.Comm, n) = _plain_mdot(petsclib) do
    LibPETSc.VecCreateMPI(
        petsclib, comm, LibPETSc.PetscInt(n), LibPETSc.PetscInt(LibPETSc.PETSC_DECIDE),
    )
end
_work_vec(petsclib, ::Nothing, u, n) = PETScCompat.PetscVec(petsclib, n)
_work_vec(petsclib, ::MPI.Comm, u, n) = LibPETSc.VecDuplicate(petsclib, u)

function _global_norm(comm, u, t)
    x = zero(eltype(u))
    for ui in u
        x += abs2(ui)
    end
    sums = MPI.Allreduce([Float64(real(x)), Float64(length(u))], +, comm)
    return real(eltype(u))(sqrt(sums[1] / max(sums[2], 1)))
end

# PETSc's floor clamps only the steps its adaptor chooses, not one handed to it.
_first_step(dt, dtmin, force_dtmin, R) =
    force_dtmin && dtmin !== nothing ? max(abs(R(dt)), abs(R(dtmin))) : abs(R(dt))

function _hand_step!(h::TSHandles{<:Any, <:Any, R}, dt, dtmin, force_dtmin) where {R}
    LibPETSc.TSSetTimeStep(h.petsclib, h.ts, _first_step(dt, dtmin, force_dtmin, R))
    return nothing
end

# PETSc's ceiling, like its floor, bounds only the steps its adaptor picks. A pick MATCHSTEP
# stretched by under 1% onto the max time is kept, as TSSolve keeps it.
function _cap_step!(pl, ts, fixed)
    fixed && return nothing
    _, hi = LibPETSc.TSAdaptGetStepLimits(pl, LibPETSc.TSGetAdapt(pl, ts))
    p = LibPETSc.TSGetTimeStep(pl, ts)
    p > hi || return nothing
    p < hi * oftype(hi, 1.01) &&
        p == LibPETSc.TSGetMaxTime(pl, ts) - LibPETSc.TSGetTime(pl, ts) && return nothing
    LibPETSc.TSSetTimeStep(pl, ts, hi)
    return nothing
end

_internalnorm(::Nothing) = DiffEqBase.ODE_DEFAULT_NORM
_internalnorm(comm::MPI.Comm) = (u, t) -> _global_norm(comm, u, t)

# Takes the user's `f` and time, not the reversed ones the context holds.
function _initial_dt(
        f1, f2, u0, p, t0::R, tdir, order, abstol, reltol, dtmin, dtmax, comm = nothing,
    ) where {R}
    dtmin_floor = max(nextfloat(max(dtmin, eps(t0))), _min_step(t0))
    smalldt = max(dtmin_floor, R(1.0e-6))
    _everywhere(comm, isempty(u0)) && return smalldt
    norm = _internalnorm(comm)
    function rhs(u, t)
        du = similar(u)
        f1(du, u, p, t)
        if f2 !== nothing
            extra = similar(u)
            f2(extra, u, p, t)
            du .+= extra
        end
        return du
    end
    sk = R.(abstol) .+ abs.(u0) .* R.(reltol)
    f0 = rhs(u0, t0)
    _everywhere(comm, all(isfinite, f0)) || return smalldt
    d0 = norm(u0 ./ sk, t0)
    d1 = norm(f0 ./ sk, t0)
    isnan(d1) && return smalldt
    dt0 = min(d0 < 1.0e-5 || d1 < 1.0e-5 ? smalldt : (d0 / d1) / 100, dtmax)
    dt0 < 10 * eps(R) && return smalldt
    f_next = rhs(u0 .+ (tdir * dt0) .* f0, t0 + tdir * dt0)
    _everywhere(comm, f0 == f_next) && return min(max(dtmin_floor, 100 * dt0), dtmax)
    d2 = norm((f_next .- f0) ./ sk, t0) / dt0
    m = max(d1, d2)
    dt1 = R(m <= 1.0e-15 ? max(1.0e-6, dt0 * 1.0e-3) : 10.0^(-(2 + log10(m)) / order))
    dt = max(dtmin_floor, min(100 * dt0, dt1, dtmax))
    return isfinite(dt) && dt > 0 ? dt : smalldt
end

const SupportedProblem = Union{SciMLBase.AbstractODEProblem, SciMLBase.AbstractDAEProblem}

function _mprk_splits(alg::TSMPRK, n, comm)
    named = vcat(alg.slow, alg.medium)
    _checked_everywhere(comm) do
        comm === nothing || _check_mprk(alg.slow, alg.medium, alg.subtype, true)
        all(<=(n), named) || throw(
            ArgumentError("`slow` or `medium` names index $(maximum(named)), but the state has $n"),
        )
    end
    rest = setdiff(1:n, named)
    _everywhere(comm, isempty(rest)) && throw(
        ArgumentError("`slow` and `medium` cover the whole state, leaving nothing fast"),
    )
    comm === nothing && return alg.slow, alg.medium, rest
    _everywhere(comm, isempty(alg.slow)) &&
        throw(ArgumentError("`slow` names no index on any rank"))
    alg.subtype in _MPRK_THREE_WAY && _everywhere(comm, isempty(alg.medium)) &&
        throw(ArgumentError("`$(alg.subtype)` needs a `medium` index on some rank"))
    return alg.slow, alg.medium, rest
end

const _NOT_SELF = "on a communicator other than MPI.COMM_SELF"

_in_threads_loop() = Threads.threadpoolsize() > 1 && current_task() !== Base.roottask

_petsc_split(pl, comm, N) = _plain_mdot(pl) do
    LibPETSc.VecCreateMPI(
        pl, comm, LibPETSc.PetscInt(LibPETSc.PETSC_DECIDE), LibPETSc.PetscInt(N),
    )
end

function _move_state!(h, x)
    pl, ctx = h.petsclib, h.ctx
    n = length(h.u0)
    rstart = first(LibPETSc.VecGetOwnershipRange(pl, h.u))
    is, scatter = Ref{Ptr{Cvoid}}(C_NULL), Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :ISCreateStride), LibPETSc.PetscErrorCode,
            (
                MPI.API.MPI_Comm, LibPETSc.PetscInt, LibPETSc.PetscInt, LibPETSc.PetscInt,
                Ptr{Ptr{Cvoid}},
            ),
            MPI.COMM_SELF, n, rstart, 1, is,
        ),
    )
    code = ccall(
        _symbol(pl, :VecScatterCreate), LibPETSc.PetscErrorCode,
        (LibPETSc.CVec, Ptr{Cvoid}, LibPETSc.CVec, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}),
        h.u, is[], x, is[], scatter,
    )
    _check_code(ccall(_symbol(pl, :ISDestroy), LibPETSc.PetscErrorCode, (Ptr{Ptr{Cvoid}},), is))
    _check_code(code)
    ctx.relayout = (; vec = h.u, scatter = scatter[], mat = nothing, rows = C_NULL)
    h.u = x
    _relayout!(ctx, ctx.relayout.vec, x, LibPETSc.SCATTER_FORWARD)
    LibPETSc.TSSetSolution(pl, h.ts, x)
    return nothing
end

# TSSetUp_IRK splits its stage vector evenly whatever the state's split, so irk runs on that one.
function _irk_on_petsc_split!(h, N, rows, cols, ijacobian, ctxptr)
    pl, comm = h.petsclib, h.ctx.comm
    x = _petsc_split(pl, comm, N)
    lo, hi = LibPETSc.VecGetOwnershipRange(pl, x)
    if _everywhere(comm, hi - lo == length(h.u0))
        PETScCompat.destroy!(x)
        return nothing
    end
    _move_state!(h, x)
    PETScCompat.destroy!(h.jac_mat)
    h.jac_mat = LibPETSc.MatCreate(pl, comm)
    _coo_matrix!(h.jac_mat, pl, hi - lo, N, rows, cols)
    LibPETSc.TSSetIJacobian(pl, h.ts, h.jac_mat, h.jac_mat, ijacobian, ctxptr)
    return nothing
end

# TSStep_IRK also strides its stage vector by the state's block size, which only 1 gets right, so
# with a DM irk runs on a plain vector, and off PETSc's split on a copy of the DM's matrix.
function _irk_on_dm!(h, N, ijacobian, ctxptr)
    pl, ctx = h.petsclib, h.ctx
    comm, n = ctx.comm, length(h.u0)
    x = comm === nothing ? _state_vec(pl, nothing, n) : _petsc_split(pl, comm, N)
    lo, hi = LibPETSc.VecGetOwnershipRange(pl, x)
    if _everywhere(comm, hi - lo == n)
        _check_code(
            ccall(
                _symbol(pl, :VecCopy), LibPETSc.PetscErrorCode,
                (LibPETSc.CVec, LibPETSc.CVec), h.u, x,
            ),
        )
        PETScCompat.destroy!(h.u)
        h.u = x
        LibPETSc.TSSetSolution(pl, h.ts, x)
        return nothing
    end
    _move_state!(h, x)
    rows, sub = Ref{Ptr{Cvoid}}(C_NULL), Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :ISCreateStride), LibPETSc.PetscErrorCode,
            (
                MPI.API.MPI_Comm, LibPETSc.PetscInt, LibPETSc.PetscInt, LibPETSc.PetscInt,
                Ptr{Ptr{Cvoid}},
            ),
            comm, hi - lo, lo, 1, rows,
        ),
    )
    ctx.relayout = (; ctx.relayout..., rows = rows[])
    _check_code(
        ccall(
            _symbol(pl, :MatCreateSubMatrix), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Cint, Ptr{Ptr{Cvoid}}),
            h.jac_mat.ptr, rows[], rows[], Cint(LibPETSc.MAT_INITIAL_MATRIX), sub,
        ),
    )
    ctx.relayout = (; ctx.relayout..., mat = h.jac_mat)
    h.jac_mat = LibPETSc.PetscMat(sub[], pl)
    LibPETSc.TSSetIJacobian(pl, h.ts, h.jac_mat, h.jac_mat, ijacobian, ctxptr)
    return nothing
end

function _check_dynamical(prob, alg, has_mass, comm, dm)
    parts = prob.u0 isa AbstractVector && hasproperty(prob.u0, :x) ? prob.u0.x : ()
    length(parts) == 2 && all(x -> x isa AbstractVector, parts) || throw(
        ArgumentError(
            "PETScDiffEq takes a DynamicalODEProblem or SecondOrderODEProblem whose initial " *
                "velocity and position are both vectors",
        ),
    )
    has_mass && throw(
        ArgumentError(
            "PETScDiffEq does not take a mass matrix on a DynamicalODEProblem or " *
                "SecondOrderODEProblem",
        ),
    )
    dm === nothing || _check_dynamical_dm(prob, alg)
    alg isa TSAlpha2 || return nothing
    prob.problem_type isa SciMLBase.SecondOrderODEProblem || throw(
        ArgumentError(
            "TSAlpha2 needs a SecondOrderODEProblem, where u' is the velocity; a " *
                "DynamicalODEProblem's f2 can be anything",
        ),
    )
    length(parts[1]) == length(parts[2]) || throw(
        ArgumentError(
            "TSAlpha2 needs the initial velocity and position to have the same length, " *
                "got $(length(parts[1])) and $(length(parts[2]))",
        ),
    )
    # _refuse_distributed checks the prototype of this rank's rows.
    comm === nothing || return nothing
    proto, n = prob.f.jac_prototype, sum(length, parts)
    proto isa SparseArrays.AbstractSparseMatrix && size(proto) != (n, n) && throw(
        ArgumentError(
            "TSAlpha2 takes a `jac_prototype` of the first-order system `[v; u]' = " *
                "[f(v, u, p, t); v]`, $n x $n, but this one is $(join(size(proto), " x "))",
        ),
    )
    return nothing
end

# Each block of the first-order form's Jacobian gets the DM's pattern, its rows running as the
# state does, this rank's velocity and then its position.
function _pair_matrix(pl, dm, m, comm)
    rstart, cols, _, _ = _checked_everywhere(() -> _dm_pattern(pl, dm, m), comm)
    starts = comm === nothing ? [rstart] : MPI.Allgather(rstart, comm)
    sizes = comm === nothing ? [m] : MPI.Allgather(m, comm)
    owner(c) = findlast(q -> sizes[q] > 0 && starts[q] <= c, eachindex(starts))
    at(c, half) = (q = owner(c); 2 * starts[q] + half * sizes[q] + c - starts[q])
    rows, pair_cols = LibPETSc.PetscInt[], LibPETSc.PetscInt[]
    for half in 0:1, r in 1:m, c in cols[r], other in 0:1
        push!(rows, 2 * rstart + half * m + r - 1)
        push!(pair_cols, at(c, other))
    end
    mat = LibPETSc.MatCreate(pl, something(comm, MPI.COMM_SELF))
    _coo_matrix!(mat, pl, 2m, 2 * sum(sizes), rows, pair_cols)
    LibPETSc.MatSetValuesCOO(
        pl, mat, zeros(PETSc.scalartype(pl), length(rows)), LibPETSc.INSERT_VALUES,
    )
    PETSc.assemble!(mat)
    return mat
end

# The DM's matrix covers one half of the state, so the Jacobian is PETSc's colouring of it.
function _check_dynamical_dm(prob, alg)
    _uses_ifunction(alg) || return nothing
    prob.f.jac === nothing || throw(
        ArgumentError(
            "PETScDiffEq cannot take a `jac` for a DynamicalODEProblem or " *
                "SecondOrderODEProblem $_WITH_DM, whose matrix holds one half of the state; " *
                "leave it out for PETSc's colouring",
        ),
    )
    _petsc_differences(alg) || throw(
        ArgumentError(
            "PETScDiffEq cannot use `$(_autodiff(alg))` for a DynamicalODEProblem or " *
                "SecondOrderODEProblem $_WITH_DM; leave `autodiff` at its default there, " *
                "`AutoFiniteDiff()`, for PETSc's colouring",
        ),
    )
    return nothing
end

const _DISTRIBUTED_IMPLICIT =
    ("beuler", "cn", "theta", "bdf", "rosw", "arkimex", "irk", "alpha", "dirk")
const _WITH_DM = "with a `dm`"

function _check_diagonal_mass(prob, is_dae, where, or = "")
    n = length(prob.u0)
    mass = is_dae ? nothing : _mass_of(prob)
    (mass === nothing || mass == LinearAlgebra.I) && return nothing
    given = prob.f.mass_matrix
    op = given isa SciMLOperators.AbstractSciMLOperator ? "$(nameof(typeof(given))) of a " : ""
    mass isa LinearAlgebra.Diagonal || throw(
        ArgumentError(
            "PETScDiffEq takes only a `Diagonal` mass matrix$or $where, not a " *
                "$op$(nameof(typeof(mass)))",
        ),
    )
    size(mass) == (n, n) || throw(
        ArgumentError(
            "the mass matrix is $(join(size(mass), " x ")), but this rank's block of " *
                "the state has $n rows",
        ),
    )
    return nothing
end

# Like the `jac_prototype`, a sparse mass matrix holds this rank's rows, with global columns.
function _check_local_mass(prob, is_dae, N)
    n = length(prob.u0)
    mass = is_dae ? nothing : _mass_of(prob)
    (mass === nothing || mass == LinearAlgebra.I) && return nothing
    mass isa SparseArrays.AbstractSparseMatrix ||
        return _check_diagonal_mass(prob, is_dae, _NOT_SELF, " or a sparse one")
    size(mass) == (n, N) || throw(
        ArgumentError(
            "the sparse mass matrix is $(join(size(mass), " x ")), but $_NOT_SELF it " *
                "holds this rank's rows, with global column indices, so it must be $n x $N",
        ),
    )
    return nothing
end

function _refuse_dm_autodiff(prob, alg, is_dae)
    ad, dm = _autodiff(alg), _alg_dm(alg)
    other = _ts_type(alg) == "irk" ? "give the problem a `jac`" :
        "give the problem a `jac`, or leave `autodiff` at its default there, " *
        "`AutoFiniteDiff()`, for the DM's colouring"
    ADTypes.dense_ad(ad) isa AutoForwardDiff || throw(
        ArgumentError(
            "PETScDiffEq cannot use `$ad` $_WITH_DM, where `f` takes the ghosted array " *
                "PETSc fills and only `AutoForwardDiff()` is carried through it; use that, " *
                "or $other",
        ),
    )
    type = _dm_type(_dm_lib(dm), dm)
    type == "da" || throw(
        ArgumentError(
            "PETScDiffEq can use `$ad` $_WITH_DM only on a DMDA so far, not on a DM of " *
                "type `$type`; $other",
        ),
    )
    (is_dae || eltype(prob.u0) <: Complex) && throw(
        ArgumentError(
            "PETScDiffEq cannot use `$ad` $_WITH_DM on " *
                "$(is_dae ? "a DAEProblem" : "a complex state") so far; $other",
        ),
    )
    return nothing
end

function _refuse_dm(prob, alg, is_dae)
    alg isa Union{
        TSRK, TSRosW, TSImplicit, TSIRK, TSDAE, TSARKIMEX, TSGeneric, TSBasicSymplectic,
        TSAlpha2,
    } || throw(
        ArgumentError(
            "PETScDiffEq cannot run $(nameof(typeof(alg))) $_WITH_DM; TSRK, TSRosW, " *
                "TSImplicit, TSIRK, TSDAE, TSARKIMEX, TSGeneric, TSBasicSymplectic and " *
                "TSAlpha2 can",
        ),
    )
    alg isa TSGeneric && !alg.explicit && !(alg.ts_type in _DISTRIBUTED_IMPLICIT) && throw(
        ArgumentError(
            "TSGeneric(\"$(alg.ts_type)\") cannot run $_WITH_DM; only " *
                "$(join(_DISTRIBUTED_IMPLICIT, ", ")) can",
        ),
    )
    has_jac = prob.f.jac !== nothing
    has_jac && !SciMLBase.isinplace(prob) && throw(
        ArgumentError(
            "a `jac` $_WITH_DM has to be in place, filling the DM's matrix it gets as `J`; " *
                "an out-of-place one has nothing to return",
        ),
    )
    prob.f.jac_prototype === nothing || throw(
        ArgumentError("the `dm` gives the Jacobian's pattern, so leave out `jac_prototype`"),
    )
    _uses_ifunction(alg) || return nothing
    has_jac || !_petsc_differences(alg) || _ts_type(alg) != "irk" || throw(
        ArgumentError(
            "TSIRK needs a `jac` or `autodiff = AutoForwardDiff()` $_WITH_DM, since PETSc " *
                "builds its coupled-stage matrix from one and has no finite-difference " *
                "fallback for it",
        ),
    )
    has_jac || _petsc_differences(alg) || _refuse_dm_autodiff(prob, alg, is_dae)
    _check_diagonal_mass(prob, is_dae, _WITH_DM)
    return nothing
end

function _check_dm(petsclib, dm)
    dm isa LibPETSc.AbstractPetscDM{typeof(petsclib)} || throw(
        ArgumentError(
            "the `dm` belongs to PETSc's $(_build_name(PETSc.scalartype(_dm_lib(dm)))) " *
                "build, but `u0` and `tspan` together run this problem in its " *
                "$(_build_name(PETSc.scalartype(petsclib))) one",
        ),
    )
    type = _dm_type(petsclib, dm)
    type in ("da", "stag", "plex") || throw(
        ArgumentError(
            "PETScDiffEq takes only a DMDA, a DMStag or a DMPlex as the `dm` so far, not a DM " *
                "of type `$type`",
        ),
    )
    return type == "plex" ? _check_plex_section(petsclib, dm.ptr) : nothing
end

function _refuse_distributed(prob, alg, is_dae, N)
    if alg isa TSGeneric
        types = alg.explicit ? _EXPLICIT_ONLY : _DISTRIBUTED_IMPLICIT
        alg.ts_type in types || throw(
            ArgumentError(
                "TSGeneric(\"$(alg.ts_type)\") cannot run $_NOT_SELF; only " *
                    "$(join(types, ", ")) can",
            ),
        )
    end
    has_jac = prob.f.jac !== nothing
    if !_uses_ifunction(alg)
        has_jac || return nothing
        prob.f.jac_prototype isa SparseMatrixCSC || throw(
            ArgumentError(
                "PETScDiffEq does not take a `jac` for an explicit method $_NOT_SELF without a " *
                    "sparse `jac_prototype` holding this rank's rows, with global column " *
                    "indices; the solve never uses it, and PETScAdjoint needs that prototype",
            ),
        )
    end
    n = length(prob.u0)
    _check_local_mass(prob, is_dae, N)
    proto = prob.f.jac_prototype
    if has_jac
        proto isa SparseMatrixCSC || throw(
            ArgumentError(
                "a `jac` $_NOT_SELF needs a sparse `jac_prototype` holding this rank's rows " *
                    "of the Jacobian, with global column indices",
            ),
        )
    elseif _petsc_differences(alg)
        _ts_type(alg) == "irk" && throw(
            ArgumentError(
                "TSIRK needs a `jac` or `autodiff = AutoForwardDiff()` $_NOT_SELF, since " *
                    "PETSc builds its coupled-stage matrix from one and has no " *
                    "finite-difference fallback for it",
            ),
        )
        proto isa SparseArrays.AbstractSparseMatrix || throw(
            ArgumentError(
                "without a `jac`, PETSc's colouring $_NOT_SELF needs a sparse " *
                    "`jac_prototype` holding this rank's rows of the Jacobian, with global " *
                    "column indices",
            ),
        )
    else
        ADTypes.dense_ad(_autodiff(alg)) isa AutoForwardDiff || throw(
            ArgumentError(
                "PETScDiffEq cannot use `$(_autodiff(alg))` $_NOT_SELF, where `f` has to " *
                    "carry the derivatives to the other ranks in its own halo exchange, as " *
                    "it does ForwardDiff's dual numbers; give the problem a `jac`, or use " *
                    "`AutoForwardDiff()` or the default there, `AutoFiniteDiff()`",
            ),
        )
        proto isa SparseMatrixCSC || throw(
            ArgumentError(
                "without a `jac`, `$(_autodiff(alg))` $_NOT_SELF needs a sparse " *
                    "`jac_prototype` holding this rank's rows of the Jacobian, with global " *
                    "column indices, to colour the whole pattern",
            ),
        )
    end
    _check_local_rows(proto, n, N)
    return nothing
end

_check_local_rows(proto, n, N) = size(proto) == (n, N) || throw(
    ArgumentError(
        "the `jac_prototype` is $(join(size(proto), " x ")), but $_NOT_SELF it holds " *
            "this rank's rows, so it must be $n x $N",
    ),
)

_check_square(proto, n) = !(proto isa AbstractMatrix) || size(proto) == (n, n) || throw(
    ArgumentError(
        "the `jac_prototype` is $(join(size(proto), " x ")), but the state has $n entries, " *
            "so it must be $n x $n",
    ),
)

# On i686 PETSc_jll's single builds fail BDF and ARKIMEX at stops.
const _SINGLE_BUILDS = Sys.ARCH !== :i686

# Fixed once PETSc.jl has loaded; callers must not mutate the shared vector.
const _BUILDS = Ref{Union{Nothing, Vector{Type}}}(nothing)

function _loaded_builds()
    builds = _BUILDS[]
    builds === nothing || return builds
    return _BUILDS[] = Type[
        PETSc.scalartype(pl) for pl in PETSc.petsclibs if
            PETSc.inttype(pl) === LibPETSc.PetscInt &&
            (_SINGLE_BUILDS || real(PETSc.scalartype(pl)) !== Float32)
    ]
end

function _eltypes(prob, builds = _loaded_builds())
    E, tE = eltype(prob.u0), eltype(prob.tspan)
    single = E === Float32 || E === ComplexF32
    R = single && tE === Float32 && (E <: Complex ? ComplexF32 : Float32) in builds ?
        Float32 : Float64
    S = E <: Complex ? Complex{R} : R
    U = single ? E : E <: Complex ? ComplexF64 : Float64
    return R, S, U
end

_build_name(S) = "$(real(S)) $(S <: Complex ? "complex" : "real")"

function _petsclib(S, builds = _loaded_builds())
    S in builds && return PETSc.getlib(; PetscScalar = S)
    throw(
        ArgumentError(
            "this problem needs PETSc's $(_build_name(S)) build, which PETSc.jl has not " *
                "loaded; with a library set by `PETSc.set_library!` it loads only that one, " *
                "and here it has loaded the $(join(map(_build_name, builds), ", ")) build",
        ),
    )
end

# DiffEqBase passes the prototype through `similar`, so its values are garbage.
function _structure(S, P::SparseMatrixCSC)
    k = SparseArrays.nnz(P)
    return SparseMatrixCSC{S, Int}(
        size(P)..., Vector{Int}(P.colptr), Vector{Int}(P.rowval[1:k]), zeros(S, k),
    )
end

# PETSc steps only the position, as its solution, with the velocity beside it. Both alias
# the halves of `h.u`, so everything that reads or writes `h.u` sees the pair.
function _set_second_order_solution!(h::TSHandles{<:Any, <:Any, <:Any, S}, nv) where {S}
    pl, n = h.petsclib, length(h.u0)
    a = LibPETSc.VecGetArrayRead(pl, h.u)
    ptr = pointer(a)
    LibPETSc.VecRestoreArrayRead(pl, h.u, a)
    comm = h.ctx.comm
    part(p, len) = _plain_mdot(pl) do
        comm === nothing ?
            LibPETSc.VecCreateSeqWithArray(
                pl, MPI.COMM_SELF, LibPETSc.PetscInt(1), LibPETSc.PetscInt(len),
                unsafe_wrap(Array, p, len),
            ) :
            LibPETSc.VecCreateMPIWithArray(
                pl, comm, LibPETSc.PetscInt(1), LibPETSc.PetscInt(len),
                LibPETSc.PetscInt(LibPETSc.PETSC_DECIDE), unsafe_wrap(Array, p, len),
            )
    end
    v = part(ptr, nv)
    push!(h.tolvecs, v)
    u = part(ptr + nv * sizeof(S), n - nv)
    push!(h.tolvecs, u)
    h.solution = u
    _check_code(
        ccall(
            _symbol(pl, :TS2SetSolution), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, LibPETSc.CVec, LibPETSc.CVec), h.ts, u, v,
        ),
    )
    h.ctx.flat_vec = h.u
    h.tdir < 0 && _write_state!(h, h.u0)
    return nothing
end

function _second_order_jacobian!(h::TSHandles{<:Any, <:Any, <:Any, S}, nv, ptrs, ctxptr) where {S}
    pl = h.petsclib
    h.jac_mat = h.ctx.J isa SparseMatrixCSC ?
        PETScCompat.aij(pl, h.ctx.row_ptr, h.ctx.row_cols0, nv) :
        PETScCompat.PetscMat(pl, zeros(S, nv, nv))
    _check_code(
        ccall(
            _symbol(pl, :TSSetI2Jacobian), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, LibPETSc.CMat, LibPETSc.CMat, Ptr{Cvoid}, Ptr{Cvoid}),
            h.ts, h.jac_mat, h.jac_mat, ptrs.i2jacobian, ctxptr,
        ),
    )
    return nothing
end

# This rank's rows of the matrix alpha2 factors, with the global columns of the position.
function _distributed_second_order!(
        h::TSHandles{<:Any, <:Any, <:Any, S}, nv, P, has_jac, ptrs, ctxptr,
    ) where {S}
    pl, ctx = h.petsclib, h.ctx
    rstart = Int(first(LibPETSc.VecGetOwnershipRange(pl, h.solution)))
    NV = size(P, 2) ÷ 2
    ptr, cols, src_v, src_u, buf = _second_order_rows(P, nv, NV, rstart)
    rows = LibPETSc.PetscInt[rstart + i - 1 for i in _row_ids(ptr)]
    mat = LibPETSc.MatCreate(pl, ctx.comm)
    has_jac ? (h.jac_mat = mat) : (h.fd_mat = mat)
    _coo_matrix!(mat, pl, nv, NV, rows, cols)
    if !has_jac
        LibPETSc.MatSetValuesCOO(pl, mat, zeros(S, length(rows)), LibPETSc.INSERT_VALUES)
        PETSc.assemble!(mat)
        return _difference_jacobian!(pl, h.ts, mat, ctxptr)
    end
    ctx.row_ptr, ctx.row_cols0, ctx.row_src, ctx.row_src2, ctx.row_buf =
        ptr, cols, src_v, src_u, buf
    ctx.coo = COOJacobian(Int[], S[], zeros(S, length(rows)))
    _check_code(
        ccall(
            _symbol(pl, :TSSetI2Jacobian), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, LibPETSc.CMat, LibPETSc.CMat, Ptr{Cvoid}, Ptr{Cvoid}),
            h.ts, mat, mat, ptrs.i2jacobian, ctxptr,
        ),
    )
    return nothing
end

# PETSc cannot parse Julia's Float32 printing (`1.0f-5`).
_option(x::Real) = string(Float64(x))

_operator_rhs() = ArgumentError(
    "PETScDiffEq does not support an operator-valued right-hand side; " *
        "supply a function f!(du, u, p, t)",
)

const _SplitProblem =
    SciMLBase.ODEProblem{<:Any, <:Any, <:Any, <:Any, <:SciMLBase.SplitFunction}

# Every algorithm but TSARKIMEX takes a SplitODEProblem as the ODE of the sum of its parts.
_summed(prob, alg) = prob
_summed(prob::_SplitProblem, ::TSARKIMEX) = prob
function _summed(prob::_SplitProblem, alg)
    f, iip = prob.f, SciMLBase.isinplace(prob)
    f1, f2 = SciMLBase.unwrapped_f(f.f1.f), SciMLBase.unwrapped_f(f.f2.f)
    any(g -> g isa SciMLOperators.AbstractSciMLOperator, (f1, f2)) && throw(_operator_rhs())
    proto1, proto2 = f.jac_prototype, f.f2.jac_prototype
    sums_jac = _uses_ifunction(alg) && f.jac !== nothing && f.f2.jac !== nothing
    sums_jac && _alg_dm(alg) !== nothing && throw(
        ArgumentError(
            "PETScDiffEq cannot add the `jac`s of a SplitODEProblem's two parts " *
                "$_WITH_DM, where each fills the DM's matrix; leave them out for the DM's " *
                "colouring, or solve the ODEProblem of the summed parts with its one `jac`",
        ),
    )
    sparse_sum = proto1 isa SparseArrays.AbstractSparseMatrix &&
        proto2 isa SparseArrays.AbstractSparseMatrix
    g = SciMLBase.ODEFunction{iip, SciMLBase.FullSpecialize}(
        _sum_rhs(f1, f2, iip);
        jac = sums_jac ? _sum_jac(
                SciMLBase.unwrapped_f(f.jac), SciMLBase.unwrapped_f(f.f2.jac), proto1,
                proto2, iip,
            ) : nothing,
        jac_prototype = sparse_sum ? _pattern_union(proto1, proto2) : nothing,
        mass_matrix = f.mass_matrix, sys = f.sys,
        initialization_data = f.initialization_data,
    )
    return SciMLBase.ODEProblem{iip}(g, prob.u0, prob.tspan, prob.p; prob.kwargs...)
end

# Types whose state between solves `_reuse!` is known to clear. ARKIMEX's implicit-only path
# seeds a restart's slope solve from the last solve's stages and keeps the algebraic rows it
# found, which only TSReset clears, so it is reused only with an additive tableau and an RHS.
_reusable(running, is_split) = first(split(running)) in _REUSED_TYPES ||
    startswith(running, "arkimex ") && is_split && haskey(_ARKIMEX_ORDER, last(split(running)))
const _REUSED_TYPES = ("rk", "rosw", "bdf", "beuler", "cn", "theta", "euler", "ssp")

const _NO_REUSE_OPTIONS = (
    "ts_init_time", "ts_max_time", "ts_max_snes_failures", "ts_max_reject",
    "ts_max_step_rejections", "ts_monitor", "ts_trajectory", "ts_save_trajectory",
    "ts_view", "ts_adjoint",
    # A lag of -2 becomes -1 once the SNES builds its matrix, and a persisting lag counts on.
    "snes_lag_jacobian", "snes_lag_jacobian_persists", "snes_lag_preconditioner",
    # Only TSSetEvaluationTimes resets the count of solutions TSSolve has stored.
    "ts_time_span", "ts_eval_times",
)

# A prefixed name, as -npc_snes_lag_jacobian, keeps the same state in an inner solver.
_stops_reuse(o) = startswith(o, "-") && any(k -> endswith(_option_name(o), k), _NO_REUSE_OPTIONS)

# The first step `_setup` gives a solve that names no `dt`; `h.ctx.f!` may be reversed.
function _first_dt(
        h, is_dae, has_mass, dtmin, abstol, reltol, dtmax, user_f1, user_f2, running,
        user_t0::R, t0, tf, tstops, u0, p, calls,
    ) where {R}
    petsclib, ts, comm, tdir = h.petsclib, h.ts, h.ctx.comm, h.tdir
    est_dtmin = dtmin === nothing ? zero(R) : abs(R(dtmin))
    calls .= 0
    is_dae && return max(R(1.0e-6) * _span(t0, tf), _min_step(user_t0))
    has_mass &&
        return max(nextfloat(max(est_dtmin, eps(user_t0))), R(1.0e-6), _min_step(user_t0))
    est_abstol = something(abstol, 1.0e-6)
    est_reltol = something(reltol, 1.0e-3)
    user_dtmax = dtmax === nothing || isinf(dtmax) ? R(Inf) : abs(R(dtmax))
    first_stop = minimum(
        (abs(R(s) - user_t0) for s in tstops if tdir * (R(s) - user_t0) > 0);
        init = R(Inf),
    )
    threw = Ref{Any}(nothing)
    estimate = _initial_dt(
        _counted(_guard_f(user_f1, comm, threw), calls, 1),
        user_f2 === nothing ? nothing :
            _counted(_guard_f(user_f2, comm, threw), calls, 2), u0,
        p, user_t0, tdir, _running_order(petsclib, ts, running),
        est_abstol, est_reltol, est_dtmin,
        min(user_dtmax, first_stop, abs(tf - t0)), comm,
    )
    _throw_anywhere(comm, threw[])
    return estimate
end

function _save_plan(R, t0, tf, tdir, saveat, save_everystep, save_start, save_end)
    saveat_times = saveat isa Number ?
        collect(R, t0:abs(R(saveat)):tf) :
        sort!(tdir .* Vector{R}(collect(saveat)))
    slack = eps(isinf(tf) ? t0 : tf)
    filter!(t -> t0 - slack <= t <= tf + slack, saveat_times)
    bound = max(abs(t0), abs(tf))
    at_start(t) = abs(t - t0) <= _near(t0, bound)
    at_end(t) = abs(t - tf) <= _near(tf, bound)
    no_saveat = !(saveat isa Number) && isempty(saveat)
    save_everystep = something(save_everystep, no_saveat)
    save_start = something(
        save_start, save_everystep || no_saveat || saveat isa Number ||
            any(at_start, saveat_times),
    )
    # OrdinaryDiffEq tests `t in saveat` on the argument as given, so a number is one time.
    end_saveat = save_end === true || no_saveat ? nothing :
        saveat isa Number ? [tdir * R(saveat)] : copy(saveat_times)
    save_end = something(
        save_end, save_everystep || no_saveat || saveat isa Number || any(at_end, saveat_times),
    )
    # OrdinaryDiffEq drops and merges only t0 and tf themselves, not times a few ulps away.
    save_start || filter!(!=(t0), saveat_times)
    # OrdinaryDiffEq saves t0 once however often saveat lists it.
    copies = findall(==(t0), saveat_times)
    length(copies) > 1 && deleteat!(saveat_times, copies[2:end])
    save_end || filter!(!=(tf), saveat_times)
    return saveat_times, save_everystep, save_start, save_end, end_saveat, bound
end

# A banded `jac_prototype` becomes its sparse pattern behind a function barrier.
_setup(problem::SupportedProblem, alg::AnyPETScTS; eltypes = _eltypes(problem), kwargs...) =
    _setup_problem(_banded_as_sparse(problem, eltypes[2]), alg; eltypes, kwargs...)

function _setup_problem(
        problem::SupportedProblem,
        alg::AnyPETScTS;
        dt = nothing,
        reltol = nothing,
        abstol = nothing,
        maxiters = 1000000,
        adaptive = true,
        dtmin = nothing,
        dtmax = nothing,
        force_dtmin = false,
        unstable_check = nothing,
        isoutofdomain = nothing,
        saveat = Float64[],
        save_everystep = nothing,
        save_start = nothing,
        save_end = nothing,
        save_on = true,
        dense = nothing,
        save_idxs = nothing,
        tstops = (),
        extra_options = String[],
        jac_advice = nothing,
        eltypes = _eltypes(problem),
        initializealg = DiffEqBase.DefaultInit(),
        direction = 1,
        transient = false,
        kwargs...,
    )
    prob = _summed(problem, alg)
    setup_warnings = String[]
    for (key, value) in pairs(kwargs)
        _drops(key, value) || continue
        push!(setup_warnings, "PETScDiffEq does not support `$key` and is ignoring it")
        @warn setup_warnings[end]
    end
    step_limit = _step_limit(maxiters)
    prob.u0 isa AbstractArray{<:Union{Real, Complex}} || throw(
        ArgumentError("PETScDiffEq requires an AbstractArray u0 of real or complex numbers"),
    )
    shape = prob.u0 isa AbstractVector ? nothing : size(prob.u0)
    abstol = _flat_tol(abstol, size(prob.u0), "abstol")
    reltol = _flat_tol(reltol, size(prob.u0), "reltol")
    for (name, value) in (
            (:dt, dt), (:dtmin, dtmin), (:dtmax, dtmax), (:saveat, saveat), (:tstops, tstops),
        )
        _check_real(value, name)
    end
    for (name, value) in ((:dt, dt), (:dtmin, dtmin), (:dtmax, dtmax))
        value !== nothing && isnan(value) && throw(ArgumentError("`$name` is NaN"))
    end
    dt === nothing || isfinite(dt) || throw(ArgumentError("`dt` is infinite"))
    dtmax === nothing || !iszero(dtmax) || throw(ArgumentError("`dtmax` is zero"))
    dt_given = dt !== nothing
    is_split = prob.f isa SciMLBase.SplitFunction
    is_dae = prob isa SciMLBase.AbstractDAEProblem
    comm = _reduction_comm(alg)
    shape === nothing || _refuse_shaped(is_dae, comm, _alg_dm(alg))
    # Each rank has its own mass matrix, so one rank alone can refuse it.
    mass_matrix = is_dae ? nothing : _checked_everywhere(() -> _mass_of(prob), comm)
    own_mass = !(mass_matrix === nothing || mass_matrix == LinearAlgebra.I)
    has_mass = _anywhere(comm, own_mass)
    dyn = prob.f isa SciMLBase.DynamicalODEFunction
    if dyn
        _checked_everywhere(comm) do
            _check_dynamical(prob, alg, has_mass, comm, _alg_dm(alg))
        end
    elseif alg isa Union{TSBasicSymplectic, TSAlpha2}
        throw(
            ArgumentError(
                "$(nameof(typeof(alg))) needs a " *
                    (alg isa TSAlpha2 ? "" : "DynamicalODEProblem or a ") * "SecondOrderODEProblem",
            ),
        )
    end
    if has_mass && !_uses_ifunction(alg)
        throw(
            ArgumentError(
                "PETScDiffEq cannot apply a mass matrix with an explicit algorithm; " *
                    "use an implicit one such as TSImplicit or TSRosW",
            ),
        )
    end
    if has_mass && is_split
        throw(
            ArgumentError(
                "$(nameof(typeof(alg))) takes no mass matrix on a SplitODEProblem; give the " *
                    "sum of f1 and f2 as an ODEProblem with the mass matrix, or use TSRosW, " *
                    "which solves the split problem whole",
            ),
        )
    end
    dm = _alg_dm(alg)
    N, looped = comm === nothing ? (length(prob.u0), 0) :
        MPI.Allreduce([length(prob.u0), Int(_in_threads_loop())], +, comm)
    looped > 0 && throw(
        ArgumentError(
            "PETScDiffEq cannot solve $_NOT_SELF when a rank calls it off the root task " *
                "(inside `Threads.@threads` or from a `Threads.@spawn` task): the ranks " *
                "could take concurrent solves in different orders and return wrong " *
                "results; run distributed solves on the root task, or use `EnsembleSerial()`",
        ),
    )
    if dm !== nothing
        _checked_everywhere(() -> _refuse_dm(prob, alg, is_dae), comm)
    elseif comm !== nothing
        _checked_everywhere(comm) do
            _refuse_distributed(prob, alg, is_dae, N)
        end
    end

    R, S, U = eltypes
    t0, tf = R(prob.tspan[1]), R(prob.tspan[2])
    isfinite(t0) || throw(ArgumentError("`tspan[1]` is $t0; the solve has to start at a finite time"))
    isnan(tf) && throw(ArgumentError("`tspan[2]` is NaN"))
    # From here on, times are PETSc's forward-running s = tdir * t.
    tdir = t0 == tf ? R(direction) : t0 < tf ? one(R) : -one(R)
    t0, tf = tdir * t0, tdir * tf

    u0 = Vector{S}(vec(prob.u0))
    n = length(u0)
    nv = dyn ? length(prob.u0.x[1]) : 0
    like = _wraps(prob, alg) ? _partition(prob.u0, u0) : nothing
    form = dyn || like === nothing ? shape : like

    slow_idxs, medium_idxs, fast_idxs =
        alg isa TSMPRK ? _mprk_splits(alg, n, comm) : (Int[], Int[], Int[])

    comm === nothing && dm === nothing && _check_square(prob.f.jac_prototype, n)
    petsclib = _petsclib(S)
    _check_inttype(petsclib)
    _check_windows_mpi(petsclib)
    PETScCompat.isinitialized(petsclib) || PETSc.initialize(petsclib)
    _arm_exit_cleanup!(petsclib)
    if dm !== nothing
        held = _checked_everywhere(() -> _check_dm(petsclib, dm), comm)
        # A DMPlex hands out an empty section until it is given one.
        held === nothing || _anywhere(comm, held > 0) || throw(
            ArgumentError("the DMPlex `dm` has no degrees of freedom; $_SECTION_HELP"),
        )
        _checked_everywhere(comm) do
            m = _dm_local_size(petsclib, dm)
            if dyn
                nv == n - nv == m || throw(
                    ArgumentError(
                        "the initial velocity and position have $nv and $(n - nv) entries " *
                            "on this rank, but the `dm` gives each $m, its own grid points " *
                            "times the degrees of freedom at each",
                    ),
                )
            else
                m == n || throw(
                    ArgumentError(
                        "`u0` has $n entries on this rank, but the `dm` gives it $m, its " *
                            "own grid points times the degrees of freedom at each",
                    ),
                )
            end
        end
    end

    iip = SciMLBase.isinplace(prob)
    # SciMLBase's wrapper is typed for the problem's types, so unwrap where PETSc's differ.
    unwrap = prob.u0 isa Array && eltype(prob.u0) === S && eltype(prob.tspan) === R ?
        identity : SciMLBase.unwrapped_f
    f1 = dyn ? _partitioned(prob.f, iip, nv) : unwrap(is_split ? prob.f.f1.f : _rhs(prob.f))
    is_dae && !iip &&
        throw(ArgumentError("PETScDiffEq requires an in-place DAEProblem residual"))
    f2 = is_split ? unwrap(prob.f.f2.f) : nothing
    for g in (f1, f2)
        g isa SciMLOperators.AbstractSciMLOperator && throw(_operator_rhs())
    end
    f1 = is_dae || dyn ? f1 : _as_inplace(f1, iip)
    f2 = f2 === nothing ? nothing : _as_inplace(f2, iip)
    f1, f2 = _shaped(f1, form), _shaped(f2, form)
    if dm !== nothing && dyn
        # A SecondOrderODEProblem's f2 is SciMLBase's `du .= v`, on the owned blocks.
        owned = prob.problem_type isa SciMLBase.SecondOrderODEProblem
        f1 = Partitioned(
            GhostedPart(f1.f1, petsclib, dm.ptr),
            owned ? f1.f2 : GhostedPart(f1.f2, petsclib, dm.ptr), nv,
        )
    elseif dm !== nothing
        f1 = Ghosted(f1, petsclib, dm.ptr)
        f2 = f2 === nothing ? nothing : Ghosted(f2, petsclib, dm.ptr)
    end
    colmap = dyn && comm !== nothing && _uses_ifunction(alg) ? _flat_columns(nv, n, comm) :
        nothing
    builds_jac = _uses_ifunction(alg) && prob.f.jac === nothing && !_petsc_differences(alg)
    has_jac = _uses_ifunction(alg) && (prob.f.jac !== nothing || builds_jac)
    dm_jac = dm !== nothing && has_jac
    ad_calls = builds_jac ? Ref(0) : nothing
    jac_fn = if !has_jac
        nothing
    elseif builds_jac
        # Dual numbers need the unwrapped function.
        f_ad = dyn ? f1 : SciMLBase.unwrapped_f(is_split ? prob.f.f1.f : _rhs(prob.f))
        user_t0 = R(prob.tspan[1])
        advice = something(jac_advice, is_dae ? _DAE_ADVICE : _ODE_ADVICE)
        if dm !== nothing
            _ad_dm_jacobian(
                _autodiff(alg), _as_inplace(f_ad, iip), petsclib, dm.ptr, u0, prob.p, user_t0,
                ad_calls, advice, comm, N,
            )
        elseif comm !== nothing
            _ad_comm_jacobian(
                _autodiff(alg), is_dae || dyn ? f_ad : _as_inplace(f_ad, iip),
                prob.f.jac_prototype, u0, prob.p, user_t0, ad_calls, advice, comm, is_dae, colmap,
            )
        elseif is_dae
            _ad_dae_jacobian(
                _autodiff(alg), f_ad, prob.f.jac_prototype, u0, prob.p, user_t0, ad_calls,
                advice,
            )
        else
            _ad_jacobian(
                _autodiff(alg), dyn ? f_ad : _shaped(_as_inplace(f_ad, iip), form),
                prob.f.jac_prototype, u0, prob.p, user_t0, ad_calls, advice,
            )
        end
    elseif dm_jac
        Ghosted(unwrap(prob.f.jac), petsclib, dm.ptr)
    elseif dyn
        _partitioned_jac(prob.f.jac, prob.u0, iip)
    else
        is_dae ? unwrap(prob.f.jac) :
            _shaped_jac(_as_inplace_jac(unwrap(prob.f.jac), iip), form)
    end
    _checked_everywhere(comm) do
        _check_tol(abstol, n, "abstol")
        _check_tol(reltol, n, "reltol")
        _check_tol_pair(abstol, reltol)
    end
    options = vcat(alg.petsc_options, extra_options)
    abstol = _option_tol(options, "ts_atol", abstol)
    reltol = _option_tol(options, "ts_rtol", reltol)
    ad_before = ad_calls === nothing ? 0 : ad_calls[]
    jac_init = jac_fn
    du0 = _start_du(prob, u0)
    p, initialized = _initialize!(
        u0, prob, prob, initializealg, f1, jac_init, petsclib, comm,
        R(prob.tspan[1]), R(prob.tspan[2]), real.(something(abstol, 1.0e-6)),
        real.(something(reltol, 1.0e-3)), dt, dtmax, du0,
    )
    ad_calls === nothing || (ad_calls[] = ad_before)
    user_f1, user_f2 = f1, f2
    f_init = f1
    if tdir < 0
        f1 = is_dae ? _reverse_residual(f1) : _reverse_rhs(f1)
        f2 = f2 === nothing ? nothing : _reverse_rhs(f2)
        jac_fn = jac_fn === nothing ? nothing :
            is_dae ? _reverse_dae_jac(jac_fn) :
            dm_jac || alg isa TSAlpha2 ? _reverse_dm_jac(jac_fn) : _reverse_jac(jac_fn)
    end
    # Wrapped last, for the `p` the context holds, which initialization may change the type of.
    if builds_jac && comm === nothing && dm === nothing && _wraps_functions(prob) &&
            !(prob.f.jac_prototype isa SparseMatrixCSC)
        jac_fn = is_dae ? _wrapped_dae_jac(jac_fn, p) : _wrapped_jac(jac_fn, p)
    end
    jac_prototype = has_jac ? prob.f.jac_prototype : nothing
    uses_sparse_jac = jac_prototype isa SparseMatrixCSC
    J0 = if !has_jac || dm_jac
        zeros(S, 0, 0)
    elseif uses_sparse_jac
        _structure(S, jac_prototype)
    else
        zeros(S, n, n)
    end
    save_args = (saveat, save_everystep, save_start, save_end)
    saveat_times, save_everystep, save_start, save_end, end_saveat, bound =
        _save_plan(R, t0, tf, tdir, save_args...)
    no_saveat = !(saveat isa Number) && isempty(saveat)
    sparse_mass = has_mass && dm === nothing && comm !== nothing &&
        _anywhere(comm, own_mass && mass_matrix isa SparseArrays.AbstractSparseMatrix)
    M = if !has_mass
        nothing
    elseif comm === nothing && dm === nothing
        _serial_mass(S, mass_matrix)
    elseif sparse_mass
        _distributed_mass(S, own_mass ? mass_matrix : nothing, n, N, comm)
    else
        # `ctx.M === nothing` steers collectives, so an identity block still gets a Diagonal.
        LinearAlgebra.Diagonal(own_mass ? Vector{S}(mass_matrix.diag) : ones(S, n))
    end
    # A rank holds only its own rows of a sparse M split over a communicator.
    mass_slope = M !== nothing && (sparse_mass || _anywhere(comm, any(_zero_rows(M))))
    missing_diag = uses_sparse_jac ?
        [i for i in 1:n if !_stored(J0, i, i)] : Int[]
    m = alg isa TSAlpha2 ? nv : n
    W0 = has_jac && !uses_sparse_jac && !dm_jac ? zeros(S, m, m) : zeros(S, 0, 0)
    idx0 = has_jac && !uses_sparse_jac && !dm_jac ?
        _PetscInt[i - 1 for i in 1:m] : _PetscInt[]
    row_ptr, row_cols0, row_src, row_src2, row_buf = if !(uses_sparse_jac && comm === nothing)
        (_PetscInt[], _PetscInt[], Int[], Int[], S[])
    elseif alg isa TSAlpha2
        _second_order_rows(J0, nv)
    else
        ptr, cols0, src, buf = _row_structure(J0, n, M)
        (ptr, cols0, src, Int[], buf)
    end
    kept = if save_idxs === nothing
        nothing
    else
        _checked_everywhere(comm) do
            v = _save_idxs(prob, save_idxs)
            all(i -> 1 <= i <= n, v) || throw(
                ArgumentError("`save_idxs` has an index outside 1:$n"),
            )
            v
        end
    end
    dense_out = dense === nothing ?
        (save_everystep && no_saveat && !has_mass && !is_dae) : Bool(dense)
    if dense_out && has_mass
        throw(
            ArgumentError(
                "PETScDiffEq cannot produce dense output with a mass matrix; " *
                    "the saved derivative would have to be M \\ f(u)",
            ),
        )
    end
    if dense_out && is_dae
        throw(
            ArgumentError(
                "PETScDiffEq cannot produce dense output for a DAEProblem; a residual " *
                    "gives no derivative to build a Hermite interpolant from",
            ),
        )
    end
    verbose = get(kwargs, :verbose, true)
    dense_saveat = dense_out && !no_saveat
    dense_saveat && _warn_dense_saveat(verbose)
    clone = dm === nothing ? nothing : _clone_dm(petsclib, dm)
    # The state of a DynamicalODEProblem is the DM's vector twice over, [v; u] on each rank.
    pair = dyn && clone !== nothing
    uvec = clone === nothing || pair ? _state_vec(petsclib, comm, n) :
        _plain_mdot(() -> LibPETSc.DMCreateGlobalVector(petsclib, clone), petsclib)
    # A single index saves numbers, as OrdinaryDiffEq does.
    A = kept !== nothing ? (_listed(save_idxs) || length(kept) > 1 ? Vector{U} : U) :
        like === nothing ? Array{U, ndims(prob.u0)} : _state_type(like, U)
    # f scatters through the caller's DM, so the handle holds a reference to it.
    dms = clone === nothing ? Ptr{Cvoid}[] : [clone.ptr, _referenced(petsclib, dm.ptr)]
    # Inferring these from abstract arguments leaves edges Julia re-verifies on every load.
    ctx = Base.inferencebarrier(TSContext)(
        petsclib, f1, f2, jac_fn, p,
        similar(u0), copy(u0), similar(u0), similar(u0), M, is_dae, missing_diag, W0,
        idx0,
        row_ptr, row_cols0, row_src, row_src2, row_buf, J0,
        R[], A[], A[], nothing, nothing,
        saveat_times, 1, save_everystep, save_start, dense_out, kept,
        clone === nothing || pair ? _work_vec(petsclib, comm, uvec, n) :
            _plain_mdot(() -> LibPETSc.DMCreateGlobalVector(petsclib, clone), petsclib),
        !has_mass && !is_dae && !_petsc_interpolant(alg), _interpolates(alg), _warn_name(alg),
        R(NaN), similar(u0), t0, copy(u0), nothing, du0 === nothing ? nothing : tdir .* du0,
        false,
        slow_idxs, medium_idxs, fast_idxs,
        R(NaN), similar(u0), false,
        zero(R), false,
        unstable_check, false, tdir, isoutofdomain,
        0, 0, 0, nothing, comm,
        false,
        C_NULL, 0, false, nothing, nothing, like,
        force_dtmin && dtmin !== nothing && dtmin != 0,
        nothing, 0, 0, bound,
        false, false, step_limit, false, nothing, nothing, 0, 0, false, shape, nothing,
        nothing, mass_slope, tf, -1, -1, _adapts(_warn_name(alg)), 0, 0,
    )::TSContext
    h = Base.inferencebarrier(TSHandles)(
        ctx, petsclib, LibPETSc.TS(petsclib), uvec, nothing, nothing, ad_calls, nothing,
        t0, tf, tdir, u0, save_start, save_end, end_saveat, false, 0, false,
        false,
        Any[], Union{Nothing, Vector{S}}[nothing, nothing], false, nothing, dms,
        !initialized, f_init, jac_init, something(abstol, 1.0e-6), something(reltol, 1.0e-3),
        nothing, nothing, nothing, false, alg, String[alg.petsc_options; extra_options],
        false, nothing, nothing, false,
    )::TSHandles
    if comm !== nothing && MPI.Comm_size(comm) > 1
        PARALLEL_HANDLES[h] = nothing
        LIVE_HANDLES[h] = (HANDLES_MADE[] += 1)
        # The caller frees a transient handle; a finalizer would keep its arrays through a GC.
    elseif !transient
        finalizer(_finalize!, h)
        LIVE_HANDLES[h] = (HANDLES_MADE[] += 1)
    end

    try
        h.ts = LibPETSc.TSCreate(petsclib, something(comm, MPI.COMM_SELF))
        ts = h.ts
        # TSAlpha2 steps the position alone, which the DM lays out and colours.
        clone === nothing || pair && !(alg isa TSAlpha2) || LibPETSc.TSSetDM(petsclib, ts, clone)
        LibPETSc.TSSetProblemType(petsclib, ts, LibPETSc.TS_NONLINEAR)
        _check_ts_type(petsclib, _ts_type(alg))
        LibPETSc.TSSetType(petsclib, ts, _ts_type(alg))
        _set_subtype!(petsclib, ts, alg)

        u = h.u
        PETScCompat.with_local_array!(u; read = false, write = true) do ua
            copyto!(ua, u0)
        end
        alg isa TSAlpha2 ? _set_second_order_solution!(h, nv) :
            LibPETSc.TSSetSolution(petsclib, ts, u)
        clone === nothing && !(alg isa TSAlpha2) && _share_dm!(petsclib, ts, u)

        ctxptr = pointer_from_objref(ctx)
        ptrs = _callbacks(ctx)
        GC.@preserve ctx begin
            if alg isa TSAlpha2
                _check_code(
                    ccall(
                        _symbol(petsclib, :TSSetI2Function), LibPETSc.PetscErrorCode,
                        (LibPETSc.CTS, LibPETSc.CVec, Ptr{Cvoid}, Ptr{Cvoid}),
                        ts, C_NULL, ptrs.i2function, ctxptr,
                    ),
                )
            elseif _uses_ifunction(alg)
                LibPETSc.TSSetIFunction(petsclib, ts, nothing, ptrs.ifunction, ctxptr)
            else
                LibPETSc.TSSetRHSFunction(petsclib, ts, nothing, ptrs.rhs, ctxptr)
            end
            layout = (
                something(comm, MPI.COMM_SELF),
                comm === nothing ? 0 : first(LibPETSc.VecGetOwnershipRange(petsclib, u)),
            )
            if alg isa TSBasicSymplectic
                _set_split!(petsclib, ts, "position", (nv + 1):n, ptrs.position, ctxptr, layout...)
                _set_split!(petsclib, ts, "momentum", 1:nv, ptrs.momentum, ctxptr, layout...)
            end
            if alg isa TSMPRK
                _set_split!(petsclib, ts, "slow", slow_idxs, ptrs.mprk_slow, ctxptr, layout...)
                alg.subtype in _MPRK_THREE_WAY && _set_split!(
                    petsclib, ts, "medium", medium_idxs, ptrs.mprk_medium, ctxptr, layout...,
                )
                _set_split!(petsclib, ts, "fast", fast_idxs, ptrs.mprk_fast, ctxptr, layout...)
            end
            if is_split
                LibPETSc.TSSetRHSFunction(petsclib, ts, nothing, ptrs.split_rhs, ctxptr)
            end
            if alg isa TSAlpha2
                if clone !== nothing
                    h.fd_mat = LibPETSc.DMCreateMatrix(petsclib, clone)
                    _difference_jacobian!(petsclib, ts, h.fd_mat, ctxptr)
                elseif comm !== nothing
                    P = has_jac ? J0 : SparseMatrixCSC(prob.f.jac_prototype)
                    _distributed_second_order!(h, nv, P, has_jac, ptrs, ctxptr)
                elseif has_jac
                    _second_order_jacobian!(h, nv, ptrs, ctxptr)
                elseif prob.f.jac_prototype isa SparseArrays.AbstractSparseMatrix
                    ptr, cols0 = _second_order_rows(SparseMatrixCSC(prob.f.jac_prototype), nv)
                    h.fd_mat = PETScCompat.aij(petsclib, ptr, cols0, nv)
                    _difference_jacobian!(petsclib, ts, h.fd_mat, ctxptr)
                else
                    _difference_jacobian!(petsclib, ts, nothing, ctxptr)
                end
            elseif pair && _uses_ifunction(alg)
                h.fd_mat = _pair_matrix(petsclib, dm.ptr, nv, comm)
                _difference_jacobian!(petsclib, ts, h.fd_mat, ctxptr)
            elseif clone !== nothing && _uses_ifunction(alg)
                mat = LibPETSc.DMCreateMatrix(petsclib, clone)
                if has_jac
                    h.jac_mat = mat
                    LibPETSc.TSSetIJacobian(petsclib, ts, mat, mat, ptrs.dm_ijacobian, ctxptr)
                else
                    h.fd_mat = mat
                    _difference_jacobian!(petsclib, ts, mat, ctxptr)
                end
            elseif comm !== nothing && _uses_ifunction(alg)
                rstart = first(LibPETSc.VecGetOwnershipRange(petsclib, u))
                M isa SparseMatrixCSC && _mass_matrix!(ctx, petsclib, comm, M, rstart, N)
                P = has_jac ? J0 : _structure(S, SparseMatrixCSC(prob.f.jac_prototype))
                rows, cols, coo = _coo_structure(P, rstart, M, colmap)
                mat = LibPETSc.MatCreate(petsclib, comm)
                has_jac ? (h.jac_mat = mat) : (h.fd_mat = mat)
                _coo_matrix!(mat, petsclib, n, N, rows, cols)
                if has_jac
                    ctx.coo = coo
                    LibPETSc.TSSetIJacobian(
                        petsclib, ts, mat, mat, ptrs.sparse_ijacobian, ctxptr,
                    )
                else
                    LibPETSc.MatSetValuesCOO(petsclib, mat, coo.vals, LibPETSc.INSERT_VALUES)
                    PETSc.assemble!(mat)
                    _difference_jacobian!(petsclib, ts, mat, ctxptr)
                end
            elseif has_jac && uses_sparse_jac
                h.jac_mat = PETScCompat.aij(petsclib, ctx.row_ptr, ctx.row_cols0, n)
                LibPETSc.TSSetIJacobian(
                    petsclib, ts, h.jac_mat, h.jac_mat, ptrs.sparse_ijacobian, ctxptr,
                )
            elseif has_jac
                h.jac_mat = PETScCompat.PetscMat(petsclib, zeros(S, n, n))
                LibPETSc.TSSetIJacobian(
                    petsclib, ts, h.jac_mat, h.jac_mat, ptrs.ijacobian, ctxptr,
                )
            elseif _uses_ifunction(alg) && prob.f.jac_prototype isa SparseArrays.AbstractSparseMatrix
                h.fd_mat = PETScCompat.PetscMat(
                    petsclib, MPI.COMM_SELF, _fd_pattern(prob.f.jac_prototype, M, n);
                    with_arrays = true,
                )
                _difference_jacobian!(petsclib, ts, h.fd_mat, ctxptr)
            elseif _uses_ifunction(alg)
                _difference_jacobian!(petsclib, ts, nothing, ctxptr)
            end
            LibPETSc.TSSetTime(petsclib, ts, t0)
            dt_given && _hand_step!(h, dt, dtmin, force_dtmin)
            LibPETSc.TSSetMaxTime(petsclib, ts, _max_time(tf))
            LibPETSc.TSSetMaxSteps(petsclib, ts, _maxsteps(step_limit))
            LibPETSc.TSSetExactFinalTime(
                petsclib, ts, LibPETSc.TS_EXACTFINALTIME_MATCHSTEP,
            )
            # With a dm the Krylov vectors come from the DM inside the solve, under these options.
            effective_options = ["-ts_error_if_step_fails", "false", "-vec_mdot_use_gemv", "0"]
            # TSSetMaxTime reads -1 as PETSC_DETERMINE; the option is stored as given.
            tf == -1 && push!(effective_options, "-ts_max_time=-1")
            append!(effective_options, _default_options(alg))
            # PETSc's sparse LU does not pivot, and an algebraic row has a zero diagonal.
            user_options = [alg.petsc_options; extra_options]
            if h.jac_mat !== nothing && (uses_sparse_jac || dm_jac) || h.fd_mat !== nothing
                _own_factor(user_options, "pc_factor_mat_solver_type") &&
                    append!(effective_options, ["-pc_factor_nonzeros_along_diagonal"])
                comm === nothing ||
                    !_own_factor(user_options, "sub_pc_factor_mat_solver_type") ||
                    append!(effective_options, ["-sub_pc_factor_nonzeros_along_diagonal"])
            end
            # ILU(0) of a dense matrix is already its full LU, which GMRES then wraps in a
            # Krylov iteration it does not need.
            # Preonly rejects a nonzero initial guess.
            dense_lu = _dense_jacobian(h, alg, comm, clone, uses_sparse_jac, dm_jac) &&
                !_names_linear_solver(user_options) &&
                !_option_flag(user_options, "ksp_initial_guess_nonzero")
            small_lu = _small_lu(h, alg, comm, clone, uses_sparse_jac, dm_jac, n) &&
                !_tunes_linear_solver(user_options) &&
                !any(o -> startswith(lowercase(o), "-pc_"), user_options)
            dense_lu && !small_lu &&
                append!(effective_options, ["-ksp_type", "preonly", "-pc_type", "lu"])
            width = dense_lu || _tunes_linear_solver(user_options) ?
                nothing : _sparse_bandwidth(h, alg, comm, clone, prob, M)
            banded_lu = width !== nothing && width <= _BANDED_LU_WIDTH
            # Without a Newton norm only a residual norm catches a NaN right-hand side, so a linear
            # solve wraps the LU in Richardson, which checks one and needs one step to converge.
            banded_linear = banded_lu &&
                (_ts_type(alg) == "rosw" || _linear_snes(user_options))
            banded_lu && append!(
                effective_options,
                banded_linear ?
                    ["-ksp_type", "richardson"] :
                    ["-ksp_type", "preonly"],
                ["-pc_type", "lu", "-pc_factor_mat_ordering_type", "natural"],
            )
            # PETSc's default -ksp_atol 1e-50 passes a solve that did nothing near underflow.
            banded_linear && !any(o -> _names_option(o, "ksp_atol"), user_options) &&
                append!(effective_options, ["-ksp_atol", "0"])
            # ILU(0) preconditions better in the reverse Cuthill-McKee order on wider patterns.
            width === nothing || banded_lu ||
                append!(effective_options, ["-pc_factor_mat_ordering_type", "rcm"])
            # glle's own controller divides by the state's length, so an empty one crashes it.
            empty_glle = n == 0 && comm === nothing && _ts_type(alg) == "glle"
            adaptive && !empty_glle || append!(effective_options, ["-ts_adapt_type", "none"])
            # glle weighs its error with tolerances of its own; passed on, a loose one can
            # make its controller fail where its defaults succeed, so the user is told instead.
            if _ts_type(alg) == "glle" && (reltol !== nothing || abstol !== nothing)
                push!(
                    setup_warnings,
                    "`glle` picks its steps with its own controller and tolerances, so " *
                        "reltol/abstol have no effect; set `-ts_gl_rtol` and `-ts_gl_atol` " *
                        "in `petsc_options` instead",
                )
                @warn setup_warnings[end]
            end
            forced = force_dtmin && dtmin !== nothing && dtmin != 0
            forced &&
                append!(effective_options, ["-ts_adapt_dt_min", _option(abs(R(dtmin)))])
            # PETSc's adaptor keeps steps in [1e-20, 1e20] and takes any step at the floor
            # whatever its error, so a span far from those scales moves the bounds with it.
            span = abs(R(tf) - R(t0))
            capped = dtmax !== nothing && !isinf(dtmax)
            # PETSc 3.22's adaptor refuses a floor below its own as a bad hmax.
            if !forced && isfinite(span) && _petsc_version(petsclib) >= v"3.25"
                floor = min(R(1.0e-20), span * eps(R))
                capped && (floor = min(floor, abs(R(dtmax)) / 2))
                0 < floor < R(1.0e-20) &&
                    append!(effective_options, ["-ts_adapt_dt_min", _option(floor)])
            end
            isfinite(span) && span > R(1.0e20) && !capped &&
                append!(effective_options, ["-ts_adapt_dt_max", _option(span)])
            (dtmax === nothing || isinf(dtmax)) || append!(
                effective_options,
                [
                    "-ts_adapt_dt_max",
                    _option(_above(abs(R(dtmax)), forced ? abs(R(dtmin)) : zero(R))),
                ],
            )
            clone !== nothing && _uses_ifunction(alg) && !has_jac &&
                (!pair || alg isa TSAlpha2) &&
                !_dm_coloured(petsclib, clone.ptr, h.fd_mat, pair ? nv : n, comm, S) &&
                append!(effective_options, ["-snes_fd_color_use_mat"])
            append!(effective_options, alg.petsc_options)
            append!(effective_options, extra_options)
            h.quiet = !any(_viewer_option, effective_options)
            if !isempty(effective_options)
                parsed = PETSc.parse_options(_last_spellings(effective_options))
                h.opts = PETScCompat.PetscOptions(petsclib; parsed...)
                try
                    # Monitors and viewers are made here, so they follow the solve's own options.
                    _with_options(h) do
                        LibPETSc.TSSetFromOptions(petsclib, ts)
                        any(o -> _names_option(o, "ts_view"), effective_options) &&
                            _open_ts_view(petsclib, something(comm, MPI.COMM_SELF))
                    end
                    # Set after the options, as -ts_monitor_cancel removes every monitor set before.
                    LibPETSc.TSMonitorSet(petsclib, ts, ptrs.monitor, ctxptr)
                catch e
                    e isa LibPETSc.PetscError || rethrow()
                    throw(
                        ArgumentError(
                            "PETSc refused the options $(repr(alg.petsc_options)) with " *
                                "PetscError($(e.code)); a value may be missing or not one " *
                                "PETSc knows, and PETSc's message is printed above",
                        ),
                    )
                end
            else
                LibPETSc.TSSetFromOptions(petsclib, ts)
                LibPETSc.TSMonitorSet(petsclib, ts, ptrs.monitor, ctxptr)
            end
            # The integrator resets PETSc's step limit from maxiters before each step.
            limit = LibPETSc.TSGetMaxSteps(petsclib, ts)
            limit == _maxsteps(ctx.maxiters) || (ctx.maxiters = Int(limit))
            # Set after the options, so PETSc runs with the tolerances `_option_tol` read.
            _set_tolerances!(h, h.abstol, h.reltol)
            # An option can change the type or subtype, so refuse on what PETSc runs.
            chosen = LibPETSc.TSGetType(petsclib, ts)
            alg isa Union{TSBasicSymplectic, TSAlpha2} && chosen != _ts_type(alg) && throw(
                ArgumentError(
                    "$(nameof(typeof(alg))) runs PETSc's `$(_ts_type(alg))`, so an option " *
                        "cannot change it to `$chosen`",
                ),
            )
            alg isa TSMPRK && chosen == "glle" && throw(
                ArgumentError(
                    "TSMPRK takes its steps one at a time, and PETSc runs `glle` only as a " *
                        "whole solve, so an option cannot change it to `glle`",
                ),
            )
            alg isa TSBasicSymplectic && _set_kicks!(ctx.f!, _symplectic_type(petsclib, ts))
            chosen != _ts_type(alg) && haskey(_NEEDS_OTHER_SETUP, chosen) && throw(
                ArgumentError(
                    "PETScDiffEq cannot drive `$chosen`, which $(_NEEDS_OTHER_SETUP[chosen])",
                ),
            )
            _uses_ifunction(alg) && chosen in _EXPLICIT_ONLY && throw(
                ArgumentError(
                    "`$chosen` is an explicit PETSc type, so it needs " *
                        "`TSGeneric(\"$chosen\"; explicit = true)` rather than an option",
                ),
            )
            !_uses_ifunction(alg) && chosen == "eimex" && throw(
                ArgumentError(
                    "`eimex` is an implicit PETSc type and integrates to zero from the " *
                        "right-hand side alone; use `TSGeneric(\"eimex\")` or `TSImplicit(\"eimex\")`",
                ),
            )
            !_uses_ifunction(alg) && chosen != _ts_type(alg) && !(chosen in _EXPLICIT_ONLY) &&
                throw(
                ArgumentError(
                    "`$chosen` is an implicit PETSc type, so it needs an implicit algorithm " *
                        "such as `TSGeneric(\"$chosen\")` rather than an option on an " *
                        "explicit algorithm",
                ),
            )
            distributable = alg isa Union{TSBasicSymplectic, TSAlpha2} ? (_ts_type(alg),) :
                _uses_ifunction(alg) ? _DISTRIBUTED_IMPLICIT :
                alg isa TSMPRK ? ("mprk", _EXPLICIT_ONLY...) : _EXPLICIT_ONLY
            comm === nothing && dm === nothing || chosen in distributable || throw(
                ArgumentError(
                    "`$chosen` cannot run $(dm === nothing ? _NOT_SELF : _WITH_DM) when an " *
                        "option picks it for $(nameof(typeof(alg))); only " *
                        "$(join(distributable, ", ")) can",
                ),
            )
            _refuse_span_options(petsclib, ts, t0, _max_time(tf))
            running = _running_name(petsclib, ts)
            _refuse_method(running, has_mass, has_jac, is_split, is_dae)
            if running in ("alpha", "alpha2")
                snes_type = _snes_type(petsclib, ts.ptr)
                snes_type in ("ksponly", "ksptransposeonly") && throw(
                    ArgumentError(
                        "PETSc's `$running` forms each step's velocity while evaluating " *
                            "its residual, which `-snes_type $snes_type` never does at " *
                            "its solution, so every step would start from a stale " *
                            "velocity; use the default Newton solve",
                    ),
                )
            end
            if chosen == "irk" && dm !== nothing
                _irk_on_dm!(h, N, ptrs.dm_ijacobian, ctxptr)
            elseif chosen == "irk" && comm !== nothing
                _irk_on_petsc_split!(h, N, rows, cols, ptrs.sparse_ijacobian, ctxptr)
            end
            # PETSc's IRK needs an AIJ Jacobian, even when picked by an option.
            if chosen == "irk" && has_jac && !uses_sparse_jac && !dm_jac
                PETScCompat.destroy!(h.jac_mat)
                h.jac_mat = PETScCompat.PetscMat(petsclib, n, n, n)
                LibPETSc.TSSetIJacobian(
                    petsclib, ts, h.jac_mat, h.jac_mat, ptrs.ijacobian, ctxptr,
                )
            end
            # PETSc's default LU cannot factor IRK's Kronecker-product stage matrix.
            if chosen == "irk" &&
                    (dense_lu || banded_lu || !any(o -> _names_option(o, "pc_type"), effective_options))
                _set_pc_type!(petsclib, ts, "pbjacobi")
                (dense_lu || banded_lu) && _set_ksp_type!(petsclib, ts, "gmres")
            elseif small_lu
                _use_small_lu!(
                    h, n, _snes_type(petsclib, ts.ptr) in ("ksponly", "ksptransposeonly"),
                )
            elseif dense_lu && _snes_type(petsclib, ts.ptr) in ("ksponly", "ksptransposeonly")
                # Without a Newton norm to see it, only GMRES's residual norm catches a NaN
                # right-hand side, so that a smaller step is tried.
                _set_pc_type!(petsclib, ts, "ilu")
                _set_ksp_type!(petsclib, ts, "gmres")
            end
            # Only valid once TSSetFromOptions has reached the linear solve.
            h.pivot_raises = _pivot_raises(petsclib, ts) ||
                _option_flag(effective_options, "ts_error_if_step_fails")
            _count_solves!(petsclib, ts.ptr, ctx, ctxptr)
            adapt_type = LibPETSc.TSAdaptGetType(petsclib, LibPETSc.TSGetAdapt(petsclib, ts))
            haskey(_ADAPT_NEEDS_SETUP, adapt_type) && throw(
                ArgumentError(
                    "PETScDiffEq cannot drive `-ts_adapt_type $adapt_type`, which " *
                        "$(_ADAPT_NEEDS_SETUP[adapt_type]); use `basic`, `dsp` or `none`",
                ),
            )
            fixed = adapt_type == "none"
            h.fixed = fixed
            # An option that picked a linear solve the setup above did not foresee keeps the
            # default solver.
            if banded_lu && !banded_linear && chosen != "irk" &&
                    (running == "rosw" || _snes_type(petsclib, ts.ptr) in ("ksponly", "ksptransposeonly"))
                _set_pc_type!(petsclib, ts, "ilu")
                _set_ksp_type!(petsclib, ts, "gmres")
            end
            adapts = _adapts(running)
            # PETSc's theta types give `basic` and `dsp` an error estimate, though they default to `none`.
            if !fixed && running in ("beuler", "cn", "theta")
                adapt_type in ("basic", "dsp") || throw(
                    ArgumentError(
                        "`$running` has no error estimate for `-ts_adapt_type $adapt_type`; " *
                            "use `basic` or `dsp`",
                    ),
                )
                adapts = true
            end
            # PETSc's adaptors throw after the first step when the method has no estimate;
            # theta's types estimate on their own (#491).
            adapts === false && !fixed &&
                first(split(running)) in ("rk", "rosw", "arkimex", "irk") && throw(
                ArgumentError(
                    "`$running` has no embedded error estimate in PETSc, so " *
                        "`-ts_adapt_type $adapt_type` cannot choose its steps; use " *
                        "`-ts_adapt_type none` with `dt`, or a method that has one",
                ),
            )
            # glle reports `none` but steps with its own controller unless an option sets
            # `-ts_adapt_type`, of which it takes only `none`.
            adapting = !fixed || running == "glle" &&
                !any(o -> _names_option(o, "ts_adapt_type"), effective_options)
            dt_option = any(effective_options) do o
                _names_petsc_option(petsclib, o, "ts_dt")
            end
            if !dt_given && !dt_option && !((adaptive || adapting) && adapts === true)
                throw(
                    ArgumentError(
                        "PETScDiffEq needs `dt` unless the solve adapts on an error estimate " *
                            "it knows about, which `$running` with `adaptive = $adaptive` " *
                            "does not",
                    ),
                )
            end
            if !dt_given && !dt_option && fixed
                throw(
                    ArgumentError(
                        "PETScDiffEq needs `dt` here: PETSc will step this solve at a fixed " *
                            "size, since the method has no embedded error estimate or " *
                            "`-ts_adapt_type none` is set",
                    ),
                )
            end
            if (reltol !== nothing || abstol !== nothing) && adapts === false
                push!(
                    setup_warnings,
                    "`$running` has no embedded error estimate in PETSc, so it steps at " *
                        "the requested dt and ignores reltol/abstol",
                )
                @warn setup_warnings[end]
            end
            ctx.dtmin = _floor(R, dtmin, force_dtmin, adapting && adapts !== false)
            ctx.retry_fp = !fixed && (comm === nothing || !_uses_ifunction(alg)) &&
                adapts !== false
            if ctx.dtmin > 0 || ctx.unstable !== nothing || comm !== nothing
                _set_post_step!(petsclib, ts, ctx)
            end
            fixed || !_uses_ifunction(alg) ||
                _retry_failed_solves!(petsclib, ts, ctx, ptrs.stage_check, effective_options)
            # PETSc's Newton forms a Jacobian at every iteration. From BDF's extrapolated guess
            # one per solve, formed again after five iterations, takes about the same steps; a
            # fixed step cannot retry a solve that fails, so it keeps one per iteration.
            !fixed && running == "bdf" &&
                !any(o -> _names_option(o, "snes_lag_jacobian"), effective_options) &&
                _set_jacobian_lag!(petsclib, _snes(petsclib, ts.ptr), 5)
            if !fixed && !_uses_ifunction(alg)
                # PETSc 3.25 renames -ts_max_reject; the pushed options are the only source.
                raised = any(effective_options) do o
                    any(n -> _names_option(o, n), _MAX_REJECT_OPTIONS)
                end
                if raised
                    _set_stage_check!(petsclib, ts, ctx, ptrs.attempt_check)
                else
                    # A TSStep makes at most PETSc's default 11 attempts, so the check, which
                    # runs at every stage, is installed only once maxiters is that close.
                    ctx.attempt_margin = 13
                end
            end
            !fixed && chosen == "rk" && _set_trial_restart!(petsclib, ts, ctx, true)
            ctx.linear = _uses_ifunction(alg) &&
                _snes_type(petsclib, ts.ptr) in ("ksponly", "ksptransposeonly")
            if running != ctx.alg_name
                ctx.hermite = !has_mass && !is_dae
                ctx.interpolates = nothing
                ctx.alg_name = running
            end
            ctx.adapts = adapts
            tableau = _tableau_name(petsclib, ts, running)
            if _implicit_first_stage(tableau)
                ctx.interpolates = false
                _exact_final_time(petsclib, ts) == LibPETSc.TS_EXACTFINALTIME_INTERPOLATE && throw(
                    ArgumentError(
                        "`-ts_exact_final_time interpolate` takes the final state from " *
                            "PETSc's interpolant, which for `$tableau` starts from its " *
                            "implicit first stage rather than the step's start; use `matchstep`",
                    ),
                )
            end
            ctx.hermite && (ctx.restep = _restep_tableau(petsclib, ts, running))
            estimates = !dt_given && !dt_option
            dt_args = (
                is_dae, has_mass, dtmin, abstol, reltol, dtmax, user_f1, user_f2, running,
            )
            est_calls = [0, 0]
            if estimates
                dt = _first_dt(
                    h, dt_args..., R(prob.tspan[1]), t0, tf, tstops, u0, p, est_calls,
                )
                ctx.nf += est_calls[1]
                ctx.nf2 += est_calls[2]
                _hand_step!(h, dt, dtmin, force_dtmin)
            end
            _cap_step!(petsclib, ts, fixed)
            if comm === nothing && dm === nothing && tf != -1 && _reusable(running, is_split) &&
                    !any(_stops_reuse, effective_options)
                h.again = (;
                    alg, initializealg, dt = dt_given ? dt : nothing, dtmin, dtmax, force_dtmin,
                    save_args, dt_args, estimates, est_calls, step_limit, hook = Ref{Any}(nothing),
                    warnings = setup_warnings, dense_saveat, verbose,
                    dt0 = LibPETSc.TSGetTimeStep(petsclib, ts),
                )
            end
        end
    catch
        _destroy!(h)
        rethrow()
    end
    return h
end

_attempts(ctx, pl, ts) = Int(LibPETSc.TSGetStepNumber(pl, ts)) +
    Int(LibPETSc.TSGetStepRejections(pl, ts)) + ctx.nreject + ctx.nfail

# PETSc counts a failed solve as a rejected step too, as OrdinaryDiffEq does for Rosenbrock.
function _read_stats(h::TSHandles)
    pl, ts, ctx = h.petsclib, h.ts, h.ctx
    fails = Int(LibPETSc.TSGetSNESFailures(pl, ts))
    nsteps = Int(LibPETSc.TSGetStepNumber(pl, ts))
    nreject = Int(LibPETSc.TSGetStepRejections(pl, ts)) - fails + ctx.nreject
    nfail = fails + ctx.nfail
    ctx.linear && ((nreject, nfail) = (nreject + nfail, 0))
    return (
        reason = LibPETSc.TSGetConvergedReason(pl, ts),
        nsteps = nsteps,
        nreject = nreject,
        # A Rosenbrock method runs no Newton iteration; PETSc counts each stage's linear solve.
        nnonliniter = startswith(ctx.alg_name, "rosw") ? 0 :
            Int(LibPETSc.TSGetSNESIterations(pl, ts)) + ctx.nits,
        nnonlinfail = nfail,
        iter = nsteps + nreject + nfail,
    )
end

const _NORM_FLOOR = sqrt(floatmin(Float32))

_maxabs(u, ::Nothing) = mapreduce(abs, max, u; init = 0.0f0)
_maxabs(u, comm::MPI.Comm) = MPI.Allreduce(_maxabs(u, nothing), max, comm)

_tiny(u, comm) = 0 < _maxabs(u, comm) < _NORM_FLOOR

_underflows(::TSHandles{<:Any, <:Any, Float64}, alg, uend, retcode) = false
_underflows(h::TSHandles{<:Any, <:Any, Float32}, alg, uend, retcode) =
    _uses_ifunction(alg) && _tiny(uend, h.ctx.comm) &&
    (_tiny(h.u0, h.ctx.comm) || retcode != SciMLBase.ReturnCode.Success)

_saves_early_end(h::TSHandles, tend, tol) =
    h.end_saveat === nothing || any(s -> abs(s - tend) <= tol, h.end_saveat)

function _assemble(
        prob, alg, h::TSHandles, tend, uend, st, kwargs, verbose = get(kwargs, :verbose, true),
    )
    ctx = h.ctx
    tf, t0, tol = h.tf, h.t0, _near(h.tf, ctx.tbound)
    # -ts_exact_final_time interpolate reports a point past tf mid-sequence.
    keep = findall(t -> t <= tf + tol, ctx.ts)
    if length(keep) != length(ctx.ts)
        ctx.ts = ctx.ts[keep]
        ctx.us = ctx.us[keep]
        ctx.dense && (ctx.dus = ctx.dus[keep])
    end
    early = tend < tf - tol
    if h.save_end && (
            isempty(ctx.ts) ||
                ctx.ts[end] < tend - tol && (!early || _saves_early_end(h, tend, tol)) ||
                !early &&
                _anywhere(ctx.comm, ctx.ts[end] <= tend + tol && ctx.us[end] != _saved(ctx, uend))
        )
        if !isempty(ctx.ts) && abs(ctx.ts[end] - tend) <= tol
            pop!(ctx.ts)
            pop!(ctx.us)
            ctx.dense && pop!(ctx.dus)
        end
        _record!(ctx, tend, uend)
    end
    # A zero span's point at tf is its start, which save_start keeps.
    # A callback's own saves at tf stay, as only the step's end point is dropped.
    # A saveat time a few ulps from t0 or tf is saved at that time, so it is not the step's.
    drop = 0 < ctx.loose <= length(ctx.ts) && abs(ctx.ts[ctx.loose] - tf) <= tol ?
        ctx.loose : length(ctx.ts) != ctx.kept ? length(ctx.ts) : 0
    if !h.save_end && t0 != tf && drop > 0 && abs(ctx.ts[drop] - tf) <= tol &&
            !insorted(ctx.ts[drop], ctx.saveat)
        deleteat!(ctx.ts, drop)
        deleteat!(ctx.us, drop)
        ctx.dense && deleteat!(ctx.dus, drop)
    end
    # Only a start point the setup recorded is dropped; a callback's save at t0 stays.
    if ctx.save_start && !h.save_start && length(ctx.ts) > 1 &&
            abs(ctx.ts[1] - t0) <= _near(t0, ctx.tbound) && !insorted(ctx.ts[1], ctx.saveat)
        popfirst!(ctx.ts)
        popfirst!(ctx.us)
        ctx.dense && popfirst!(ctx.dus)
    end

    finite = _everywhere(ctx.comm, all(isfinite, uend))
    retcode = if !finite || h.stopped == PETSC_ERR_FP || ctx.unstable_hit
        SciMLBase.ReturnCode.Unstable
    elseif tend >= tf - tol
        SciMLBase.ReturnCode.Success
    elseif st.iter >= ctx.maxiters
        SciMLBase.ReturnCode.MaxIters
    elseif st.reason == LibPETSc.TS_DIVERGED_NONLINEAR_SOLVE
        SciMLBase.ReturnCode.ConvergenceFailure
    elseif ctx.dt_too_small || st.reason == LibPETSc.TS_DIVERGED_STEP_REJECTED
        SciMLBase.ReturnCode.DtLessThanMin
    else
        SciMLBase.ReturnCode.Failure
    end
    t_end = _user_t(h.tdir, tend)
    if ctx.stuck !== nothing
        _ends_early(alg, last(ctx.stuck), verbose, first(ctx.stuck))
    elseif retcode == SciMLBase.ReturnCode.MaxIters
        _ends_early(alg, "it reached `maxiters` at t = $t_end", verbose, :max_iters)
    elseif retcode == SciMLBase.ReturnCode.DtLessThanMin
        _ends_early(
            alg, "its next step is below `dtmin` = $(ctx.dtmin) at t = $t_end", verbose,
            :dt_min_unstable,
        )
    end
    if h.jac_mat !== nothing && h.ad_calls === nothing && st.nsteps > 0 && ctx.njacs == 0
        @warn "`$(_ts_type(alg))` took $(st.nsteps) steps without ever calling the " *
            "Jacobian this package gave PETSc, so it is not solving implicitly and the " *
            "result should not be trusted; an explicit PETSc type needs `explicit = true`"
    end
    _underflows(h, alg, uend, retcode) && @warn "`$(_warn_name(alg))` ended in PETSc's " *
        "single-precision build on a state whose entries are all below " *
        "$(Float32(_NORM_FLOOR)) in size, where that build's vector norms underflow to " *
        "zero, so its Newton iteration can stop without moving the state, whether it " *
        "reports success or fails. Rescale the problem, or give it a Float64 span to solve " *
        "it in double precision"
    stats = SciMLBase.DEStats(
        _nf(h), ctx.nf2, -1, ctx.nsolve, ctx.njacs, st.nnonliniter, st.nnonlinfail, -1, -1,
        ctx.ncondition, st.nsteps, st.nreject, 0.0,
    )
    ts, dus = _user_time(h)
    return SciMLBase.build_solution(
        prob, alg, ts, ctx.us; retcode = retcode, stats = stats,
        dense = ctx.dense, interp = _interp(ctx, ts, dus),
        saved_subsystem = _saved_subsystem(prob, ctx),
        calculate_error = get(kwargs, :calculate_error, true),
        timeseries_errors = get(kwargs, :timeseries_errors, true),
        dense_errors = get(kwargs, :dense_errors, false),
    )
end

# Every option PETSc 3.22 and 3.25 read as a viewer or monitor contains one of these.
const _VIEWER_WORDS = (
    "view", "monitor", "converged_reason", "converged_rate", "test", "compare", "estimate",
    "eigenvalues", "singularvalues", "residual", "draw", "saws", "display", "plot", "help",
    "adapt_error", "extrude", "forest",
)
_viewer_option(opt) =
    startswith(opt, "-") && (name = _option_name(opt); any(w -> occursin(w, name), _VIEWER_WORDS))

# PETSc reads these from its global options alone, or only beside a deprecated name.
const _UNREAD_OPTIONS = ("options_left", "options_suppress_deprecated_warnings")

# PETSc drops a name it does not know without a word, and `-options_left` reports only on its
# global options, so once the solve has read what it reads the user's unread ones are named.
function _warn_unread_options(h::TSHandles)
    (h.opts === nothing || h.destroyed) && return nothing
    given = sort!(String[String(key) for key in keys(PETSc.parse_options(h.user_options))])
    filter!(name -> !(lowercase(name) in _UNREAD_OPTIONS), given)
    isempty(given) && return nothing
    pl, n = h.petsclib, Ref{_PetscInt}(0)
    names, values = Ref{Ptr{Ptr{Cchar}}}(C_NULL), Ref{Ptr{Ptr{Cchar}}}(C_NULL)
    # PETSc replaces a deprecated name it reads with the new one, so only held names count.
    _check_code(
        ccall(
            _symbol(pl, :PetscOptionsLeftGet), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{_PetscInt}, Ptr{Ptr{Ptr{Cchar}}}, Ptr{Ptr{Ptr{Cchar}}}),
            h.opts.ptr, n, names, values,
        ),
    )
    left = Set(lowercase(unsafe_string(unsafe_load(names[], i))) for i in 1:n[])
    _check_code(
        ccall(
            _symbol(pl, :PetscOptionsLeftRestore), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{_PetscInt}, Ptr{Ptr{Ptr{Cchar}}}, Ptr{Ptr{Ptr{Cchar}}}),
            h.opts.ptr, n, names, values,
        ),
    )
    here = Bool[lowercase(name) in left for name in given]
    # A rank outside a sub-communicator, as telescope's, never reads that solver's options.
    comm = h.ctx.comm
    flags = comm === nothing ? here : MPI.Allreduce(here, &, comm)
    unread = ["-" * name for (name, f) in zip(given, flags) if f]
    isempty(unread) && return nothing
    list = join(unread, ", ")
    it = length(unread) == 1 ? "it" : "they"
    @warn "PETSc never read $list from `petsc_options`, so $it had no effect on this " *
        "solve; PETSc ignores a name it does not know, and the options of a type or " *
        "object the solve does not use" maxlog = 1 _id = Symbol(:unread, list)
    return nothing
end

# TSSolve opens the -ts_view viewer only after its last step, which a viewer that cannot
# open would then lose, so it is opened once here, where the options are refused.
function _open_ts_view(pl, comm)
    viewer, format = Ref{Ptr{Cvoid}}(C_NULL), Ref{Cint}(0)
    set = Ref{LibPETSc.PetscBool}(LibPETSc.PETSC_FALSE)
    _check_code(
        ccall(
            _symbol(pl, :PetscOptionsCreateViewer), _Err,
            (
                MPI.API.MPI_Comm, Ptr{Cvoid}, Ptr{Cchar}, Cstring, Ptr{Ptr{Cvoid}}, Ptr{Cint},
                Ptr{LibPETSc.PetscBool},
            ),
            comm, C_NULL, C_NULL, "-ts_view", viewer, format, set,
        ),
    )
    viewer[] == C_NULL ||
        _check_code(ccall(_symbol(pl, :PetscViewerDestroy), _Err, (Ptr{Ptr{Cvoid}},), viewer))
    return nothing
end

# Block Jacobi and SNES's colouring read their options when first set up, inside the solve.
function _with_options(f::F, h::TSHandles) where {F}
    push!(h.opts)
    try
        return _with_viewers(f, h)
    finally
        pop!(h.opts)
    end
end

# Solves in progress that turned PETSc's viewers off while the caller had them on.
const VIEWERS_HIDDEN = Ref(0)

# Without a viewer option set, every viewer lookup PETSc makes in a solve finds nothing, so
# a quiet solve skips them; a solve nested in one turns them back on for its own options.
function _with_viewers(f::F, h::TSHandles) where {F}
    pl = h.petsclib
    hide = h.quiet && !_viewers_off(pl)
    hide || !h.quiet && VIEWERS_HIDDEN[] > 0 || return f()
    LibPETSc.PetscOptionsPushCreateViewerOff(
        pl, hide ? LibPETSc.PETSC_TRUE : LibPETSc.PETSC_FALSE,
    )
    VIEWERS_HIDDEN[] += hide
    try
        return f()
    finally
        VIEWERS_HIDDEN[] -= hide
        LibPETSc.PetscOptionsPopCreateViewerOff(pl)
    end
end

_viewers_off(pl) = LibPETSc.PetscOptionsGetCreateViewerOff(pl) != LibPETSc.PETSC_FALSE

function _object_type(pl, obj)
    name = Ref{Ptr{Cchar}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :PetscObjectGetType), _Err, (Ptr{Cvoid}, Ptr{Ptr{Cchar}}), obj, name,
        ),
    )
    return name[] == C_NULL ? "" : unsafe_string(name[])
end

# Whether PETSc's `solver`, or any when it is `nothing`, supports an `mtype` matrix, and
# whether it makes this factorization of one.
function _factors(pl, solver, mtype, ftype)
    supports, create = Ref(LibPETSc.PETSC_FALSE), Ref{Ptr{Cvoid}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :MatSolverTypeGet), _Err,
            (
                Cstring, Cstring, LibPETSc.MatFactorType, Ptr{LibPETSc.PetscBool},
                Ptr{LibPETSc.PetscBool}, Ptr{Ptr{Cvoid}},
            ),
            something(solver, Cstring(C_NULL)), mtype, ftype, C_NULL, supports, create,
        ),
    )
    return supports[] == LibPETSc.PETSC_TRUE, create[] != C_NULL
end

const _FACTOR_PCS = Dict(
    "lu" => LibPETSc.MAT_FACTOR_LU, "cholesky" => LibPETSc.MAT_FACTOR_CHOLESKY,
    "ilu" => LibPETSc.MAT_FACTOR_ILU, "icc" => LibPETSc.MAT_FACTOR_ICC,
)

# The type of the KSP's own preconditioner, of the matrix it is given, and the solver it
# factors with, if it names one.
function _top_pc(pl, ts)
    ksp, pc = Ref{LibPETSc.CKSP}(C_NULL), Ref{Ptr{Cvoid}}(C_NULL)
    set, P, name = Ref(LibPETSc.PETSC_FALSE), Ref{Ptr{Cvoid}}(C_NULL), Ref{Ptr{Cchar}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :SNESGetKSP), _Err, (LibPETSc.CSNES, Ptr{LibPETSc.CKSP}),
            _snes(pl, ts.ptr), ksp,
        ),
    )
    _check_code(
        ccall(_symbol(pl, :KSPGetPC), _Err, (LibPETSc.CKSP, Ptr{Ptr{Cvoid}}), ksp[], pc),
    )
    # PCGetOperators would create a matrix that is not set.
    _check_code(
        ccall(
            _symbol(pl, :PCGetOperatorsSet), _Err,
            (Ptr{Cvoid}, Ptr{LibPETSc.PetscBool}, Ptr{LibPETSc.PetscBool}), pc[], C_NULL, set,
        ),
    )
    set[] == LibPETSc.PETSC_TRUE || return "", "", nothing
    _check_code(
        ccall(
            _symbol(pl, :PCGetOperators), _Err, (Ptr{Cvoid}, Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}}),
            pc[], C_NULL, P,
        ),
    )
    pc_type = _object_type(pl, pc[])
    haskey(_FACTOR_PCS, pc_type) && _check_code(
        ccall(
            _symbol(pl, :PCFactorGetMatSolverType), _Err, (Ptr{Cvoid}, Ptr{Ptr{Cchar}}),
            pc[], name,
        ),
    )
    return pc_type, _object_type(pl, P[]), name[] == C_NULL ? nothing : unsafe_string(name[])
end

# PETSc takes a solver that cannot handle the Jacobian's matrix type and fails in the first
# linear solve with a bare code. Its message for the first error says when that was the cause.
function _refuse_matrix_type(e, h)
    e isa LibPETSc.PetscError || return nothing
    pl, text, why = h.petsclib, Ref{Ptr{Cchar}}(C_NULL), Ref{Ptr{Cchar}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :PetscErrorMessage), _Err, (_Err, Ptr{Ptr{Cchar}}, Ptr{Ptr{Cchar}}),
            e.code, text, why,
        ),
    )
    why = why[] == C_NULL ? "" : rstrip(unsafe_string(why[]), '.')
    named = match(
        r"^MatSolverType (\S+) does not support (?:factorization type (\S+) for )?matrix type (\S+)$",
        why,
    )
    unnamed = match(
        r"^Could not locate a solver type for factorization type (\S+) and matrix type (\S+)$",
        why,
    )
    graph = match(r"^No method creategraph for Mat of type (\S+)$", why)
    if e.code == PETSC_ERR_MISSING_FACTOR && named !== nothing
        solver, ftype, mtype, gamg = String(named[1]), named[2], named[3], false
    elseif e.code == PETSC_ERR_MISSING_FACTOR && unnamed !== nothing
        solver, ftype, mtype, gamg = nothing, unnamed[1], unnamed[2], false
    elseif e.code == PETSC_ERR_SUP && graph !== nothing
        solver, ftype, mtype, gamg = nothing, nothing, graph[1], true
    elseif e.code == PETSC_ERR_USER && why == "Require AIJ matrix"
        solver, ftype, mtype, gamg = nothing, nothing, nothing, true
    elseif occursin(
            r"^(Could not locate solver type|Unknown or unregistered type|Unable to find requested PC type)",
            why,
        )
        # Values PETSc checks only when the first step sets up the preconditioner.
        throw(ArgumentError("PETSc could not set up the linear solver from the options: $why"))
    else
        return nothing
    end
    pc_type, jtype, pc_solver = _top_pc(pl, h.ts)
    # The message is about the Jacobian only when the KSP's own preconditioner failed on it.
    own = something(mtype, jtype) == jtype && (
        gamg ? pc_type == "gamg" :
            haskey(_FACTOR_PCS, pc_type) && solver == pc_solver &&
            something(ftype, uppercase(pc_type)) == uppercase(pc_type)
    )
    own || throw(ArgumentError("PETSc's linear solver cannot take a matrix it was given: $why"))
    # GAMG builds its graph from an AIJ matrix only.
    aij = gamg || last(_factors(pl, solver, "seqaij", _FACTOR_PCS[pc_type]))
    hint = jtype == "seqdense" && aij ?
        "; with a sparse `jac_prototype` that matrix is `seqaij`, which this solver supports" : ""
    throw(
        ArgumentError(
            "PETSc's linear solver cannot take the `$jtype` matrix that holds this solve's " *
                "Jacobian: $why$hint",
        ),
    )
end

# Under a distributed comm the error is returned, to raise once the ranks agree on who threw.
function _run!(f::F, h::TSHandles) where {F}
    ctx = h.ctx
    GC.@preserve ctx begin
        try
            _quiet_errors(() -> _with_options(f, h), h)
        catch e
            if ctx.comm === nothing
                ctx.err === nothing && !_failed_step(e, h) &&
                    (_refuse_matrix_type(e, h); rethrow())
            elseif !_failed_step(e, h)
                return e
            end
            h.stopped = e.code
        end
    end
    return nothing
end

"""
    PETScDiffEq.reusing(f)

Call `f()`, letting each `solve` made meanwhile start again on the PETSc objects of an
earlier solve instead of building and destroying its own, when the two differ only in
`u0`, `p` or `tspan`. Results are the same as without it. An `EnsembleProblem` solved with
`EnsembleSerial()` or `EnsembleThreads()` does this already; use it around a loop of solves
such as a parameter sweep or a fit:

```julia
sols = PETScDiffEq.reusing() do
    [solve(remake(prob; p = p), TSRosW()) for p in ps]
end
```

The objects are freed when the outermost `reusing` returns. Solves made by other tasks
while `f` runs may reuse them too. A solve is made as before when it has a callback,
`tstops`, `isoutofdomain` or a Float32 clock, runs over a communicator or a DM, has a state
that is not a real `Array`, uses a method `reinit!` cannot reuse, or passes an option whose
PETSc state outlives a solve, as `-snes_lag_jacobian`, `-ts_time_span` and `-ts_monitor` do;
one whose `f`, mass matrix, Jacobian sparsity, algorithm or keywords differ from every kept
solve's starts anew.
"""
function reusing(f)
    _locked(() -> (REUSERS[] += 1))
    try
        return f()
    finally
        _locked() do
            (REUSERS[] -= 1) == 0 && _drop_kept!()
        end
    end
end

const REUSERS = Ref(0)
# Newest first; read and changed only under PETSC_LOCK.
const KEPT_HANDLES = Any[]
const _MAX_KEPT = 4

struct _Kept
    h::Any
    prob::Any
    alg::Any
    kwargs::Any
    snap::Any
end

# What the setup may have copied from the problem; u0, du0, p and tspan are given again.
_held_parts(prob) = Tuple(
    getfield(prob, k) for k in fieldnames(typeof(prob)) if !(k in (:u0, :du0, :tspan, :p))
)

const _Walked = Union{SciMLBase.AbstractSciMLFunction, AnyPETScTS}

_snap(x::AbstractArray) = deepcopy(x)
_snap(x::Union{Tuple, NamedTuple}) = map(_snap, x)
_snap(x::Base.Pairs) = _snap(values(x))
_snap(x::SciMLBase.CallbackSet) = (x, map(c -> collect(Any, c), _callback_lists(x)))
_callback_lists(x::SciMLBase.CallbackSet) = (x.continuous_callbacks, x.discrete_callbacks)
_snap(x::_Walked) = (x, ntuple(i -> _snap_field(x, i), nfields(x)))
_snap(x) = x

# A copy of `x` taken earlier, compared by value for arrays and by identity otherwise.
_same(s, x::SparseMatrixCSC) = s isa SparseMatrixCSC && typeof(s) === typeof(x) &&
    size(s) == size(x) && s.colptr == x.colptr && s.rowval == x.rowval &&
    isequal(s.nzval, x.nzval)
_same(s, x::AbstractArray) = typeof(s) === typeof(x) && size(s) == size(x) && isequal(s, x)
_same(s, x::Union{Tuple, NamedTuple}) = s isa Union{Tuple, NamedTuple} &&
    keys(s) == keys(x) && all(i -> _same(s[i], x[i]), keys(x))
_same(s, x::Base.Pairs) = _same(s, values(x))
# Newer SciMLBase gives each problem its own empty CallbackSet, of vectors.
_same(s, x::SciMLBase.CallbackSet) = s isa Tuple && typeof(s[1]) === typeof(x) &&
    all(zip(s[2], _callback_lists(x))) do (a, b)
    length(a) == length(b) && all(splat(===), zip(a, b))
end
_same(s, x::_Walked) = s isa Tuple && typeof(s[1]) === typeof(x) &&
    all(i -> _same_field(s[2][i], x, i), 1:nfields(x))
# SciMLBase wraps f anew for each solve.
_same(s, x) = s === x || SciMLBase.unwrapped_f(s) === SciMLBase.unwrapped_f(x)

# Only a prototype's structure reaches the setup, and solves may write values into it.
# A SplitFunction's `_func_cache` is scratch for calling it whole, which the setup never does.
# Initialization reads the problem it is given, at setup and on reuse alike.
const _UNHELD_FIELDS = (:_func_cache, :initialization_data)
_snap_field(x, i) = fieldname(typeof(x), i) === :jac_prototype ?
    _pattern(getfield(x, i)) : fieldname(typeof(x), i) in _UNHELD_FIELDS ? nothing :
    _snap(getfield(x, i))
_same_field(s, x, i) = fieldname(typeof(x), i) === :jac_prototype ?
    _same_pattern(s, getfield(x, i)) : fieldname(typeof(x), i) in _UNHELD_FIELDS ||
    _same(s, getfield(x, i))

_pattern(J::SparseMatrixCSC) = (size(J), copy(J.colptr), J.rowval[1:SparseArrays.nnz(J)])
_pattern(J::AbstractArray) = (typeof(J), size(J))
# A Bidiagonal's type does not say which side its second band is on.
_pattern(J::LinearAlgebra.Bidiagonal) = (typeof(J), size(J), J.uplo)
_pattern(J) = _snap(J)
_same_pattern(s, J::SparseMatrixCSC) = s isa Tuple{Tuple, Vector, Vector} &&
    s[1] == size(J) && s[2] == J.colptr && s[3] == view(J.rowval, 1:SparseArrays.nnz(J))
_same_pattern(s, J::AbstractArray) = s == (typeof(J), size(J))
_same_pattern(s, J::LinearAlgebra.Bidiagonal) = s == _pattern(J)
_same_pattern(s, J) = _same(s, J)

# An operator mass matrix or prototype can change in place behind an identical object.
_plain_function(f::SciMLBase.AbstractSciMLFunction) =
    all(i -> _plain_function(getfield(f, i)), 1:nfields(f))
_plain_function(::SciMLOperators.AbstractSciMLOperator) = false
_plain_function(_) = true

function _fits(k::_Kept, prob, alg, kwargs)
    typeof(prob) === typeof(k.prob) && typeof(alg) === typeof(k.alg) &&
        typeof(kwargs) === typeof(k.kwargs) || return false
    size(k.prob.u0) == size(prob.u0) || return false
    sign(prob.tspan[2] - prob.tspan[1]) == k.h.tdir || return false
    return _same(k.snap, (_held_parts(prob), alg, values(kwargs)))
end

function _take_kept(prob, alg, kwargs)
    i = findfirst(k -> _fits(k, prob, alg, kwargs), KEPT_HANDLES)
    i === nothing && return nothing
    return popat!(KEPT_HANDLES, i)
end

function _keepable(h, prob, alg, kwargs)
    h.again === nothing && return nothing
    prob.u0 isa Array && _scalar(h) <: Real || return nothing
    prob isa SciMLBase.AbstractDAEProblem && !(prob.du0 isa Union{Nothing, Array}) &&
        return nothing
    prob.f isa SciMLBase.DynamicalODEFunction && return nothing
    _plain_function(prob.f) || return nothing
    return _Kept(h, prob, alg, kwargs, _snap((_held_parts(prob), alg, values(kwargs))))
end

_scalar(::TSHandles{<:Any, <:Any, <:Any, S}) where {S} = S

function _keep!(k::_Kept)
    h = k.h
    h.again.hook[] = pop!(POST_STEP_CTX, h.ts.ptr, nothing)
    haskey(LIVE_HANDLES, h) || (LIVE_HANDLES[h] = (HANDLES_MADE[] += 1))
    pushfirst!(KEPT_HANDLES, k)
    length(KEPT_HANDLES) > _MAX_KEPT && _destroy_kept!(pop!(KEPT_HANDLES))
    return nothing
end

function _destroy_kept!(k::_Kept)
    _destroy!(k.h)
    delete!(LIVE_HANDLES, k.h)
    return nothing
end

function _drop_kept!()
    while !isempty(KEPT_HANDLES)
        _destroy_kept!(pop!(KEPT_HANDLES))
    end
    return nothing
end

# MPRK and basicsymplectic miss tf, Float32 landing refuses short steps,
# isoutofdomain retries steps, and the integrator ends a zero span without a step.
function _solves_by_integrator(
        prob, alg; callback = nothing, tstops = (), d_discontinuities = (),
        isoutofdomain = nothing, kwargs...,
    )
    R = first(_eltypes(prob))
    return !_no_callback(callback) || _late(tstops) || !isempty(tstops) ||
        !isempty(d_discontinuities) || alg isa Union{TSMPRK, TSBasicSymplectic} ||
        isoutofdomain !== nothing || R === Float32 ||
        R(prob.tspan[1]) == R(prob.tspan[2])
end

function _solve_unlocked(
        prob::SupportedProblem, alg::AnyPETScTS;
        callback = nothing, tstops = (), d_discontinuities = (), kwargs...,
    )
    if _solves_by_integrator(prob, alg; callback, tstops, d_discontinuities, kwargs...)
        integ = _init_unlocked(
            prob, alg; callback = callback, tstops = tstops,
            d_discontinuities = d_discontinuities, kwargs...,
        )
        try
            return _solve_integrator_unlocked(integ)
        finally
            _destroy!(integ.h)
        end
    end
    kept = REUSERS[] > 0 ? _take_kept(prob, alg, kwargs) : nothing
    h, new_kept = nothing, false
    if kept !== nothing
        reused = try
            _reuse!(kept.h, prob, (); tssolve = true)
        catch
            _destroy_kept!(kept)
            rethrow()
        end
        reused ? (h = kept.h) : (_destroy_kept!(kept); kept = nothing)
    end
    if h === nothing
        h = _setup(prob, alg; kwargs..., transient = true)
        kept = REUSERS[] > 0 ? _keepable(h, prob, alg, kwargs) : nothing
        new_kept = kept !== nothing
    end
    (h.ctx.unstable !== nothing || h.ctx.dtmin > 0) && _refuse_glle(
        h, prob,
        "which does not stop between steps, so it cannot take `unstable_check` or an " *
            "adaptive `dtmin`",
    )
    ctx, pl = h.ctx, h.petsclib
    # An integrator reads save_on at each save, as OrdinaryDiffEq does; here it holds throughout.
    if get(kwargs, :save_on, true) !== true
        ctx.save_everystep = false
        empty!(ctx.saveat)
    end
    tend, uend, st, retried = h.t0, copy(h.u0), nothing, false
    try
        prob = _with_p(prob, h.ctx.p)
        h.init_failed && return _initial_failure(prob, alg, h, kwargs)
        floor = abs(oftype(h.t0, something(get(kwargs, :dtmin, nothing), 0.0)))
        forced = get(kwargs, :force_dtmin, false) === true
        verbose = get(kwargs, :verbose, true)
        fixed = LibPETSc.TSAdaptGetType(pl, LibPETSc.TSGetAdapt(pl, h.ts)) == "none"
        _match_steps_here!(h; tssolve = true)
        if new_kept
            _with_options(() -> LibPETSc.TSSetUp(pl, h.ts), h)
            _mark_fresh!(h)
        end
        # glle never moves PETSc's previous time, and its loop reads no stop.
        ctx.halt_stalled = ctx.comm === nothing && LibPETSc.TSGetType(pl, h.ts) != "glle"
        if fixed || ctx.halt_stalled
            ctx.halt_nonfinite = fixed
            _set_post_step!(pl, h.ts, ctx)
        end
        raised, failure = false, nothing
        while true
            _release_work_vec!(ctx)
            ctx.own_matchstep && _cut_first_step!(pl, h.ts)
            failure = _run!(h) do
                LibPETSc.TSSolve(pl, h.ts, _solution_vec(h))
            end
            raised = h.stopped != 0
            retried |= raised
            raised && _retry_solve!(h, alg, floor, forced, verbose) || break
        end
        _throw_if_threw!(ctx)
        failure === nothing || throw(failure)
        _warn_unread_options(h)
        h.stopped == 0 || _warn_failed_step(alg, h.stopped, verbose)
        ctx.stalled && _stalled!(h, alg, _user_t(h.tdir, ctx.end_s), verbose)
        # PETSc sets the solve time only when TSSolve returns normally, and a step that
        # raises leaves its rejected trial in the solution vector.
        tend, uend = raised || ctx.stalled ? (ctx.end_s, copy(ctx.end_u)) :
            (LibPETSc.TSGetSolveTime(pl, h.ts), _read_state!(similar(h.u0), ctx, h.u))
        # PETSc's last step can end an ulp off tf, where the integrator lands.
        if tend != h.tf && abs(tend - h.tf) <= _near(h.tf, ctx.tbound)
            isempty(ctx.ts) || ctx.ts[end] != tend || (ctx.ts[end] = h.tf)
            tend = h.tf
        end
        st = _read_stats(h)
    finally
        # A retry can change the TS for later solves, as rosw's unfrozen Jacobian does.
        kept !== nothing && st !== nothing && !retried && ctx.err === nothing || _destroy!(h)
    end
    if h.destroyed
        sol = _assemble(prob, alg, h, tend, uend, st, kwargs)
        ctx.comm === nothing || _throw_if_threw!(ctx)
        return sol
    end
    sol = try
        _assemble(prob, alg, h, tend, uend, st, kwargs)
    catch
        _destroy!(h)
        rethrow()
    end
    SciMLBase.successful_retcode(sol.retcode) ? _keep!(kept) : _destroy!(h)
    return sol
end

_solution_vec(h::TSHandles) = something(h.solution, h.u)

_state_size(h::TSHandles) = something(h.ctx.shape, size(h.u0))

# PETSc's alpha2 weighs the velocity and the position with one tolerance vector of the
# position's length, so a tolerance on `[v; u]` takes the tighter of each pair.
function _fold_second_order(tol, nv)
    tol isa AbstractVector || return tol
    t = collect(tol)
    return min.(view(t, 1:nv), view(t, (nv + 1):(2nv)))
end

function _symplectic_type(pl, ts)
    name = Ref{Ptr{Cchar}}(C_NULL)
    _check_code(
        ccall(
            _symbol(pl, :TSBasicSymplecticGetType), LibPETSc.PetscErrorCode,
            (LibPETSc.CTS, Ptr{Ptr{Cchar}}), ts, name,
        ),
    )
    return unsafe_string(name[])
end

# BDF and theta estimate their error without a DM work vector, so none is left out.
function _dm_clear(pl, ts)
    _check_code(
        ccall(
            _symbol(pl, Val(:PetscPushErrorHandler)), LibPETSc.PetscErrorCode,
            (Ptr{Cvoid}, Ptr{Cvoid}), _symbol(pl, :PetscReturnErrorHandler), C_NULL,
        ),
    )
    try
        return ccall(
            _symbol(pl, :DMClearGlobalVectors), LibPETSc.PetscErrorCode, (Ptr{Cvoid},),
            _ts_dm(pl, ts),
        ) == 0
    finally
        _check_code(ccall(_symbol(pl, Val(:PetscPopErrorHandler)), LibPETSc.PetscErrorCode, ()))
    end
end

function _retryable!(h)
    ctx = h.ctx
    ctx.retry_fp || return false
    h.stopped == PETSC_ERR_FP &&
        return !_threw!(ctx) && (_return_work_vec!(ctx, h.ts) || _dm_clear(h.petsclib, h.ts))
    h.stopped == PETSC_ERR_MAT_LU_ZRPVT || return false
    startswith(ctx.alg_name, "rosw") && _unfreeze_jacobian!(h.petsclib, _snes(h.petsclib, h.ts))
    return true
end

function _stalled!(h, alg, t, verbose)
    pl, ctx = h.petsclib, h.ctx
    LibPETSc.TSSetStepNumber(pl, h.ts, LibPETSc.TSGetStepNumber(pl, h.ts) - 1)
    ctx.nreject += 1
    ctx.unstable_hit = true
    _ends_early(
        alg, "its step fell below the floating point spacing at t = $t", verbose, :dt_epsilon,
    )
    return nothing
end

function _initial_failure(prob, alg, h, kwargs)
    h.save_start && isempty(h.ctx.ts) && _record!(h.ctx, h.t0, h.u0)
    st = try
        _read_stats(h)
    finally
        _destroy!(h)
    end
    sol = _assemble(prob, alg, h, h.t0, copy(h.u0), st, kwargs)
    return SciMLBase.solution_new_retcode(sol, SciMLBase.ReturnCode.InitialFailure)
end

function _retry_solve!(h, alg, floor, forced, verbose)
    ctx, pl = h.ctx, h.petsclib
    _retryable!(h) || return false
    code, h.stopped = h.stopped, 0
    dt, _ = _retry_step(h, ctx.end_s, LibPETSc.TSGetTimeStep(pl, h.ts), floor, forced, code)
    dt === nothing && (_warn_failed_step(alg, code, verbose); return false)
    _attempts(ctx, pl, h.ts) >= ctx.maxiters && return false
    # TSSolve zeroes its counters when it starts on step 0.
    if LibPETSc.TSGetStepNumber(pl, h.ts) == 0
        st = _read_stats(h)
        ctx.nreject, ctx.nits, ctx.nfail = st.nreject, st.nnonliniter, st.nnonlinfail
    end
    _write_state!(h, ctx.end_u)
    ctx.hermite && (ctx.fend = ctx.fstart)
    LibPETSc.TSSetTimeStep(pl, h.ts, dt)
    LibPETSc.TSRestartStep(pl, h.ts)
    return true
end

_refuse_discrete(prob) = prob isa SciMLBase.AbstractDiscreteProblem && throw(
    ArgumentError(
        "PETScDiffEq does not support $(nameof(typeof(prob))); PETSc's TS integrates " *
            "differential equations, not maps",
    ),
)

function SciMLBase.__solve(prob::SupportedProblem, alg::AnyPETScTS; kwargs...)
    _refuse_discrete(prob)
    fixed = _with_fixed_f(prob, alg; kwargs...)
    sol = _locked(() -> _solve_unlocked(fixed, alg; kwargs...))
    # The solution is the caller's, and so is the problem it saves.
    return fixed === prob ? sol :
        Base.inferencebarrier(ConstructionBase.setproperties)(sol, (; prob))
end

SciMLBase.__solve(
    prob::SupportedProblem, alg::AnyPETScTS, ::AbstractVector, ::AbstractVector, ks = nothing;
    kwargs...,
) = SciMLBase.__solve(prob, alg; kwargs...)

# Other ensemble algorithms solve on other processes, which `reusing` does not reach.
SciMLBase.__solve(
    prob::SciMLBase.EnsembleProblem{<:SupportedProblem}, alg::AnyPETScTS,
    ensemblealg::Union{SciMLBase.EnsembleSerial, SciMLBase.EnsembleThreads}; kwargs...,
) = reusing() do
    invoke(
        SciMLBase.__solve,
        Tuple{
            SciMLBase.AbstractEnsembleProblem, SciMLBase.AbstractDEAlgorithm,
            SciMLBase.BasicEnsembleAlgorithm,
        },
        prob, alg, ensemblealg; kwargs...,
    )
end

mutable struct PETScIntegratorOpts{H, R}
    h::H
    adaptive::Bool
    abstol::Any
    reltol::Any
    dtmin::R
    dtmax::R
    verbose::Any
    force_dtmin::Bool
    save_on::Bool
    maxiters::Int
    save_everystep::Bool
    save_start::Bool
    save_end::Bool
    save_discretes::Bool
    dense::Bool
    save_idxs::Union{Nothing, Int, Vector{Int}}
    calck::Bool
    internalnorm::Any
    unstable_check::Any
    isoutofdomain::Any
    callback::Any
    tstops::Vector{R}
    saveat::Vector{R}
    d_discontinuities::Vector{R}
    written::Vector{Symbol}
end

const FIXED_OPTS = (
    :dense, :save_idxs, :calck, :internalnorm, :callback, :tstops, :saveat, :d_discontinuities,
    :written, :force_dtmin,
)

function _setopt_unlocked(o::PETScIntegratorOpts{H, R}, name::Symbol, v) where {H, R}
    h = getfield(o, :h)
    name in FIXED_OPTS && throw(
        ArgumentError("`$name` cannot change on a live integrator; pass it to `init`"),
    )
    name in (:abstol, :reltol) && (v = _flat_tol(v, _state_size(h), name))
    name in (:abstol, :reltol) && _checked_everywhere(h.ctx.comm) do
        _check_tol(v, length(h.u0), name)
        other = getfield(o, name === :abstol ? :reltol : :abstol)
        name === :abstol ? _check_tol_pair(v, other) : _check_tol_pair(other, v)
    end
    name in (:dtmin, :dtmax) && isnan(v) && throw(ArgumentError("`$name` is NaN"))
    name === :dtmax && iszero(v) && throw(ArgumentError("`dtmax` is zero"))
    changed = name === :adaptive && v != getfield(o, :adaptive)
    changed && h !== nothing && !h.destroyed && _check_live_adaptive(h, v)
    setfield!(
        o, name, name in (:dtmin, :dtmax) ? R(v) : name === :maxiters ? _step_limit(v) : v,
    )
    name in getfield(o, :written) || push!(getfield(o, :written), name)
    (h === nothing || h.destroyed) && return v
    pl = h.petsclib
    if name === :abstol || name === :reltol
        _set_tolerances!(h, getfield(o, :abstol), getfield(o, :reltol))
    elseif name === :maxiters
        h.ctx.maxiters = getfield(o, :maxiters)
        LibPETSc.TSSetMaxSteps(pl, h.ts, _maxsteps(h.ctx.maxiters))
    elseif name === :save_everystep
        h.ctx.save_everystep = v
    elseif name === :save_start
        h.save_start = v
    elseif name === :save_end
        h.save_end = v
    elseif name === :unstable_check
        h.ctx.unstable = v
    elseif name === :isoutofdomain
        h.ctx.domain = v
    elseif name === :dtmin && getfield(o, :force_dtmin)
        adapt = LibPETSc.TSGetAdapt(pl, h.ts)
        _, hi = LibPETSc.TSAdaptGetStepLimits(pl, adapt)
        lo = abs(getfield(o, :dtmin))
        LibPETSc.TSAdaptSetStepLimits(pl, adapt, lo, _above(hi, lo))
    elseif name === :dtmin || name === :adaptive
        changed && _set_adaptive!(h, getfield(o, :adaptive))
        h.ctx.dtmin = _floor(
            R, getfield(o, :dtmin), getfield(o, :force_dtmin),
            getfield(o, :adaptive) && h.ctx.adapts !== false,
        )
    elseif name === :dtmax
        adapt = LibPETSc.TSGetAdapt(pl, h.ts)
        lo, _ = LibPETSc.TSAdaptGetStepLimits(pl, adapt)
        hi = abs(getfield(o, :dtmax))
        LibPETSc.TSAdaptSetStepLimits(pl, adapt, lo, isfinite(hi) ? _above(hi, lo) : floatmax(R))
    end
    return v
end

Base.setproperty!(o::PETScIntegratorOpts, name::Symbol, v) =
    _locked(() -> _setopt_unlocked(o, name, v))

function _check_live_adaptive(h::TSHandles, adaptive)
    pl, ctx = h.petsclib, h.ctx
    adapts = ctx.adapts
    adapts === false && !adaptive && return nothing
    why = adapts === false ? "`$(ctx.alg_name)` has no embedded error estimate in PETSc" :
        adapts === nothing ? "PETScDiffEq does not know whether `$(ctx.alg_name)` has an " *
        "error estimate" :
        ctx.alg_name == "alpha2" ? "`alpha2` sets up its error estimate when it starts" :
        any(s -> _names_option(s, "ts_adapt_type"), h.user_options) ?
        "the options pick `-ts_adapt_type`" :
        LibPETSc.TSAdaptGetType(pl, LibPETSc.TSGetAdapt(pl, h.ts)) in ("basic", "none") ?
        nothing : "PETSc runs another TSAdapt"
    why === nothing || throw(
        ArgumentError(
            "`adaptive` cannot change on this live integrator, since $why; pass it to `init`",
        ),
    )
    return nothing
end

# Puts in or takes out what `_setup` installs for an adaptive step.
function _set_adaptive!(h::TSHandles, adaptive::Bool)
    pl, ts, ctx = h.petsclib, h.ts, h.ctx
    ctx.adapts === true || return nothing
    _check_code(
        ccall(
            _symbol(pl, :TSAdaptSetType), LibPETSc.PetscErrorCode, (Ptr{Cvoid}, Cstring),
            LibPETSc.TSGetAdapt(pl, ts), adaptive ? "basic" : "none",
        ),
    )
    h.fixed = !adaptive
    h.switched = true
    implicit = _uses_ifunction(h.alg)
    ctx.retry_fp = adaptive && (ctx.comm === nothing || !implicit)
    ctx.retry_fp || ctx.comm !== nothing || _release_work_vec!(ctx)
    opts = h.user_options
    if implicit
        adaptive ? _retry_failed_solves!(pl, ts, ctx, _callbacks(ctx).stage_check, opts) :
            _retry_failed_solves!(pl, ts, ctx, C_NULL, opts, 1, 10)
    elseif adaptive && any(o -> any(n -> _names_option(o, n), _MAX_REJECT_OPTIONS), opts)
        _set_stage_check!(pl, ts, ctx, _callbacks(ctx).attempt_check)
    else
        ctx.attempt_margin = adaptive ? 13 : -1
        _set_stage_check!(pl, ts, ctx, C_NULL)
    end
    LibPETSc.TSGetType(pl, ts) == "rk" && _set_trial_restart!(pl, ts, ctx, adaptive)
    ctx.alg_name == "bdf" && !any(o -> _names_option(o, "snes_lag_jacobian"), opts) &&
        _set_jacobian_lag!(pl, _snes(pl, ts.ptr), adaptive ? 5 : 1)
    return nothing
end

struct _EventScratch{R}
    s0::Vector{Float64}
    sk::Vector{Float64}
    buf::Vector{Float64}
    nudged::Vector{Bool}
    start::Vector{R}
end

_EventScratch{R}(m::Int) where {R} = _EventScratch{R}(
    Vector{Float64}(undef, m), Vector{Float64}(undef, m), Vector{Float64}(undef, m),
    Vector{Bool}(undef, m), Vector{R}(undef, m),
)

"""
    PETScIntegrator

The integrator `SciMLBase.init` returns for a PETSc TS algorithm. Step it with
`step!`, run it to the end with `solve!`, stop it early with `terminate!` and
restart it with `reinit!`. Between steps `u`, `uprev`, `t`, `tprev` and `dt`
are readable, `integ(t)`, `integ(t, Val{1})`, `integ(t; idxs)` and `integ(out, t)` give the
state or its slope inside the step just taken, and `add_tstop!` schedules a time to land on
exactly. `integ.ps[sym]` gets and sets parameters by symbol, and a write is a
`derivative_discontinuity!(integ, true)`, so the next step restarts the method and
initializes a DAE again. Assigning `u` or `t` takes effect at the next step, as `set_u!` and
`set_t!` do.

These are in the types PETSc steps in. The clock, and so `t`, `dt` and the saved times, is
`Float32` for a `Float32` or `ComplexF32` state with a `Float32` span and `Float64`
otherwise, whatever the span's type. The state is the problem's own, except that a
whole-number one is stepped in `Float64` by an adaptive method and a single-precision one with a `Float64` span in
double precision, while the solution it saves stays in single. For a `DynamicalODEProblem` or
`SecondOrderODEProblem` the state is an `ArrayPartition` of the velocity and the position, as
in OrdinaryDiffEq. An array-shaped `u0` gives `u`, `uprev` and every state read from the
integrator as an `Array` of its size, and a `u0` of another array type, such as a
`ComponentArray`, gives them as `similar(u0)` makes them. For an out-of-place problem with a static `u0` (an `SVector` or `SMatrix`) and StaticArrays loaded, `f`, `jac`, `unstable_check`, `isoutofdomain` and the saved states `sol.u` get the state in that type. `f` and `jac` get it in PETSc's working precision; `sol.u` keeps the element type of `u0`. The integrator's own `u` and `uprev` stay the mutable `similar(u0)`, since it updates them in place.

`iter` counts every step attempted, accepted, rejected or failed, as `maxiters` does, and
`stats` is the running `sol.stats`. `opts`
carries the options OrdinaryDiffEq's integrator exposes where PETSc has them. Assigning
`maxiters`, `save_everystep`, `save_start`, `save_end`, `save_discretes`, `unstable_check`,
`isoutofdomain`, `dtmin` or `adaptive` takes effect at once, a fixed step going on at the
step PETSc proposed last. `adaptive` raises an `ArgumentError` for `TSAlpha2`, a `TSGeneric`
type PETScDiffEq does not know, or options that pick `-ts_adapt_type`, and `adaptive = true`
does for a method with no error estimate, such as `TSRK("4")`. `tstops` and `saveat`
are the live queues keyed by `tdir * t`, with `saveat` keeping the times already passed;
`unstable_check` and `isoutofdomain` are `nothing` unless given; `dense`, `save_idxs`,
`calck`, `internalnorm`, `callback` and `force_dtmin` are fixed at `init`.
"""
mutable struct PETScIntegrator{Alg, S, R, P, H, Pr, CB, CC, UT <: AbstractArray{S}} <:
    SciMLBase.AbstractODEIntegrator{Alg, true, UT, R}
    alg::Alg
    u::UT
    uprev::UT
    t::R
    tprev::R
    dt::R
    tdir::R
    p::P
    h::H
    prob::Pr
    callbacks::CB
    continuous::CC
    f::Any
    opts::Any
    ucache::UT
    tmp1::UT
    tmp2::UT
    event_t::Vector{Vector{R}}
    event_residual::Vector{Vector{Float64}}
    event_scratch::Vector{_EventScratch{R}}
    kwargs::Any
    tstops::Vector{R}
    tstops_cache::Any
    d_discontinuities::Vector{R}
    d_discontinuities_cache::Vector{R}
    dtcache::R
    sol::Any
    finished::Bool
    derivative_discontinuity::Bool
    stop::Union{Nothing, SciMLBase.ReturnCode.T}
    iter::Int
end

_no_callback(cb) = cb === nothing || (
    cb isa SciMLBase.CallbackSet &&
        isempty(cb.discrete_callbacks) && isempty(cb.continuous_callbacks)
)

_split_callbacks(::Nothing) = ((), ())
_split_callbacks(cb::SciMLBase.DiscreteCallback) = ((cb,), ())
_split_callbacks(cb::SciMLBase.ContinuousCallback) = ((), (cb,))
function _split_callbacks(cb::SciMLBase.CallbackSet)
    for c in cb.continuous_callbacks
        _check_continuous(c)
    end
    return (cb.discrete_callbacks, cb.continuous_callbacks)
end
_split_callbacks(cb::SciMLBase.AbstractContinuousCallback) = (_check_continuous(cb); ((), (cb,)))
_check_continuous(::SciMLBase.ContinuousCallback) = nothing
_check_continuous(::SciMLBase.VectorContinuousCallback) = nothing
_check_continuous(cb) = throw(
    ArgumentError(
        "PETScDiffEq does not support $(typeof(cb).name.name); use a ContinuousCallback, " *
            "a VectorContinuousCallback or a DiscreteCallback",
    ),
)

function _discontinuity_unlocked(integ::PETScIntegrator, bool::Bool)
    integ.derivative_discontinuity = bool
    bool && _dirty!(integ.h.ctx)
    return nothing
end

SciMLBase.derivative_discontinuity!(integ::PETScIntegrator, bool::Bool) =
    _locked(() -> _discontinuity_unlocked(integ, bool))

# SciMLBase before 3.51 leaves a `ps` write undeclared.
SII.finalize_parameters_hook!(integ::PETScIntegrator, _) =
    SciMLBase.derivative_discontinuity!(integ, true)

function _set_p_unlocked(integ::PETScIntegrator, v)
    setfield!(integ, :p, convert(fieldtype(typeof(integ), :p), v))
    h = integ.h
    h.ctx.p = integ.p
    _dirty!(h.ctx)
    # An FSAL method reuses its last stage's slope, taken with the old p, unless restarted.
    # BDF keeps only past states, which stay valid, and a restart drops it to first order.
    h.destroyed || h.ctx.alg_name == "bdf" || LibPETSc.TSRestartStep(h.petsclib, h.ts)
    return v
end

function Base.setproperty!(integ::PETScIntegrator, name::Symbol, v)
    name === :p && return _locked(() -> _set_p_unlocked(integ, v))
    name === :u && _check_length(getfield(integ, :u), v)
    name === :dtcache && return _locked(() -> _set_dtcache_unlocked(integ, v))
    return setfield!(integ, name, convert(fieldtype(typeof(integ), name), v))
end

# A fixed-step solve takes each step at `dtcache`, as OrdinaryDiffEq's does.
function _set_dtcache_unlocked(integ::PETScIntegrator, v)
    v = convert(fieldtype(typeof(integ), :dtcache), v)
    h = integ.h
    v == getfield(integ, :dtcache) || !h.fixed || integ.finished ||
        isnan(v) || iszero(v) || LibPETSc.TSSetTimeStep(h.petsclib, h.ts, integ.tdir * v)
    return setfield!(integ, :dtcache, v)
end

Base.getproperty(integ::PETScIntegrator, name::Symbol) =
    name === :stats ? getfield(integ, :sol).stats :
    invoke(getproperty, Tuple{SciMLBase.DEIntegrator, Symbol}, integ, name)
Base.propertynames(integ::PETScIntegrator, private::Bool = false) =
    (fieldnames(typeof(integ))..., :stats, :ps)
SciMLBase.has_stats(::PETScIntegrator) = true

SciMLBase.get_dt(integ::PETScIntegrator) = integ.dt
function _proposed_dt_unlocked(integ::PETScIntegrator)
    integ.finished && return integ.tdir * abs(integ.dt)
    return integ.tdir * LibPETSc.TSGetTimeStep(integ.h.petsclib, integ.h.ts)
end

SciMLBase.get_proposed_dt(integ::PETScIntegrator) = _locked(() -> _proposed_dt_unlocked(integ))
function _set_proposed_dt_unlocked(integ::PETScIntegrator, dt)
    _checked_everywhere(integ.h.ctx.comm) do
        isnan(dt) && throw(ArgumentError("`set_proposed_dt!` was given a NaN step"))
    end
    integ.finished && return nothing
    h, opts = integ.h, integ.opts
    dt = _smallest(h.ctx.comm, abs(oftype(integ.t, dt)))
    # OrdinaryDiffEq raises an adaptive step to the spacing at t, and the adaptor grows it back.
    h.fixed || (dt = max(dt, eps(integ.t)))
    _hand_step!(h, dt, getfield(opts, :dtmin), getfield(opts, :force_dtmin))
    _cap_step!(h.petsclib, h.ts, h.fixed)
    # As in OrdinaryDiffEq, a fixed-step solve goes on at this step after a stop too.
    setfield!(integ, :dtcache, integ.tdir * dt)
    return nothing
end

SciMLBase.set_proposed_dt!(integ::PETScIntegrator, dt) =
    _locked(() -> _set_proposed_dt_unlocked(integ, dt))
SciMLBase.set_proposed_dt!(integ::PETScIntegrator, other::SciMLBase.DEIntegrator) =
    SciMLBase.set_proposed_dt!(integ, SciMLBase.get_proposed_dt(other))

# AutoAbstol writes into a tolerance vector, so the options hold their own copy.
_own_tol(tol) = tol isa AbstractVector ? copy(tol) : tol

function _make_opts(
        h::TSHandles{<:Any, <:Any, R}, kwargs;
        tstops = R[], d_discontinuities = R[], callback = nothing,
    ) where {R}
    ctx = h.ctx
    return PETScIntegratorOpts(
        h, !h.fixed,
        _own_tol(h.abstol), _own_tol(h.reltol),
        R(something(get(kwargs, :dtmin, nothing), 0.0)),
        R(something(get(kwargs, :dtmax, nothing), Inf)),
        get(kwargs, :verbose, true), get(kwargs, :force_dtmin, false) === true,
        get(kwargs, :save_on, true) === true,
        ctx.maxiters, ctx.save_everystep, h.save_start, h.save_end,
        get(kwargs, :save_discretes, true) === true, ctx.dense, _given_idxs(ctx),
        ctx.hermite || ctx.interpolates === true, _internalnorm(ctx.comm),
        ctx.unstable, ctx.domain,
        callback isa SciMLBase.CallbackSet ? callback : SciMLBase.CallbackSet(callback),
        tstops, ctx.saveat, d_discontinuities, Symbol[],
    )
end

SciMLBase.isadaptive(integ::PETScIntegrator) =
    getfield(integ.opts, :adaptive) && integ.h.ctx.adapts !== false

function (integ::PETScIntegrator)(t, ::Type{deriv} = Val{0}; idxs = nothing) where {deriv}
    t isa Number || return [integ(ti, deriv; idxs) for ti in t]
    u = _checked_state(integ, t, deriv)
    idxs === nothing && return copy(u)
    _symbolic(idxs) || return u[idxs]
    if deriv !== Val{0}
        index = j -> j isa Integer ? j : SII.variable_index(integ, j)
        i = SII.symbolic_type(idxs) == SII.NotSymbolic() ? map(index, collect(idxs)) :
            index(idxs)
        (i === nothing || i isa AbstractArray && any(isnothing, i)) && throw(
            ArgumentError("`integ(t, $deriv; idxs)` takes the slope of states only, not $idxs"),
        )
        return u[i]
    end
    state = SII.ProblemState(; u = u, p = SII.parameter_values(integ), t = t)
    return SII.getsym(integ, idxs)(state)
end

_symbolic(idxs) = SII.symbolic_type(idxs) != SII.NotSymbolic() ||
    idxs isa Union{AbstractArray, Tuple} && any(_symbolic, idxs)

function (integ::PETScIntegrator)(
        out::AbstractArray, t::Union{Number, AbstractArray}, ::Type{deriv} = Val{0};
        idxs = nothing,
    ) where {deriv}
    t isa Number || return [integ(out, ti, deriv; idxs) for ti in t]
    u = _checked_state(integ, t, deriv)
    idxs === nothing ? copyto!(out, u) : (out .= view(u, idxs))
    return out
end

function _raise_threw!(integ::PETScIntegrator)
    ctx = integ.h.ctx
    (ctx.comm === nothing || !_threw!(ctx)) && return nothing
    # The cached slopes may hold the NaN that stood in for `f`.
    err, ctx.err, ctx.fstart, ctx.fend = ctx.err, nothing, nothing, nothing
    throw(err)
end

function _checked_du(integ::PETScIntegrator)
    ctx = integ.h.ctx
    if ctx.dae || ctx.mass_slope
        _everywhere(ctx.comm, _at_step_end(integ)) ||
            throw(ctx.dae ? _no_du() : _no_mass_du(ctx))
        du = integ.tdir .* ctx.fend
    else
        du = _derivative(ctx, integ.tdir * integ.t, integ.u)
        _raise_threw!(integ)
        ctx.M === nothing || _mass_solve!(du, ctx.M)
        du .*= integ.tdir
    end
    return _integ_state(ctx, du, identity)
end

_mass_solve!(du, M::LinearAlgebra.Diagonal) = (du ./= M.diag)
function _mass_solve!(du, M)
    F = LinearAlgebra.lu(M; check = false)
    LinearAlgebra.issuccess(F) || throw(
        ArgumentError(
            "`get_du` solves M du = f(u), and the mass matrix is singular without a zero " *
                "row to mark an algebraic equation, so it has no derivative to give",
        ),
    )
    return du .= F \ du
end

_at_step_end(integ::PETScIntegrator) = integ.h.ctx.fend !== nothing &&
    integ.tdir * integ.t == integ.h.ctx.end_s && _same_entries(integ.u, integ.h.ctx.end_u)

# The integrator updates its states in place, so they stay mutable even for a static `u0`.
_integ_state(ctx, x, f = copy) = ctx.wrapped_u === nothing ? _as_u0(ctx, f(x)) :
    copyto!(similar(ctx.wrapped_u, eltype(x)), x)

SciMLBase.get_du(integ::PETScIntegrator) = _checked_du(integ)
function SciMLBase.get_du!(out, integ::PETScIntegrator)
    copyto!(out, _checked_du(integ))
    return out
end
SciMLBase.get_tmp_cache(integ::PETScIntegrator) = (integ.tmp1, integ.tmp2)
DiffEqBase.get_tstops(integ::PETScIntegrator) = integ.tstops
DiffEqBase.get_tstops_array(integ::PETScIntegrator) = integ.tstops
DiffEqBase.get_tstops_max(integ::PETScIntegrator) = last(integ.tstops)

function _set_u_unlocked(integ::PETScIntegrator, u)
    _check_length(integ.u, u, integ.h.ctx.comm)
    integ.finished || _glee_moves(integ, u) && throw(ArgumentError(_GLEE_MOVED))
    copyto!(integ.u, u)
    integ.finished && return nothing
    _write_state!(integ.h, integ.u)
    LibPETSc.TSRestartStep(integ.h.petsclib, integ.h.ts)
    integ.derivative_discontinuity = true
    return nothing
end

SciMLBase.set_u!(integ::PETScIntegrator, u) = _locked(() -> _set_u_unlocked(integ, u))

_initializealg(integ::PETScIntegrator) =
    get(integ.kwargs, :initializealg, DiffEqBase.DefaultInit())

_with_p(prob, p) = p === prob.p ? prob : _rebuilt(prob, prob.f, p)
_rebuilt(prob::SciMLBase.AbstractODEProblem, f, p) =
    SciMLBase.ODEProblem{SciMLBase.isinplace(prob)}(
    f, prob.u0, prob.tspan, p, prob.problem_type; prob.kwargs...,
)
_rebuilt(prob::SciMLBase.AbstractDAEProblem, f, p) =
    SciMLBase.DAEProblem{SciMLBase.isinplace(prob)}(
    f, prob.du0, prob.u0, prob.tspan, p;
    differential_vars = prob.differential_vars, prob.kwargs...,
)

# OrdinaryDiffEq's OverrideInit leaves its parameters in the integrator and in `sol.prob`.
function _adopt_p!(integ::PETScIntegrator, p)
    p === integ.p || _set_p_unlocked(integ, p)
    p === integ.prob.p && return nothing
    integ.prob = _with_p(integ.prob, p)
    sol = integ.sol
    rebuilt = SciMLBase.build_solution(
        integ.prob, integ.alg, sol.t, sol.u; retcode = sol.retcode, stats = sol.stats,
        dense = sol.dense, interp = sol.interp,
        saved_subsystem = _saved_subsystem(integ.prob, integ.h.ctx),
        calculate_error = get(integ.kwargs, :calculate_error, true),
        timeseries_errors = get(integ.kwargs, :timeseries_errors, true),
        dense_errors = get(integ.kwargs, :dense_errors, false),
    )
    integ.sol = _with_discretes(rebuilt, _discretes(sol))
    return nothing
end

# `slope` is the DAE's derivative in PETSc's time, as `ctx.fend` holds it.
function _initialize_state!(integ::PETScIntegrator, init, slope = integ.h.ctx.fend)
    h = integ.h
    ctx = h.ctx
    prob = _with_p(_banded_as_sparse(_summed(integ.prob, integ.alg), eltype(h.u0)), integ.p)
    u = integ.u isa Array ? vec(integ.u) : Vector(integ.u)
    du = ctx.dae && slope !== nothing ? integ.tdir .* slope : _start_du(prob, u)
    before = h.ad_calls === nothing ? 0 : h.ad_calls[]
    p, ok = _initialize!(
        u, prob, integ, init, h.f_init, h.jac_init, h.petsclib, ctx.comm, integ.t,
        _user_t(integ.tdir, h.tf), real.(integ.opts.abstol), real.(integ.opts.reltol),
        iszero(integ.dt) ? nothing : integ.dt, integ.opts.dtmax, du,
    )
    h.ad_calls === nothing || (h.ad_calls[] = before)
    u === integ.u || copyto!(integ.u, u)
    _overrides(init, prob.f) && _adopt_p!(integ, p)
    if ok && ctx.dae && _resolve_init(init, prob.f) isa _INIT_ALGS
        _end_step_here!(integ)
        ctx.fend = integ.tdir .* du
    end
    return ok
end

function _initial_failure!(integ::PETScIntegrator)
    code = SciMLBase.ReturnCode.InitialFailure
    integ.finished ? (integ.sol = SciMLBase.solution_new_retcode(integ.sol, code)) :
        _finish!(integ, code)
    return nothing
end

# Whether a callback without its own `initializealg` is followed by a `CheckInit`.
function _solve_checks(integ::PETScIntegrator)
    h = integ.h
    h.checks === nothing && (
        h.checks = _resolve_init(_initializealg(integ), integ.prob.f) isa SciMLBase.CheckInit
    )
    return h.checks
end

# The zero rows of the mass matrix, which does not change during a solve.
function _algebraic_rows(integ::PETScIntegrator)
    h = integ.h
    if h.rows === nothing
        mass = _mass_of(integ.prob)
        plain = mass === nothing || mass == LinearAlgebra.I
        h.rows = plain ? falses(length(integ.u)) : BitVector(_zero_rows(mass))
    end
    return h.rows
end

# The algebraic rows of the residual a `CheckInit` after a callback reads on a mass matrix,
# or nothing where no such check follows or they are not finite.
function _check_residual(integ::PETScIntegrator, init)
    h = integ.h
    ctx = h.ctx
    !ctx.dae && ctx.M !== nothing || return nothing
    checks = init === nothing ? _solve_checks(integ) :
        _resolve_init(init, integ.prob.f) isa SciMLBase.CheckInit
    checks || return nothing
    eqs = _algebraic_rows(integ)
    _anywhere(ctx.comm, any(eqs)) || return nothing
    u = integ.u isa Array ? vec(integ.u) : Vector(integ.u)
    r = similar(u)
    # An `f` that throws here leaves the callback to run and the check to follow it.
    finite = try
        h.f_init(r, u, integ.p, integ.t)
        r .= ifelse.(eqs, r, zero(eltype(r)))
        all(isfinite, r)
    catch e
        e isa InterruptException && rethrow()
        false
    end
    return _everywhere(ctx.comm, finite) ? r : nothing
end

function _reinitialize!(integ::PETScIntegrator, init, before, slope = integ.h.ctx.fend)
    ctx = integ.h.ctx
    ctx.dae || ctx.M !== nothing || return nothing
    init = _resolve_init(something(init, _initializealg(integ)), integ.prob.f)
    # PETSc keeps a DAEProblem's derivative to itself, so a state left alone passes the check.
    ctx.dae && init isa SciMLBase.CheckInit && _everywhere(ctx.comm, integ.u == before) &&
        return nothing
    # The state PETSc gives at an event or a step end can miss a mass matrix's algebraic
    # equations by more than abstol, so a callback that leaves their residual alone passes.
    !ctx.dae && before !== nothing &&
        _everywhere(ctx.comm, _check_residual(integ, init) == before) && return nothing
    _initialize_state!(integ, init, slope) || _initial_failure!(integ)
    return nothing
end

function _initialize_dae_unlocked(integ::PETScIntegrator, init)
    _initialize_state!(integ, init) || return _initial_failure!(integ)
    integ.finished && return nothing
    h = integ.h
    _write_state!(h, integ.u)
    LibPETSc.TSRestartStep(h.petsclib, h.ts)
    return nothing
end

SciMLBase.initialize_dae!(integ::PETScIntegrator, init = _initializealg(integ)) =
    _locked(() -> _initialize_dae_unlocked(integ, init))

function _set_t_unlocked(integ::PETScIntegrator, t)
    isnan(t) && throw(ArgumentError("`set_t!` was given a NaN time"))
    integ.tdir * t > integ.h.tf && throw(
        ArgumentError(
            "cannot set the time to $t, beyond the final time $(integ.tdir * integ.h.tf); " *
                "PETScDiffEq cannot integrate past the problem's tspan",
        ),
    )
    integ.t = oftype(integ.t, t)
    _end_step_here!(integ)
    integ.finished && return nothing
    # History taken at the old times no longer lines up with the new clock.
    LibPETSc.TSSetTime(integ.h.petsclib, integ.h.ts, integ.tdir * integ.t)
    LibPETSc.TSRestartStep(integ.h.petsclib, integ.h.ts)
    return nothing
end

SciMLBase.set_t!(integ::PETScIntegrator, t) = _locked(() -> _set_t_unlocked(integ, t))

function SciMLBase.add_saveat!(integ::PETScIntegrator, t)
    isnan(t) && throw(ArgumentError("cannot add a saveat at NaN"))
    t = oftype(integ.t, t)
    ctx = integ.h.ctx
    s = integ.tdir * t
    s < integ.tdir * integ.t &&
        throw(ArgumentError("cannot add a saveat at $t, behind the current time $(integ.t)"))
    i = searchsortedlast(ctx.saveat, s; lt = <) + 1
    insert!(ctx.saveat, i, s)
    i < ctx.saveat_idx && (ctx.saveat_idx += 1)
    return nothing
end

function _change_t_unlocked(
        integ::PETScIntegrator, t, modify_save_endpoint::Type{Val{T}} = Val{false},
    ) where {T}
    t = oftype(integ.t, t)
    integ.finished && return _change_t_finished!(integ, t, T)
    # As in OrdinaryDiffEq, only `Val{true}` drops the saved points past `t`.
    ts = integ.h.ctx.ts
    T || isempty(ts) || integ.tdir * t >= ts[end] || throw(
        ArgumentError(
            "cannot change t to $t, the solution already holds a point at " *
                "$(_user_t(integ.tdir, ts[end])); moving the integrator behind a saved point " *
                "would leave the saved times out of order, unless `Val{true}` drops them",
        ),
    )
    x = _state_at(integ, t)
    _glee_moves(integ, x) && (integ.h.moved = true)
    copyto!(integ.u, x)
    integ.t = t
    integ.dt = integ.t - integ.tprev
    _end_step_here!(integ)
    _write_state!(integ.h, integ.u)
    LibPETSc.TSSetTime(integ.h.petsclib, integ.h.ts, integ.tdir * t)
    LibPETSc.TSRestartStep(integ.h.petsclib, integ.h.ts)
    T && _rewind_saves!(integ)
    _raise_threw!(integ)
    return nothing
end

# After the solve the integrator stays finished; only its state and the saved end point move.
function _change_t_finished!(integ::PETScIntegrator, t, modify_save_endpoint::Bool)
    t == integ.t && return nothing
    copyto!(integ.u, _state_at(integ, t))
    integ.t = t
    integ.dt = integ.t - integ.tprev
    _end_step_here!(integ)
    modify_save_endpoint && _replace_saved_end!(integ)
    return nothing
end

# OrdinaryDiffEq's endpoint rule on the assembled solution, dropping points at or past `t`.
function _replace_saved_end!(integ::PETScIntegrator)
    h, sol, t = integ.h, integ.sol, integ.t
    ctx, s = h.ctx, integ.tdir * integ.t
    h.save_end || return nothing
    if !isempty(sol.t)
        sol.t[end] == t && return nothing
        tol = _near(h.tf, ctx.tbound)
        h.end_saveat === nothing || any(x -> abs(x - s) <= tol, h.end_saveat) ||
            return nothing
    end
    while !isempty(sol.t) && integ.tdir * sol.t[end] >= s
        pop!(sol.t)
        pop!(sol.u)
        ctx.dense && pop!(sol.interp.du)
    end
    push!(sol.t, t)
    push!(sol.u, _saved(ctx, integ.u))
    if ctx.dense
        du = integ.tdir .* _select(_derivative(ctx, s, integ.u), ctx.save_idxs)
        push!(sol.interp.du, _kept(ctx, du))
    end
    return nothing
end

function _unrecord!(ctx::TSContext)
    pop!(ctx.ts)
    pop!(ctx.us)
    ctx.user_ts === nothing || pop!(ctx.user_ts)
    if ctx.dense
        pop!(ctx.dus)
        ctx.user_dus === nothing || pop!(ctx.user_dus)
    end
    return nothing
end

function _rewind_saves!(integ::PETScIntegrator)
    ctx = integ.h.ctx
    s = integ.tdir * integ.t
    while !isempty(ctx.ts) && ctx.ts[end] > s
        _unrecord!(ctx)
    end
    while ctx.saveat_idx > 1 && ctx.saveat[ctx.saveat_idx - 1] > s
        ctx.saveat_idx -= 1
    end
    integ.opts.save_on && ctx.save_everystep && !_last_recorded(ctx, s) &&
        _record_end!(ctx, s, integ.u)
    return nothing
end

SciMLBase.change_t_via_interpolation!(
    integ::PETScIntegrator, t, modify_save_endpoint::Type{Val{T}} = Val{false},
) where {T} = _locked(() -> _change_t_unlocked(integ, t, modify_save_endpoint))

function _save_here!(integ::PETScIntegrator)
    integ.opts.save_on && _record!(integ.h.ctx, integ.tdir * integ.t, integ.u)
    return nothing
end

_discretes(sol::SciMLBase.ODESolution) = sol.discretes
_discretes(_) = nothing

# `build_solution` starts an empty collection, so a rebuilt solution takes the one saved into.
_with_discretes(sol, discretes) = discretes === nothing ? sol :
    ConstructionBase.setproperties(sol, (; discretes))

# The partitions OrdinaryDiffEq saves after an affect!: a vector callback's fired events only.
function _save_discretes!(integ::PETScIntegrator, cb, crossing = nothing)
    integ.opts.save_discretes && _discretes(integ.sol) !== nothing || return nothing
    if cb isa SciMLBase.VectorContinuousCallback
        for i in eachindex(crossing)
            crossing[i] == 0 || SciMLBase.save_discretes!(integ, cb, i)
        end
    else
        SciMLBase.save_discretes!(integ, cb)
    end
    return nothing
end

function _savevalues_unlocked(integ::PETScIntegrator, force_save = false)
    (integ.finished || !integ.opts.save_on) && return (false, false)
    ctx = integ.h.ctx
    n = length(ctx.ts)
    _save_step!(integ, integ.t, false)
    s = integ.tdir * integ.t
    if force_save || (ctx.save_everystep && !_last_recorded(ctx, s))
        _record!(ctx, s, integ.u)
    end
    saved = length(ctx.ts) > n
    _raise_threw!(integ)
    return (saved, saved && ctx.ts[end] == s)
end

SciMLBase.savevalues!(integ::PETScIntegrator, force_save = false) =
    _locked(() -> _savevalues_unlocked(integ, force_save))

function SciMLBase.step!(integ::PETScIntegrator, dt, stop_at_tdt = false)
    isnan(dt) && throw(ArgumentError("`step!` was given a NaN step"))
    integ.tdir * dt < 0 && throw(ArgumentError("cannot step backward in time"))
    next_t = integ.t + oftype(integ.t, dt)
    tf = _user_t(integ.tdir, integ.h.tf)
    stop_at_tdt && integ.tdir * next_t < integ.tdir * tf && SciMLBase.add_tstop!(integ, next_t)
    while !integ.finished && integ.tdir * integ.t < integ.tdir * next_t
        SciMLBase.step!(integ)
    end
    return nothing
end

_extrapolates(integ::PETScIntegrator) = integ.h.ctx.M === nothing && !integ.h.ctx.dae &&
    !integ.finished && integ.tprev != integ.t

function _outside_step(integ::PETScIntegrator, t, ahead::Bool)
    step = "the step just taken, $(integ.tprev) to $(integ.t)"
    ahead && integ.tdir * t > integ.tdir * integ.t || return ArgumentError(
        "PETScDiffEq can only interpolate inside $step$(ahead ? ", or past its end" : ""), " *
            "but $t was asked for",
    )
    why = integ.finished ? "the integrator has finished" :
        integ.tprev == integ.t ? "no step has been taken yet" :
        "a mass matrix or a DAEProblem gives no derivative to build a Hermite interpolant from"
    return ArgumentError("PETScDiffEq cannot extrapolate to $t, past $step: $why")
end

# PETSc's TSInterpolate refuses times past its clock, so `ahead` extrapolates the Hermite cubic.
function _state_at_unlocked(
        integ::PETScIntegrator, t, deriv::Type{D} = Val{0}, ahead::Bool = false,
    ) where {D}
    # Snap only from outside the step: Float32 root-finder probes can round onto an end.
    s, s0, s1 = integ.tdir * t, integ.tdir * integ.tprev, integ.tdir * integ.t
    if s == s1 || s1 < s <= s1 + _near(integ.t, integ.h.ctx.tbound)
        return deriv === Val{0} ? integ.u : _interpolate!(integ, s1, deriv)
    elseif s == s0 || s0 - _near(integ.tprev, integ.h.ctx.tbound) <= s < s0
        return deriv === Val{0} ? integ.uprev : _interpolate!(integ, s0, deriv)
    end
    s0 <= s <= s1 && return _interpolate!(integ, s, deriv)
    ahead && s > s1 && _extrapolates(integ) || throw(_outside_step(integ, t, ahead))
    ctx = integ.h.ctx
    return _hermite!(integ.ucache, ctx, s, s0, integ.uprev, ctx.end_s, ctx.end_u, deriv)
end

function _state_at(
        integ::PETScIntegrator, t, deriv::Type{D} = Val{0}, ahead::Bool = false,
    ) where {D}
    deriv === Val{0} || deriv === Val{1} || throw(_unsupported_deriv(deriv))
    return _locked(() -> _state_at_unlocked(integ, oftype(integ.t, t), deriv, ahead))
end

function _checked_state(integ::PETScIntegrator, t, deriv::Type{D} = Val{0}) where {D}
    u = _state_at(integ, t, deriv, true)
    _raise_threw!(integ)
    return u
end

# `s` is PETSc's time. Returns `integ.ucache`, which the next call overwrites.
function _interpolate!(integ::PETScIntegrator, s, deriv::Type{D} = Val{0}) where {D}
    s = oftype(integ.t, s)
    h = integ.h
    ctx = h.ctx
    if !ctx.hermite
        integ.finished && return _interpolate_finished!(integ, s, deriv)
        if deriv === Val{0}
            v = _petsc_interpolate!(ctx, h.ts, s)
            v === nothing && throw(_no_interpolant(ctx, h.ts))
            return _readvec!(integ.ucache, h.petsclib, v)
        end
        (ctx.M === nothing && !ctx.dae) || throw(_no_slope(ctx))
    end
    return _hermite!(
        integ.ucache, ctx, s, integ.tdir * integ.tprev, integ.uprev, ctx.end_s, ctx.end_u,
        deriv,
    )
end

function _interpolate_finished!(
        integ::PETScIntegrator, s, deriv::Type{D} = Val{0},
    ) where {D}
    ctx = integ.h.ctx
    (ctx.M === nothing && !ctx.dae) || throw(
        ArgumentError(
            "the integrator has finished and freed PETSc's interpolant, and a mass matrix " *
                "or a DAEProblem gives no derivative to build another from; interpolate " *
                "before the last step completes, or use the solution's saveat times",
        ),
    )
    return _hermite!(
        integ.ucache, ctx, s, integ.tdir * integ.tprev, integ.uprev,
        integ.tdir * integ.t, integ.u, deriv,
    )
end

function _pin_step!(integ::PETScIntegrator)
    ctx = integ.h.ctx
    ctx.hermite || return nothing
    ctx.fstart === nothing &&
        (ctx.fstart = _derivative(ctx, integ.tdir * integ.tprev, integ.uprev))
    ctx.fend === nothing && (ctx.fend = _derivative(ctx, ctx.end_s, ctx.end_u))
    ctx.restep === nothing ||
        _inner_points!(ctx, integ.tdir * integ.tprev, vec(integ.uprev), ctx.end_s)
    return nothing
end

function _end_step_here!(integ::PETScIntegrator)
    ctx = integ.h.ctx
    ctx.end_s = integ.tdir * integ.t
    copyto!(ctx.end_u, integ.u)
    ctx.fend = nothing
    return nothing
end

# BDF solves for the slope at its step's end; the theta methods step along the chord, which
# is that slope for backward Euler only.
function _keep_dae_slope!(integ::PETScIntegrator)
    ctx = integ.h.ctx
    if ctx.alg_name == "bdf"
        ctx.fend = copy(ctx.mudot)
    elseif ctx.dae || ctx.alg_name == "beuler"
        ctx.fend = (integ.u .- integ.uprev) ./ (integ.tdir * integ.dt)
    end
    return nothing
end

# ksponly never evaluates the residual at its solution, where BDF's slope is formed.
function _linear_bdf_slope!(h)
    ctx, pl = h.ctx, h.petsclib
    (ctx.dae || ctx.mass_slope) && ctx.linear && ctx.alg_name == "bdf" || return nothing
    Int(LibPETSc.TSGetConvergedReason(pl, h.ts)) < 0 && return nothing
    _check_code(
        ccall(
            _symbol(pl, :SNESComputeFunction), LibPETSc.PetscErrorCode,
            (LibPETSc.CSNES, LibPETSc.CVec, LibPETSc.CVec),
            _snes(pl, h.ts.ptr), h.u.ptr, ctx.work.ptr,
        ),
    )
    return nothing
end

_ncond(::SciMLBase.ContinuousCallback) = 1
_ncond(cb::SciMLBase.VectorContinuousCallback) = cb.len

_watched(u, idxs::Nothing) = u
_watched(u, idxs::Number) = u[idxs]
_watched(u, idxs) = view(u, idxs)

function _fill_conditions!(out, integ::PETScIntegrator, cb::SciMLBase.ContinuousCallback, t)
    integ.h.ctx.ncondition += 1
    out[1] = cb.condition(_watched(_state_at(integ, t), cb.idxs), t, integ)
    return out
end

function _fill_conditions!(
        out, integ::PETScIntegrator, cb::SciMLBase.VectorContinuousCallback, t,
    )
    integ.h.ctx.ncondition += 1
    cb.condition(out, _watched(_state_at(integ, t), cb.idxs), t, integ)
    return out
end

function _is_event(prev, next, cb::SciMLBase.ContinuousCallback)
    return (
        (prev < 0 && cb.affect! !== nothing) || (prev > 0 && cb.affect_neg! !== nothing)
    ) && sign(prev) * sign(next) <= 0
end
_is_event(prev, next, ::SciMLBase.VectorContinuousCallback) = prev != 0 && sign(prev) * sign(next) <= 0

function _event_root(integ::PETScIntegrator, cb, lo, hi, i::Int, buf)
    condition(t, _) = _fill_conditions!(buf, integ, cb, t)[i]
    return DiffEqBase.find_root(condition, (lo, hi), cb.rootfind)
end

# SciMLBase's vector mask: +1 is a crossing from negative to positive.
_crossing(::SciMLBase.ContinuousCallback, s0, keep, m) = s0[1]
function _crossing(::SciMLBase.VectorContinuousCallback, s0, keep, m)
    mask = zeros(Int8, m)
    for i in keep
        mask[i] = s0[i] < 0 ? Int8(1) : Int8(-1)
    end
    return mask
end

function _find_event(integ::PETScIntegrator, cb, k::Int)
    t0, t1 = integ.tprev, integ.t
    integ.tdir * (t1 - t0) > 0 || return nothing
    m = _ncond(cb)
    sc = integ.event_scratch[k]
    s0, sk, buf, nudged, start = sc.s0, sc.sk, sc.buf, sc.nudged, sc.start
    _fill_conditions!(s0, integ, cb, t0)
    ev, residual = integ.event_t[k], integ.event_residual[k]
    for i in 1:m
        nudged[i] = ev[i] == t0 && abs(s0[i] - residual[i]) <= cb.abstol
    end
    fill!(start, t0)
    if any(nudged)
        tn = t0 + (t1 - t0) * oftype(t0, cb.repeat_nudge)
        _fill_conditions!(buf, integ, cb, tn)
        for i in 1:m
            nudged[i] && (s0[i] = buf[i]; start[i] = tn)
        end
    end
    past(i, t) = integ.tdir * t > integ.tdir * start[i]
    if cb.rootfind === SciMLBase.NoRootFind
        _fill_conditions!(sk, integ, cb, t1)
        crossed = [i for i in 1:m if _is_event(s0[i], sk[i], cb)]
        isempty(crossed) || return (t1, _crossing(cb, s0, crossed, m))
        # As DiffEqBase does, the interpolation points are looked at only without a crossing
        # between the ends, and the event is the first point past a sign change. A type
        # with no state between step ends has only the ends to compare.
        h = integ.h
        h.ctx.hermite || _petsc_interpolate!(h.ctx, h.ts, t1) !== nothing || return nothing
        n = cb.interp_points
        for k in 1:(n - 2)
            tk = t0 + (t1 - t0) * oftype(t0, k / (n - 1))
            _fill_conditions!(buf, integ, cb, tk)
            hit = [i for i in 1:m if past(i, tk) && _is_event(s0[i], buf[i], cb)]
            isempty(hit) || return (tk, _crossing(cb, s0, hit, m))
            for i in 1:m
                past(i, tk) && (s0[i] = buf[i])
            end
        end
        return nothing
    end
    lo = t0
    n = max(cb.interp_points, 1)
    for k in 1:n
        tk = k == n ? t1 : t0 + (t1 - t0) * oftype(t0, k / n)
        _fill_conditions!(sk, integ, cb, tk)
        if any(i -> past(i, tk) && _is_event(s0[i], sk[i], cb), 1:m)
            hit = [i for i in 1:m if past(i, tk) && _is_event(s0[i], sk[i], cb)]
            from = lo
            roots = [
                sk[i] == 0 ? tk :
                    _event_root(integ, cb, past(i, from) ? from : start[i], tk, i, buf)
                    for i in hit
            ]
            first_root = roots[argmin(integ.tdir .* roots)]
            together = 10 * eps(first_root)
            keep = [
                hit[j] for j in eachindex(hit)
                    if integ.tdir * roots[j] <= integ.tdir * first_root + together
            ]
            return (first_root, _crossing(cb, s0, keep, m))
        end
        for i in 1:m
            past(i, tk) && (s0[i] = sk[i])
        end
        lo = tk
    end
    return nothing
end

function _agreed_event(integ::PETScIntegrator, cb, k::Int)
    comm = integ.h.ctx.comm
    comm === nothing && return _find_event(integ, cb, k)
    m = _ncond(cb)
    found = err = nothing
    try
        found = _find_event(integ, cb, k)
    catch e
        err = e
    end
    mine = zeros(m + 3)
    mine[1] = err !== nothing
    found === nothing || (mine[2] = 1; mine[3] = found[1]; mine[4:end] .= found[2])
    seen = reshape(MPI.Allgather(mine, comm), m + 3, :)
    any(!iszero, view(seen, 1, :)) && throw(something(err, _remote_error()))
    hits = findall(!iszero, view(seen, 2, :))
    isempty(hits) && return nothing
    j = hits[argmin([integ.tdir * seen[3, i] for i in hits])]
    t = oftype(integ.t, seen[3, j])
    cb isa SciMLBase.VectorContinuousCallback || return (t, seen[4, j])
    # Other ranks' roots within `_find_event`'s tolerance add their entries, earliest first.
    crossing = zeros(Int8, m)
    together = 10 * eps(t)
    for i in sort(hits; by = i -> integ.tdir * seen[3, i])
        integ.tdir * seen[3, i] <= integ.tdir * seen[3, j] + together || break
        for r in 1:m
            crossing[r] == 0 && (crossing[r] = seen[3 + r, i])
        end
    end
    return (t, crossing)
end

_mark_fired!(ev, ::SciMLBase.ContinuousCallback, _, t) = (ev[1] = t; nothing)
function _mark_fired!(ev, ::SciMLBase.VectorContinuousCallback, mask, t)
    for i in eachindex(mask)
        mask[i] == 0 || (ev[i] = t)
    end
    return nothing
end

function _fire!(integ::PETScIntegrator, cb::SciMLBase.ContinuousCallback, prevsign)
    if prevsign < 0
        cb.affect! === nothing ? (integ.derivative_discontinuity = false) : cb.affect!(integ)
    else
        cb.affect_neg! === nothing ? (integ.derivative_discontinuity = false) :
            cb.affect_neg!(integ)
    end
    return nothing
end

function _fire!(integ::PETScIntegrator, cb::SciMLBase.VectorContinuousCallback, mask)
    cb.affect! === nothing ? (integ.derivative_discontinuity = false) :
        cb.affect!(integ, mask)
    return nothing
end

function _rollback!(integ::PETScIntegrator, t, dt, interpolate::Bool)
    t, dt = oftype(integ.t, t), oftype(integ.t, dt)
    h = integ.h
    pl = h.petsclib
    if interpolate && t != integ.t
        copyto!(integ.u, _interpolate!(integ, integ.tdir * t))
        integ.t = t
        _end_step_here!(integ)
    end
    integ.t = t
    _dirty!(h.ctx)
    _glee_moves(integ) && (integ.h.moved = true)
    _write_state!(h, integ.u)
    LibPETSc.TSSetTime(pl, h.ts, integ.tdir * t)
    LibPETSc.TSSetTimeStep(pl, h.ts, integ.tdir * dt)
    LibPETSc.TSRestartStep(pl, h.ts)
    integ.dt = integ.t - integ.tprev
    return nothing
end

# The step point from before an affect! goes ahead of the affect!'s own saves, as in
# OrdinaryDiffEq, and with them it stays past a dropped end point unless the state changed.
function _record_pre!(ctx, t, n, pre, du, modified)
    if pre !== nothing
        _record!(ctx, t, pre, du)
        for v in (ctx.ts, ctx.us, ctx.user_ts, ctx.dense ? ctx.dus : nothing, ctx.user_dus)
            v === nothing || v === ctx.user_dus && !ctx.dense || insert!(v, n + 1, pop!(v))
        end
    end
    modified || (ctx.kept = length(ctx.ts))
    return nothing
end

function _apply_continuous_callbacks!(integ::PETScIntegrator, dt)
    isempty(integ.continuous) && return false
    ctx = integ.h.ctx
    # A rank's own root search must not call `f`, which is collective.
    ctx.comm === nothing || _pin_step!(integ)
    best, best_cb, best_crossing, best_k = nothing, nothing, nothing, 0
    for (k, cb) in enumerate(integ.continuous)
        found = _agreed_event(integ, cb, k)
        found === nothing && continue
        if best === nothing || integ.tdir * found[1] < integ.tdir * best
            best, best_cb, best_crossing, best_k = found[1], cb, found[2], k
        end
    end
    best === nothing && return false
    if !SciMLBase.isadaptive(integ)
        # A fixed-step solve goes on at `dt` after the event, as OrdinaryDiffEq's does.
        dt = integ.dtcache
    elseif best_cb.dtrelax != 1
        dt = integ.tdir * max(nextfloat(abs(integ.opts.dtmin)), abs(dt) * best_cb.dtrelax)
    end
    saved = _save_step!(integ, best, false; slack = zero(best))
    slope = ctx.fend
    _rollback!(integ, best, dt, true)
    residual = integ.event_residual[best_k]
    best_cb.rootfind === SciMLBase.NoRootFind ? fill!(residual, 0.0) :
        _fill_conditions!(residual, integ, best_cb, integ.t)
    best_cb.save_positions[1] && !saved && _save_here!(integ)
    pre = integ.opts.save_on && ctx.save_everystep && !saved && !best_cb.save_positions[1] ?
        copy(integ.u) : nothing
    # The slope before the affect!, which may change p, keeps the dense output on the step.
    pre_du = pre !== nothing && ctx.dense ? _derivative(ctx, integ.tdir * integ.t, pre) : nothing
    nsaved = length(ctx.ts)
    integ.derivative_discontinuity = true
    _pin_step!(integ)
    before = ctx.dae ? copy(integ.u) : _check_residual(integ, best_cb.initializealg)
    stop = let cb = best_cb, crossing = best_crossing
        _affect!(integ) do
            _checked_everywhere(() -> _fire!(integ, cb, crossing), ctx.comm)
        end
    end
    integ.finished && return true
    # OrdinaryDiffEq saves no discretes after an affect! that clears the discontinuity.
    modified = _anywhere(ctx.comm, integ.derivative_discontinuity)
    if stop !== nothing
        _stop!(integ, best_cb, stop, (nsaved, pre, pre_du), best_crossing, modified, false)
        return stop
    end
    modified && _reinitialize!(integ, best_cb.initializealg, before, slope)
    integ.finished && return true
    integ.derivative_discontinuity = false
    _rollback!(integ, integ.t, _proposed_dt_unlocked(integ), false)
    _mark_fired!(integ.event_t[best_k], best_cb, best_crossing, integ.t)
    # As in OrdinaryDiffEq, a solve that saves every step keeps the state before the affect!.
    _record_pre!(ctx, integ.tdir * integ.t, nsaved, pre, pre_du, modified)
    if best_cb.save_positions[2] && modified
        _save_here!(integ)
        _save_discretes!(integ, best_cb, best_crossing)
    end
    return true
end

# As in OrdinaryDiffEq, a terminate! ends the solve once the later callbacks have run.
function _apply_callbacks!(integ::PETScIntegrator, saved::Bool, stopped = nothing)
    h = integ.h
    ctx = h.ctx
    for cb in integ.callbacks
        integ.finished && return nothing
        ctx.ncondition += 1
        _checked_anywhere(() -> cb.condition(integ.u, integ.t, integ), ctx.comm) || continue
        # The step's own point stands for the save before the affect!, or is the step's alone.
        saved && !cb.save_positions[1] && (ctx.loose = length(ctx.ts))
        cb.save_positions[1] && !saved && _save_here!(integ)
        cb.save_positions[1] && (ctx.kept = length(ctx.ts))
        saved = false
        integ.derivative_discontinuity = true
        _pin_step!(integ)
        before = ctx.dae ? copy(integ.u) : _check_residual(integ, cb.initializealg)
        stop = _affect!(() -> _checked_everywhere(() -> cb.affect!(integ), ctx.comm), integ)
        integ.finished && return nothing
        if stop !== nothing
            stopped = stop
            integ.derivative_discontinuity = false
            _stop!(integ, cb, stop, nothing, nothing, true, false)
            continue
        end
        if _anywhere(ctx.comm, integ.derivative_discontinuity)
            _reinitialize!(integ, cb.initializealg, before)
            integ.finished && return nothing
            _glee_moves(integ) && (h.moved = true)
            _write_state!(h, integ.u)
            LibPETSc.TSRestartStep(h.petsclib, h.ts)
            _dirty!(ctx)
        else
            # A cleared flag keeps BDF's past states and an FSAL slope, as OrdinaryDiffEq's do.
            _take_written_state!(integ, false)
        end
        integ.derivative_discontinuity = false
        if cb.save_positions[2]
            _save_here!(integ)
            _save_discretes!(integ, cb)
            ctx.kept = length(ctx.ts)
        end
    end
    stopped === nothing || _finish!(integ, stopped)
    return nothing
end

function _initialize_callbacks!(integ::PETScIntegrator, initialize_save::Bool)
    h = integ.h
    cbs = (integ.continuous..., integ.callbacks...)
    before = copy(integ.u)
    modified = false
    _checked_everywhere(h.ctx.comm) do
        for cb in cbs
            integ.derivative_discontinuity = false
            cb.initialize(cb, integ.u, integ.t, integ)
            modified |= integ.derivative_discontinuity
        end
    end
    integ.derivative_discontinuity = false
    _anywhere(h.ctx.comm, modified) &&
        _reinitialize!(integ, nothing, h.ctx.dae ? before : nothing)
    integ.finished && return nothing
    initialize_save && integ.opts.save_discretes && _discretes(integ.sol) !== nothing &&
        SciMLBase.save_discretes_if_enabled!(integ, integ.opts.callback; skip_duplicates = true)
    _everywhere(h.ctx.comm, integ.u == before) && return nothing
    _glee_moves(integ) && (integ.h.moved = true)
    copyto!(integ.uprev, integ.u)
    _write_state!(h, integ.u)
    LibPETSc.TSRestartStep(h.petsclib, h.ts)
    initialize_save && any(cb -> cb.save_positions[2], cbs) && _save_here!(integ)
    return nothing
end

# PETSc's GLLE has a whole solve, with no single step and no stop between steps.
function _refuse_glle(h, prob, cannot)
    LibPETSc.TSGetType(h.petsclib, h.ts) == "glle" || return nothing
    _destroy!(h)
    other = prob isa SciMLBase.AbstractDAEProblem ? "TSDAE(\"bdf\")" : "TSImplicit(\"bdf\")"
    throw(
        ArgumentError(
            "PETSc runs `glle` only as a whole solve, $cannot; solve without them, or use " *
                "another type such as `$other`",
        ),
    )
end

function _init_unlocked(
        prob::SupportedProblem, alg::AnyPETScTS;
        callback = nothing, tstops = (), d_discontinuities = (), kwargs...,
    )
    late = _late(tstops) ? tstops : nothing
    late === nothing && _check_real(tstops, :tstops)
    _check_real(d_discontinuities, :d_discontinuities)
    R = first(_eltypes(prob))
    tstops = late === nothing ? _times(R, tstops) : R[]
    d_discontinuities = _times(R, d_discontinuities)
    stops_given = vcat(tstops, d_discontinuities)
    callbacks, continuous = _split_callbacks(callback)
    h = _setup(prob, alg; tstops = stops_given, kwargs...)
    _refuse_glle(
        h, prob,
        "with no single step, so it cannot take `init` and `step!`, nor what a solve needs " *
            "them for: a callback, `tstops`, `d_discontinuities`, `isoutofdomain` or a " *
            "Float32 clock",
    )
    prob = _with_p(prob, h.ctx.p)
    if late !== nothing
        tstops = try
            given = late(h.ctx.p, prob.tspan)
            _check_real(given, :tstops)
            _times(R, given)
        catch
            _destroy!(h)
            rethrow()
        end
        stops_given = vcat(tstops, d_discontinuities)
    end
    try
        _with_options(() -> LibPETSc.TSSetUp(h.petsclib, h.ts), h)
        _match_steps_here!(h, stops_given)
    catch
        _destroy!(h)
        rethrow()
    end
    _mark_fresh!(h)
    _initial_save!(h)
    stops = _tstops(stops_given, h)
    dt0 = h.tdir * LibPETSc.TSGetTimeStep(h.petsclib, h.ts)
    # With `h` abstract, inferring this call leaves an edge Julia 1.10 takes 40 s to verify.
    integ = Base.inferencebarrier(PETScIntegrator)(
        alg, _integ_state(h.ctx, h.u0), _integ_state(h.ctx, h.u0), _user_t(h.tdir, h.t0),
        _user_t(h.tdir, h.t0),
        dt0, h.tdir,
        prob.p, h, prob, callbacks, continuous, prob.f,
        _make_opts(
            h, kwargs; tstops = stops, d_discontinuities = d_discontinuities,
            callback = callback,
        ),
        _integ_state(h.ctx, h.u0), _integ_state(h.ctx, h.u0, similar),
        _integ_state(h.ctx, h.u0, similar),
        Vector{R}[fill(R(NaN), _ncond(cb)) for cb in continuous],
        Vector{Float64}[fill(NaN, _ncond(cb)) for cb in continuous],
        _EventScratch{R}[_EventScratch{R}(_ncond(cb)) for cb in continuous], NamedTuple(kwargs),
        stops, something(late, tstops), d_discontinuities, d_discontinuities, dt0,
        _initial_solution(prob, alg, h, kwargs), false, false, nothing, 0,
    )
    if h.init_failed
        integ.sol = _initial_failure(prob, alg, h, kwargs)
        integ.finished = true
        return integ
    end
    try
        _initialize_callbacks!(integ, get(kwargs, :initialize_save, true))
    catch
        _destroy!(h)
        rethrow()
    end
    _past_discontinuity!(integ)
    return integ
end

function SciMLBase.__init(prob::SupportedProblem, alg::AnyPETScTS; kwargs...)
    _refuse_discrete(prob)
    return _locked(() -> _init_unlocked(prob, alg; kwargs...))
end

function _restore_prev!(integ::PETScIntegrator, outer)
    outer === nothing && return nothing
    integ.tprev = outer[1]
    copyto!(integ.uprev, outer[2])
    return nothing
end

function _reject_step!(integ::PETScIntegrator, before, outer, taken)
    h = integ.h
    ctx, pl = h.ctx, h.petsclib
    code, h.stopped = h.stopped, 0
    nstep, integ.dt, integ.dtcache, ctx.pdirty = before
    if code == 0
        integ.t = integ.tprev
        copyto!(integ.u, integ.uprev)
    end
    _glee_moves(integ) && (integ.h.moved = true)
    _write_state!(h, integ.u)
    LibPETSc.TSSetTime(pl, h.ts, integ.tdir * integ.t)
    LibPETSc.TSSetStepNumber(pl, h.ts, LibPETSc.PetscInt(nstep))
    floor = abs(getfield(integ.opts, :dtmin))
    forced = getfield(integ.opts, :force_dtmin)
    dt, at_floor = _retry_step(h, integ.tdir * integ.t, taken, floor, forced, code)
    if dt === nothing || _attempts(ctx, pl, h.ts) >= ctx.maxiters
        dt === nothing && code != 0 && _warn_failed_step(integ.alg, code, integ.opts.verbose)
        _restore_prev!(integ, outer)
        ctx.fstart = nothing
        _finish!(integ)
        return nothing
    end
    LibPETSc.TSSetTimeStep(pl, h.ts, dt)
    LibPETSc.TSRestartStep(pl, h.ts)
    at_floor || return _step_unlocked(integ, outer)
    domain, ctx.domain = ctx.domain, nothing
    try
        return _step_unlocked(integ, outer)
    finally
        ctx.domain = domain
    end
end

# PETSc needs dt_max strictly above dt_min.
_above(hi, lo) = hi > lo ? hi : nextfloat(lo)

# No setter sees a tolerance vector written in place, so each step takes it as it stands.
function _take_written_tolerances!(integ::PETScIntegrator)
    h = integ.h
    abstol, reltol = getfield(integ.opts, :abstol), getfield(integ.opts, :reltol)
    abstol isa Float64 && reltol isa Float64 && return nothing
    abstol isa AbstractVector || reltol isa AbstractVector || return nothing
    _checked_everywhere(h.ctx.comm) do
        _check_tol(abstol, length(h.u0), :abstol)
        _check_tol(reltol, length(h.u0), :reltol)
        _check_tol_pair(abstol, reltol)
    end
    _set_tolerances!(h, abstol, reltol)
    return nothing
end

function _take_written_time!(integ::PETScIntegrator)
    h = integ.h
    integ.tdir * integ.t == LibPETSc.TSGetTime(h.petsclib, h.ts) && return nothing
    _set_t_unlocked(integ, integ.t)
    return nothing
end

function _take_written_state!(integ::PETScIntegrator, restart::Bool = true)
    h = integ.h
    held = _with_u(u -> _read_state!(integ.ucache, h.ctx, u), h)
    _everywhere(h.ctx.comm, held == integ.u) && return nothing
    _glee_moves(integ) && (integ.h.moved = true)
    _write_state!(h, integ.u)
    restart && LibPETSc.TSRestartStep(h.petsclib, h.ts)
    _dirty!(h.ctx)
    return nothing
end

function _take_discontinuity!(integ::PETScIntegrator)
    h = integ.h
    # `set_u!` leaves `end_u` behind, so only a DAE state nothing touched passes as consistent.
    _reinitialize!(integ, nothing, h.ctx.dae ? copy(h.ctx.end_u) : nothing)
    integ.derivative_discontinuity = false
    integ.finished && return nothing
    _glee_moves(integ) && (integ.h.moved = true)
    _write_state!(h, integ.u)
    LibPETSc.TSRestartStep(h.petsclib, h.ts)
    _dirty!(h.ctx)
    return nothing
end

# GLEE steps from vectors of its own, which PETSc sets from the state only at setup.
function _glee_moves(integ::PETScIntegrator, u = integ.u)
    h = integ.h
    LibPETSc.TSGetType(h.petsclib, h.ts) == "glee" || return false
    held = _with_u(v -> _read_state!(similar(integ.u), h.ctx, v), h)
    return !_everywhere(h.ctx.comm, held == u)
end

const _GLEE_MOVED =
    "PETSc's `glee` steps from vectors of its own that it sets from the state only when " *
    "the solve starts, so it cannot step on from a state it did not step to: one changed " *
    "by a callback, `set_u!` or `u_modified!`, a ContinuousCallback's event, a step " *
    "`isoutofdomain` rejects, or `change_t_via_interpolation!`; use another type such as " *
    "`TSRK(\"4\")`, or `reinit!` to start again"

_times(R, ts) = ts isa Number ? [R(ts)] : collect(R, ts)

# SciMLBase's late-binding form: `tstops(p, tspan)`, called once the problem is initialized.
_late(tstops) = !(tstops isa Union{AbstractArray, Tuple, Number})

# d_discontinuities are right-continuous, so the next step starts an ulp past one.
function _past_discontinuity!(integ::PETScIntegrator)
    integ.finished && return nothing
    integ.t in integ.d_discontinuities || return nothing
    h = integ.h
    s = nextfloat(integ.tdir * integ.t)
    integ.t = _user_t(integ.tdir, s)
    LibPETSc.TSSetTime(h.petsclib, h.ts, s)
    LibPETSc.TSRestartStep(h.petsclib, h.ts)
    _dirty!(h.ctx)
    return nothing
end

function _tstops(tstops, h::TSHandles{<:Any, <:Any, R}) where {R}
    stops = sort!(unique!(h.tdir .* _times(R, tstops)))
    filter!(s -> h.t0 < s < h.tf, stops)
    return push!(stops, h.tf)
end

function _add_tstop_unlocked(integ::PETScIntegrator, t)
    isnan(t) && throw(ArgumentError("cannot add a tstop at NaN"))
    t = oftype(integ.t, t)
    s = integ.tdir * t
    s < integ.tdir * integ.t &&
        throw(ArgumentError("cannot add a tstop at $t, behind the current time $(integ.t)"))
    s > integ.h.tf && throw(
        ArgumentError(
            "cannot add a tstop at $t, beyond the final time $(integ.tdir * integ.h.tf); " *
                "PETScDiffEq cannot integrate past the problem's tspan",
        ),
    )
    i = searchsortedfirst(integ.tstops, s)
    (i <= length(integ.tstops) && integ.tstops[i] == s) || insert!(integ.tstops, i, s)
    return nothing
end

SciMLBase.add_tstop!(integ::PETScIntegrator, t) = _locked(() -> _add_tstop_unlocked(integ, t))
SciMLBase.has_tstop(integ::PETScIntegrator) = !isempty(integ.tstops)
# These return the queue key `tdir * t`, not the caller's time.
SciMLBase.first_tstop(integ::PETScIntegrator) = integ.tstops[1]
SciMLBase.pop_tstop!(integ::PETScIntegrator) = popfirst!(integ.tstops)

# `record = false` passes over the start's saves, as `reinit!` without `erase_sol` does.
function _initial_save!(h::TSHandles, record = true)
    ctx = h.ctx
    tol = _near(h.t0, ctx.tbound)
    landed = false
    while ctx.saveat_idx <= length(ctx.saveat) && ctx.saveat[ctx.saveat_idx] <= h.t0 + tol
        record && _record_end!(ctx, ctx.saveat[ctx.saveat_idx], h.u0)
        ctx.saveat_idx += 1
        landed = true
    end
    record && h.save_start && !landed && _record_end!(ctx, h.t0, h.u0)
    return nothing
end

# An empty `dus` keeps its type, so a solution's type does not depend on `dense`.
_user_time(h::TSHandles) = h.tdir > 0 ? (h.ctx.ts, h.ctx.dus) :
    (_user_t.(h.tdir, h.ctx.ts), eltype(h.ctx.dus)[-d for d in h.ctx.dus])

_nf(h::TSHandles) = h.ctx.nf + (h.ad_calls === nothing ? 0 : h.ad_calls[])

function _initial_solution(prob, alg, h::TSHandles, kwargs)
    ts, dus = _user_time(h)
    # The running `sol` shares these arrays, and `_record!` extends a reversed span's copies.
    h.tdir > 0 || ((h.ctx.user_ts, h.ctx.user_dus) = (ts, dus))
    stats = SciMLBase.DEStats(0)
    stats.nw = stats.nfpiter = stats.nfpconvfail = -1
    stats.nsolve = h.ctx.nsolve
    return SciMLBase.build_solution(
        prob, alg, ts, h.ctx.us; retcode = SciMLBase.ReturnCode.Default,
        dense = h.ctx.dense, interp = _interp(h.ctx, ts, dus), stats = stats,
        saved_subsystem = _saved_subsystem(prob, h.ctx),
        calculate_error = get(kwargs, :calculate_error, true),
    )
end

# `sol` is untyped, and the builtin `getfield` reads it without a dynamic dispatch.
function _live_stats!(integ::PETScIntegrator)
    h = integ.h
    st = _read_stats(h)
    integ.iter = st.iter
    ctx, stats = h.ctx, getfield(getfield(integ, :sol), :stats)
    stats isa SciMLBase.DEStats || return nothing
    stats.nf, stats.nf2, stats.njacs = _nf(h), ctx.nf2, ctx.njacs
    stats.nsolve, stats.ncondition = ctx.nsolve, ctx.ncondition
    stats.nnonliniter, stats.nnonlinconvfail = st.nnonliniter, st.nnonlinfail
    stats.naccept, stats.nreject = st.nsteps, st.nreject
    return nothing
end

# What a reused TS starts from: the context as `_setup` left it, before any save or step.
function _mark_fresh!(h::TSHandles)
    h.again === nothing && return nothing
    ctx = h.ctx
    h.fresh = Any[getfield(ctx, i) for i in 1:fieldcount(typeof(ctx))]
    for name in (:ts, :us, :dus)
        h.fresh[Base.fieldindex(typeof(ctx), name)] = empty(getfield(ctx, name))
    end
    return nothing
end

function _ts_state(h::TSHandles)
    pl, ts, ctx = h.petsclib, h.ts, h.ctx
    return (
        Any[getfield(ctx, i) for i in 1:fieldcount(typeof(ctx))], copy(ctx.u), copy(ctx.end_u),
        (h.t0, h.tf, h.u0, h.save_start, h.save_end, h.end_saveat, h.stopped, h.init_failed),
        h.ad_calls === nothing ? 0 : h.ad_calls[],
        LibPETSc.TSGetTime(pl, ts), LibPETSc.TSGetStepNumber(pl, ts),
        LibPETSc.TSGetTimeStep(pl, ts), LibPETSc.TSGetMaxTime(pl, ts),
        LibPETSc.TSGetConvergedReason(pl, ts),
        PETScCompat.with_local_array!(copy, h.u; read = true, write = false),
    )
end

function _restore_ts_state!(h::TSHandles, st)
    pl, ts, ctx = h.petsclib, h.ts, h.ctx
    fields, u, end_u, hs, ad, t, n, dt, tmax, reason, sol = st
    _return_work_vec!(ctx, ts)
    _release_work_vec!(ctx)
    for i in eachindex(fields)
        setfield!(ctx, i, fields[i])
    end
    ctx.workvec = C_NULL
    copyto!(ctx.u, u)
    copyto!(ctx.end_u, end_u)
    h.t0, h.tf, h.u0, h.save_start, h.save_end, h.end_saveat, h.stopped, h.init_failed = hs
    h.ad_calls === nothing || (h.ad_calls[] = ad)
    PETScCompat.with_local_array!(a -> copyto!(a, sol), h.u; read = false, write = true)
    LibPETSc.TSSetTime(pl, ts, t)
    LibPETSc.TSSetStepNumber(pl, ts, n)
    LibPETSc.TSSetTimeStep(pl, ts, dt)
    LibPETSc.TSSetMaxTime(pl, ts, tmax)
    LibPETSc.TSSetConvergedReason(pl, ts, reason)
    return nothing
end

# Puts `h` back where `_setup` would leave a new one for `prob`, keeping its PETSc objects.
# Returns false, touching nothing, when only a new `_setup` can do that.
function _reuse!(
        h::TSHandles{<:Any, <:Any, R, S}, prob, tstops; tssolve = false,
    ) where {R, S}
    a = h.again
    (a === nothing || h.destroyed || h.fresh === nothing) && return false
    pl, ts, ctx = h.petsclib, h.ts, h.ctx
    ps = _banded_as_sparse(_summed(prob, a.alg), S)
    t0u, tfu = R(ps.tspan[1]), R(ps.tspan[2])
    isfinite(t0u) && !isnan(tfu) && tfu != -h.tdir || return false
    t0, tf = h.tdir * t0u, h.tdir * tfu
    u0 = Vector{S}(vec(ps.u0))
    length(u0) == length(h.u0) || return false
    du0 = _start_du(ps, u0)
    ad = h.ad_calls === nothing ? 0 : h.ad_calls[]
    p, initialized = try
        _initialize!(
            u0, ps, ps, a.initializealg, h.f_init, h.jac_init, pl, nothing, t0u, tfu,
            real.(h.abstol), real.(h.reltol), a.dt, a.dtmax, du0,
        )
    finally
        h.ad_calls === nothing || (h.ad_calls[] = ad)
    end
    plan = _save_plan(R, t0, tf, h.tdir, a.save_args...)
    calls = [0, 0]
    dt = a.estimates ? _first_dt(h, a.dt_args..., t0u, t0, tf, tstops, u0, p, calls) : a.dt0
    p isa fieldtype(typeof(ctx), :p) || return false
    fresh = h.fresh
    _return_work_vec!(ctx, ts)
    _release_work_vec!(ctx)
    for i in eachindex(fresh)
        setfield!(ctx, i, fresh[i])
    end
    ctx.attempt_margin < 0 || _set_stage_check!(pl, ts, ctx, C_NULL)
    # PETSc's counts run on over the solves of one TS; these offsets take back the earlier ones.
    # TSSolve zeroes them itself when it starts on step 0.
    if !tssolve
        fails = Int(LibPETSc.TSGetSNESFailures(pl, ts))
        ctx.nreject = fails - Int(LibPETSc.TSGetStepRejections(pl, ts))
        ctx.nfail = -fails
        ctx.nits = -Int(LibPETSc.TSGetSNESIterations(pl, ts))
    end
    # The context comes back as the first solve's setup left it, its estimate's calls counted.
    ctx.nf += calls[1] - a.est_calls[1]
    ctx.nf2 += calls[2] - a.est_calls[2]
    ctx.p = p
    copyto!(ctx.u, u0)
    copyto!(ctx.end_u, u0)
    ctx.ts, ctx.us, ctx.dus = empty(ctx.ts), empty(ctx.us), empty(ctx.dus)
    ctx.saveat = plan[1]
    ctx.save_start = plan[3]
    ctx.end_s = t0
    ctx.fend = du0 === nothing ? nothing : h.tdir .* du0
    ctx.tbound = plan[6]
    ctx.tend = tf
    h.t0, h.tf, h.u0 = t0, tf, u0
    h.save_start, h.save_end, h.end_saveat = plan[3], plan[4], plan[5]
    h.stopped = 0
    h.init_failed = !initialized
    h.moved = false
    h.ad_calls === nothing || (h.ad_calls[] = 0)
    _write_state!(h, u0)
    LibPETSc.TSSetTime(pl, ts, t0)
    LibPETSc.TSSetStepNumber(pl, ts, LibPETSc.PetscInt(0))
    LibPETSc.TSSetTimeStep(pl, ts, a.estimates ? _first_step(dt, a.dtmin, a.force_dtmin, R) : dt)
    LibPETSc.TSSetMaxTime(pl, ts, _max_time(tf))
    _cap_step!(pl, ts, h.fixed)
    LibPETSc.TSSetMaxSteps(pl, ts, _maxsteps(a.step_limit))
    LibPETSc.TSSetConvergedReason(pl, ts, LibPETSc.TS_CONVERGED_ITERATING)
    LibPETSc.TSAdaptReset(pl, LibPETSc.TSGetAdapt(pl, ts))
    LibPETSc.TSRestartStep(pl, ts)
    a.hook[] === nothing || (POST_STEP_CTX[ts.ptr] = a.hook[])
    a.hook[] = nothing
    # A new setup would warn again.
    foreach(m -> @warn(m), a.warnings)
    a.dense_saveat && _warn_dense_saveat(a.verbose)
    return true
end

# As in OrdinaryDiffEq, a restart writes into the arrays the integrator holds, which callers
# may keep.
_refill(old, new) = typeof(old) === typeof(new) && size(old) == size(new) ? copyto!(old, new) : new

function _reinit_unlocked(
        integ::PETScIntegrator, u0, given::Bool;
        reset_dt = nothing, reinit_cache = true,
        t0 = integ.prob.tspan[1], tf = integ.prob.tspan[2],
        erase_sol = true, saveat = nothing, tstops = integ.tstops_cache,
        d_discontinuities = integ.d_discontinuities_cache,
        reinit_callbacks = true, initialize_save = true, reinit_dae = true,
    )
    _late(tstops) && (tstops = tstops(integ.p, (t0, tf)))
    _check_real(tstops, :tstops)
    _check_real(d_discontinuities, :d_discontinuities)
    # `_in_shape` refuses another length for a state of another shape.
    integ.prob.u0 isa AbstractVector && _check_length(integ.prob.u0, u0, integ.h.ctx.comm)
    R = typeof(integ.t)
    # A reversed span wraps the problem's functions in another type, which `integ.h` cannot hold.
    t0 == tf || isnan(t0) || isnan(tf) || sign(tf - t0) == integ.tdir || throw(
        ArgumentError(
            "`reinit!` cannot run the integrator from $t0 to $tf: it was made for a span " *
                "running $(integ.tdir > 0 ? "forward" : "backward") in time; make a new " *
                "integrator with `init` for the other direction",
        ),
    )
    u0 = _retype(integ.prob.u0, _in_shape(integ.prob.u0, u0))
    p = integ.p
    if reinit_dae && SciMLBase.has_initializeprob(integ.prob.f)
        u0, p = SciMLBase.late_binding_update_u0_p(integ.prob, u0, missing, t0, u0, p)
    end
    tstops, d_discontinuities = _times(R, tstops), _times(R, d_discontinuities)
    old = integ.h
    dt = reset_dt === false ? _proposed_dt_unlocked(integ) : nothing
    lazy_initialization = reinit_dae ? nothing : true
    prob = SciMLBase.remake(
        integ.prob; u0, p, tspan = _retype(integ.prob.tspan, (t0, tf)), lazy_initialization,
    )
    if prob isa SciMLBase.DAEProblem &&
            _everywhere(old.ctx.comm, given && _starts_at_end(old.ctx, prob, integ.tdir))
        du0 = _integ_state(old.ctx, integ.tdir .* old.ctx.fend, identity)
        prob = SciMLBase.remake(prob; du0, lazy_initialization)
    end
    written = getfield(integ.opts, :written)
    # No setter sees a tolerance vector written in place, so compare it with the one set up.
    moved = filter(
        k -> _anywhere(old.ctx.comm, getfield(integ.opts, k) != getfield(old, k)),
        [:abstol, :reltol],
    )
    carried = Tuple(union(written, moved))
    kept = NamedTuple{carried}(map(k -> getfield(integ.opts, k), carried))
    setup_kwargs = merge(integ.kwargs, kept)
    # As in OrdinaryDiffEq, a fixed step made live keeps the step it has.
    get(setup_kwargs, :adaptive, true) === false && get(setup_kwargs, :dt, nothing) === nothing &&
        (setup_kwargs = merge(setup_kwargs, (dt = abs(_proposed_dt_unlocked(integ)),)))
    # As in OrdinaryDiffEq, a new saveat keeps the save_start and save_end init worked out.
    saveat === nothing || (
        setup_kwargs = merge(
            setup_kwargs, (saveat = saveat, save_start = old.save_start, save_end = old.save_end),
        )
    )
    reinit_dae || (setup_kwargs = merge(setup_kwargs, (initializealg = SciMLBase.NoInit(),)))
    if !erase_sol && !old.ctx.dense && old.ctx.save_idxs !== nothing && !isempty(old.ctx.ts)
        setup_kwargs = merge(setup_kwargs, (dense = false,))
    end
    stops = vcat(tstops, d_discontinuities)
    before = erase_sol && saveat === nothing && reinit_dae && old.fresh !== nothing &&
        !old.destroyed && isempty(carried) ? _ts_state(old) : nothing
    reused = before !== nothing && _reuse!(old, prob, stops)
    h = reused ? old : _setup(
            prob, integ.alg; tstops = stops, setup_kwargs..., direction = integ.tdir,
        )
    try
        if !reused
            _with_options(() -> LibPETSc.TSSetUp(h.petsclib, h.ts), h)
            _match_steps_here!(h, stops)
            # Built for this call's own saveat, init or dense, which a later reinit! drops.
            saveat === nothing && reinit_dae && erase_sol ? _mark_fresh!(h) : (h.again = nothing)
        end
        reused && _match_steps_here!(h, stops)
        if !erase_sol
            append!(h.ctx.ts, old.ctx.ts)
            append!(h.ctx.us, old.ctx.us)
            if h.ctx.dense
                if old.ctx.dense
                    append!(h.ctx.dus, old.ctx.dus)
                else
                    for (t, u) in zip(old.ctx.ts, old.ctx.us)
                        push!(h.ctx.dus, _kept(h.ctx, _derivative(h.ctx, t, u)))
                    end
                end
            end
        end
        initialize_save && _initial_save!(h, erase_sol)
        if reset_dt === true
            dt = _estimate_dt(
                h, _make_opts(h, setup_kwargs), h.u0, h.t0,
                _tstops(vcat(tstops, d_discontinuities), h),
            )
        end
    catch
        reused ? _restore_ts_state!(h, before) : _destroy!(h)
        rethrow()
    end
    try
        integ.h = h
    catch
        reused || _destroy!(h)
        rethrow()
    end
    reused || _destroy!(old)
    h.ctx.kept = 0
    h.ctx.loose = 0
    if p !== integ.p || _overrides(get(setup_kwargs, :initializealg, DiffEqBase.DefaultInit()), prob.f)
        setfield!(integ, :p, convert(fieldtype(typeof(integ), :p), h.ctx.p))
        integ.prob = _with_p(integ.prob, integ.p)
    end
    integ.u = _refill(integ.u, _integ_state(h.ctx, h.u0))
    integ.uprev = _refill(integ.uprev, _integ_state(h.ctx, h.u0))
    integ.f = integ.prob.f
    integ.ucache = _refill(integ.ucache, _integ_state(h.ctx, h.u0))
    integ.tmp1 = _refill(integ.tmp1, _integ_state(h.ctx, h.u0, similar))
    integ.tmp2 = _refill(integ.tmp2, _integ_state(h.ctx, h.u0, similar))
    integ.tdir = h.tdir
    integ.t = _user_t(h.tdir, h.t0)
    integ.tprev = _user_t(h.tdir, h.t0)
    integ.dt = h.tdir * LibPETSc.TSGetTimeStep(h.petsclib, h.ts)
    integ.dtcache = integ.dt
    integ.tstops = _tstops(vcat(tstops, d_discontinuities), h)
    integ.d_discontinuities = d_discontinuities
    integ.opts = _make_opts(
        h, setup_kwargs; tstops = integ.tstops, d_discontinuities = d_discontinuities,
        callback = getfield(integ.opts, :callback),
    )
    append!(getfield(integ.opts, :written), carried)
    integ.finished = false
    integ.iter = 0
    dt === nothing || _use_dt!(integ, dt, reset_dt === true)
    for ev in integ.event_t
        fill!(ev, NaN)
    end
    integ.derivative_discontinuity = false
    sol = _initial_solution(integ.prob, integ.alg, h, integ.kwargs)
    integ.sol = erase_sol ? sol : _with_discretes(sol, _discretes(integ.sol))
    if h.init_failed
        integ.sol = _initial_failure(integ.prob, integ.alg, h, integ.kwargs)
        integ.finished = true
        return nothing
    end
    reinit_callbacks && _initialize_callbacks!(integ, initialize_save)
    _past_discontinuity!(integ)
    return nothing
end

_retype(old, new) = !(eltype(old) <: Union{AbstractFloat, Complex}) ? new :
    new isa AbstractArray ? _partition(new, new, eltype(old)) : eltype(old).(new)

# Whether the derivative `ctx` holds is the one at the start of `prob`.
_starts_at_end(ctx, prob, tdir) = ctx.fend !== nothing && !ctx.pdirty &&
    tdir * oftype(ctx.end_s, prob.tspan[1]) == ctx.end_s && _same_entries(prob.u0, ctx.end_u)

# `f` keeps seeing the problem's shape and array type, so another is read in linear order.
function _in_shape(old, new)
    new isa AbstractArray || return new
    retype = typeof(similar(new, eltype(old))) != typeof(similar(old)) || _static(new) != _static(old)
    retype || size(new) != size(old) || return new
    retype || !(old isa AbstractVector && new isa AbstractVector) || return new
    length(new) == length(old) || throw(
        DimensionMismatch(
            "`reinit!` was given a state of size $(size(new)), but the problem's `u0` has " *
                "size $(size(old)); give one with its $(length(old)) entries",
        ),
    )
    T = eltype(old) <: Union{AbstractFloat, Complex} ? eltype(old) : eltype(new)
    return retype ? _partition(old, new, T) : reshape(new, size(old))
end

SciMLBase.reinit!(integ::PETScIntegrator; kwargs...) =
    _locked(() -> _reinit_unlocked(integ, integ.prob.u0, false; kwargs...))
SciMLBase.reinit!(integ::PETScIntegrator, u0; kwargs...) =
    _locked(() -> _reinit_unlocked(integ, u0, true; kwargs...))

@static if isdefined(SciMLBase, :has_reinit)
    SciMLBase.has_reinit(::PETScIntegrator) = true
end

function _finish!(integ::PETScIntegrator, retcode = nothing)
    integ.finished && return nothing
    h = integ.h
    retcode === nothing || (integ.sol = SciMLBase.solution_new_retcode(integ.sol, retcode))
    _checked_everywhere(h.ctx.comm) do
        for cb in (integ.continuous..., integ.callbacks...)
            cb.finalize(cb, integ.u, integ.t, integ)
        end
    end
    _warn_unread_options(h)
    st = _read_stats(h)
    integ.iter = st.iter
    s = integ.tdir * integ.t
    unsaved = !_last_recorded(h.ctx, s)
    sol = _assemble(
        integ.prob, integ.alg, h, s, copy(integ.u), st, integ.kwargs, integ.opts.verbose,
    )
    sol = _with_discretes(sol, _discretes(integ.sol))
    integ.sol = retcode === nothing ? sol : SciMLBase.solution_new_retcode(sol, retcode)
    # As in OrdinaryDiffEq, a finalizer's discretes are saved with an end point added here.
    unsaved && integ.opts.save_discretes && _last_recorded(h.ctx, s) &&
        _discretes(sol) !== nothing &&
        SciMLBase.save_final_discretes!(integ, integ.opts.callback)
    integ.finished = true
    # A serial TS that ended well outlives the solve, for `reinit!` to start again on it.
    if h.again === nothing || h.stopped != 0 || h.ctx.err !== nothing ||
            !SciMLBase.successful_retcode(integ.sol.retcode)
        _destroy!(h)
    else
        h.again.hook[] = pop!(POST_STEP_CTX, h.ts.ptr, nothing)
    end
    h.ctx.comm === nothing || _throw_if_threw!(h.ctx)
    return nothing
end

function _terminate_unlocked(
        integ::PETScIntegrator, retcode = SciMLBase.ReturnCode.Terminated,
    )
    empty!(integ.tstops)
    if integ.stop === nothing
        _finish!(integ, retcode)
        _destroy!(integ.h)
    else
        integ.stop = retcode
        integ.sol = SciMLBase.solution_new_retcode(integ.sol, retcode)
    end
    return nothing
end

# Runs an affect!, holding a terminate! it makes until the callback's own saves are done.
function _affect!(f, integ::PETScIntegrator)
    integ.stop = SciMLBase.ReturnCode.Default
    stop = nothing
    try
        f()
    finally
        integ.stop == SciMLBase.ReturnCode.Default || (stop = integ.stop)
        integ.stop = nothing
    end
    return stop
end

function _stop!(
        integ::PETScIntegrator, cb, retcode, pre, crossing = nothing, modified = true,
        finish = true,
    )
    pre === nothing || _record_pre!(integ.h.ctx, integ.tdir * integ.t, pre..., modified)
    if cb.save_positions[2] && modified
        _save_here!(integ)
        _save_discretes!(integ, cb, crossing)
    end
    finish && _finish!(integ, retcode)
    return nothing
end

SciMLBase.terminate!(integ::PETScIntegrator, retcode = SciMLBase.ReturnCode.Terminated) =
    _locked(() -> _terminate_unlocked(integ, retcode))

function _save_step!(
        integ::PETScIntegrator, upto, endpoint::Bool;
        slack = _near(upto, integ.h.ctx.tbound),
    )
    h = integ.h
    ctx = h.ctx
    tol = _near(integ.t, ctx.tbound)
    n = length(ctx.ts)
    on = integ.opts.save_on
    landed = false
    while ctx.saveat_idx <= length(ctx.saveat) &&
            ctx.saveat[ctx.saveat_idx] <= integ.tdir * upto + slack
        want = ctx.saveat[ctx.saveat_idx]
        if on && abs(want - integ.tdir * integ.t) <= tol
            _record_end!(ctx, want, integ.u)
            landed = true
        elseif on
            _record!(ctx, want, _interpolate!(integ, want))
        end
        ctx.saveat_idx += 1
    end
    endpoint && on && ctx.save_everystep && !landed &&
        _record_end!(ctx, integ.tdir * upto, integ.u)
    return length(ctx.ts) > n && _last_recorded(ctx, integ.tdir * upto)
end

# MATCHSTEP's `bad hmax` check fails on long spans in PETSc 3.22's 32-bit x86 build. Elsewhere
# t + (tmax - t) misses tmax by up to |tmax - t| eps / 2 + |tmax| eps / 2, which fails its
# 10 eps |tmax| only for a step at least 19 |tmax| long, as on a span that ends near 0.
_bad_hmax(h, stops = ()) = Sys.ARCH === :i686 || _off_max_time(h.t0, h.tf) ||
    any(s -> _off_max_time(h.t0, h.tdir * s), stops)

_off_max_time(t0, tmax) = !iszero(tmax) && abs(tmax - t0) > 8 * abs(tmax)

# TSSolve refuses PETSc's evaluation times under any mode but MATCHSTEP; -ts_eval_times
# arrived in 3.23 as a separate key. Asked of the options PETSc holds, so its own last-wins
# and case rules apply; both are names PETSc reads anyway, so asking leaves no warning out.
function _evaluates(h)
    h.opts === nothing && return false
    pl = h.petsclib
    function set(name)
        found, buf = Ref{LibPETSc.PetscBool}(LibPETSc.PETSC_FALSE), zeros(UInt8, 256)
        _check_code(
            ccall(
                _symbol(pl, :PetscOptionsGetString), LibPETSc.PetscErrorCode,
                (Ptr{Cvoid}, Ptr{Cchar}, Ptr{Cchar}, Ptr{UInt8}, Csize_t, Ptr{LibPETSc.PetscBool}),
                h.opts.ptr, C_NULL, name, buf, sizeof(buf), found,
            ),
        )
        n = something(findfirst(iszero, buf), length(buf) + 1) - 1
        return found[] == LibPETSc.PETSC_TRUE && !isempty(strip(String(buf[1:n])))
    end
    return set("-ts_time_span") || _petsc_version(pl) >= v"3.23" && set("-ts_eval_times")
end

# The span is set before the options, so an option can move either end of it.
function _refuse_span_options(pl, ts, t0, tmax)
    LibPETSc.TSGetTime(pl, ts) == t0 && LibPETSc.TSGetMaxTime(pl, ts) == tmax || throw(
        ArgumentError(
            "`-ts_init_time` and `-ts_max_time` cannot move the ends of `tspan`; " *
                "change `tspan` instead",
        ),
    )
    _exact_final_time(pl, ts) == LibPETSc.TS_EXACTFINALTIME_STEPOVER && throw(
        ArgumentError(
            "`-ts_exact_final_time stepover` ends the solve past the end of `tspan`; " *
                "use `matchstep` or `interpolate`",
        ),
    )
    return nothing
end

# PETSc's steps for these never reach TSAdaptChoose, which is where MATCHSTEP acts.
const _SKIPS_MATCHSTEP = ("basicsymplectic", "glle", "mprk")

# PETSc then steps over the final time, and `_matchstep!` applies its rule after each step.
function _take_matchstep!(h::TSHandles)
    pl, ts = h.petsclib, h.ts
    LibPETSc.TSGetType(pl, ts) in _SKIPS_MATCHSTEP && return nothing
    LibPETSc.TSSetExactFinalTime(pl, ts, LibPETSc.TS_EXACTFINALTIME_STEPOVER)
    h.ctx.own_matchstep = true
    return nothing
end

# The MATCHSTEP block of PETSc 3.22's TSAdaptChoose, without its `bad hmax` check.
function _matchstep!(pl, ts)
    t, p = LibPETSc.TSGetTime(pl, ts), LibPETSc.TSGetTimeStep(pl, ts)
    tmax = LibPETSc.TSGetMaxTime(pl, ts)
    t < tmax || return nothing
    tend, hmax, q = t + p, tmax - t, p
    tend > tmax && (q = hmax)
    tend < tmax && 2p > hmax && (q = hmax / 2)
    tend < tmax && p * oftype(p, 1.01) > hmax && (q = hmax)
    q == p || LibPETSc.TSSetTimeStep(pl, ts, q)
    return nothing
end

# TSSolve's cut of the first step under MATCHSTEP.
function _cut_first_step!(pl, ts)
    p = LibPETSc.TSGetTimeStep(pl, ts)
    left = LibPETSc.TSGetMaxTime(pl, ts) - LibPETSc.TSGetTime(pl, ts)
    p != left && (p >= left || left - p <= 10 * eps(typeof(p)) * left) &&
        LibPETSc.TSSetTimeStep(pl, ts, left)
    return nothing
end

# MATCHSTEP refuses a step leaving under 10 eps (1.2e-6 in Float32) before a stop.
function _match_steps_here!(
        h::TSHandles{<:Any, <:Any, R}, stops = (); tssolve = false,
    ) where {R}
    # TSStep never stores the solutions these options exist for.
    !tssolve && _evaluates(h) && throw(
        ArgumentError(
            "`-ts_time_span` and `-ts_eval_times` need PETSc's TSSolve, which this solve " *
                "does not use (it steps with TSStep, for example because of callbacks or " *
                "tstops); use `saveat` and `tstops` instead",
        ),
    )
    pl, ts = h.petsclib, h.ts
    mode = _exact_final_time(pl, ts)
    if R !== Float32
        # A kept TS takes the mode its new span needs, whichever an earlier span left. A
        # user's stepover is refused, so a stepover here is this package's.
        mode == LibPETSc.TS_EXACTFINALTIME_INTERPOLATE && return nothing
        if _bad_hmax(h, stops) && !(tssolve && _evaluates(h))
            mode == LibPETSc.TS_EXACTFINALTIME_STEPOVER ? (h.ctx.own_matchstep = true) :
                _take_matchstep!(h)
        else
            mode == LibPETSc.TS_EXACTFINALTIME_STEPOVER &&
                LibPETSc.TSSetExactFinalTime(pl, ts, LibPETSc.TS_EXACTFINALTIME_MATCHSTEP)
            h.ctx.own_matchstep = false
        end
        return nothing
    end
    mode == LibPETSc.TS_EXACTFINALTIME_MATCHSTEP || return nothing
    LibPETSc.TSSetExactFinalTime(pl, ts, LibPETSc.TS_EXACTFINALTIME_STEPOVER)
    h.matches = true
    h.fixed = LibPETSc.TSAdaptGetType(pl, LibPETSc.TSGetAdapt(pl, ts)) == "none"
    return nothing
end

# PETSc's MATCHSTEP rule, so no sliver is left before the stop.
function _match_step!(pl, ts, remaining, s, fixed)
    p = LibPETSc.TSGetTimeStep(pl, ts)
    q = p * oftype(p, 1.01) > remaining ? remaining : 2p > remaining ? remaining / 2 : p
    fixed || (q = max(q, min(remaining, _min_step(s))))
    q == p || LibPETSc.TSSetTimeStep(pl, ts, q)
    return p
end

function _match_step!(integ::PETScIntegrator, remaining)
    h = integ.h
    p = _match_step!(h.petsclib, h.ts, remaining, integ.tdir * integ.t, h.fixed)
    h.fixed || (integ.dtcache = integ.tdir * p)
    return nothing
end

function _resumed_step(pl, ts, dtcache, stop, matches, fixed)
    matches && return fixed ? dtcache : max(dtcache, _min_step(stop))
    fixed && return dtcache
    # PETSc cuts its proposal only while its clock is short of its max time.
    LibPETSc.TSGetTime(pl, ts) < LibPETSc.TSGetMaxTime(pl, ts) && return dtcache
    return max(dtcache, LibPETSc.TSGetTimeStep(pl, ts))
end

function _resumed_step(integ::PETScIntegrator, stop)
    h = integ.h
    return _resumed_step(
        h.petsclib, h.ts, integ.tdir * integ.dtcache, stop, h.matches,
        h.matches ? h.fixed : _fixed_step(h),
    )
end

_fixed_step(h::TSHandles) =
    LibPETSc.TSAdaptGetType(h.petsclib, LibPETSc.TSGetAdapt(h.petsclib, h.ts)) == "none"

# `sol` is untyped and a ReturnCode crossing it is boxed: compare past it, with `code` constant.
@inline _retcode_is(integ::PETScIntegrator, code) = _retcode_is(getfield(integ, :sol), code)
_retcode_is(sol, code) = sol.retcode == code

function _step_unlocked(integ::PETScIntegrator, outer = nothing)
    integ.finished && _retcode_is(integ, SciMLBase.ReturnCode.InitialFailure) &&
        return nothing
    integ.finished && throw(
        ArgumentError(
            "this integrator has finished at t = $(integ.t) and cannot step further; " *
                "call reinit! to restart it",
        ),
    )
    h = integ.h
    # TSStep cannot move a zero span, which ends where it starts.
    h.t0 == h.tf && return _finish!(integ)
    ctx, pl = h.ctx, h.petsclib
    if _attempts(ctx, pl, h.ts) >= ctx.maxiters
        _finish!(integ)
        return nothing
    end
    if outer === nothing && _anywhere(ctx.comm, integ.derivative_discontinuity)
        _take_discontinuity!(integ)
        integ.finished && return nothing
    end
    outer === nothing && _take_written_time!(integ)
    outer === nothing && _take_written_state!(integ)
    outer === nothing && _take_written_tolerances!(integ)
    h.moved && throw(ArgumentError(_GLEE_MOVED))
    # A live switch of `adaptive` steps on from the step PETSc has proposed.
    if outer === nothing && h.switched
        integ.dtcache = integ.tdir * LibPETSc.TSGetTimeStep(pl, h.ts)
        h.switched = false
    end
    _cap_step!(pl, h.ts, h.fixed)
    dtprev = integ.tdir * LibPETSc.TSGetTimeStep(pl, h.ts)
    before = (Int(LibPETSc.TSGetStepNumber(pl, h.ts)), integ.dt, integ.dtcache, ctx.pdirty)
    prev = outer === nothing && ctx.domain !== nothing ? (integ.tprev, copy(integ.uprev)) : outer
    start = integ.t
    reuse = ctx.hermite && integ.tdir * integ.t == ctx.end_s &&
        _everywhere(ctx.comm, _same_entries(integ.u, ctx.end_u) && !ctx.pdirty)
    ctx.fstart = reuse ? ctx.fend : nothing
    ctx.pdirty = false
    tol = _near(h.tf, ctx.tbound)
    _pop_reached_tstops!(integ, ctx, false)
    # PETSc keeps the step shortened onto its max time, so `dtcache` holds the uncut one.
    stop = !isempty(integ.tstops) && integ.tstops[1] < h.tf - tol ? integ.tstops[1] : nothing
    target = stop === nothing ? h.tf : stop
    # Stages that round past a stop are evaluated at it, as at tf.
    ctx.tend = target
    # TSSetMaxTime reads -1 as PETSC_DETERMINE.
    smax = target == -1 ? nextfloat(target) : _max_time(target)
    LibPETSc.TSSetMaxTime(pl, h.ts, smax)
    if h.matches
        _match_step!(integ, target - integ.tdir * integ.t)
    elseif LibPETSc.TSGetTimeStep(pl, h.ts) > smax - integ.tdir * integ.t
        # TSAdaptChoose rejects a step past the max time, so it is shortened here.
        LibPETSc.TSSetTimeStep(pl, h.ts, smax - integ.tdir * integ.t)
    end
    h.stopped = 0
    (ctx.retry_fp || ctx.comm !== nothing) && ctx.workvec == C_NULL &&
        _hold_work_vec!(ctx, h.ts)
    _arm_attempts!(ctx, h.ts.ptr)
    _mark_trial!(ctx, h.ts.ptr)
    failure = _run!(h) do
        LibPETSc.TSStep(pl, h.ts)
        _linear_bdf_slope!(h)
    end
    if _threw!(ctx)
        err = ctx.err
        _finish!(integ)
        throw(err)
    end
    failure === nothing || throw(failure)
    if h.stopped != 0 && SciMLBase.isadaptive(integ) && _retryable!(h)
        return _reject_step!(integ, before, prev, LibPETSc.TSGetTimeStep(pl, h.ts))
    end
    h.stopped == 0 ? _undo_failed_irk!(ctx, pl, h.ts.ptr) :
        _warn_failed_step(integ.alg, h.stopped, integ.opts.verbose)
    integ.t = _user_t(integ.tdir, LibPETSc.TSGetTime(pl, h.ts))
    if integ.tdir * integ.t <= integ.tdir * start
        if h.stopped == 0 && Int(LibPETSc.TSGetConvergedReason(pl, h.ts)) == 0
            _stalled!(h, integ.alg, integ.t, integ.opts.verbose)
        end
        _restore_prev!(integ, prev)
        _finish!(integ)
        return nothing
    end
    ctx.own_matchstep && _matchstep!(pl, h.ts)
    copyto!(integ.uprev, integ.u)
    integ.tprev = start
    if stop === nothing
        h.matches || (integ.dtcache = integ.tdir * LibPETSc.TSGetTimeStep(pl, h.ts))
        if integ.tdir * integ.t != h.tf && integ.tdir * integ.t >= h.tf - tol
            integ.t = _user_t(integ.tdir, h.tf)
            LibPETSc.TSSetTime(pl, h.ts, h.tf)
        end
    elseif integ.tdir * integ.t >= stop - _near(stop, ctx.tbound)
        resumed = _resumed_step(integ, stop)
        integ.t = _user_t(integ.tdir, stop)
        LibPETSc.TSSetTime(pl, h.ts, stop)
        LibPETSc.TSSetTimeStep(pl, h.ts, resumed)
    elseif !h.matches && !_fixed_step(h)
        # PETSc has cut this proposal to the stop, so it is a lower bound of the uncut one.
        integ.dtcache = integ.tdir * LibPETSc.TSGetTimeStep(pl, h.ts)
    end
    integ.dt = integ.t - integ.tprev
    _with_u(u -> _read_state!(integ.u, ctx, u), h)
    if ctx.domain !== nothing && SciMLBase.isadaptive(integ) &&
            _predicate(() -> ctx.domain(_user_state(ctx.wrapped_u, integ.u), ctx.p, integ.t), ctx)
        return _reject_step!(integ, before, prev, abs(integ.t - integ.tprev))
    end
    _end_step_here!(integ)
    (ctx.dae || ctx.mass_slope) && _keep_dae_slope!(integ)
    # Only callbacks see the stats before the step's end updates them again.
    isempty(integ.callbacks) && isempty(integ.continuous) || _live_stats!(integ)
    fired = _apply_continuous_callbacks!(integ, dtprev)
    integ.finished && return nothing
    saved = fired === false && _save_step!(integ, integ.t, true)
    # Discrete callbacks run with the stop they landed on still at the head of the queue.
    _apply_callbacks!(integ, saved, fired isa Bool ? nothing : fired)
    _pop_reached_tstops!(integ, ctx)
    integ.finished && return nothing
    if integ.tdir * integ.t < h.tf - tol
        hnext = LibPETSc.TSGetTimeStep(pl, h.ts)
        limit = isempty(integ.tstops) ? h.tf : min(integ.tstops[1], h.tf)
        if ctx.dtmin > 0 && hnext < ctx.dtmin && integ.tdir * integ.t + hnext < limit - tol
            ctx.dt_too_small = true
        elseif ctx.unstable !== nothing &&
                _predicate(
                () -> ctx.unstable(
                    integ.tdir * hnext, _user_state(ctx.wrapped_u, integ.u), ctx.p, integ.t,
                ), ctx,
            )
            ctx.unstable_hit = true
            _unstable_check_hit!(ctx, integ.tdir * integ.t)
        end
    end
    if !_everywhere(ctx.comm, all(isfinite, integ.u)) || integ.tdir * integ.t >= h.tf - tol ||
            ctx.unstable_hit ||
            ctx.dt_too_small || _attempts(ctx, pl, h.ts) >= ctx.maxiters
        _finish!(integ)
    else
        _past_discontinuity!(integ)
        _live_stats!(integ)
        _retcode_is(integ, SciMLBase.ReturnCode.Default) && (
            integ.sol =
                SciMLBase.solution_new_retcode(integ.sol, SciMLBase.ReturnCode.Success)
        )
    end
    return nothing
end

SciMLBase.step!(integ::PETScIntegrator) = _locked(() -> _step_unlocked(integ))

function _solve_integrator_unlocked(integ::PETScIntegrator)
    while !integ.finished
        SciMLBase.step!(integ)
    end
    return integ.sol
end

SciMLBase.solve!(integ::PETScIntegrator) = _locked(() -> _solve_integrator_unlocked(integ))

SciMLBase.done(integ::PETScIntegrator) = integ.finished

# SciMLBase's generic checks with step!'s rules; step! already warns, so this does not.
# Collective on a distributed integrator, as step! is.
function SciMLBase.check_error(integ::PETScIntegrator)
    RC = SciMLBase.ReturnCode
    code = integ.sol.retcode::RC.T
    code == RC.Success || code == RC.Default || return code
    h = integ.h
    ctx, pl = h.ctx, h.petsclib
    isnan(integ.dt) && return RC.DtNaN
    _attempts(ctx, pl, h.ts) > ctx.maxiters && return RC.MaxIters
    hnext = LibPETSc.TSGetTimeStep(pl, h.ts)
    tol = _near(h.tf, ctx.tbound)
    limit = isempty(integ.tstops) ? h.tf : min(integ.tstops[1], h.tf)
    ctx.dtmin > 0 && hnext < ctx.dtmin && integ.tdir * integ.t + hnext < limit - tol &&
        return RC.DtLessThanMin
    ctx.unstable !== nothing && _predicate(
        () -> ctx.unstable(
            integ.tdir * hnext, _user_state(ctx.wrapped_u, integ.u), ctx.p, integ.t,
        ), ctx,
    ) && return RC.Unstable
    return RC.Success
end

function _postamble_unlocked(integ::PETScIntegrator)
    integ.finished || _finish!(integ, integ.sol.retcode)
    return nothing
end

SciMLBase.postamble!(integ::PETScIntegrator) = _locked(() -> _postamble_unlocked(integ))

SciMLBase.last_step_failed(integ::PETScIntegrator) =
    integ.finished && !SciMLBase.isadaptive(integ) &&
    integ.sol.retcode == SciMLBase.ReturnCode.ConvergenceFailure

SciMLBase.change_t_via_interpolation!(
    integ::PETScIntegrator, t, modify_save_endpoint::Type{Val{T}}, reinitialize_alg,
) where {T} = SciMLBase.change_t_via_interpolation!(integ, t, modify_save_endpoint)

SciMLBase.set_abstol!(integ::PETScIntegrator, abstol) = (integ.opts.abstol = abstol; nothing)
SciMLBase.set_reltol!(integ::PETScIntegrator, reltol) = (integ.opts.reltol = reltol; nothing)

_counted(::Nothing, calls, k) = nothing
_counted(f, calls, k) = function (du, u, p, t)
    calls[k] += 1
    return f(du, u, p, t)
end

function _estimate_dt(h::TSHandles{<:Any, <:Any, R}, opts, u, s, stops) where {R}
    ctx = h.ctx
    dtmin = abs(getfield(opts, :dtmin))
    ctx.dae && return max(R(1.0e-6) * _span(h.t0, h.tf), _min_step(s))
    ctx.M === nothing ||
        return max(nextfloat(max(dtmin, eps(s))), R(1.0e-6), _min_step(s))
    i = findfirst(>(s), stops)
    stop = i === nothing ? h.tf : min(stops[i], h.tf)
    threw, calls = Ref{Any}(nothing), [0, 0]
    f2 = ctx.f2! === nothing ? nothing : _guard_f(ctx.f2!, ctx.comm, threw)
    dt = _initial_dt(
        _counted(_guard_f(ctx.f!, ctx.comm, threw), calls, 1), _counted(f2, calls, 2),
        u, ctx.p, s, one(R), _running_order(h.petsclib, h.ts, ctx.alg_name),
        getfield(opts, :abstol), getfield(opts, :reltol), dtmin,
        min(abs(getfield(opts, :dtmax)), stop - s), ctx.comm,
    )
    ctx.nf += calls[1]
    ctx.nf2 += calls[2]
    _throw_anywhere(ctx.comm, threw[])
    return dt
end

function _use_dt!(integ::PETScIntegrator, dt, estimated = false)
    dt = abs(oftype(integ.t, dt))
    integ.dt = integ.tdir * dt
    estimated && !SciMLBase.isadaptive(integ) && return nothing
    h = integ.h
    if estimated
        _hand_step!(h, dt, getfield(integ.opts, :dtmin), getfield(integ.opts, :force_dtmin))
        _cap_step!(h.petsclib, h.ts, h.fixed)
        integ.dt = integ.tdir * LibPETSc.TSGetTimeStep(h.petsclib, h.ts)
    else
        LibPETSc.TSSetTimeStep(h.petsclib, h.ts, dt)
    end
    integ.dtcache = integ.dt
    return nothing
end

function _auto_dt_unlocked(integ::PETScIntegrator)
    integ.finished && return nothing
    h = integ.h
    _use_dt!(
        integ, _estimate_dt(h, integ.opts, vec(integ.u), integ.tdir * integ.t, integ.tstops),
        true,
    )
    _live_stats!(integ)
    return nothing
end

SciMLBase.auto_dt_reset!(integ::PETScIntegrator) = _locked(() -> _auto_dt_unlocked(integ))

_no_resize() = throw(
    ArgumentError(
        "PETScDiffEq cannot change the length of the state: PETSc sizes its vectors, " *
            "matrices and solvers when the integrator is made, so a state of another " *
            "length needs a new integrator",
    ),
)
_check_length(u, v, comm = nothing) = _checked_everywhere(comm) do
    length(v) == length(u) || throw(
        ArgumentError(
            "PETScDiffEq cannot change the length of the state: it has $(length(u)) " *
                "entries and was given $(length(v)), and a state of another length needs a " *
                "new integrator",
        ),
    )
end
Base.resize!(::PETScIntegrator, ::Int) = _no_resize()
Base.deleteat!(::PETScIntegrator, idxs) = _no_resize()
SciMLBase.addat!(::PETScIntegrator, idxs, val = nothing) = _no_resize()

include("autodiff.jl")
include("adjoint.jl")
include("initialization.jl")
include("precompile.jl")

end
