# The PETSc.jl calls that differ between 0.4 and 0.5, under their 0.5 names.
module PETScCompat

using PETSc: PETSc
using PETSc.LibPETSc: LibPETSc
using MPI: MPI

const V05 = pkgversion(PETSc) >= v"0.5.0-"
const V06 = pkgversion(PETSc) >= v"0.6.0-"

# PETSc.jl 0.5.4 adds `PetscVec(pl, ptr; own)`; 0.5.5 warns on any `VecPtr` call.
@static if pkgversion(PETSc) >= v"0.5.4-"
    VecPtr(pl, ptr) = LibPETSc.PetscVec(pl, ptr; own = false)
else
    VecPtr(pl, ptr) = PETSc.VecPtr(pl, ptr, false)
end

@static if V05
    const with_local_array! = PETSc.with_local_array!
    const destroy! = PETSc.destroy!
    const isinitialized = PETSc.isinitialized
    const isfinalized = PETSc.isfinalized
    const PetscVec = PETSc.PetscVec
    const PetscMat = PETSc.PetscMat
    const PetscOptions = PETSc.PetscOptions
    const TSRKSetType = LibPETSc.TSRKSetType
    const TSRosWSetType = LibPETSc.TSRosWSetType
    const TSIRKSetType = LibPETSc.TSIRKSetType
    const TSARKIMEXSetType = LibPETSc.TSARKIMEXSetType
    const reshape_local_array = PETSc.reshape_local_array
    aij(pl, ptr, cols, n) =
        LibPETSc.PetscMat(pl, ptr, cols, zeros(PETSc.scalartype(pl), length(cols)); ncols = n)
else
    # A development checkout can carry a version number older than its API.
    let pl = first(PETSc.petsclibs)
        hasmethod(
            LibPETSc.TSRKSetType, Tuple{typeof(pl), LibPETSc.TS{typeof(pl)}, Ptr{Cchar}},
        ) || error("PETSc.jl $(pkgversion(PETSc)) lacks the 0.4 API this branch uses")
    end

    const with_local_array! = PETSc.withlocalarray!
    const destroy! = PETSc.destroy
    const isinitialized = PETSc.initialized
    const isfinalized = PETSc.finalized
    PetscVec(pl, x) = PETSc.VecSeq(pl, x)
    PetscMat(pl, A::Matrix) = PETSc.MatSeqDense(pl, A)
    PetscMat(pl, m::Integer, n::Integer, nnz::Integer) = PETSc.MatSeqAIJ(pl, m, n, nnz)
    function PetscMat(pl, comm, S; with_arrays::Bool = false)
        with_arrays ||
            throw(ArgumentError("with PETSc.jl 0.4 only `with_arrays = true` is supported"))
        return PETSc.MatSeqAIJWithArrays(pl, comm, S)
    end
    PetscOptions(pl; kw...) = PETSc.Options(pl; kw...)
    # As PETSc.MatSeqAIJWithArrays, which keeps the arrays PETSc borrows until `destroy`.
    function aij(pl, ptr, cols, n)
        vals = zeros(PETSc.scalartype(pl), length(cols))
        I = PETSc.inttype(pl)
        mat = LibPETSc.MatCreateSeqAIJWithArrays(
            pl, MPI.COMM_SELF, I(length(ptr) - 1), I(n), ptr, cols, vals,
        )
        PETSc._MATSEQAIJ_WITHARRAYS_STORAGE[mat.ptr] = (ptr, cols, vals)
        return mat
    end

    function _cstr(f::F, s::AbstractString) where {F}
        str = String(s)
        return GC.@preserve str f(Base.unsafe_convert(Ptr{Cchar}, str))
    end
    TSRKSetType(pl, ts, s) = _cstr(p -> LibPETSc.TSRKSetType(pl, ts, p), s)
    TSRosWSetType(pl, ts, s) = _cstr(p -> LibPETSc.TSRosWSetType(pl, ts, p), s)
    TSIRKSetType(pl, ts, s) = _cstr(p -> LibPETSc.TSIRKSetType(pl, ts, p), s)
    TSARKIMEXSetType(pl, ts, s) = _cstr(p -> LibPETSc.TSARKIMEXSetType(pl, ts, p), s)

    # 0.4 pads every DM to three dimensions, so its trailing axes are dropped here.
    function reshape_local_array(x, dm::LibPETSc.AbstractPetscDM{L}) where {L}
        a = PETSc.reshapelocalarray(x, dm)
        return reshape(a, axes(a)[1:(LibPETSc.DMGetDimension(PETSc.getlib(L), dm) + 1)])
    end
end

end
