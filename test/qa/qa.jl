using ExplicitImports: improper_qualified_accesses
using SciMLTesting, PETScDiffEq, Test
using PETScDiffEq: SciMLBase

@testset "AutoSpecialize Jacobian wrapping" begin
    decay!(du, u, p, t) = (du .= -u; nothing)
    decay(u, p, t) = -u
    for (iip, f) in ((true, decay!), (false, decay)),
            (mode, expected) in (
                (SciMLBase.AutoSpecialize, true), (SciMLBase.FullSpecialize, false),
                (SciMLBase.NoSpecialize, false),
            )
        prob = SciMLBase.ODEProblem(SciMLBase.ODEFunction{iip, mode}(f), [1.0], (0.0, 1.0))
        @test PETScDiffEq._wraps_functions(prob) == expected
    end
end

@testset "No non-public SciMLBase specialization access" begin
    accesses = [
        row for (_, rows) in improper_qualified_accesses(PETScDiffEq) for row in rows
            if row.accessing_from === SciMLBase && row.name === :specialization && !row.public_access
    ]
    @test isempty(accesses)
end

# PETSc_jll is a dep only to cap versions PETSc.jl allows but cannot load.
run_qa(
    PETScDiffEq; ei_broken = (:all_qualified_accesses_are_public,),
    aqua_kwargs = (stale_deps = (ignore = [:PETSc_jll],),),
)
