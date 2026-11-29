using MPI, PETScDiffEq, SciMLBase, SparseArrays, Test

@testset "cold MPI discrete adjoint" begin
    @test !MPI.Initialized()
    comm = MPI.COMM_WORLD
    alg = TSRK("4"; comm)
    @test !MPI.Initialized()

    decay!(du, u, p, t) = (du .= -(MPI.Comm_rank(comm) + 1) .* u; nothing)
    f = ODEFunction(decay!; jac_prototype = sparse(ones(1, 2)))
    prob = ODEProblem(f, [1.0], (0.0, 1.0))
    du0, dp = PETScDiffEq._discrete_adjoint(
        prob, alg, PETScAdjoint(); t = [1.0],
        dgdu_discrete = (out, u, p, t, i) -> (out .= 1.0),
        dt = 1 / 128, adaptive = false,
    )

    @test MPI.Initialized()
    @test MPI.Comm_size(comm) == 2
    @test du0 ≈ [exp(-(MPI.Comm_rank(comm) + 1))] atol = 1.0e-9
    @test dp === nothing
end
