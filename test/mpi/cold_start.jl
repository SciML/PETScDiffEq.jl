using MPI, PETScDiffEq, SciMLBase, Test

@testset "cold MPI solve" begin
    @test !MPI.Initialized()
    comm = MPI.COMM_WORLD
    alg = PETScDiffEq.TSRK("5dp"; comm)
    @test !MPI.Initialized()

    decay!(du, u, p, t) = (du .= -(MPI.Comm_rank(comm) + 1) .* u; nothing)
    prob = SciMLBase.ODEProblem(decay!, [1.0, 2.0], (0.0, 1.0))
    sol = SciMLBase.solve(prob, alg; abstol = 1.0e-10, reltol = 1.0e-10)

    @test MPI.Initialized()
    @test MPI.Comm_size(comm) == 2
    @test sol.retcode == SciMLBase.ReturnCode.Success
    @test sol.t[end] == 1.0
    @test sol.u[end] ≈ prob.u0 .* exp(-(MPI.Comm_rank(comm) + 1)) atol = 1.0e-9
end
