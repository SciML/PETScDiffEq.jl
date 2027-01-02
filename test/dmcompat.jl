const _DM_PETSc = PETScDiffEq.PETSc

if pkgversion(_DM_PETSc) >= v"0.5.4-"
    function test_dmda(
            pl, comm, boundary_type, global_dim, dof_per_node, stencil_width,
            stencil_type = nothing; kw...,
        )
        if stencil_type === nothing
            return _DM_PETSc.DMDA(
                pl, comm, boundary_type, global_dim, dof_per_node;
                stencil_width = stencil_width, kw...,
            )
        end
        return _DM_PETSc.DMDA(
            pl, comm, boundary_type, global_dim, dof_per_node;
            stencil_width = stencil_width, stencil_type = stencil_type, kw...,
        )
    end

    function test_dmstag(
            pl, comm, boundary_type, global_dim, dof_per_node, stencil_width,
            stencil_type = nothing; kw...,
        )
        if stencil_type === nothing
            return _DM_PETSc.DMStag(
                pl, comm, boundary_type, global_dim, dof_per_node;
                stencil_width = stencil_width, kw...,
            )
        end
        return _DM_PETSc.DMStag(
            pl, comm, boundary_type, global_dim, dof_per_node;
            stencil_width = stencil_width, stencil_type = stencil_type, kw...,
        )
    end
else
    function test_dmda(
            pl, comm, boundary_type, global_dim, dof_per_node, stencil_width,
            stencil_type = nothing; kw...,
        )
        if stencil_type === nothing
            return _DM_PETSc.DMDA(
                pl, comm, boundary_type, global_dim, dof_per_node, stencil_width; kw...,
            )
        end
        return _DM_PETSc.DMDA(
            pl, comm, boundary_type, global_dim, dof_per_node, stencil_width, stencil_type;
            kw...,
        )
    end

    function test_dmstag(
            pl, comm, boundary_type, global_dim, dof_per_node, stencil_width,
            stencil_type = nothing; kw...,
        )
        if stencil_type === nothing
            return _DM_PETSc.DMStag(
                pl, comm, boundary_type, global_dim, dof_per_node, stencil_width; kw...,
            )
        end
        return _DM_PETSc.DMStag(
            pl, comm, boundary_type, global_dim, dof_per_node, stencil_width, stencil_type;
            kw...,
        )
    end
end
