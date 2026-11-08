# Field and Particle Boundary Conditions matching FLEKS PicBC.cpp & ParticlesBC.cpp

"""
    apply_fake2d_k_clamp!(mf::AMReX.JlMultiFab, is_fake_2d::Bool)

In Fake-2D (`nz == 1`), clamp all `z`-direction layers outside the valid `z` range
to equal the valid `k` layer.
"""
function apply_fake2d_k_clamp!(mf::AMReX.JlMultiFab, is_fake_2d::Bool)
    if !is_fake_2d
        return nothing
    end
    nc = Int(AMReX.n_comp(mf))
    AMReX.each_fab(mf) do mfi, vbx, arr
        _, _, rz_v = AMReX.bounds(vbx)
        klo = first(rz_v)
        khi = last(rz_v)
        frx, fry, frz = axes(arr)[1:3]
        @inbounds for n in 1:nc, k in frz
            k_src = clamp(k, klo, khi)
            if k != k_src
                for j in fry, i in frx
                    arr[i, j, k, n] = arr[i, j, k_src, n]
                end
            end
        end
    end
    return nothing
end

"""
    apply_center_B_bc!(grid::FLEKSGrid, lev::Int, center_B::AMReX.JlMultiFab, bc::FieldBCConfig)

Fill periodic/internal ghost cells and apply physical boundary conditions (`OUTFLOW`, `CONDUCTING`, `FIXED`)
to cell-centered magnetic field `center_B`.
"""
function apply_center_B_bc!(
        grid::FLEKSGrid, lev::Int, center_B::AMReX.JlMultiFab, bc::FieldBCConfig;
        time::Float64 = 0.0
    )
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(center_B, geom)

    if lev == 0 && !all(grid.config.is_periodic)
        dom = AMReX.domain(geom)
        rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
        dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
        max_d = grid.is_fake_2d ? 2 : 3

        AMReX.each_fab(center_B) do mfi, vbx, arr
            frx, fry, frz = axes(arr)[1:3]
            for d in 1:max_d
                if !grid.config.is_periodic[d]
                    # Low face
                    btype_lo = bc.lo[d]
                    if btype_lo != BC_PERIODIC
                        for k in frz, j in fry, i in frx
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if idx_d < dlo[d]
                                i_mir = d == 1 ? (2 * dlo[1] - 1 - i) : i
                                j_mir = d == 2 ? (2 * dlo[2] - 1 - j) : j
                                k_mir = d == 3 ? (2 * dlo[3] - 1 - k) : k
                                i_edge = d == 1 ? dlo[1] : i
                                j_edge = d == 2 ? dlo[2] : j
                                k_edge = d == 3 ? dlo[3] : k
                                if btype_lo == BC_OUTFLOW
                                    for c in 1:3
                                        arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                                    end
                                elseif btype_lo == BC_CONDUCTING
                                    for c in 1:3
                                        sgn = (c == d) ? -1.0 : 1.0
                                        arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                                    end
                                elseif btype_lo == BC_FIXED || btype_lo == BC_INFLOW
                                    fval = bc.fixed_B_lo[d]
                                    arr[i, j, k, 1] = fval[1]
                                    arr[i, j, k, 2] = fval[2]
                                    arr[i, j, k, 3] = fval[3]
                                elseif btype_lo == BC_WAVE
                                    fval = bc.fixed_B_lo[d]
                                    ph = bc.wave_freq * time
                                    arr[i, j, k, 1] = fval[1] + bc.wave_amp[1] * cos(ph)
                                    arr[i, j, k, 2] = fval[2] + bc.wave_amp[2] * cos(ph)
                                    arr[i, j, k, 3] = fval[3] + bc.wave_amp[3] * bc.wave_pol * sin(ph)
                                end
                            end
                        end
                    end
                    # High face
                    btype_hi = bc.hi[d]
                    if btype_hi != BC_PERIODIC
                        for k in frz, j in fry, i in frx
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if idx_d > dhi[d]
                                i_mir = d == 1 ? (2 * dhi[1] + 1 - i) : i
                                j_mir = d == 2 ? (2 * dhi[2] + 1 - j) : j
                                k_mir = d == 3 ? (2 * dhi[3] + 1 - k) : k
                                i_edge = d == 1 ? dhi[1] : i
                                j_edge = d == 2 ? dhi[2] : j
                                k_edge = d == 3 ? dhi[3] : k
                                if btype_hi == BC_OUTFLOW
                                    for c in 1:3
                                        arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                                    end
                                elseif btype_hi == BC_CONDUCTING
                                    for c in 1:3
                                        sgn = (c == d) ? -1.0 : 1.0
                                        arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                                    end
                                elseif btype_hi == BC_FIXED || btype_hi == BC_INFLOW
                                    fval = bc.fixed_B_hi[d]
                                    arr[i, j, k, 1] = fval[1]
                                    arr[i, j, k, 2] = fval[2]
                                    arr[i, j, k, 3] = fval[3]
                                elseif btype_hi == BC_WAVE
                                    fval = bc.fixed_B_hi[d]
                                    ph = bc.wave_freq * time
                                    arr[i, j, k, 1] = fval[1] + bc.wave_amp[1] * cos(ph)
                                    arr[i, j, k, 2] = fval[2] + bc.wave_amp[2] * cos(ph)
                                    arr[i, j, k, 3] = fval[3] + bc.wave_amp[3] * bc.wave_pol * sin(ph)
                                end
                            end
                        end
                    end
                end
            end
        end
    elseif lev > 0
        cs_mf = grid.cell_status[lev + 1]
        AMReX.each_fab(center_B) do mfi, vbx, arr
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            vlo = (first(rx), first(ry), first(rz))
            vhi = (last(rx), last(ry), last(rz))
            frx, fry, frz = axes(arr)[1:3]
            @inbounds for k in frz, j in fry, i in frx
                if Bit.is_lev_boundary(cs_arr[i, j, k, 1])
                    ic = clamp(i, vlo[1], vhi[1])
                    jc = clamp(j, vlo[2], vhi[2])
                    kc = clamp(k, vlo[3], vhi[3])
                    arr[i, j, k, 1] = arr[ic, jc, kc, 1]
                    arr[i, j, k, 2] = arr[ic, jc, kc, 2]
                    arr[i, j, k, 3] = arr[ic, jc, kc, 3]
                end
            end
        end
    end

    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    if grid.config.use_body && bmode == BODY_LINETIED
        cs_mf = grid.cell_status[lev + 1]
        b_body = bc.B_body
        AMReX.each_fab(center_B) do mfi, vbx, arr
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if Bit.is_body(cs_arr[i, j, k, 1])
                    arr[i, j, k, 1] = b_body[1]
                    arr[i, j, k, 2] = b_body[2]
                    arr[i, j, k, 3] = b_body[3]
                end
            end
        end
        AMReX.fill_boundary!(center_B, geom)
    end

    apply_fake2d_k_clamp!(center_B, grid.is_fake_2d)
    return nothing
end

"""
    apply_node_B_bc!(grid::FLEKSGrid, lev::Int, node_B::AMReX.JlMultiFab, bc::FieldBCConfig)
"""
function apply_node_B_bc!(
        grid::FLEKSGrid, lev::Int, node_B::AMReX.JlMultiFab, bc::FieldBCConfig;
        b0::Union{Nothing, IntrinsicB0Fields} = nothing
    )
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(node_B, geom)

    if lev == 0 && !all(grid.config.is_periodic)
        dom = AMReX.domain(geom)
        rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
        dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
        max_d = grid.is_fake_2d ? 2 : 3

        AMReX.each_fab(node_B) do mfi, vbx, arr
            frx, fry, frz = axes(arr)[1:3]
            for d in 1:max_d
                if !grid.config.is_periodic[d]
                    btype_lo = bc.lo[d]
                    if btype_lo != BC_PERIODIC
                        for k in frz, j in fry, i in frx
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if idx_d <= dlo[d]
                                i_edge = d == 1 ? dlo[1] : i
                                j_edge = d == 2 ? dlo[2] : j
                                k_edge = d == 3 ? dlo[3] : k
                                i_in = d == 1 ? (dlo[1] + 1) : i
                                j_in = d == 2 ? (dlo[2] + 1) : j
                                k_in = d == 3 ? (dlo[3] + 1) : k
                                if btype_lo == BC_OUTFLOW
                                    if idx_d < dlo[d]
                                        for c in 1:3
                                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                                        end
                                    end
                                elseif btype_lo == BC_CONDUCTING
                                    arr[i_edge, j_edge, k_edge, d] = 0.0
                                    if idx_d < dlo[d]
                                        for c in 1:3
                                            arr[i, j, k, c] = (c == d) ? 0.0 : arr[i_in, j_in, k_in, c]
                                        end
                                    end
                                elseif btype_lo == BC_FIXED || btype_lo == BC_INFLOW
                                    fval = bc.fixed_B_lo[d]
                                    arr[i, j, k, 1] = fval[1]
                                    arr[i, j, k, 2] = fval[2]
                                    arr[i, j, k, 3] = fval[3]
                                end
                            end
                        end
                    end
                    btype_hi = bc.hi[d]
                    if btype_hi != BC_PERIODIC
                        for k in frz, j in fry, i in frx
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if idx_d >= dhi[d]
                                i_edge = d == 1 ? dhi[1] : i
                                j_edge = d == 2 ? dhi[2] : j
                                k_edge = d == 3 ? dhi[3] : k
                                i_in = d == 1 ? (dhi[1] - 1) : i
                                j_in = d == 2 ? (dhi[2] - 1) : j
                                k_in = d == 3 ? (dhi[3] - 1) : k
                                if btype_hi == BC_OUTFLOW
                                    if idx_d > dhi[d]
                                        for c in 1:3
                                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                                        end
                                    end
                                elseif btype_hi == BC_CONDUCTING
                                    arr[i_edge, j_edge, k_edge, d] = 0.0
                                    if idx_d > dhi[d]
                                        for c in 1:3
                                            arr[i, j, k, c] = (c == d) ? 0.0 : arr[i_in, j_in, k_in, c]
                                        end
                                    end
                                elseif btype_hi == BC_FIXED || btype_hi == BC_INFLOW
                                    fval = bc.fixed_B_hi[d]
                                    arr[i, j, k, 1] = fval[1]
                                    arr[i, j, k, 2] = fval[2]
                                    arr[i, j, k, 3] = fval[3]
                                end
                            end
                        end
                    end
                end
            end
        end
    elseif lev > 0
        ns_mf = grid.node_status[lev + 1]
        AMReX.each_fab(node_B) do mfi, vbx, arr
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            vlo = (first(rx), first(ry), first(rz))
            vhi = (last(rx), last(ry), last(rz))
            frx, fry, frz = axes(arr)[1:3]
            @inbounds for k in frz, j in fry, i in frx
                if Bit.is_lev_boundary(ns_arr[i, j, k, 1])
                    ic = clamp(i, vlo[1], vhi[1])
                    jc = clamp(j, vlo[2], vhi[2])
                    kc = clamp(k, vlo[3], vhi[3])
                    arr[i, j, k, 1] = arr[ic, jc, kc, 1]
                    arr[i, j, k, 2] = arr[ic, jc, kc, 2]
                    arr[i, j, k, 3] = arr[ic, jc, kc, 3]
                end
            end
        end
    end

    if b0 !== nothing
        bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
        if grid.config.use_body && bmode == BODY_CONDUCTING
            project_conducting_body_B!(grid, lev, node_B, b0.node_B0[lev + 1])
        end
    end

    apply_fake2d_k_clamp!(node_B, grid.is_fake_2d)
    return nothing
end

@doc raw"""
    project_conducting_body_B!(grid, lev, node_B, node_B0)

Conducting-body condition with an intrinsic field (C++ `project_body_B`): on the body
surface shell nodes (`is_body && !is_body_interior`) remove the normal component of the
**total** field, ``\mathbf B_1 \leftarrow \mathbf B_1 - [(\mathbf B_1+\mathbf B_0)\cdot\hat{\mathbf n}]\hat{\mathbf n}``,
so that ``\mathbf B_\text{tot}\cdot\hat{\mathbf n} = 0`` there.
"""
function project_conducting_body_B!(
        grid::FLEKSGrid, lev::Int, node_B::AMReX.JlMultiFab, node_B0::AMReX.JlMultiFab
    )
    ns_mf = grid.node_status[lev + 1]
    plo = prob_lo(grid, lev)
    dx = cell_size(grid, lev)
    bc0 = grid.config.body_center
    AMReX.each_fab(node_B) do mfi, vbx, arr
        ns = AMReX.iarray4(ns_mf, mfi)
        a0 = AMReX.array4(node_B0, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            st = ns[i, j, k, 1]
            (Bit.is_body(st) && !Bit.is_body_interior(st)) || continue
            nx = plo[1] + i * dx[1] - bc0[1]
            ny = plo[2] + j * dx[2] - bc0[2]
            nz = grid.is_fake_2d ? 0.0 : plo[3] + k * dx[3] - bc0[3]
            r = sqrt(nx * nx + ny * ny + nz * nz)
            r > 0.0 || continue
            nx /= r; ny /= r; nz /= r
            bn = (arr[i, j, k, 1] + a0[i, j, k, 1]) * nx +
                (arr[i, j, k, 2] + a0[i, j, k, 2]) * ny +
                (arr[i, j, k, 3] + a0[i, j, k, 3]) * nz
            arr[i, j, k, 1] -= bn * nx
            arr[i, j, k, 2] -= bn * ny
            arr[i, j, k, 3] -= bn * nz
        end
    end
    AMReX.fill_boundary!(node_B, geometry(grid, lev))
    return nothing
end

"""
    apply_node_E_bc!(grid::FLEKSGrid, lev::Int, node_E::AMReX.JlMultiFab, bc::FieldBCConfig)

Apply boundary conditions to node-centered electric field `node_E` (`CONDUCTING`: zero tangential `E` on wall,
`OUTFLOW`: zero gradient, `FIXED`/`INFLOW`: prescribed `E`).
"""
function apply_node_E_bc!(
        grid::FLEKSGrid, lev::Int, node_E::AMReX.JlMultiFab, bc::FieldBCConfig
    )
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(node_E, geom)

    if lev == 0 && !all(grid.config.is_periodic)
        dom = AMReX.domain(geom)
        rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
        dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
        max_d = grid.is_fake_2d ? 2 : 3

        AMReX.each_fab(node_E) do mfi, vbx, arr
            frx, fry, frz = axes(arr)[1:3]
            for d in 1:max_d
                if !grid.config.is_periodic[d]
                    btype_lo = bc.lo[d]
                    if btype_lo != BC_PERIODIC
                        for k in frz, j in fry, i in frx
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if idx_d <= dlo[d]
                                i_edge = d == 1 ? dlo[1] : i
                                j_edge = d == 2 ? dlo[2] : j
                                k_edge = d == 3 ? dlo[3] : k
                                if btype_lo == BC_OUTFLOW
                                    if idx_d < dlo[d]
                                        for c in 1:3
                                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                                        end
                                    end
                                elseif btype_lo == BC_CONDUCTING
                                    for c in 1:3
                                        if c != d
                                            arr[i, j, k, c] = 0.0
                                        elseif idx_d < dlo[d]
                                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                                        end
                                    end
                                elseif btype_lo == BC_FIXED || btype_lo == BC_INFLOW
                                    fval = bc.fixed_E_lo[d]
                                    arr[i, j, k, 1] = fval[1]
                                    arr[i, j, k, 2] = fval[2]
                                    arr[i, j, k, 3] = fval[3]
                                end
                            end
                        end
                    end

                    btype_hi = bc.hi[d]
                    if btype_hi != BC_PERIODIC
                        for k in frz, j in fry, i in frx
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if idx_d >= dhi[d]
                                i_edge = d == 1 ? dhi[1] : i
                                j_edge = d == 2 ? dhi[2] : j
                                k_edge = d == 3 ? dhi[3] : k
                                if btype_hi == BC_OUTFLOW
                                    if idx_d > dhi[d]
                                        for c in 1:3
                                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                                        end
                                    end
                                elseif btype_hi == BC_CONDUCTING
                                    for c in 1:3
                                        if c != d
                                            arr[i, j, k, c] = 0.0
                                        elseif idx_d > dhi[d]
                                            arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                                        end
                                    end
                                elseif btype_hi == BC_FIXED || btype_hi == BC_INFLOW
                                    fval = bc.fixed_E_hi[d]
                                    arr[i, j, k, 1] = fval[1]
                                    arr[i, j, k, 2] = fval[2]
                                    arr[i, j, k, 3] = fval[3]
                                end
                            end
                        end
                    end
                end
            end
        end
    elseif lev > 0
        ns_mf = grid.node_status[lev + 1]
        AMReX.each_fab(node_E) do mfi, vbx, arr
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            vlo = (first(rx), first(ry), first(rz))
            vhi = (last(rx), last(ry), last(rz))
            frx, fry, frz = axes(arr)[1:3]
            @inbounds for k in frz, j in fry, i in frx
                if Bit.is_lev_boundary(ns_arr[i, j, k, 1])
                    ic = clamp(i, vlo[1], vhi[1])
                    jc = clamp(j, vlo[2], vhi[2])
                    kc = clamp(k, vlo[3], vhi[3])
                    arr[i, j, k, 1] = arr[ic, jc, kc, 1]
                    arr[i, j, k, 2] = arr[ic, jc, kc, 2]
                    arr[i, j, k, 3] = arr[ic, jc, kc, 3]
                end
            end
        end
    end

    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    if grid.config.use_body && (bmode == BODY_LINETIED || bmode == BODY_CONDUCTING)
        ns_mf = grid.node_status[lev + 1]
        AMReX.each_fab(node_E) do mfi, vbx, arr
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                if Bit.is_body(ns_arr[i, j, k, 1])
                    arr[i, j, k, 1] = 0.0
                    arr[i, j, k, 2] = 0.0
                    arr[i, j, k, 3] = 0.0
                end
            end
        end
        AMReX.fill_boundary!(node_E, geom)
    end

    apply_fake2d_k_clamp!(node_E, grid.is_fake_2d)
    return nothing
end

"""
    apply_pe_zero_gradient_bc!(grid::FLEKSGrid, lev::Int, pe_mf::AMReX.JlMultiFab)

Zero-gradient (Neumann / foextrap) boundary condition across non-periodic domain faces for scalar `Pe`.
"""
function apply_pe_zero_gradient_bc!(grid::FLEKSGrid, lev::Int, pe_mf::AMReX.JlMultiFab)
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(pe_mf, geom)

    if !all(grid.config.is_periodic)
        dom = AMReX.domain(geom)
        rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
        dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
        max_d = grid.is_fake_2d ? 2 : 3
        nc = Int(AMReX.n_comp(pe_mf))

        AMReX.each_fab(pe_mf) do mfi, vbx, arr
            frx, fry, frz = axes(arr)[1:3]
            for d in 1:max_d
                if !grid.config.is_periodic[d]
                    for n in 1:nc, k in frz, j in fry, i in frx
                        idx_d = d == 1 ? i : (d == 2 ? j : k)
                        if idx_d < dlo[d]
                            i_e = d == 1 ? dlo[1] : i
                            j_e = d == 2 ? dlo[2] : j
                            k_e = d == 3 ? dlo[3] : k
                            arr[i, j, k, n] = arr[i_e, j_e, k_e, n]
                        elseif idx_d > dhi[d]
                            i_e = d == 1 ? dhi[1] : i
                            j_e = d == 2 ? dhi[2] : j
                            k_e = d == 3 ? dhi[3] : k
                            arr[i, j, k, n] = arr[i_e, j_e, k_e, n]
                        end
                    end
                end
            end
        end
        AMReX.fill_boundary!(pe_mf, geom)
    end

    apply_fake2d_k_clamp!(pe_mf, grid.is_fake_2d)
    return nothing
end

"""
    fold_wall_ghost_nodes!(grid::FLEKSGrid, lev::Int, node_mf::AMReX.JlMultiFab, pbc::ParticleBCConfig)

Fold particle moments/current deposited into ghost nodes across reflecting/absorbing walls back into the domain.
"""
function fold_wall_ghost_nodes!(
        grid::FLEKSGrid, lev::Int, node_mf::AMReX.JlMultiFab, pbc::ParticleBCConfig
    )
    if all(grid.config.is_periodic)
        return nothing
    end
    geom = geometry(grid, lev)
    dom = AMReX.domain(geom)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    max_d = grid.is_fake_2d ? 2 : 3
    nc = Int(AMReX.n_comp(node_mf))

    AMReX.each_fab(node_mf) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        vlo = (first(rx), first(ry), first(rz))
        vhi = (last(rx), last(ry), last(rz))
        frx, fry, frz = axes(arr)[1:3]

        for d in 1:max_d
            if !grid.config.is_periodic[d] && pbc.lo[d] == PBC_REFLECT
                if vlo[d] == dlo[d]
                    # Double wall node and fold ghost layer dlo[d] - 1 into dlo[d] + 1
                    for n in 1:nc, k in rz, j in ry, i in rx
                        idx_d = d == 1 ? i : (d == 2 ? j : k)
                        if idx_d == dlo[d]
                            i_g = d == 1 ? (dlo[1] - 1) : i
                            j_g = d == 2 ? (dlo[2] - 1) : j
                            k_g = d == 3 ? (dlo[3] - 1) : k
                            i_in = d == 1 ? (dlo[1] + 1) : i
                            j_in = d == 2 ? (dlo[2] + 1) : j
                            k_in = d == 3 ? (dlo[3] + 1) : k
                            arr[i_in, j_in, k_in, n] += arr[i_g, j_g, k_g, n]
                            arr[i_g, j_g, k_g, n] = 0.0
                        end
                    end
                end
            end
            if !grid.config.is_periodic[d] && pbc.hi[d] == PBC_REFLECT
                if vhi[d] == dhi[d]
                    for n in 1:nc, k in rz, j in ry, i in rx
                        idx_d = d == 1 ? i : (d == 2 ? j : k)
                        if idx_d == dhi[d]
                            i_g = d == 1 ? (dhi[1] + 1) : i
                            j_g = d == 2 ? (dhi[2] + 1) : j
                            k_g = d == 3 ? (dhi[3] + 1) : k
                            i_in = d == 1 ? (dhi[1] - 1) : i
                            j_in = d == 2 ? (dhi[2] - 1) : j
                            k_in = d == 3 ? (dhi[3] - 1) : k
                            arr[i_in, j_in, k_in, n] += arr[i_g, j_g, k_g, n]
                            arr[i_g, j_g, k_g, n] = 0.0
                        end
                    end
                end
            end
        end
    end
    return nothing
end

"""
    apply_particle_domain_bc!(px, py, pz, ux, uy, uz, idcpu, p, plo, phi, is_per, pbc, is_fake_2d)

Apply particle domain boundary conditions (`PBC_PERIODIC`, `PBC_REFLECT`, `PBC_ABSORB`, `PBC_OPEN`)
to particle `p`. Marks `idcpu[p]` invalid if absorbed/exited.
"""
@inline function apply_particle_domain_bc!(
        px::Vector{Float64}, py::Vector{Float64}, pz::Vector{Float64},
        ux::Vector{Float64}, uy::Vector{Float64}, uz::Vector{Float64},
        idcpu::Vector{UInt64}, p::Int,
        plo::NTuple{3, Float64}, phi::NTuple{3, Float64},
        is_per::NTuple{3, Bool}, pbc::ParticleBCConfig, is_fake_2d::Bool
    )
    x = px[p]
    y = py[p]
    z = pz[p]
    if !isfinite(x) || !isfinite(y) || (!is_fake_2d && !isfinite(z))
        idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
        return nothing
    end

    # X direction
    if !is_per[1]
        if x < plo[1]
            if pbc.lo[1] == PBC_REFLECT
                px[p] = clamp(2.0 * plo[1] - x, plo[1], prevfloat(phi[1]))
                ux[p] = -ux[p]
            else
                idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
                return nothing
            end
        elseif x >= phi[1]
            if pbc.hi[1] == PBC_REFLECT
                px[p] = clamp(2.0 * phi[1] - x, plo[1], prevfloat(phi[1]))
                ux[p] = -ux[p]
            else
                idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
                return nothing
            end
        end
    elseif x < plo[1] || x >= phi[1]
        px[p] = clamp(plo[1] + mod(x - plo[1], phi[1] - plo[1]), plo[1], prevfloat(phi[1]))
    end

    # Y direction
    if !is_per[2]
        if y < plo[2]
            if pbc.lo[2] == PBC_REFLECT
                py[p] = clamp(2.0 * plo[2] - y, plo[2], prevfloat(phi[2]))
                uy[p] = -uy[p]
            else
                idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
                return nothing
            end
        elseif y >= phi[2]
            if pbc.hi[2] == PBC_REFLECT
                py[p] = clamp(2.0 * phi[2] - y, plo[2], prevfloat(phi[2]))
                uy[p] = -uy[p]
            else
                idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
                return nothing
            end
        end
    elseif y < plo[2] || y >= phi[2]
        py[p] = clamp(plo[2] + mod(y - plo[2], phi[2] - plo[2]), plo[2], prevfloat(phi[2]))
    end

    # Z direction
    if !is_fake_2d
        if !is_per[3]
            if z < plo[3]
                if pbc.lo[3] == PBC_REFLECT
                    pz[p] = clamp(2.0 * plo[3] - z, plo[3], prevfloat(phi[3]))
                    uz[p] = -uz[p]
                else
                    idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
                    return nothing
                end
            elseif z >= phi[3]
                if pbc.hi[3] == PBC_REFLECT
                    pz[p] = clamp(2.0 * phi[3] - z, plo[3], prevfloat(phi[3]))
                    uz[p] = -uz[p]
                else
                    idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
                    return nothing
                end
            end
        elseif z < plo[3] || z >= phi[3]
            pz[p] = clamp(plo[3] + mod(z - plo[3], phi[3] - plo[3]), plo[3], prevfloat(phi[3]))
        end
    end
    return nothing
end
