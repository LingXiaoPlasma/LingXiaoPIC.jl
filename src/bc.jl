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
    AMReX.is_device_accessible(mf) && return _gpu_apply_fake2d_k_clamp!(mf)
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
    apply_center_B_bc!(grid::PICGrid, lev::Int, center_B::AMReX.JlMultiFab, bc::FieldBCConfig)

Fill periodic/internal ghost cells and apply physical boundary conditions (`OUTFLOW`, `CONDUCTING`, `FIXED`)
to cell-centered magnetic field `center_B`.
"""
@noinline function _apply_lev_boundary_3c_bc!(mf::AMReX.JlMultiFab, status_mf::AMReX.JliMultiFab)
    AMReX.each_fab(mf) do mfi, vbx, arr
        st_arr = AMReX.iarray4(status_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        vlo = (first(rx), first(ry), first(rz))
        vhi = (last(rx), last(ry), last(rz))
        frx, fry, frz = axes(arr)[1:3]
        @inbounds for k in frz, j in fry, i in frx
            if Bit.is_lev_boundary(st_arr[i, j, k, 1])
                ic = clamp(i, vlo[1], vhi[1])
                jc = clamp(j, vlo[2], vhi[2])
                kc = clamp(k, vlo[3], vhi[3])
                arr[i, j, k, 1] = arr[ic, jc, kc, 1]
                arr[i, j, k, 2] = arr[ic, jc, kc, 2]
                arr[i, j, k, 3] = arr[ic, jc, kc, 3]
            end
        end
    end
    return nothing
end

@inline _is_extrap_bc(t::FieldBCType)::Bool =
    t == BC_OUTFLOW || t == BC_ABSORB || t == BC_VACUUM || t == BC_SILVER_MULLER

@inline _is_dirichlet_or_cond_bc(t::FieldBCType)::Bool =
    t != BC_PERIODIC && !_is_extrap_bc(t)

@inline _is_dirichlet_bc(t::FieldBCType)::Bool =
    t == BC_FIXED || t == BC_INFLOW || t == BC_WAVE

@inline function _outer_bc_passes(grid::PICGrid, bc::FieldBCConfig)::Tuple{Bool, Bool}
    max_d = grid.is_fake_2d ? 2 : 3
    has_extrap = false
    has_dir_cond = false
    for d in 1:max_d
        if !grid.config.is_periodic[d]
            (_is_extrap_bc(bc.lo[d]) || _is_extrap_bc(bc.hi[d])) && (has_extrap = true)
            (_is_dirichlet_or_cond_bc(bc.lo[d]) || _is_dirichlet_or_cond_bc(bc.hi[d])) && (has_dir_cond = true)
        end
    end
    return (has_extrap, has_dir_cond)
end

@noinline function _apply_center_B_outer_bc!(
        grid::PICGrid, geom, center_B::AMReX.JlMultiFab, bc::FieldBCConfig,
        time::Float64, wave_bc::Union{Nothing, WaveBoundaryManager},
        disc_bc::Union{Nothing, DiscontinuityBC},
        center_B0::Union{Nothing, AMReX.JlMultiFab} = nothing,
    )
    has_extrap, has_dir_cond = _outer_bc_passes(grid, bc)
    (!has_extrap && !has_dir_cond) && return nothing

    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    max_d = grid.is_fake_2d ? 2 : 3
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    is_fake_2d = grid.is_fake_2d

    AMReX.each_fab(center_B) do mfi, _, arr
        b0_arr = center_B0 === nothing ? nothing : AMReX.array4(center_B0, mfi)
        frx, fry, frz = axes(arr)[1:3]

        # Pass 1: Extrapolation (OUTFLOW / ABSORB / VACUUM / SILVER_MULLER) faces
        if has_extrap
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                if _is_extrap_bc(bc.lo[d])
                    ir = d == 1 ? (first(frx):min(last(frx), dlo[1] - 1)) : frx
                    jr = d == 2 ? (first(fry):min(last(fry), dlo[2] - 1)) : fry
                    kr = d == 3 ? (first(frz):min(last(frz), dlo[3] - 1)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            i_edge = d == 1 ? dlo[1] : i
                            j_edge = d == 2 ? dlo[2] : j
                            k_edge = d == 3 ? dlo[3] : k
                            for c in 1:3
                                arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                            end
                        end
                    end
                end
                if _is_extrap_bc(bc.hi[d])
                    ir = d == 1 ? (max(first(frx), dhi[1] + 1):last(frx)) : frx
                    jr = d == 2 ? (max(first(fry), dhi[2] + 1):last(fry)) : fry
                    kr = d == 3 ? (max(first(frz), dhi[3] + 1):last(frz)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            i_edge = d == 1 ? dhi[1] : i
                            j_edge = d == 2 ? dhi[2] : j
                            k_edge = d == 3 ? dhi[3] : k
                            for c in 1:3
                                arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                            end
                        end
                    end
                end
            end
        end

        # Pass 2: Dirichlet (FIXED / INFLOW / WAVE) and CONDUCTING faces (win at corners)
        if has_dir_cond
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                btype_lo = bc.lo[d]
                if _is_dirichlet_or_cond_bc(btype_lo)
                    ir = d == 1 ? (first(frx):min(last(frx), dlo[1] - 1)) : frx
                    jr = d == 2 ? (first(fry):min(last(fry), dlo[2] - 1)) : fry
                    kr = d == 3 ? (first(frz):min(last(frz), dlo[3] - 1)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            if btype_lo == BC_CONDUCTING
                                i_mir = d == 1 ? (2 * dlo[1] - 1 - i) : i
                                j_mir = d == 2 ? (2 * dlo[2] - 1 - j) : j
                                k_mir = d == 3 ? (2 * dlo[3] - 1 - k) : k
                                for c in 1:3
                                    sgn = (c == d) ? -1.0 : 1.0
                                    arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                                end
                            elseif btype_lo == BC_FIXED
                                fval = bc.fixed_B_lo[d]
                                arr[i, j, k, 1] = fval[1]
                                arr[i, j, k, 2] = fval[2]
                                arr[i, j, k, 3] = fval[3]
                            elseif btype_lo == BC_INFLOW
                                pos = (plo[1] + (i + 0.5) * dx[1], plo[2] + (j + 0.5) * dx[2], is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3])
                                fval = disc_bc !== nothing ? eval_disc_B(disc_bc, pos, time) : bc.fixed_B_lo[d]
                                dB = wave_bc !== nothing ? eval_wave_B(wave_bc, d, 1, pos, time) : (0.0, 0.0, 0.0)
                                b0x = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 1]
                                b0y = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 2]
                                b0z = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 3]
                                arr[i, j, k, 1] = fval[1] + dB[1] - b0x
                                arr[i, j, k, 2] = fval[2] + dB[2] - b0y
                                arr[i, j, k, 3] = fval[3] + dB[3] - b0z
                            elseif btype_lo == BC_WAVE
                                fval = bc.fixed_B_lo[d]
                                b0x = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 1]
                                b0y = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 2]
                                b0z = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 3]
                                if wave_bc !== nothing
                                    pos = (plo[1] + (i + 0.5) * dx[1], plo[2] + (j + 0.5) * dx[2], is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3])
                                    dB = eval_wave_B(wave_bc, d, 1, pos, time)
                                    arr[i, j, k, 1] = fval[1] + dB[1] - b0x
                                    arr[i, j, k, 2] = fval[2] + dB[2] - b0y
                                    arr[i, j, k, 3] = fval[3] + dB[3] - b0z
                                else
                                    ph = bc.wave_freq * time
                                    arr[i, j, k, 1] = fval[1] + bc.wave_amp[1] * cos(ph) - b0x
                                    arr[i, j, k, 2] = fval[2] + bc.wave_amp[2] * cos(ph) - b0y
                                    arr[i, j, k, 3] = fval[3] + bc.wave_amp[3] * bc.wave_pol * sin(ph) - b0z
                                end
                            end
                        end
                    end
                end

                btype_hi = bc.hi[d]
                if _is_dirichlet_or_cond_bc(btype_hi)
                    ir = d == 1 ? (max(first(frx), dhi[1] + 1):last(frx)) : frx
                    jr = d == 2 ? (max(first(fry), dhi[2] + 1):last(fry)) : fry
                    kr = d == 3 ? (max(first(frz), dhi[3] + 1):last(frz)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            if btype_hi == BC_CONDUCTING
                                i_mir = d == 1 ? (2 * dhi[1] + 1 - i) : i
                                j_mir = d == 2 ? (2 * dhi[2] + 1 - j) : j
                                k_mir = d == 3 ? (2 * dhi[3] + 1 - k) : k
                                for c in 1:3
                                    sgn = (c == d) ? -1.0 : 1.0
                                    arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                                end
                            elseif btype_hi == BC_FIXED
                                fval = bc.fixed_B_hi[d]
                                arr[i, j, k, 1] = fval[1]
                                arr[i, j, k, 2] = fval[2]
                                arr[i, j, k, 3] = fval[3]
                            elseif btype_hi == BC_INFLOW
                                pos = (plo[1] + (i + 0.5) * dx[1], plo[2] + (j + 0.5) * dx[2], is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3])
                                fval = disc_bc !== nothing ? eval_disc_B(disc_bc, pos, time) : bc.fixed_B_hi[d]
                                dB = wave_bc !== nothing ? eval_wave_B(wave_bc, d, 2, pos, time) : (0.0, 0.0, 0.0)
                                b0x = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 1]
                                b0y = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 2]
                                b0z = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 3]
                                arr[i, j, k, 1] = fval[1] + dB[1] - b0x
                                arr[i, j, k, 2] = fval[2] + dB[2] - b0y
                                arr[i, j, k, 3] = fval[3] + dB[3] - b0z
                            elseif btype_hi == BC_WAVE
                                fval = bc.fixed_B_hi[d]
                                b0x = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 1]
                                b0y = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 2]
                                b0z = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 3]
                                if wave_bc !== nothing
                                    pos = (plo[1] + (i + 0.5) * dx[1], plo[2] + (j + 0.5) * dx[2], is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3])
                                    dB = eval_wave_B(wave_bc, d, 2, pos, time)
                                    arr[i, j, k, 1] = fval[1] + dB[1] - b0x
                                    arr[i, j, k, 2] = fval[2] + dB[2] - b0y
                                    arr[i, j, k, 3] = fval[3] + dB[3] - b0z
                                else
                                    ph = bc.wave_freq * time
                                    arr[i, j, k, 1] = fval[1] + bc.wave_amp[1] * cos(ph) - b0x
                                    arr[i, j, k, 2] = fval[2] + bc.wave_amp[2] * cos(ph) - b0y
                                    arr[i, j, k, 3] = fval[3] + bc.wave_amp[3] * bc.wave_pol * sin(ph) - b0z
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

@noinline function _apply_body_B_bc!(
        center_B::AMReX.JlMultiFab, cs_mf::AMReX.JliMultiFab,
        b_body::NTuple{3, Float64}, geom,
    )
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
    return nothing
end

function _apply_center_B_bc_core!(
        grid::PICGrid, lev::Int, center_B::AMReX.JlMultiFab, bc::FieldBCConfig,
        center_B0::Union{Nothing, AMReX.JlMultiFabAllocated},
        time::Float64,
        wave_bc::Union{Nothing, WaveBoundaryManager},
        disc_bc::Union{Nothing, DiscontinuityBC},
        clamp_lev_boundary::Bool,
    )
    grid.is_gpu && return _gpu_apply_center_B_bc!(grid, lev, center_B, bc, time, wave_bc, disc_bc, center_B0, clamp_lev_boundary)
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(center_B, geom)

    if lev == 0 && !all(grid.config.is_periodic)
        _apply_center_B_outer_bc!(grid, geom, center_B, bc, time, wave_bc, disc_bc, center_B0)
    elseif lev > 0 && clamp_lev_boundary
        _apply_lev_boundary_3c_bc!(center_B, grid.cell_status[lev + 1])
    end

    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    if grid.config.use_body && bmode == BODY_LINETIED
        _apply_body_B_bc!(center_B, grid.cell_status[lev + 1], bc.B_body, geom)
    end

    apply_fake2d_k_clamp!(center_B, grid.is_fake_2d)
    return nothing
end

@noinline function _apply_center_B_bc_with_b0!(
        grid::PICGrid, lev::Int, center_B::AMReX.JlMultiFab, bc::FieldBCConfig,
        b0::IntrinsicB0Fields,
        time::Float64,
        wave_bc::Union{Nothing, WaveBoundaryManager},
        disc_bc::Union{Nothing, DiscontinuityBC},
        clamp_lev_boundary::Bool,
    )
    return _apply_center_B_bc_core!(
        grid, lev, center_B, bc, b0.center_B0[lev + 1], time, wave_bc, disc_bc, clamp_lev_boundary,
    )
end

function apply_center_B_bc!(
        grid::PICGrid, lev::Int, center_B::AMReX.JlMultiFab, bc::FieldBCConfig;
        time::Float64 = 0.0,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        disc_bc::Union{Nothing, DiscontinuityBC} = nothing,
        b0::Union{Nothing, IntrinsicB0Fields} = nothing,
        clamp_lev_boundary::Bool = true,
    )
    if b0 === nothing
        return _apply_center_B_bc_core!(
            grid, lev, center_B, bc, nothing, time, wave_bc, disc_bc, clamp_lev_boundary,
        )
    end
    return _apply_center_B_bc_with_b0!(
        grid, lev, center_B, bc, b0, time, wave_bc, disc_bc, clamp_lev_boundary,
    )
end

@inline function _apply_sim_center_B_bc!(
        sim, lev::Int, center_B::AMReX.JlMultiFab;
        time::Float64 = sim.time, clamp_lev_boundary::Bool = true,
    )
    if sim.b0 === nothing
        return _apply_center_B_bc_core!(
            sim.grid, lev, center_B, sim.field_bc, nothing, time, sim.wave_bc, sim.disc_bc, clamp_lev_boundary,
        )
    end
    return _apply_center_B_bc_with_b0!(
        sim.grid, lev, center_B, sim.field_bc, sim.b0, time, sim.wave_bc, sim.disc_bc, clamp_lev_boundary,
    )
end

@noinline function _apply_node_B_outer_bc!(
        grid::PICGrid, geom, node_B::AMReX.JlMultiFab, bc::FieldBCConfig,
        time::Float64 = 0.0,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        disc_bc::Union{Nothing, DiscontinuityBC} = nothing,
        node_B0::Union{Nothing, AMReX.JlMultiFab} = nothing,
    )
    has_extrap, has_dir_cond = _outer_bc_passes(grid, bc)
    (!has_extrap && !has_dir_cond) && return nothing

    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    max_d = grid.is_fake_2d ? 2 : 3
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    is_fake_2d = grid.is_fake_2d

    AMReX.each_fab(node_B) do mfi, _, arr
        b0_arr = node_B0 === nothing ? nothing : AMReX.array4(node_B0, mfi)
        frx, fry, frz = axes(arr)[1:3]

        if has_extrap
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                if _is_extrap_bc(bc.lo[d])
                    ir = d == 1 ? (first(frx):min(last(frx), dlo[1] - 1)) : frx
                    jr = d == 2 ? (first(fry):min(last(fry), dlo[2] - 1)) : fry
                    kr = d == 3 ? (first(frz):min(last(frz), dlo[3] - 1)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            i_edge = d == 1 ? dlo[1] : i
                            j_edge = d == 2 ? dlo[2] : j
                            k_edge = d == 3 ? dlo[3] : k
                            for c in 1:3
                                arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                            end
                        end
                    end
                end
                if _is_extrap_bc(bc.hi[d])
                    ir = d == 1 ? (max(first(frx), dhi[1] + 1):last(frx)) : frx
                    jr = d == 2 ? (max(first(fry), dhi[2] + 1):last(fry)) : fry
                    kr = d == 3 ? (max(first(frz), dhi[3] + 1):last(frz)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            i_edge = d == 1 ? dhi[1] : i
                            j_edge = d == 2 ? dhi[2] : j
                            k_edge = d == 3 ? dhi[3] : k
                            for c in 1:3
                                arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                            end
                        end
                    end
                end
            end
        end

        if has_dir_cond
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                btype_lo = bc.lo[d]
                if _is_dirichlet_or_cond_bc(btype_lo)
                    ir = d == 1 ? (first(frx):min(last(frx), dlo[1])) : frx
                    jr = d == 2 ? (first(fry):min(last(fry), dlo[2])) : fry
                    kr = d == 3 ? (first(frz):min(last(frz), dlo[3])) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if btype_lo == BC_CONDUCTING
                                if idx_d == dlo[d]
                                    arr[i, j, k, d] = 0.0
                                else
                                    i_mir = d == 1 ? clamp(2 * dlo[1] - i, first(frx), last(frx)) : i
                                    j_mir = d == 2 ? clamp(2 * dlo[2] - j, first(fry), last(fry)) : j
                                    k_mir = d == 3 ? clamp(2 * dlo[3] - k, first(frz), last(frz)) : k
                                    for c in 1:3
                                        sgn = (c == d) ? -1.0 : 1.0
                                        arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                                    end
                                end
                            elseif btype_lo == BC_FIXED
                                fval = bc.fixed_B_lo[d]
                                arr[i, j, k, 1] = fval[1]
                                arr[i, j, k, 2] = fval[2]
                                arr[i, j, k, 3] = fval[3]
                            elseif btype_lo == BC_INFLOW
                                pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                                fval = disc_bc !== nothing ? eval_disc_B(disc_bc, pos, time) : bc.fixed_B_lo[d]
                                dB = wave_bc !== nothing ? eval_wave_B(wave_bc, d, 1, pos, time) : (0.0, 0.0, 0.0)
                                b0x = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 1]
                                b0y = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 2]
                                b0z = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 3]
                                arr[i, j, k, 1] = fval[1] + dB[1] - b0x
                                arr[i, j, k, 2] = fval[2] + dB[2] - b0y
                                arr[i, j, k, 3] = fval[3] + dB[3] - b0z
                            elseif btype_lo == BC_WAVE
                                fval = bc.fixed_B_lo[d]
                                b0x = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 1]
                                b0y = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 2]
                                b0z = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 3]
                                if wave_bc !== nothing
                                    pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                                    dB = eval_wave_B(wave_bc, d, 1, pos, time)
                                    arr[i, j, k, 1] = fval[1] + dB[1] - b0x
                                    arr[i, j, k, 2] = fval[2] + dB[2] - b0y
                                    arr[i, j, k, 3] = fval[3] + dB[3] - b0z
                                else
                                    ph = bc.wave_freq * time
                                    arr[i, j, k, 1] = fval[1] + bc.wave_amp[1] * cos(ph) - b0x
                                    arr[i, j, k, 2] = fval[2] + bc.wave_amp[2] * cos(ph) - b0y
                                    arr[i, j, k, 3] = fval[3] + bc.wave_amp[3] * bc.wave_pol * sin(ph) - b0z
                                end
                            end
                        end
                    end
                end

                btype_hi = bc.hi[d]
                if _is_dirichlet_or_cond_bc(btype_hi)
                    ir = d == 1 ? (max(first(frx), dhi[1]):last(frx)) : frx
                    jr = d == 2 ? (max(first(fry), dhi[2]):last(fry)) : fry
                    kr = d == 3 ? (max(first(frz), dhi[3]):last(frz)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if btype_hi == BC_CONDUCTING
                                if idx_d == dhi[d]
                                    arr[i, j, k, d] = 0.0
                                else
                                    i_mir = d == 1 ? clamp(2 * dhi[1] - i, first(frx), last(frx)) : i
                                    j_mir = d == 2 ? clamp(2 * dhi[2] - j, first(fry), last(fry)) : j
                                    k_mir = d == 3 ? clamp(2 * dhi[3] - k, first(frz), last(frz)) : k
                                    for c in 1:3
                                        sgn = (c == d) ? -1.0 : 1.0
                                        arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                                    end
                                end
                            elseif btype_hi == BC_FIXED
                                fval = bc.fixed_B_hi[d]
                                arr[i, j, k, 1] = fval[1]
                                arr[i, j, k, 2] = fval[2]
                                arr[i, j, k, 3] = fval[3]
                            elseif btype_hi == BC_INFLOW
                                pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                                fval = disc_bc !== nothing ? eval_disc_B(disc_bc, pos, time) : bc.fixed_B_hi[d]
                                dB = wave_bc !== nothing ? eval_wave_B(wave_bc, d, 2, pos, time) : (0.0, 0.0, 0.0)
                                b0x = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 1]
                                b0y = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 2]
                                b0z = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 3]
                                arr[i, j, k, 1] = fval[1] + dB[1] - b0x
                                arr[i, j, k, 2] = fval[2] + dB[2] - b0y
                                arr[i, j, k, 3] = fval[3] + dB[3] - b0z
                            elseif btype_hi == BC_WAVE
                                fval = bc.fixed_B_hi[d]
                                b0x = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 1]
                                b0y = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 2]
                                b0z = b0_arr === nothing ? 0.0 : b0_arr[i, j, k, 3]
                                if wave_bc !== nothing
                                    pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                                    dB = eval_wave_B(wave_bc, d, 2, pos, time)
                                    arr[i, j, k, 1] = fval[1] + dB[1] - b0x
                                    arr[i, j, k, 2] = fval[2] + dB[2] - b0y
                                    arr[i, j, k, 3] = fval[3] + dB[3] - b0z
                                else
                                    ph = bc.wave_freq * time
                                    arr[i, j, k, 1] = fval[1] + bc.wave_amp[1] * cos(ph) - b0x
                                    arr[i, j, k, 2] = fval[2] + bc.wave_amp[2] * cos(ph) - b0y
                                    arr[i, j, k, 3] = fval[3] + bc.wave_amp[3] * bc.wave_pol * sin(ph) - b0z
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _apply_node_B_bc_core!(
        grid::PICGrid, lev::Int, node_B::AMReX.JlMultiFab, bc::FieldBCConfig,
        node_B0::Union{Nothing, AMReX.JlMultiFabAllocated},
        time::Float64 = 0.0,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        disc_bc::Union{Nothing, DiscontinuityBC} = nothing,
        clamp_lev_boundary::Bool = true,
    )
    grid.is_gpu && return _gpu_apply_node_B_bc_core!(grid, lev, node_B, bc, node_B0, time, wave_bc, disc_bc, clamp_lev_boundary)
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(node_B, geom)

    if lev == 0 && !all(grid.config.is_periodic)
        _apply_node_B_outer_bc!(grid, geom, node_B, bc, time, wave_bc, disc_bc, node_B0)
    elseif lev > 0 && clamp_lev_boundary
        _apply_lev_boundary_3c_bc!(node_B, grid.node_status[lev + 1])
    end

    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    if grid.config.use_body && bmode == BODY_CONDUCTING
        project_conducting_body_B!(grid, lev, node_B, node_B0)
    end

    apply_fake2d_k_clamp!(node_B, grid.is_fake_2d)
    return nothing
end

@noinline function _apply_node_B_bc_with_b0!(
        grid::PICGrid, lev::Int, node_B::AMReX.JlMultiFab, bc::FieldBCConfig,
        b0::IntrinsicB0Fields,
        time::Float64,
        wave_bc::Union{Nothing, WaveBoundaryManager},
        disc_bc::Union{Nothing, DiscontinuityBC},
        clamp_lev_boundary::Bool,
    )
    return _apply_node_B_bc_core!(
        grid, lev, node_B, bc, b0.node_B0[lev + 1], time, wave_bc, disc_bc, clamp_lev_boundary,
    )
end

"""
    apply_node_B_bc!(grid::PICGrid, lev::Int, node_B::AMReX.JlMultiFab, bc::FieldBCConfig;
                     b0=nothing, time=0.0, wave_bc=nothing, disc_bc=nothing)
    apply_node_B_bc!(sim, lev::Int, node_B::AMReX.JlMultiFab = sim.node_B[lev + 1])

Synchronize periodic/MPI ghost cells and apply domain, AMR level-boundary, and
conducting-body magnetic boundary conditions to `node_B` at level `lev`.
"""
function apply_node_B_bc!(
        grid::PICGrid, lev::Int, node_B::AMReX.JlMultiFab, bc::FieldBCConfig;
        b0::Union{Nothing, IntrinsicB0Fields} = nothing,
        time::Float64 = 0.0,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        disc_bc::Union{Nothing, DiscontinuityBC} = nothing,
        clamp_lev_boundary::Bool = true,
    )
    if b0 === nothing
        return _apply_node_B_bc_core!(
            grid, lev, node_B, bc, nothing, time, wave_bc, disc_bc, clamp_lev_boundary,
        )
    end
    return _apply_node_B_bc_with_b0!(
        grid, lev, node_B, bc, b0, time, wave_bc, disc_bc, clamp_lev_boundary,
    )
end

@inline function _apply_sim_node_B_bc!(
        sim, lev::Int, node_B::AMReX.JlMultiFab;
        time::Float64 = sim.time, clamp_lev_boundary::Bool = true,
    )
    if sim.b0 === nothing
        return _apply_node_B_bc_core!(
            sim.grid, lev, node_B, sim.field_bc, nothing, time, sim.wave_bc, sim.disc_bc, clamp_lev_boundary,
        )
    end
    return _apply_node_B_bc_with_b0!(
        sim.grid, lev, node_B, sim.field_bc, sim.b0, time, sim.wave_bc, sim.disc_bc, clamp_lev_boundary,
    )
end

@doc raw"""
    project_conducting_body_B!(grid, lev, node_B, node_B0)

Conducting-body condition with an intrinsic field (C++ `project_body_B`): on the body
surface shell nodes (`is_body && !is_body_interior`) remove the normal component of the
**total** field, ``\mathbf B_1 \leftarrow \mathbf B_1 - [(\mathbf B_1+\mathbf B_0)\cdot\hat{\mathbf n}]\hat{\mathbf n}``,
so that ``\mathbf B_\text{tot}\cdot\hat{\mathbf n} = 0`` there.
"""
function project_conducting_body_B!(
        grid::PICGrid, lev::Int, node_B::AMReX.JlMultiFab,
        node_B0::Union{Nothing, AMReX.JlMultiFab} = nothing,
    )
    (!grid.config.use_body || isempty(grid.node_body_normal)) && return nothing
    grid.is_gpu && return _gpu_project_conducting_body_B!(grid, lev, node_B, node_B0)
    ns_mf = grid.node_status[lev + 1]
    nbn_mf = grid.node_body_normal[lev + 1]
    AMReX.each_fab(node_B) do mfi, vbx, arr
        ns = AMReX.iarray4(ns_mf, mfi)
        nbn = AMReX.array4(nbn_mf, mfi)
        a0 = node_B0 === nothing ? nothing : AMReX.array4(node_B0, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            st = ns[i, j, k, 1]
            (Bit.is_body(st) && !Bit.is_body_interior(st)) || continue
            nx = nbn[i, j, k, 1]
            ny = nbn[i, j, k, 2]
            nz = nbn[i, j, k, 3]
            (nx * nx + ny * ny + nz * nz) > 0.0 || continue
            b0x = a0 === nothing ? 0.0 : a0[i, j, k, 1]
            b0y = a0 === nothing ? 0.0 : a0[i, j, k, 2]
            b0z = a0 === nothing ? 0.0 : a0[i, j, k, 3]
            bn = (arr[i, j, k, 1] + b0x) * nx +
                (arr[i, j, k, 2] + b0y) * ny +
                (arr[i, j, k, 3] + b0z) * nz
            arr[i, j, k, 1] -= bn * nx
            arr[i, j, k, 2] -= bn * ny
            arr[i, j, k, 3] -= bn * nz
        end
    end
    AMReX.fill_boundary!(node_B, geometry(grid, lev))
    return nothing
end

"""
    apply_node_E_bc!(grid::PICGrid, lev::Int, node_E::AMReX.JlMultiFab, bc::FieldBCConfig)

Apply boundary conditions to node-centered electric field `node_E` (`CONDUCTING`: zero tangential `E` on wall,
`OUTFLOW`: zero gradient, `FIXED`/`INFLOW`: prescribed `E`).
"""
@noinline function _apply_node_E_outer_bc!(
        grid::PICGrid, geom, node_E::AMReX.JlMultiFab, bc::FieldBCConfig,
        time::Float64, wave_bc::Union{Nothing, WaveBoundaryManager},
        disc_bc::Union{Nothing, DiscontinuityBC},
        homogeneous::Bool = false,
    )
    has_extrap, has_dir_cond = _outer_bc_passes(grid, bc)
    (!has_extrap && !has_dir_cond) && return nothing

    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    max_d = grid.is_fake_2d ? 2 : 3
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    is_fake_2d = grid.is_fake_2d

    AMReX.each_fab(node_E) do _, _, arr
        frx, fry, frz = axes(arr)[1:3]

        if has_extrap
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                if _is_extrap_bc(bc.lo[d])
                    ir = d == 1 ? (first(frx):min(last(frx), dlo[1] - 1)) : frx
                    jr = d == 2 ? (first(fry):min(last(fry), dlo[2] - 1)) : fry
                    kr = d == 3 ? (first(frz):min(last(frz), dlo[3] - 1)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            i_edge = d == 1 ? dlo[1] : i
                            j_edge = d == 2 ? dlo[2] : j
                            k_edge = d == 3 ? dlo[3] : k
                            for c in 1:3
                                arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                            end
                        end
                    end
                end
                if _is_extrap_bc(bc.hi[d])
                    ir = d == 1 ? (max(first(frx), dhi[1] + 1):last(frx)) : frx
                    jr = d == 2 ? (max(first(fry), dhi[2] + 1):last(fry)) : fry
                    kr = d == 3 ? (max(first(frz), dhi[3] + 1):last(frz)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            i_edge = d == 1 ? dhi[1] : i
                            j_edge = d == 2 ? dhi[2] : j
                            k_edge = d == 3 ? dhi[3] : k
                            for c in 1:3
                                arr[i, j, k, c] = arr[i_edge, j_edge, k_edge, c]
                            end
                        end
                    end
                end
            end
        end

        if has_dir_cond
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                btype_lo = bc.lo[d]
                if _is_dirichlet_or_cond_bc(btype_lo)
                    ir = d == 1 ? (first(frx):min(last(frx), dlo[1])) : frx
                    jr = d == 2 ? (first(fry):min(last(fry), dlo[2])) : fry
                    kr = d == 3 ? (first(frz):min(last(frz), dlo[3])) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if btype_lo == BC_CONDUCTING
                                if idx_d == dlo[d]
                                    for c in 1:3
                                        if c != d
                                            arr[i, j, k, c] = 0.0
                                        end
                                    end
                                else
                                    i_mir = d == 1 ? clamp(2 * dlo[1] - i, first(frx), last(frx)) : i
                                    j_mir = d == 2 ? clamp(2 * dlo[2] - j, first(fry), last(fry)) : j
                                    k_mir = d == 3 ? clamp(2 * dlo[3] - k, first(frz), last(frz)) : k
                                    for c in 1:3
                                        sgn = (c != d) ? -1.0 : 1.0
                                        arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                                    end
                                end
                            elseif _is_dirichlet_bc(btype_lo)
                                if homogeneous
                                    arr[i, j, k, 1] = 0.0
                                    arr[i, j, k, 2] = 0.0
                                    arr[i, j, k, 3] = 0.0
                                else
                                    pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                                    fval = (btype_lo == BC_INFLOW && disc_bc !== nothing) ? eval_disc_E(disc_bc, pos, time) : bc.fixed_E_lo[d]
                                    dE = ((btype_lo == BC_INFLOW || btype_lo == BC_WAVE) && wave_bc !== nothing) ? eval_wave_E(wave_bc, d, 1, pos, time) : (0.0, 0.0, 0.0)
                                    arr[i, j, k, 1] = fval[1] + dE[1]
                                    arr[i, j, k, 2] = fval[2] + dE[2]
                                    arr[i, j, k, 3] = fval[3] + dE[3]
                                end
                            end
                        end
                    end
                end

                btype_hi = bc.hi[d]
                if _is_dirichlet_or_cond_bc(btype_hi)
                    ir = d == 1 ? (max(first(frx), dhi[1]):last(frx)) : frx
                    jr = d == 2 ? (max(first(fry), dhi[2]):last(fry)) : fry
                    kr = d == 3 ? (max(first(frz), dhi[3]):last(frz)) : frz
                    if !isempty(ir) && !isempty(jr) && !isempty(kr)
                        @inbounds for k in kr, j in jr, i in ir
                            idx_d = d == 1 ? i : (d == 2 ? j : k)
                            if btype_hi == BC_CONDUCTING
                                if idx_d == dhi[d]
                                    for c in 1:3
                                        if c != d
                                            arr[i, j, k, c] = 0.0
                                        end
                                    end
                                else
                                    i_mir = d == 1 ? clamp(2 * dhi[1] - i, first(frx), last(frx)) : i
                                    j_mir = d == 2 ? clamp(2 * dhi[2] - j, first(fry), last(fry)) : j
                                    k_mir = d == 3 ? clamp(2 * dhi[3] - k, first(frz), last(frz)) : k
                                    for c in 1:3
                                        sgn = (c != d) ? -1.0 : 1.0
                                        arr[i, j, k, c] = sgn * arr[i_mir, j_mir, k_mir, c]
                                    end
                                end
                            elseif _is_dirichlet_bc(btype_hi)
                                if homogeneous
                                    arr[i, j, k, 1] = 0.0
                                    arr[i, j, k, 2] = 0.0
                                    arr[i, j, k, 3] = 0.0
                                else
                                    pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
                                    fval = (btype_hi == BC_INFLOW && disc_bc !== nothing) ? eval_disc_E(disc_bc, pos, time) : bc.fixed_E_hi[d]
                                    dE = ((btype_hi == BC_INFLOW || btype_hi == BC_WAVE) && wave_bc !== nothing) ? eval_wave_E(wave_bc, d, 2, pos, time) : (0.0, 0.0, 0.0)
                                    arr[i, j, k, 1] = fval[1] + dE[1]
                                    arr[i, j, k, 2] = fval[2] + dE[2]
                                    arr[i, j, k, 3] = fval[3] + dE[3]
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end

@noinline function _apply_body_E_bc!(node_E::AMReX.JlMultiFab, ns_mf::AMReX.JliMultiFab, geom)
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
    return nothing
end

@noinline function _apply_conducting_body_E_bc!(grid::PICGrid, lev::Int, node_E::AMReX.JlMultiFab)
    (!grid.config.use_body || isempty(grid.node_body_normal)) && return nothing
    ns_mf = grid.node_status[lev + 1]
    nbn_mf = grid.node_body_normal[lev + 1]
    AMReX.each_fab(node_E) do mfi, vbx, arr
        ns_arr = AMReX.iarray4(ns_mf, mfi)
        nbn = AMReX.array4(nbn_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            st = ns_arr[i, j, k, 1]
            Bit.is_body(st) || continue
            if Bit.is_body_interior(st)
                arr[i, j, k, 1] = 0.0
                arr[i, j, k, 2] = 0.0
                arr[i, j, k, 3] = 0.0
            else
                nx = nbn[i, j, k, 1]
                ny = nbn[i, j, k, 2]
                nz = nbn[i, j, k, 3]
                if (nx * nx + ny * ny + nz * nz) > 0.0
                    en = arr[i, j, k, 1] * nx + arr[i, j, k, 2] * ny + arr[i, j, k, 3] * nz
                    arr[i, j, k, 1] = en * nx
                    arr[i, j, k, 2] = en * ny
                    arr[i, j, k, 3] = en * nz
                else
                    arr[i, j, k, 1] = 0.0
                    arr[i, j, k, 2] = 0.0
                    arr[i, j, k, 3] = 0.0
                end
            end
        end
    end
    AMReX.fill_boundary!(node_E, geometry(grid, lev))
    return nothing
end

function _apply_node_E_bc_no_iono!(
        grid::PICGrid, lev::Int, node_E::AMReX.JlMultiFab, bc::FieldBCConfig,
        time::Float64,
        wave_bc::Union{Nothing, WaveBoundaryManager},
        disc_bc::Union{Nothing, DiscontinuityBC},
        clamp_lev_boundary::Bool,
        homogeneous::Bool,
        is_hybrid::Bool = false,
    )
    grid.is_gpu && return _gpu_apply_node_E_bc!(
        grid, lev, node_E, bc, time, wave_bc, disc_bc, clamp_lev_boundary,
        nothing, nothing, homogeneous, is_hybrid,
    )
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(node_E, geom)

    if lev == 0 && !all(grid.config.is_periodic)
        _apply_node_E_outer_bc!(grid, geom, node_E, bc, time, wave_bc, disc_bc, homogeneous)
    elseif lev > 0 && clamp_lev_boundary
        _apply_lev_boundary_3c_bc!(node_E, grid.node_status[lev + 1])
    end

    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    if grid.config.use_body
        bmode == BODY_IONOSPHERE && _require_spherical_body(grid, "BODY_IONOSPHERE")
        if bmode == BODY_LINETIED || bmode == BODY_IONOSPHERE || (bmode == BODY_INSULATING && is_hybrid)
            _apply_body_E_bc!(node_E, grid.node_status[lev + 1], geom)
        elseif bmode == BODY_CONDUCTING
            _apply_conducting_body_E_bc!(grid, lev, node_E)
        end
    end

    apply_fake2d_k_clamp!(node_E, grid.is_fake_2d)
    return nothing
end

function apply_node_E_bc!(
        grid::PICGrid, lev::Int, node_E::AMReX.JlMultiFab, bc::FieldBCConfig;
        time::Float64 = 0.0,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        disc_bc::Union{Nothing, DiscontinuityBC} = nothing,
        clamp_lev_boundary::Bool = true,
        ionosphere = nothing,
        b0 = nothing,
        homogeneous::Bool = false,
        is_hybrid::Bool = false,
    )
    if ionosphere === nothing || homogeneous
        return _apply_node_E_bc_no_iono!(
            grid, lev, node_E, bc, time, wave_bc, disc_bc, clamp_lev_boundary, homogeneous, is_hybrid,
        )
    end
    grid.is_gpu && return _gpu_apply_node_E_bc!(
        grid, lev, node_E, bc, time, wave_bc, disc_bc, clamp_lev_boundary,
        ionosphere, b0, homogeneous, is_hybrid,
    )
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(node_E, geom)

    if lev == 0 && !all(grid.config.is_periodic)
        _apply_node_E_outer_bc!(grid, geom, node_E, bc, time, wave_bc, disc_bc, homogeneous)
    elseif lev > 0 && clamp_lev_boundary
        _apply_lev_boundary_3c_bc!(node_E, grid.node_status[lev + 1])
    end

    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    if grid.config.use_body
        if bmode == BODY_LINETIED || (bmode == BODY_INSULATING && is_hybrid)
            _apply_body_E_bc!(node_E, grid.node_status[lev + 1], geom)
        elseif bmode == BODY_CONDUCTING
            _apply_conducting_body_E_bc!(grid, lev, node_E)
        elseif bmode == BODY_IONOSPHERE
            _require_spherical_body(grid, "BODY_IONOSPHERE")
            apply_ionosphere_E_bc!(node_E, grid, lev, ionosphere; b0 = b0)
        end
    end

    apply_fake2d_k_clamp!(node_E, grid.is_fake_2d)
    return nothing
end

function _apply_ambipolar_E_bc!(
        grid::PICGrid, lev::Int, nE_ambi::AMReX.JlMultiFab, bc::FieldBCConfig,
    )
    grid.is_gpu && return _gpu_apply_ambipolar_E_bc!(grid, lev, nE_ambi, bc)
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(nE_ambi, geom)

    if lev == 0 && !all(grid.config.is_periodic)
        rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
        dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
        max_d = grid.is_fake_2d ? 2 : 3
        has_cond = false
        for d in 1:max_d
            if !grid.config.is_periodic[d] && (bc.lo[d] == BC_CONDUCTING || bc.hi[d] == BC_CONDUCTING)
                has_cond = true
            end
        end
        if has_cond
            AMReX.each_fab(nE_ambi) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for d in 1:max_d
                    grid.config.is_periodic[d] && continue
                    if bc.lo[d] == BC_CONDUCTING && (dlo[d] in (d == 1 ? rx : (d == 2 ? ry : rz)))
                        ir = d == 1 ? (dlo[1]:dlo[1]) : rx
                        jr = d == 2 ? (dlo[2]:dlo[2]) : ry
                        kr = d == 3 ? (dlo[3]:dlo[3]) : rz
                        @inbounds for k in kr, j in jr, i in ir
                            arr[i, j, k, d] = 0.0
                        end
                    end
                    if bc.hi[d] == BC_CONDUCTING && (dhi[d] in (d == 1 ? rx : (d == 2 ? ry : rz)))
                        ir = d == 1 ? (dhi[1]:dhi[1]) : rx
                        jr = d == 2 ? (dhi[2]:dhi[2]) : ry
                        kr = d == 3 ? (dhi[3]:dhi[3]) : rz
                        @inbounds for k in kr, j in jr, i in ir
                            arr[i, j, k, d] = 0.0
                        end
                    end
                end
            end
        end
    end

    if grid.config.use_body && (bc.body_mode != BODY_NONE || grid.config.body_field_bc != BODY_NONE)
        _apply_body_E_bc!(nE_ambi, grid.node_status[lev + 1], geom)
    end

    apply_fake2d_k_clamp!(nE_ambi, grid.is_fake_2d)
    return nothing
end

"""
    apply_pe_zero_gradient_bc!(grid::PICGrid, lev::Int, pe_mf::AMReX.JlMultiFab)

Zero-gradient (Neumann / foextrap) boundary condition across non-periodic domain faces for scalar `Pe`.
"""
function apply_pe_zero_gradient_bc!(grid::PICGrid, lev::Int, pe_mf::AMReX.JlMultiFab)
    grid.is_gpu && return _gpu_apply_pe_zero_gradient_bc!(grid, lev, pe_mf)
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(pe_mf, geom)

    if !all(grid.config.is_periodic)
        rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
        dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
        max_d = grid.is_fake_2d ? 2 : 3
        nc = Int(AMReX.n_comp(pe_mf))

        AMReX.each_fab(pe_mf) do mfi, vbx, arr
            frx, fry, frz = axes(arr)[1:3]
            for d in 1:max_d
                if !grid.config.is_periodic[d]
                    ir_lo = d == 1 ? (first(frx):min(last(frx), dlo[1] - 1)) : frx
                    jr_lo = d == 2 ? (first(fry):min(last(fry), dlo[2] - 1)) : fry
                    kr_lo = d == 3 ? (first(frz):min(last(frz), dlo[3] - 1)) : frz
                    if !isempty(ir_lo) && !isempty(jr_lo) && !isempty(kr_lo)
                        @inbounds for n in 1:nc, k in kr_lo, j in jr_lo, i in ir_lo
                            i_e = d == 1 ? dlo[1] : i
                            j_e = d == 2 ? dlo[2] : j
                            k_e = d == 3 ? dlo[3] : k
                            arr[i, j, k, n] = arr[i_e, j_e, k_e, n]
                        end
                    end
                    ir_hi = d == 1 ? (max(first(frx), dhi[1] + 1):last(frx)) : frx
                    jr_hi = d == 2 ? (max(first(fry), dhi[2] + 1):last(fry)) : fry
                    kr_hi = d == 3 ? (max(first(frz), dhi[3] + 1):last(frz)) : frz
                    if !isempty(ir_hi) && !isempty(jr_hi) && !isempty(kr_hi)
                        @inbounds for n in 1:nc, k in kr_hi, j in jr_hi, i in ir_hi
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

@inline function _is_odd_wall_comp(c::Int, d::Int, nc::Int, is_vector::Bool)::Bool
    if is_vector
        return c == d
    elseif nc == nMoments
        if d == 1
            return c == iMx_ || c == iPxy_ || c == iPxz_
        elseif d == 2
            return c == iMy_ || c == iPxy_ || c == iPyz_
        else
            return c == iMz_ || c == iPxz_ || c == iPyz_
        end
    end
    return false
end

@inline _is_uncoupled_wall_pbc(btype::ParticleBCType)::Bool =
    btype == PBC_REFLECT || btype == PBC_INFLOW || btype == PBC_OUTFLOW ||
    btype == PBC_OPEN || btype == PBC_ABSORB

"""
    fold_wall_ghost_nodes!(grid::PICGrid, lev::Int, node_mf::AMReX.JlMultiFab, pbc::ParticleBCConfig;
                           is_vector::Bool = (Int(AMReX.n_comp(node_mf)) == 3),
                           zero_normal::Bool = true)

Apply mirror symmetry for node-centered particle deposits (moments, currents, scalar charge) at
non-periodic domain walls matching FLEKS `ParticlesMoments.cpp` (`fold_wall_ghost_nodes`) and
`ParticlesMassMatrix.cpp` (`apply_jhat_mirror`): doubles even wall-node components (compensating
for half-space CIC node volume), folds the first ghost layer onto the first interior node with
matching parity on `PBC_REFLECT` faces, and clears the first ghost layer. When `zero_normal = true`
(default, used for macroscopic fluid moments and Esirkepov/mover currents `node_J_tot`), odd
components are zeroed at `PBC_REFLECT` faces. When `zero_normal = false` (used for the ECsim
predicted current `node_J_hat`), all components including the wall-normal component are doubled
on `PBC_REFLECT` faces to preserve half-volume scaling (`V_wall = V_cell / 2`), PEC image-charge
symmetry `(-q)(-v_n) = +q v_n`, and exact ECsim gather/scatter adjointness on free normal `E_n`.
"""
function fold_wall_ghost_nodes!(
        grid::PICGrid, lev::Int, node_mf::AMReX.JlMultiFab, pbc::ParticleBCConfig;
        is_vector::Bool = (Int(AMReX.n_comp(node_mf)) == 3),
        zero_normal::Bool = true,
    )
    grid.is_gpu && return _gpu_fold_wall_ghost_nodes!(grid, lev, node_mf, pbc, is_vector, zero_normal)
    if all(grid.config.is_periodic) || Int(AMReX.n_grow(node_mf)) == 0
        return nothing
    end
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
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
            grid.config.is_periodic[d] && continue
            btype_lo = pbc.lo[d]
            if _is_uncoupled_wall_pbc(btype_lo) && vlo[d] == dlo[d]
                is_ref = (btype_lo == PBC_REFLECT)
                ir = d == 1 ? (dlo[1]:dlo[1]) : frx
                jr = d == 2 ? (dlo[2]:dlo[2]) : fry
                kr = d == 3 ? (dlo[3]:dlo[3]) : frz
                @inbounds for n in 1:nc
                    is_odd = is_ref && zero_normal && _is_odd_wall_comp(n, d, nc, is_vector)
                    for k in kr, j in jr, i in ir
                        i_g = d == 1 ? (dlo[1] - 1) : i
                        j_g = d == 2 ? (dlo[2] - 1) : j
                        k_g = d == 3 ? (dlo[3] - 1) : k
                        if is_odd
                            arr[i, j, k, n] = 0.0
                        else
                            arr[i, j, k, n] *= 2.0
                        end
                        if is_ref
                            i_in = d == 1 ? (dlo[1] + 1) : i
                            j_in = d == 2 ? (dlo[2] + 1) : j
                            k_in = d == 3 ? (dlo[3] + 1) : k
                            gval = arr[i_g, j_g, k_g, n]
                            arr[i_in, j_in, k_in, n] += is_odd ? -gval : gval
                        end
                        arr[i_g, j_g, k_g, n] = 0.0
                    end
                end
            end
            btype_hi = pbc.hi[d]
            if _is_uncoupled_wall_pbc(btype_hi) && vhi[d] == dhi[d]
                is_ref = (btype_hi == PBC_REFLECT)
                ir = d == 1 ? (dhi[1]:dhi[1]) : frx
                jr = d == 2 ? (dhi[2]:dhi[2]) : fry
                kr = d == 3 ? (dhi[3]:dhi[3]) : frz
                @inbounds for n in 1:nc
                    is_odd = is_ref && zero_normal && _is_odd_wall_comp(n, d, nc, is_vector)
                    for k in kr, j in jr, i in ir
                        i_g = d == 1 ? (dhi[1] + 1) : i
                        j_g = d == 2 ? (dhi[2] + 1) : j
                        k_g = d == 3 ? (dhi[3] + 1) : k
                        if is_odd
                            arr[i, j, k, n] = 0.0
                        else
                            arr[i, j, k, n] *= 2.0
                        end
                        if is_ref
                            i_in = d == 1 ? (dhi[1] - 1) : i
                            j_in = d == 2 ? (dhi[2] - 1) : j
                            k_in = d == 3 ? (dhi[3] - 1) : k
                            gval = arr[i_g, j_g, k_g, n]
                            arr[i_in, j_in, k_in, n] += is_odd ? -gval : gval
                        end
                        arr[i_g, j_g, k_g, n] = 0.0
                    end
                end
            end
        end
    end
    return nothing
end

"""
    apply_mass_matrix_mirror!(grid::PICGrid, lev::Int, mm_mf::AMReX.JlMultiFab, pbc::ParticleBCConfig;
                              zero_normal::Bool = false)

Apply wall-volume mirror scaling for the nodal implicit mass matrix `node_mm` at non-periodic
domain walls: doubles wall-node mass-matrix blocks (compensating for half-space CIC node volume)
and clears the first ghost layer. When `zero_normal = true`, rows of the wall-normal current
component are zeroed on `PBC_REFLECT` faces; keeping `zero_normal = false` (default) preserves
plasma permittivity on the free normal electric field `E_n` at `BC_CONDUCTING` walls.
"""
function apply_mass_matrix_mirror!(
        grid::PICGrid, lev::Int, mm_mf::AMReX.JlMultiFab, pbc::ParticleBCConfig;
        zero_normal::Bool = false,
    )
    grid.is_gpu && return _gpu_apply_mass_matrix_mirror!(grid, lev, mm_mf, pbc, zero_normal)
    if all(grid.config.is_periodic) || Int(AMReX.n_grow(mm_mf)) == 0
        return nothing
    end
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    max_d = grid.is_fake_2d ? 2 : 3
    nc = Int(AMReX.n_comp(mm_mf))
    n_blocks = nc ÷ 9

    AMReX.each_fab(mm_mf) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        vlo = (first(rx), first(ry), first(rz))
        vhi = (last(rx), last(ry), last(rz))
        frx, fry, frz = axes(arr)[1:3]

        for d in 1:max_d
            grid.config.is_periodic[d] && continue
            btype_lo = pbc.lo[d]
            if _is_uncoupled_wall_pbc(btype_lo) && vlo[d] == dlo[d]
                is_ref = zero_normal && (btype_lo == PBC_REFLECT)
                ir = d == 1 ? (dlo[1]:dlo[1]) : frx
                jr = d == 2 ? (dlo[2]:dlo[2]) : fry
                kr = d == 3 ? (dlo[3]:dlo[3]) : frz
                @inbounds for b in 0:(n_blocks - 1), col in 1:3, row in 1:3
                    comp = 9 * b + 3 * (col - 1) + row
                    coef = (is_ref && row == d) ? 0.0 : 2.0
                    for k in kr, j in jr, i in ir
                        i_g = d == 1 ? (dlo[1] - 1) : i
                        j_g = d == 2 ? (dlo[2] - 1) : j
                        k_g = d == 3 ? (dlo[3] - 1) : k
                        arr[i, j, k, comp] *= coef
                        arr[i_g, j_g, k_g, comp] = 0.0
                    end
                end
            end
            btype_hi = pbc.hi[d]
            if _is_uncoupled_wall_pbc(btype_hi) && vhi[d] == dhi[d]
                is_ref = zero_normal && (btype_hi == PBC_REFLECT)
                ir = d == 1 ? (dhi[1]:dhi[1]) : frx
                jr = d == 2 ? (dhi[2]:dhi[2]) : fry
                kr = d == 3 ? (dhi[3]:dhi[3]) : frz
                @inbounds for b in 0:(n_blocks - 1), col in 1:3, row in 1:3
                    comp = 9 * b + 3 * (col - 1) + row
                    coef = (is_ref && row == d) ? 0.0 : 2.0
                    for k in kr, j in jr, i in ir
                        i_g = d == 1 ? (dhi[1] + 1) : i
                        j_g = d == 2 ? (dhi[2] + 1) : j
                        k_g = d == 3 ? (dhi[3] + 1) : k
                        arr[i, j, k, comp] *= coef
                        arr[i_g, j_g, k_g, comp] = 0.0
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
Base.@propagate_inbounds @inline function apply_particle_domain_bc!(
        px::AbstractVector{T}, py::AbstractVector{T}, pz::AbstractVector{T},
        ux::AbstractVector{T}, uy::AbstractVector{T}, uz::AbstractVector{T},
        idcpu::AbstractVector{UInt64}, p::Int,
        plo::NTuple{3, T}, phi::NTuple{3, T},
        is_per::NTuple{3, Bool}, pbc::ParticleBCConfig, is_fake_2d::Bool,
    ) where {T <: AbstractFloat}
    two = T(2)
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
                px[p] = clamp(two * plo[1] - x, plo[1], prevfloat(phi[1]))
                ux[p] = -ux[p]
            else
                idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
                return nothing
            end
        elseif x >= phi[1]
            if pbc.hi[1] == PBC_REFLECT
                px[p] = clamp(two * phi[1] - x, plo[1], prevfloat(phi[1]))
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
                py[p] = clamp(two * plo[2] - y, plo[2], prevfloat(phi[2]))
                uy[p] = -uy[p]
            else
                idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
                return nothing
            end
        elseif y >= phi[2]
            if pbc.hi[2] == PBC_REFLECT
                py[p] = clamp(two * phi[2] - y, plo[2], prevfloat(phi[2]))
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
                    pz[p] = clamp(two * plo[3] - z, plo[3], prevfloat(phi[3]))
                    uz[p] = -uz[p]
                else
                    idcpu[p] = AMReX.make_invalid_idcpu(idcpu[p])
                    return nothing
                end
            elseif z >= phi[3]
                if pbc.hi[3] == PBC_REFLECT
                    pz[p] = clamp(two * phi[3] - z, plo[3], prevfloat(phi[3]))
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

# ---------------------------------------------------------------------------
# Absorbing Sponge Layer (mirrors Pic::apply_absorbing_wall / #ABSORB)
# ---------------------------------------------------------------------------

@inline function _absorb_sigma(
        pos::NTuple{3, T}, plo::NTuple{3, T}, phi::NTuple{3, T},
        bc::FieldBCConfig, cfg::AbsorbLayerConfig, is_fake_2d::Bool
    ) where {T <: AbstractFloat}
    sigma = zero(T)
    sig_max = T(cfg.sigma_max)
    pwr = cfg.power isa Integer ? cfg.power : T(cfg.power)
    max_d = is_fake_2d ? 2 : 3
    for d in 1:max_d
        tlo = T(cfg.thickness_lo[d])
        if bc.lo[d] == BC_ABSORB && tlo > zero(T)
            dist_in = pos[d] - plo[d]
            if dist_in < tlo
                s = clamp(one(T) - dist_in / tlo, zero(T), one(T))
                sigma += sig_max * s^pwr
            end
        end
        thi = T(cfg.thickness_hi[d])
        if bc.hi[d] == BC_ABSORB && thi > zero(T)
            dist_in = phi[d] - pos[d]
            if dist_in < thi
                s = clamp(one(T) - dist_in / thi, zero(T), one(T))
                sigma += sig_max * s^pwr
            end
        end
    end
    return sigma
end

"""
    apply_absorbing_layer!(grid::PICGrid, lev::Int, center_B, node_E, bc::FieldBCConfig,
                           cfg::AbsorbLayerConfig, dt::Float64)

Smoothly relax electromagnetic perturbations `(B - B_ref, E - E_ref)` inside `BC_ABSORB`
sponge layers using `exp(-sigma(x) * dt)`.
"""
function apply_absorbing_layer!(
        grid::PICGrid, lev::Int,
        center_B::AMReX.JlMultiFab, node_E::AMReX.JlMultiFab,
        bc::FieldBCConfig, cfg::AbsorbLayerConfig, dt::Float64
    )
    grid.is_gpu && return _gpu_apply_absorbing_layer!(grid, lev, center_B, node_E, bc, cfg, dt)
    cfg.sigma_max <= 0.0 && return nothing
    plo = prob_lo(grid, lev)
    phi = prob_hi(grid, lev)
    dx = cell_size(grid, lev)
    is_fake_2d = grid.is_fake_2d
    Bref = cfg.B_ref
    Eref = cfg.E_ref

    AMReX.each_fab(center_B) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            pos = (plo[1] + (i + 0.5) * dx[1], plo[2] + (j + 0.5) * dx[2], is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3])
            sig = _absorb_sigma(pos, plo, phi, bc, cfg, is_fake_2d)
            if sig > 0.0
                fac = exp(-sig * dt)
                arr[i, j, k, 1] = Bref[1] + (arr[i, j, k, 1] - Bref[1]) * fac
                arr[i, j, k, 2] = Bref[2] + (arr[i, j, k, 2] - Bref[2]) * fac
                arr[i, j, k, 3] = Bref[3] + (arr[i, j, k, 3] - Bref[3]) * fac
            end
        end
    end

    AMReX.each_fab(node_E) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            pos = (plo[1] + i * dx[1], plo[2] + j * dx[2], is_fake_2d ? 0.0 : plo[3] + k * dx[3])
            sig = _absorb_sigma(pos, plo, phi, bc, cfg, is_fake_2d)
            if sig > 0.0
                fac = exp(-sig * dt)
                arr[i, j, k, 1] = Eref[1] + (arr[i, j, k, 1] - Eref[1]) * fac
                arr[i, j, k, 2] = Eref[2] + (arr[i, j, k, 2] - Eref[2]) * fac
                arr[i, j, k, 3] = Eref[3] + (arr[i, j, k, 3] - Eref[3]) * fac
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Flux-Weighted Particle Inflow & Open-Boundary Replenishment (ParticlesBC.cpp)
# ---------------------------------------------------------------------------

@inline function _erfc_approx(x::Float64)::Float64
    # Abramowitz & Stegun 7.1.26 (max error 1.5e-7) — avoids SpecialFunctions dep
    ax = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    r = poly * exp(-ax * ax)
    return x >= 0.0 ? r : (2.0 - r)
end

"""
    drifting_maxwellian_inward_flux(n::Float64, u_in::Float64, vth::Float64) -> Float64

Exact one-sided inward particle number flux `Γ_in = ∫_0^∞ v f(v) dv` for a 1D Maxwellian
with density `n`, inward bulk speed `u_in`, and thermal velocity `vth = sqrt(kT/m)`.
"""
@inline function drifting_maxwellian_inward_flux(n::Float64, u_in::Float64, vth::Float64)::Float64
    n <= 0.0 && return 0.0
    if vth <= 1.0e-30
        return u_in > 0.0 ? n * u_in : 0.0
    end
    s = u_in / (sqrt(2.0) * vth)
    return n * (0.5 * u_in * _erfc_approx(-s) + (vth / sqrt(2.0 * π)) * exp(-s * s))
end

"""
    sample_drifting_maxwellian_flux(u_in::Float64, vth::Float64, rng::AbstractRNG) -> Float64

Sample inward normal velocity `v > 0` from the flux distribution `p(v) ∝ v * exp(-(v - u_in)^2 / (2 vth^2))`
using exact mixture / rejection sampling (Garcia & Wagner 2006 / FLEKS `ParticlesBC.cpp`).
"""
function sample_drifting_maxwellian_flux(u_in::Float64, vth::Float64, rng::AbstractRNG)::Float64
    if vth <= 1.0e-30
        return max(0.0, u_in)
    end
    # Exact mixture decomposition for u_in >= 0:
    # v * N(u_in, vth^2) = u_in * N(u_in, vth^2) + (v - u_in) * N(u_in, vth^2)
    if u_in >= 0.0
        w_ray = vth / sqrt(2.0 * π)
        w_gauss = u_in
        p_ray = w_ray / (w_ray + w_gauss)
        for _ in 1:64
            if rand(rng) < p_ray
                v = u_in + vth * sqrt(-2.0 * log(max(1.0e-30, rand(rng))))
                return v
            else
                v = u_in + vth * randn(rng)
                v > 0.0 && return v
            end
        end
        return max(1.0e-12 * vth, u_in)
    else
        # Subsonic/backflow tail u_in < 0: shifted Rayleigh rejection
        a = -u_in / vth
        for _ in 1:128
            z = sqrt(a * a - 2.0 * log(max(1.0e-30, rand(rng))))
            if rand(rng) * z <= (z - a)
                return (z - a) * vth
            end
        end
        return vth * 0.1
    end
end

@inline function _has_inflow_pbc(pbc::ParticleBCConfig, is_fake_2d::Bool)::Bool
    max_d = is_fake_2d ? 2 : 3
    @inbounds for d in 1:max_d
        (pbc.lo[d] == PBC_INFLOW || pbc.hi[d] == PBC_INFLOW) && return true
    end
    return false
end

@inline function _has_open_pbc(pbc::ParticleBCConfig, is_fake_2d::Bool)::Bool
    max_d = is_fake_2d ? 2 : 3
    @inbounds for d in 1:max_d
        (pbc.lo[d] == PBC_OPEN || pbc.hi[d] == PBC_OPEN) && return true
    end
    return false
end

@inline function _has_inflow_field_bc(bc::FieldBCConfig, is_fake_2d::Bool)::Bool
    max_d = is_fake_2d ? 2 : 3
    @inbounds for d in 1:max_d
        (bc.lo[d] == BC_INFLOW || bc.hi[d] == BC_INFLOW) && return true
    end
    return false
end

@inline function _inflow_cell_key(
        d::Int, side::Int, i::Int, j::Int, k::Int,
        dlo::NTuple{3, Int}, is_fake_2d::Bool, lev::Int = 0,
    )::Int64
    c1 = d == 1 ? (j - dlo[2]) : (i - dlo[1])
    c2 = d == 3 ? (j - dlo[2]) : (is_fake_2d ? 0 : (k - dlo[3]))
    return (Int64(1) << 62) | (Int64(lev & 0x3f) << 56) | (Int64(d * 2 + side) << 48) | (Int64(c1) << 24) | Int64(c2)
end

"""
    inject_inflow_particles!(sp, grid::PICGrid, pbc::ParticleBCConfig,
                             inflow_cfg::Union{Nothing, InflowBCConfig}, dt::Float64;
                             time=0.0, disc_bc=nothing, wave_bc=nothing, rng=Random.default_rng()) -> Int

Inject macro-particles across all `PBC_INFLOW` faces on level 0 according to the exact
drifting-Maxwellian inward flux `Γ_in * A_face * dt`, using a per-cell fractional flux
accumulator (`sp.inject_flux_acc`, matching FLEKS `ParticlesBC.cpp`) and fractional entry
advance `x = x_face ± min(1e-3 * dx + v_n * U(0,1) * dt, 0.999 * dx)`.
Returns total injected particle count.
"""
function inject_inflow_particles!(
        sp, grid::PICGrid, pbc::ParticleBCConfig,
        inflow_cfg::Union{Nothing, InflowBCConfig}, dt::Float64;
        time::Float64 = 0.0,
        disc_bc::Union{Nothing, DiscontinuityBC} = nothing,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        rng::AbstractRNG = Random.default_rng(),
    )::Int
    grid.is_gpu && return _gpu_inject_inflow_particles!(sp, grid, pbc, inflow_cfg, dt, time, disc_bc, wave_bc, rng)
    dt <= 0.0 && return 0
    _has_inflow_pbc(pbc, grid.is_fake_2d) || return 0
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    my_rank = Int(AMReX.mpi_rank())
    ppc_tot = max(1, sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3]))
    q_sign = sp.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs = abs(sp.config.charge == 0.0 ? 1.0 : sp.config.charge)
    sp_idx = sp.species_id
    sc = sp.sm_scratch
    acc_dict = sp.inject_flux_acc
    n_default = sp.mass > 0.0 ? (sp.config.density / sp.mass) : 0.0
    n_added_ref = Ref(0)

    for lev in 0:(nlev - 1)
        rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
        dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
        plo = prob_lo(grid, lev)
        phi = prob_hi(grid, lev)
        dx = cell_size(grid, lev)
        vol_cell = cell_volume(grid, lev)
        cs_mf = grid.cell_status[lev + 1]

        AMReX.each_fab(cs_mf) do mfi, vbx, cs_arr
            rx, ry, rz = AMReX.bounds(vbx)
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))

            empty!(sc.new_px); empty!(sc.new_py); empty!(sc.new_pz); empty!(sc.new_qp)
            empty!(sc.new_up); empty!(sc.new_vp); empty!(sc.new_wp)

            for d in 1:max_d, side in 1:2
                btype = side == 1 ? pbc.lo[d] : pbc.hi[d]
                btype == PBC_INFLOW || continue

                has_disc_sp = disc_bc !== nothing && sp_idx <= length(disc_bc.state1)
                st = nothing
                if !has_disc_sp && inflow_cfg !== nothing
                    states = side == 1 ? inflow_cfg.lo[d] : inflow_cfg.hi[d]
                    (states === nothing || sp_idx > length(states)) && continue
                    st = states[sp_idx]
                end

                face_idx = side == 1 ? dlo[d] : dhi[d]
                r_d = d == 1 ? rx : (d == 2 ? ry : rz)
                (face_idx in r_d) || continue

                area_face = vol_cell / dx[d]
                sgn_in = side == 1 ? 1.0 : -1.0
                face_coord = side == 1 ? plo[d] : phi[d]

                ir = d == 1 ? (face_idx:face_idx) : rx
                jr = d == 2 ? (face_idx:face_idx) : ry
                kr = d == 3 ? (face_idx:face_idx) : rz

                for k in kr, j in jr, i in ir
                    Bit.is_refined(cs_arr[i, j, k, 1]) && continue
                    xc = d == 1 ? face_coord : plo[1] + (i + 0.5) * dx[1]
                    yc = d == 2 ? face_coord : plo[2] + (j + 0.5) * dx[2]
                    zc = is_fake_2d ? 0.0 : (d == 3 ? face_coord : plo[3] + (k + 0.5) * dx[3])
                    pos = (xc, yc, zc)

                    if has_disc_sp
                        n_d, u_d, vt_d = eval_disc_species(disc_bc, sp_idx, pos, time)
                        n_loc = n_d
                        u_loc = u_d
                        vth_loc = (vt_d, vt_d, vt_d)
                    elseif st !== nothing
                        n_loc = st.density
                        u_loc = st.u_bulk
                        vth_loc = st.u_th
                    else
                        n_loc = n_default
                        u_loc = sp.config.u_bulk
                        vth_loc = sp.config.u_th
                    end
                    if wave_bc !== nothing
                        dv = eval_wave_velocity_kick(wave_bc, d, side, sp_idx, pos, time)
                        u_loc = (u_loc[1] + dv[1], u_loc[2] + dv[2], u_loc[3] + dv[3])
                    end

                    u_in = sgn_in * u_loc[d]
                    flux = drifting_maxwellian_inward_flux(n_loc, u_in, vth_loc[d])
                    flux <= 0.0 && continue

                    w_macro = (n_loc * vol_cell) / ppc_tot
                    w_macro <= 0.0 && continue
                    expected_np = (flux * area_face * dt) / w_macro

                    ckey = _inflow_cell_key(d, side, i, j, k, dlo, is_fake_2d, lev)
                    acc = get(acc_dict, ckey, NaN)
                    if isnan(acc)
                        acc = rand(rng)
                    end
                    acc += expected_np
                    np_inject = floor(Int, acc)
                    if np_inject <= 0
                        acc_dict[ckey] = max(0.0, acc)
                        continue
                    end
                    acc_dict[ckey] = acc - np_inject
                    qp_val = q_sign * q_abs * w_macro

                    for _ in 1:np_inject
                        vn = sample_drifting_maxwellian_flux(u_in, vth_loc[d], rng)
                        dist = vn > 0.0 ? min(1.0e-3 * dx[d] + vn * rand(rng) * dt, 0.5 * (phi[d] - plo[d])) : 1.0e-3 * dx[d]

                        px = d == 1 ? clamp(face_coord + sgn_in * dist, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                        py = d == 2 ? clamp(face_coord + sgn_in * dist, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                        pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))

                        ux = d == 1 ? (sgn_in * vn) : (u_loc[1] + vth_loc[1] * randn(rng))
                        uy = d == 2 ? (sgn_in * vn) : (u_loc[2] + vth_loc[2] * randn(rng))
                        uz = d == 3 ? (sgn_in * vn) : (u_loc[3] + vth_loc[3] * randn(rng))

                        push!(sc.new_px, px); push!(sc.new_py, py); push!(sc.new_pz, pz)
                        push!(sc.new_up, ux); push!(sc.new_vp, uy); push!(sc.new_wp, uz)
                        push!(sc.new_qp, qp_val)
                    end
                end
            end

            n_add = length(sc.new_px)
            if n_add > 0
                AMReX.ensure_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx))
                old_np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + n_add)
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
                idv = sv.idcpu
                pxv, pyv, pzv = sv.px, sv.py, sv.pz
                qpv = sv.real[iqp_]
                upv = sv.real[iup_]
                vpv = sv.real[ivp_]
                wpv = sv.real[iwp_]
                supv = sv.int[isupID_]
                sid = Int32(sp_idx)
                @inbounds for m in 1:n_add
                    dst = old_np + m
                    idv[dst] = AMReX.pack_idcpu(sp.next_id, my_rank)
                    sp.next_id += 1
                    pxv[dst] = sc.new_px[m]; pyv[dst] = sc.new_py[m]; pzv[dst] = sc.new_pz[m]
                    qpv[dst] = sc.new_qp[m]
                    upv[dst] = sc.new_up[m]; vpv[dst] = sc.new_vp[m]; wpv[dst] = sc.new_wp[m]
                    supv[dst] = sid
                end
                n_added_ref[] += n_add
            end
        end
    end

    n_added_total = n_added_ref[]
    any_added = AMReX.parallel_nprocs() > 1 ?
        (AMReX.parallel_reduce_sum_long(Int64(n_added_total)) > 0) :
        (n_added_total > 0)
    if any_added
        AMReX.redistribute!(sp.pc)
    end
    return n_added_total
end

inject_inflow_particles!(
    sp, grid::PICGrid, pbc::ParticleBCConfig, dt::Float64; kwargs...,
) = inject_inflow_particles!(sp, grid, pbc, nothing, dt; kwargs...)

@inline function _append_scratch_to_tile!(
        sp, lev::Int, gidx::Int, tidx::Int, my_rank::Int, sc,
    )::Int
    n_add = length(sc.new_px)
    n_add == 0 && return 0
    AMReX.ensure_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx))
    old_np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
    AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + n_add)
    sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
    idv = sv.idcpu
    pxv, pyv, pzv = sv.px, sv.py, sv.pz
    qpv = sv.real[iqp_]
    upv = sv.real[iup_]
    vpv = sv.real[ivp_]
    wpv = sv.real[iwp_]
    supv = sv.int[isupID_]
    sid = Int32(sp.species_id)
    @inbounds for m in 1:n_add
        dst = old_np + m
        idv[dst] = AMReX.pack_idcpu(sp.next_id, my_rank)
        sp.next_id += 1
        pxv[dst] = sc.new_px[m]; pyv[dst] = sc.new_py[m]; pzv[dst] = sc.new_pz[m]
        qpv[dst] = sc.new_qp[m]
        upv[dst] = sc.new_up[m]; vpv[dst] = sc.new_vp[m]; wpv[dst] = sc.new_wp[m]
        supv[dst] = sid
    end
    return n_add
end

@inline function _resolve_inflow_state_at(
        sp, d::Int, side::Int, pos::NTuple{3, Float64}, time::Float64,
        inflow_cfg::Union{Nothing, InflowBCConfig},
        disc_bc::Union{Nothing, DiscontinuityBC},
        wave_bc::Union{Nothing, WaveBoundaryManager},
        n_default::Float64,
    )
    sp_idx = sp.species_id
    has_disc_sp = disc_bc !== nothing && sp_idx <= length(disc_bc.state1)
    if has_disc_sp
        n_loc, u_loc, vt_d = eval_disc_species(disc_bc, sp_idx, pos, time)
        vth_loc = (vt_d, vt_d, vt_d)
    elseif inflow_cfg !== nothing
        states = side == 1 ? inflow_cfg.lo[d] : inflow_cfg.hi[d]
        if states !== nothing && sp_idx <= length(states)
            st = states[sp_idx]
            n_loc = st.density
            u_loc = st.u_bulk
            vth_loc = st.u_th
        else
            n_loc = n_default
            u_loc = sp.config.u_bulk
            vth_loc = sp.config.u_th
        end
    else
        n_loc = n_default
        u_loc = sp.config.u_bulk
        vth_loc = sp.config.u_th
    end
    if wave_bc !== nothing
        dv = eval_wave_velocity_kick(wave_bc, d, side, sp_idx, pos, time)
        u_loc = (u_loc[1] + dv[1], u_loc[2] + dv[2], u_loc[3] + dv[3])
    end
    return (n_loc, u_loc, vth_loc)
end

"""
    inject_inflow_pairs!(sp_ion, sp_elec, grid, pbc, inflow_cfg, dt; time=0.0, disc_bc=nothing, wave_bc=nothing, rng=..., replenish_thermal_electrons=true) -> Int

Inject charge-neutral co-located ion+electron pairs at `PBC_INFLOW` domain faces.
Pair counts and injection positions are driven by `sp_ion` inward flux, with each paired
electron placed at the exact same coordinates `(px, py, pz)` and exact neutralizing charge
`qp_elec = -qp_ion`, eliminating Debye-scale charge separation at inflow boundaries.
When `replenish_thermal_electrons = true` (default), any excess inward thermal electron
flux ``\\Gamma_{e,\\mathrm{eq}}^{\\mathrm{in}} - (Z_i/|Z_e|)\\,\\Gamma_i^{\\mathrm{in}}``
on subsonic or transverse faces is also injected independently so high-thermal-speed
electrons escaping across magnetic-field-normal faces are replenished net-current-free.
Set `replenish_thermal_electrons = false` for strict 1:1 co-located pair injection only.
"""
function inject_inflow_pairs!(
        sp_ion, sp_elec, grid::PICGrid, pbc::ParticleBCConfig,
        inflow_cfg::Union{Nothing, InflowBCConfig}, dt::Float64;
        time::Float64 = 0.0,
        disc_bc::Union{Nothing, DiscontinuityBC} = nothing,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        replenish_thermal_electrons::Bool = true,
    )::Int
    grid.is_gpu && return _gpu_inject_inflow_pairs!(
        sp_ion, sp_elec, grid, pbc, inflow_cfg, dt, time, disc_bc, wave_bc, rng,
        replenish_thermal_electrons,
    )
    dt <= 0.0 && return 0
    _has_inflow_pbc(pbc, grid.is_fake_2d) || return 0
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    my_rank = Int(AMReX.mpi_rank())
    ppc_tot = max(1, sp_ion.config.ppc[1] * sp_ion.config.ppc[2] * (is_fake_2d ? 1 : sp_ion.config.ppc[3]))
    ppc_tot_e = max(1, sp_elec.config.ppc[1] * sp_elec.config.ppc[2] * (is_fake_2d ? 1 : sp_elec.config.ppc[3]))
    q_sign_i = sp_ion.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs_i = abs(sp_ion.config.charge == 0.0 ? 1.0 : sp_ion.config.charge)
    q_sign_e = sp_elec.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs_e = abs(sp_elec.config.charge == 0.0 ? 1.0 : sp_elec.config.charge)
    sc_i = sp_ion.sm_scratch
    sc_e = sp_elec.sm_scratch
    acc_dict = sp_ion.inject_flux_acc
    acc_dict_e = sp_elec.inject_flux_acc
    ni_default = sp_ion.mass > 0.0 ? (sp_ion.config.density / sp_ion.mass) : 0.0
    ne_default = sp_elec.mass > 0.0 ? (sp_elec.config.density / sp_elec.mass) : 0.0
    n_added_i_ref = Ref(0)
    n_added_e_ref = Ref(0)

    for lev in 0:(nlev - 1)
        rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
        dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
        plo = prob_lo(grid, lev)
        phi = prob_hi(grid, lev)
        dx = cell_size(grid, lev)
        vol_cell = cell_volume(grid, lev)
        cs_mf = grid.cell_status[lev + 1]

        AMReX.each_fab(cs_mf) do mfi, vbx, cs_arr
            rx, ry, rz = AMReX.bounds(vbx)
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))

            empty!(sc_i.new_px); empty!(sc_i.new_py); empty!(sc_i.new_pz); empty!(sc_i.new_qp)
            empty!(sc_i.new_up); empty!(sc_i.new_vp); empty!(sc_i.new_wp)
            empty!(sc_e.new_px); empty!(sc_e.new_py); empty!(sc_e.new_pz); empty!(sc_e.new_qp)
            empty!(sc_e.new_up); empty!(sc_e.new_vp); empty!(sc_e.new_wp)

            for d in 1:max_d, side in 1:2
                btype = side == 1 ? pbc.lo[d] : pbc.hi[d]
                btype == PBC_INFLOW || continue

                has_disc_i = disc_bc !== nothing && sp_ion.species_id <= length(disc_bc.state1)
                if !has_disc_i && inflow_cfg !== nothing
                    states = side == 1 ? inflow_cfg.lo[d] : inflow_cfg.hi[d]
                    (states === nothing || sp_ion.species_id > length(states)) && continue
                end

                face_idx = side == 1 ? dlo[d] : dhi[d]
                r_d = d == 1 ? rx : (d == 2 ? ry : rz)
                (face_idx in r_d) || continue

                area_face = vol_cell / dx[d]
                sgn_in = side == 1 ? 1.0 : -1.0
                face_coord = side == 1 ? plo[d] : phi[d]
                max_dist = 0.5 * (phi[d] - plo[d])
                ir = d == 1 ? (face_idx:face_idx) : rx
                jr = d == 2 ? (face_idx:face_idx) : ry
                kr = d == 3 ? (face_idx:face_idx) : rz

                for k in kr, j in jr, i in ir
                    Bit.is_refined(cs_arr[i, j, k, 1]) && continue
                    xc = d == 1 ? face_coord : plo[1] + (i + 0.5) * dx[1]
                    yc = d == 2 ? face_coord : plo[2] + (j + 0.5) * dx[2]
                    zc = is_fake_2d ? 0.0 : (d == 3 ? face_coord : plo[3] + (k + 0.5) * dx[3])
                    pos = (xc, yc, zc)

                    ni_loc, ui_loc, vthi_loc = _resolve_inflow_state_at(
                        sp_ion, d, side, pos, time, inflow_cfg, disc_bc, wave_bc, ni_default,
                    )
                    ni_loc > 0.0 || continue
                    u_in_i = sgn_in * ui_loc[d]
                    flux_i = drifting_maxwellian_inward_flux(ni_loc, u_in_i, vthi_loc[d])
                    (!replenish_thermal_electrons && flux_i <= 0.0) && continue

                    _, ue_loc, vthe_loc = _resolve_inflow_state_at(
                        sp_elec, d, side, pos, time, inflow_cfg, disc_bc, wave_bc, ne_default,
                    )
                    u_in_e = sgn_in * ue_loc[d]
                    ckey = _inflow_cell_key(d, side, i, j, k, dlo, is_fake_2d, lev)

                    if flux_i > 0.0
                        w_macro_i = (ni_loc * vol_cell) / ppc_tot
                        if w_macro_i > 0.0
                            expected_np = (flux_i * area_face * dt) / w_macro_i
                            acc = get(acc_dict, ckey, NaN)
                            if isnan(acc)
                                acc = rand(rng)
                            end
                            acc += expected_np
                            np_inject = floor(Int, acc)
                            acc_dict[ckey] = acc - np_inject

                            if np_inject > 0
                                qp_i = q_sign_i * q_abs_i * w_macro_i
                                qp_e = -qp_i
                                for _ in 1:np_inject
                                    vn_i = sample_drifting_maxwellian_flux(u_in_i, vthi_loc[d], rng)
                                    dist = vn_i > 0.0 ? min(1.0e-3 * dx[d] + vn_i * rand(rng) * dt, max_dist) : 1.0e-3 * dx[d]
                                    px = d == 1 ? clamp(face_coord + sgn_in * dist, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                                    py = d == 2 ? clamp(face_coord + sgn_in * dist, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                                    pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))

                                    uxi = d == 1 ? (sgn_in * vn_i) : (ui_loc[1] + vthi_loc[1] * randn(rng))
                                    uyi = d == 2 ? (sgn_in * vn_i) : (ui_loc[2] + vthi_loc[2] * randn(rng))
                                    uzi = d == 3 ? (sgn_in * vn_i) : (ui_loc[3] + vthi_loc[3] * randn(rng))
                                    push!(sc_i.new_px, px); push!(sc_i.new_py, py); push!(sc_i.new_pz, pz)
                                    push!(sc_i.new_up, uxi); push!(sc_i.new_vp, uyi); push!(sc_i.new_wp, uzi)
                                    push!(sc_i.new_qp, qp_i)

                                    vn_e = sample_drifting_maxwellian_flux(u_in_e, vthe_loc[d], rng)
                                    uxe = d == 1 ? (sgn_in * vn_e) : (ue_loc[1] + vthe_loc[1] * randn(rng))
                                    uye = d == 2 ? (sgn_in * vn_e) : (ue_loc[2] + vthe_loc[2] * randn(rng))
                                    uze = d == 3 ? (sgn_in * vn_e) : (ue_loc[3] + vthe_loc[3] * randn(rng))
                                    push!(sc_e.new_px, px); push!(sc_e.new_py, py); push!(sc_e.new_pz, pz)
                                    push!(sc_e.new_up, uxe); push!(sc_e.new_vp, uye); push!(sc_e.new_wp, uze)
                                    push!(sc_e.new_qp, qp_e)
                                end
                            end
                        end
                    end

                    if replenish_thermal_electrons
                        charge_ratio = q_abs_i / q_abs_e
                        ne_match = charge_ratio * ni_loc
                        flux_e_eq = drifting_maxwellian_inward_flux(ne_match, u_in_e, vthe_loc[d])
                        excess_flux_e = max(0.0, flux_e_eq - charge_ratio * max(flux_i, 0.0))
                        if excess_flux_e > 0.0
                            w_macro_e = (ne_match * vol_cell) / ppc_tot_e
                            if w_macro_e > 0.0
                                expected_ex = (excess_flux_e * area_face * dt) / w_macro_e
                                acc_e = get(acc_dict_e, ckey, NaN)
                                if isnan(acc_e)
                                    acc_e = rand(rng)
                                end
                                acc_e += expected_ex
                                np_ex = floor(Int, acc_e)
                                acc_dict_e[ckey] = acc_e - np_ex

                                if np_ex > 0
                                    qp_ex = q_sign_e * q_abs_e * w_macro_e
                                    for _ in 1:np_ex
                                        vn_e = sample_drifting_maxwellian_flux(u_in_e, vthe_loc[d], rng)
                                        dist_e = vn_e > 0.0 ? min(1.0e-3 * dx[d] + vn_e * rand(rng) * dt, max_dist) : 1.0e-3 * dx[d]
                                        px = d == 1 ? clamp(face_coord + sgn_in * dist_e, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                                        py = d == 2 ? clamp(face_coord + sgn_in * dist_e, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                                        pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist_e, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))
                                        uxe = d == 1 ? (sgn_in * vn_e) : (ue_loc[1] + vthe_loc[1] * randn(rng))
                                        uye = d == 2 ? (sgn_in * vn_e) : (ue_loc[2] + vthe_loc[2] * randn(rng))
                                        uze = d == 3 ? (sgn_in * vn_e) : (ue_loc[3] + vthe_loc[3] * randn(rng))
                                        push!(sc_e.new_px, px); push!(sc_e.new_py, py); push!(sc_e.new_pz, pz)
                                        push!(sc_e.new_up, uxe); push!(sc_e.new_vp, uye); push!(sc_e.new_wp, uze)
                                        push!(sc_e.new_qp, qp_ex)
                                    end
                                end
                            end
                        end
                    end
                end
            end

            n_add_i = _append_scratch_to_tile!(sp_ion, lev, gidx, tidx, my_rank, sc_i)
            n_add_e = _append_scratch_to_tile!(sp_elec, lev, gidx, tidx, my_rank, sc_e)
            n_added_i_ref[] += n_add_i
            n_added_e_ref[] += n_add_e
        end
    end

    n_added_i = n_added_i_ref[]
    n_added_e = n_added_e_ref[]
    is_mpi = AMReX.parallel_nprocs() > 1
    any_i = is_mpi ? (AMReX.parallel_reduce_sum_long(Int64(n_added_i)) > 0) : (n_added_i > 0)
    any_e = is_mpi ? (AMReX.parallel_reduce_sum_long(Int64(n_added_e)) > 0) : (n_added_e > 0)
    any_i && AMReX.redistribute!(sp_ion.pc)
    any_e && AMReX.redistribute!(sp_elec.pc)
    return n_added_i + n_added_e
end

@noinline function _inject_sim_inflow_particles!(sim, dt::Float64, t_mid::Float64)::Int
    total = 0
    elec_idx = findfirst(sp -> !sp.config.is_neutral && sp.config.charge < 0.0, sim.species)
    if sim.part_bc.pair_couple_bc && elec_idx !== nothing
        paired_elec = false
        sp_e = sim.species[elec_idx]
        for (s, sp) in enumerate(sim.species)
            (sp.config.is_neutral || s == elec_idx) && continue
            if sp.config.charge > 0.0
                total += inject_inflow_pairs!(
                    sp, sp_e, sim.grid, sim.part_bc, sim.inflow_cfg, dt;
                    time = t_mid, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, rng = sim.bc_rng,
                )
                paired_elec = true
            else
                total += inject_inflow_particles!(
                    sp, sim.grid, sim.part_bc, sim.inflow_cfg, dt;
                    time = t_mid, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, rng = sim.bc_rng,
                )
            end
        end
        if !paired_elec
            total += inject_inflow_particles!(
                sp_e, sim.grid, sim.part_bc, sim.inflow_cfg, dt;
                time = t_mid, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, rng = sim.bc_rng,
            )
        end
        return total
    end
    for sp in sim.species
        sp.config.is_neutral && continue
        total += inject_inflow_particles!(
            sp, sim.grid, sim.part_bc, sim.inflow_cfg, dt;
            time = t_mid, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, rng = sim.bc_rng,
        )
    end
    return total
end

@noinline function _inject_sim_open_particles!(
        sim, dt::Float64;
        ensure_moments::Bool = false,
        vacuum_density::Float64 = 1.0e-12,
        clamp_inward_drift::Bool = false,
    )::Int
    total = 0
    Bl = ensure_moments ? lorentz_node_B(sim) : nothing
    if ensure_moments && Bl !== nothing
        for (s, sp) in enumerate(sim.species)
            sp.config.is_neutral && continue
            sum_moments!(
                sp, sim.grid, sim.node_plasma[s], Bl;
                pbc = sim.part_bc, convert_to_fluid = true,
            )
        end
    end
    elec_idx = findfirst(sp -> !sp.config.is_neutral && sp.config.charge < 0.0, sim.species)
    if sim.part_bc.pair_couple_bc && elec_idx !== nothing
        paired_elec = false
        sp_e = sim.species[elec_idx]
        for (s, sp) in enumerate(sim.species)
            (sp.config.is_neutral || s == elec_idx) && continue
            if sp.config.charge > 0.0
                total += inject_open_pairs!(
                    sp, sp_e, sim.grid, sim.part_bc, sim.node_plasma[s][1], sim.node_plasma[elec_idx][1], dt;
                    rng = sim.bc_rng,
                    vacuum_density = vacuum_density,
                    clamp_inward_drift = clamp_inward_drift,
                )
                paired_elec = true
            else
                total += inject_open_particles!(
                    sp, sim.grid, sim.part_bc, sim.node_plasma[s][1], dt;
                    rng = sim.bc_rng,
                    vacuum_density = vacuum_density,
                    clamp_inward_drift = clamp_inward_drift,
                )
            end
        end
        if !paired_elec
            total += inject_open_particles!(
                sp_e, sim.grid, sim.part_bc, sim.node_plasma[elec_idx][1], dt;
                rng = sim.bc_rng,
                vacuum_density = vacuum_density,
                clamp_inward_drift = clamp_inward_drift,
            )
        end
        return total
    end
    for (s, sp) in enumerate(sim.species)
        sp.config.is_neutral && continue
        total += inject_open_particles!(
            sp, sim.grid, sim.part_bc, sim.node_plasma[s][1], dt;
            rng = sim.bc_rng,
            vacuum_density = vacuum_density,
            clamp_inward_drift = clamp_inward_drift,
        )
    end
    return total
end

# ---------------------------------------------------------------------------
# Silver–Müller Outgoing Radiation BC & Convolutional PML (CPML)
# ---------------------------------------------------------------------------

"""
    apply_silver_muller_bc!(grid::PICGrid, lev::Int,
                            center_B::AMReX.JlMultiFab, node_E::AMReX.JlMultiFab,
                            node_E_old::AMReX.JlMultiFab, bc::FieldBCConfig, dt::Float64; c=1.0)
    apply_silver_muller_bc!(grid::PICGrid, lev::Int,
                            center_B::AMReX.JlMultiFab, node_E::AMReX.JlMultiFab,
                            node_curl_B::AMReX.JlMultiFab, node_J::AMReX.JlMultiFab,
                            bc::FieldBCConfig, dt::Float64; c=1.0)

Apply the first-order Silver–Müller outgoing electromagnetic radiation boundary condition
`(E_t^{n+1/2} + n̂ × B^{n+1/2}) = 0` on `lev == 0` non-periodic domain faces configured with
`BC_SILVER_MULLER`. The 6-argument overload reads `node_E_old` directly; the 7-argument
overload reconstructs `E_old = E - dt * (curl(B) - 4π J)` on boundary nodes with zero
extra MultiFab allocations.
"""
function _apply_silver_muller_face_node!(
        e_arr, b_arr, i::Int, j::Int, k::Int, d::Int, s::T,
        icell::Int, drx::UnitRange{Int}, dry::UnitRange{Int}, drz::UnitRange{Int},
        e_old_1::T, e_old_2::T, e_old_3::T,
        c_old::T, c_b::T, is_fake_2d::Bool
    ) where {T <: AbstractFloat}
    if is_fake_2d
        j0 = clamp(j - 1, first(dry), last(dry))
        j1 = clamp(j, first(dry), last(dry))
        i0 = clamp(i - 1, first(drx), last(drx))
        i1 = clamp(i, first(drx), last(drx))
        half = T(0.5)
        if d == 1
            bx = half * (b_arr[icell, j0, 0, 1] + b_arr[icell, j1, 0, 1])
            by = half * (b_arr[icell, j0, 0, 2] + b_arr[icell, j1, 0, 2])
            bz = half * (b_arr[icell, j0, 0, 3] + b_arr[icell, j1, 0, 3])
        else
            bx = half * (b_arr[i0, icell, 0, 1] + b_arr[i1, icell, 0, 1])
            by = half * (b_arr[i0, icell, 0, 2] + b_arr[i1, icell, 0, 2])
            bz = half * (b_arr[i0, icell, 0, 3] + b_arr[i1, icell, 0, 3])
        end
    else
        i0 = clamp(i - 1, first(drx), last(drx)); i1 = clamp(i, first(drx), last(drx))
        j0 = clamp(j - 1, first(dry), last(dry)); j1 = clamp(j, first(dry), last(dry))
        k0 = clamp(k - 1, first(drz), last(drz)); k1 = clamp(k, first(drz), last(drz))
        qtr = T(0.25)
        if d == 1
            bx = qtr * (b_arr[icell, j0, k0, 1] + b_arr[icell, j1, k0, 1] + b_arr[icell, j0, k1, 1] + b_arr[icell, j1, k1, 1])
            by = qtr * (b_arr[icell, j0, k0, 2] + b_arr[icell, j1, k0, 2] + b_arr[icell, j0, k1, 2] + b_arr[icell, j1, k1, 2])
            bz = qtr * (b_arr[icell, j0, k0, 3] + b_arr[icell, j1, k0, 3] + b_arr[icell, j0, k1, 3] + b_arr[icell, j1, k1, 3])
        elseif d == 2
            bx = qtr * (b_arr[i0, icell, k0, 1] + b_arr[i1, icell, k0, 1] + b_arr[i0, icell, k1, 1] + b_arr[i1, icell, k1, 1])
            by = qtr * (b_arr[i0, icell, k0, 2] + b_arr[i1, icell, k0, 2] + b_arr[i0, icell, k1, 2] + b_arr[i1, icell, k1, 2])
            bz = qtr * (b_arr[i0, icell, k0, 3] + b_arr[i1, icell, k0, 3] + b_arr[i0, icell, k1, 3] + b_arr[i1, icell, k1, 3])
        else
            bx = qtr * (b_arr[i0, j0, icell, 1] + b_arr[i1, j0, icell, 1] + b_arr[i0, j1, icell, 1] + b_arr[i1, j1, icell, 1])
            by = qtr * (b_arr[i0, j0, icell, 2] + b_arr[i1, j0, icell, 2] + b_arr[i0, j1, icell, 2] + b_arr[i1, j1, icell, 2])
            bz = qtr * (b_arr[i0, j0, icell, 3] + b_arr[i1, j0, icell, 3] + b_arr[i0, j1, icell, 3] + b_arr[i1, j1, icell, 3])
        end
    end

    # Target E_t = -(n̂ × B) with n̂ = s * e_d
    if d == 1
        e_arr[i, j, k, 2] = c_old * e_old_2 + c_b * (s * bz)
        e_arr[i, j, k, 3] = c_old * e_old_3 + c_b * (-s * by)
    elseif d == 2
        e_arr[i, j, k, 1] = c_old * e_old_1 + c_b * (-s * bz)
        e_arr[i, j, k, 3] = c_old * e_old_3 + c_b * (s * bx)
    else
        e_arr[i, j, k, 1] = c_old * e_old_1 + c_b * (s * by)
        e_arr[i, j, k, 2] = c_old * e_old_2 + c_b * (-s * bx)
    end
    return nothing
end

function apply_silver_muller_bc!(
        grid::PICGrid, lev::Int,
        center_B::AMReX.JlMultiFab, node_E::AMReX.JlMultiFab,
        node_E_old::AMReX.JlMultiFab, bc::FieldBCConfig, dt::Float64;
        c::Float64 = 1.0,
    )
    grid.is_gpu && return _gpu_apply_silver_muller_bc_old!(grid, lev, center_B, node_E, node_E_old, bc, dt, c)
    lev == 0 || return nothing
    has_sm = any(==(BC_SILVER_MULLER), bc.lo) || any(==(BC_SILVER_MULLER), bc.hi)
    has_sm || return nothing

    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    drx, dry, drz = grid.domain_bounds[1]
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
    inv_dx = inv_cell_size(grid, 0)

    AMReX.each_fab(node_E) do mfi, vbx, e_arr
        b_arr = AMReX.array4(center_B, mfi)
        eo_arr = AMReX.array4(node_E_old, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        for d in 1:max_d
            grid.config.is_periodic[d] && continue
            alpha = c * dt * inv_dx[d]
            c_old = (1.0 - alpha) / (1.0 + alpha)
            c_b = 2.0 * alpha / (1.0 + alpha)

            if bc.lo[d] == BC_SILVER_MULLER
                idx_f = dlo[d]
                ir = d == 1 ? (idx_f:idx_f) : rx
                jr = d == 2 ? (idx_f:idx_f) : ry
                kr = d == 3 ? (idx_f:idx_f) : rz
                if (idx_f in (d == 1 ? rx : (d == 2 ? ry : rz)))
                    @inbounds for k in kr, j in jr, i in ir
                        _apply_silver_muller_face_node!(
                            e_arr, b_arr, i, j, k, d, -1.0, idx_f, drx, dry, drz,
                            eo_arr[i, j, k, 1], eo_arr[i, j, k, 2], eo_arr[i, j, k, 3],
                            c_old, c_b, is_fake_2d
                        )
                    end
                end
            end
            if bc.hi[d] == BC_SILVER_MULLER
                idx_f = dhi[d]
                icell = last((d == 1 ? drx : (d == 2 ? dry : drz)))
                ir = d == 1 ? (idx_f:idx_f) : rx
                jr = d == 2 ? (idx_f:idx_f) : ry
                kr = d == 3 ? (idx_f:idx_f) : rz
                if (idx_f in (d == 1 ? rx : (d == 2 ? ry : rz)))
                    @inbounds for k in kr, j in jr, i in ir
                        _apply_silver_muller_face_node!(
                            e_arr, b_arr, i, j, k, d, 1.0, icell, drx, dry, drz,
                            eo_arr[i, j, k, 1], eo_arr[i, j, k, 2], eo_arr[i, j, k, 3],
                            c_old, c_b, is_fake_2d
                        )
                    end
                end
            end
        end
    end
    apply_node_E_bc!(grid, lev, node_E, bc; clamp_lev_boundary = true)
    return nothing
end

function apply_silver_muller_bc!(
        grid::PICGrid, lev::Int,
        center_B::AMReX.JlMultiFab, node_E::AMReX.JlMultiFab,
        node_curl_B::AMReX.JlMultiFab, node_J::AMReX.JlMultiFab,
        bc::FieldBCConfig, dt::Float64;
        c::Float64 = 1.0,
    )
    grid.is_gpu && return _gpu_apply_silver_muller_bc_rhs!(grid, lev, center_B, node_E, node_curl_B, node_J, bc, dt, c)
    lev == 0 || return nothing
    has_sm = any(==(BC_SILVER_MULLER), bc.lo) || any(==(BC_SILVER_MULLER), bc.hi)
    has_sm || return nothing

    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    drx, dry, drz = grid.domain_bounds[1]
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
    inv_dx = inv_cell_size(grid, 0)
    four_pi_dt = 4.0 * π * dt

    AMReX.each_fab(node_E) do mfi, vbx, e_arr
        b_arr = AMReX.array4(center_B, mfi)
        cb_arr = AMReX.array4(node_curl_B, mfi)
        j_arr = AMReX.array4(node_J, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        for d in 1:max_d
            grid.config.is_periodic[d] && continue
            alpha = c * dt * inv_dx[d]
            c_old = (1.0 - alpha) / (1.0 + alpha)
            c_b = 2.0 * alpha / (1.0 + alpha)

            if bc.lo[d] == BC_SILVER_MULLER
                idx_f = dlo[d]
                ir = d == 1 ? (idx_f:idx_f) : rx
                jr = d == 2 ? (idx_f:idx_f) : ry
                kr = d == 3 ? (idx_f:idx_f) : rz
                if (idx_f in (d == 1 ? rx : (d == 2 ? ry : rz)))
                    @inbounds for k in kr, j in jr, i in ir
                        eo1 = e_arr[i, j, k, 1] - dt * cb_arr[i, j, k, 1] + four_pi_dt * j_arr[i, j, k, 1]
                        eo2 = e_arr[i, j, k, 2] - dt * cb_arr[i, j, k, 2] + four_pi_dt * j_arr[i, j, k, 2]
                        eo3 = e_arr[i, j, k, 3] - dt * cb_arr[i, j, k, 3] + four_pi_dt * j_arr[i, j, k, 3]
                        _apply_silver_muller_face_node!(
                            e_arr, b_arr, i, j, k, d, -1.0, idx_f, drx, dry, drz,
                            eo1, eo2, eo3, c_old, c_b, is_fake_2d
                        )
                    end
                end
            end
            if bc.hi[d] == BC_SILVER_MULLER
                idx_f = dhi[d]
                icell = last((d == 1 ? drx : (d == 2 ? dry : drz)))
                ir = d == 1 ? (idx_f:idx_f) : rx
                jr = d == 2 ? (idx_f:idx_f) : ry
                kr = d == 3 ? (idx_f:idx_f) : rz
                if (idx_f in (d == 1 ? rx : (d == 2 ? ry : rz)))
                    @inbounds for k in kr, j in jr, i in ir
                        eo1 = e_arr[i, j, k, 1] - dt * cb_arr[i, j, k, 1] + four_pi_dt * j_arr[i, j, k, 1]
                        eo2 = e_arr[i, j, k, 2] - dt * cb_arr[i, j, k, 2] + four_pi_dt * j_arr[i, j, k, 2]
                        eo3 = e_arr[i, j, k, 3] - dt * cb_arr[i, j, k, 3] + four_pi_dt * j_arr[i, j, k, 3]
                        _apply_silver_muller_face_node!(
                            e_arr, b_arr, i, j, k, d, 1.0, icell, drx, dry, drz,
                            eo1, eo2, eo3, c_old, c_b, is_fake_2d
                        )
                    end
                end
            end
        end
    end
    apply_node_E_bc!(grid, lev, node_E, bc; clamp_lev_boundary = true)
    return nothing
end

"""
    CPMLState(grid::PICGrid, cfg::CPMLConfig)

Per-level Convolutional Perfectly Matched Layer (CPML) auxiliary memory `MultiFab` state
holding 6 cell-centered `psi_E` components and 6 node-centered `psi_B` components across
all AMR levels.
"""
mutable struct CPMLState
    const cfg::CPMLConfig
    psi_E::Vector{AMReX.JlMultiFabAllocated}
    psi_B::Vector{AMReX.JlMultiFabAllocated}
end

function CPMLState(grid::PICGrid, cfg::CPMLConfig)
    nlev = n_levels(grid)
    psi_E = [allocate_cell_mf(grid, l, 6, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    psi_B = [allocate_node_mf(grid, l, 6, 0; init_val = 0.0) for l in 0:(nlev - 1)]
    return CPMLState(cfg, psi_E, psi_B)
end

@inline function _cpml_axis_coeffs(
        pos_d::T, plo_d::T, phi_d::T, dx_d::T,
        n_lo::Int, n_hi::Int, cfg::CPMLConfig, dt::T
    ) where {T <: AbstractFloat}
    s = zero(T)
    if n_lo > 0
        l_lo = n_lo * dx_d
        dist = pos_d - plo_d
        if dist < l_lo
            s = clamp(one(T) - dist / l_lo, zero(T), one(T))
        end
    end
    if n_hi > 0
        l_hi = n_hi * dx_d
        dist = phi_d - pos_d
        if dist < l_hi
            s_hi = clamp(one(T) - dist / l_hi, zero(T), one(T))
            s_hi > s && (s = s_hi)
        end
    end
    s <= zero(T) && return (one(T), one(T), zero(T))

    sig_max = cfg.sigma_max > 0.0 ? T(cfg.sigma_max) : (T(0.8) * (T(cfg.poly_order) + one(T)) / dx_d)
    p_ord = cfg.poly_order isa Integer ? cfg.poly_order : T(cfg.poly_order)
    a_ord = cfg.alpha_order isa Integer ? cfg.alpha_order : T(cfg.alpha_order)
    sp = s^p_ord
    sigma = sig_max * sp
    kappa = one(T) + (T(cfg.kappa_max) - one(T)) * sp
    alpha = T(cfg.alpha_max) * (one(T) - s)^a_ord
    b = exp(-(sigma / kappa + alpha) * dt)
    denom = sigma * kappa + kappa * kappa * alpha
    c = denom > T(1.0e-30) ? (sigma / denom) * (b - one(T)) : zero(T)
    return (one(T) / kappa, b, c)
end

"""
    apply_cpml_curl_E!(cpml::CPMLState, grid::PICGrid, lev::Int,
                       node_E::AMReX.JlMultiFab, center_curl_E::AMReX.JlMultiFab, dt::Float64)

Advance the 6 cell-centered CPML auxiliary variables `cpml.psi_E` over `dt` and apply the
stretched-coordinate correction to `center_curl_E` computed from `node_E`.
"""
function apply_cpml_curl_E!(
        cpml::CPMLState, grid::PICGrid, lev::Int,
        node_E::AMReX.JlMultiFab, center_curl_E::AMReX.JlMultiFab, dt::Float64
    )
    grid.is_gpu && return _gpu_apply_cpml_curl_E!(cpml, grid, lev, node_E, center_curl_E, dt)
    cfg = cpml.cfg
    any(>(0), cfg.n_cells_lo) || any(>(0), cfg.n_cells_hi) || return nothing

    is_fake_2d = grid.is_fake_2d
    plo = prob_lo(grid, 0)
    phi = prob_hi(grid, 0)
    dx_lev = cell_size(grid, lev)
    idx, idy, idz = inv_cell_size(grid, lev)
    lev_plo = prob_lo(grid, lev)
    psi_mf = cpml.psi_E[lev + 1]

    AMReX.each_fab(center_curl_E) do mfi, vbx, c_arr
        n_arr = AMReX.array4(node_E, mfi)
        p_arr = AMReX.array4(psi_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            cx = 0.5 * idx
            cy = 0.5 * idy
            @inbounds for k in rz, j in ry, i in rx
                yc = lev_plo[2] + (j + 0.5) * dx_lev[2]
                xc = lev_plo[1] + (i + 0.5) * dx_lev[1]
                ikx, bx, cx_m = _cpml_axis_coeffs(xc, plo[1], phi[1], dx_lev[1], cfg.n_cells_lo[1], cfg.n_cells_hi[1], cfg, dt)
                iky, by, cy_m = _cpml_axis_coeffs(yc, plo[2], phi[2], dx_lev[2], cfg.n_cells_lo[2], cfg.n_cells_hi[2], cfg, dt)

                if bx != 1.0 || ikx != 1.0
                    dEy_dx = cx * (n_arr[i + 1, j, 0, 2] + n_arr[i + 1, j + 1, 0, 2] - n_arr[i, j, 0, 2] - n_arr[i, j + 1, 0, 2])
                    dEz_dx = cx * (n_arr[i + 1, j, 0, 3] + n_arr[i + 1, j + 1, 0, 3] - n_arr[i, j, 0, 3] - n_arr[i, j + 1, 0, 3])
                    p3 = bx * p_arr[i, j, k, 3] + cx_m * dEy_dx
                    p5 = bx * p_arr[i, j, k, 5] + cx_m * dEz_dx
                    p_arr[i, j, k, 3] = p3
                    p_arr[i, j, k, 5] = p5
                    c_arr[i, j, k, 2] -= (ikx - 1.0) * dEz_dx + p5
                    c_arr[i, j, k, 3] += (ikx - 1.0) * dEy_dx + p3
                end
                if by != 1.0 || iky != 1.0
                    dEx_dy = cy * (n_arr[i, j + 1, 0, 1] + n_arr[i + 1, j + 1, 0, 1] - n_arr[i, j, 0, 1] - n_arr[i + 1, j, 0, 1])
                    dEz_dy = cy * (n_arr[i, j + 1, 0, 3] + n_arr[i + 1, j + 1, 0, 3] - n_arr[i, j, 0, 3] - n_arr[i + 1, j, 0, 3])
                    p1 = by * p_arr[i, j, k, 1] + cy_m * dEx_dy
                    p6 = by * p_arr[i, j, k, 6] + cy_m * dEz_dy
                    p_arr[i, j, k, 1] = p1
                    p_arr[i, j, k, 6] = p6
                    c_arr[i, j, k, 1] += (iky - 1.0) * dEz_dy + p6
                    c_arr[i, j, k, 3] -= (iky - 1.0) * dEx_dy + p1
                end
            end
        else
            cx = 0.25 * idx; cy = 0.25 * idy; cz = 0.25 * idz
            @inbounds for k in rz, j in ry, i in rx
                xc = lev_plo[1] + (i + 0.5) * dx_lev[1]
                yc = lev_plo[2] + (j + 0.5) * dx_lev[2]
                zc = lev_plo[3] + (k + 0.5) * dx_lev[3]
                ikx, bx, cx_m = _cpml_axis_coeffs(xc, plo[1], phi[1], dx_lev[1], cfg.n_cells_lo[1], cfg.n_cells_hi[1], cfg, dt)
                iky, by, cy_m = _cpml_axis_coeffs(yc, plo[2], phi[2], dx_lev[2], cfg.n_cells_lo[2], cfg.n_cells_hi[2], cfg, dt)
                ikz, bz, cz_m = _cpml_axis_coeffs(zc, plo[3], phi[3], dx_lev[3], cfg.n_cells_lo[3], cfg.n_cells_hi[3], cfg, dt)

                if bx != 1.0 || ikx != 1.0
                    dEy_dx = cx * (
                        (n_arr[i + 1, j, k, 2] + n_arr[i + 1, j + 1, k, 2] + n_arr[i + 1, j, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                            (n_arr[i, j, k, 2] + n_arr[i, j + 1, k, 2] + n_arr[i, j, k + 1, 2] + n_arr[i, j + 1, k + 1, 2])
                    )
                    dEz_dx = cx * (
                        (n_arr[i + 1, j, k, 3] + n_arr[i + 1, j + 1, k, 3] + n_arr[i + 1, j, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                            (n_arr[i, j, k, 3] + n_arr[i, j + 1, k, 3] + n_arr[i, j, k + 1, 3] + n_arr[i, j + 1, k + 1, 3])
                    )
                    p3 = bx * p_arr[i, j, k, 3] + cx_m * dEy_dx
                    p5 = bx * p_arr[i, j, k, 5] + cx_m * dEz_dx
                    p_arr[i, j, k, 3] = p3; p_arr[i, j, k, 5] = p5
                    c_arr[i, j, k, 2] -= (ikx - 1.0) * dEz_dx + p5
                    c_arr[i, j, k, 3] += (ikx - 1.0) * dEy_dx + p3
                end
                if by != 1.0 || iky != 1.0
                    dEx_dy = cy * (
                        (n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                            (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1])
                    )
                    dEz_dy = cy * (
                        (n_arr[i, j + 1, k, 3] + n_arr[i + 1, j + 1, k, 3] + n_arr[i, j + 1, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                            (n_arr[i, j, k, 3] + n_arr[i + 1, j, k, 3] + n_arr[i, j, k + 1, 3] + n_arr[i + 1, j, k + 1, 3])
                    )
                    p1 = by * p_arr[i, j, k, 1] + cy_m * dEx_dy
                    p6 = by * p_arr[i, j, k, 6] + cy_m * dEz_dy
                    p_arr[i, j, k, 1] = p1; p_arr[i, j, k, 6] = p6
                    c_arr[i, j, k, 1] += (iky - 1.0) * dEz_dy + p6
                    c_arr[i, j, k, 3] -= (iky - 1.0) * dEx_dy + p1
                end
                if bz != 1.0 || ikz != 1.0
                    dEx_dz = cz * (
                        (n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                            (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1])
                    )
                    dEy_dz = cz * (
                        (n_arr[i, j, k + 1, 2] + n_arr[i + 1, j, k + 1, 2] + n_arr[i, j + 1, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                            (n_arr[i, j, k, 2] + n_arr[i + 1, j, k, 2] + n_arr[i, j + 1, k, 2] + n_arr[i + 1, j + 1, k, 2])
                    )
                    p2 = bz * p_arr[i, j, k, 2] + cz_m * dEx_dz
                    p4 = bz * p_arr[i, j, k, 4] + cz_m * dEy_dz
                    p_arr[i, j, k, 2] = p2; p_arr[i, j, k, 4] = p4
                    c_arr[i, j, k, 1] -= (ikz - 1.0) * dEy_dz + p4
                    c_arr[i, j, k, 2] += (ikz - 1.0) * dEx_dz + p2
                end
            end
        end
    end
    return nothing
end

"""
    apply_cpml_curl_B!(cpml::CPMLState, grid::PICGrid, lev::Int,
                       center_B::AMReX.JlMultiFab, node_curl_B::AMReX.JlMultiFab, dt::Float64)

Advance the 6 node-centered CPML auxiliary variables `cpml.psi_B` over `dt` and apply the
stretched-coordinate correction to `node_curl_B` computed from `center_B`.
"""
function apply_cpml_curl_B!(
        cpml::CPMLState, grid::PICGrid, lev::Int,
        center_B::AMReX.JlMultiFab, node_curl_B::AMReX.JlMultiFab, dt::Float64
    )
    grid.is_gpu && return _gpu_apply_cpml_curl_B!(cpml, grid, lev, center_B, node_curl_B, dt)
    cfg = cpml.cfg
    any(>(0), cfg.n_cells_lo) || any(>(0), cfg.n_cells_hi) || return nothing

    is_fake_2d = grid.is_fake_2d
    plo = prob_lo(grid, 0)
    phi = prob_hi(grid, 0)
    dx_lev = cell_size(grid, lev)
    idx, idy, idz = inv_cell_size(grid, lev)
    lev_plo = prob_lo(grid, lev)
    psi_mf = cpml.psi_B[lev + 1]

    AMReX.each_fab(node_curl_B) do mfi, vbx, n_arr
        b_arr = AMReX.array4(center_B, mfi)
        p_arr = AMReX.array4(psi_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            cx = 0.5 * idx
            cy = 0.5 * idy
            @inbounds for k in rz, j in ry, i in rx
                xn = lev_plo[1] + i * dx_lev[1]
                yn = lev_plo[2] + j * dx_lev[2]
                ikx, bx, cx_m = _cpml_axis_coeffs(xn, plo[1], phi[1], dx_lev[1], cfg.n_cells_lo[1], cfg.n_cells_hi[1], cfg, dt)
                iky, by, cy_m = _cpml_axis_coeffs(yn, plo[2], phi[2], dx_lev[2], cfg.n_cells_lo[2], cfg.n_cells_hi[2], cfg, dt)

                if bx != 1.0 || ikx != 1.0
                    dBy_dx = cx * (b_arr[i, j, 0, 2] + b_arr[i, j - 1, 0, 2] - b_arr[i - 1, j, 0, 2] - b_arr[i - 1, j - 1, 0, 2])
                    dBz_dx = cx * (b_arr[i, j, 0, 3] + b_arr[i, j - 1, 0, 3] - b_arr[i - 1, j, 0, 3] - b_arr[i - 1, j - 1, 0, 3])
                    p3 = bx * p_arr[i, j, k, 3] + cx_m * dBy_dx
                    p5 = bx * p_arr[i, j, k, 5] + cx_m * dBz_dx
                    p_arr[i, j, k, 3] = p3; p_arr[i, j, k, 5] = p5
                    n_arr[i, j, k, 2] -= (ikx - 1.0) * dBz_dx + p5
                    n_arr[i, j, k, 3] += (ikx - 1.0) * dBy_dx + p3
                end
                if by != 1.0 || iky != 1.0
                    dBx_dy = cy * (b_arr[i, j, 0, 1] + b_arr[i - 1, j, 0, 1] - b_arr[i, j - 1, 0, 1] - b_arr[i - 1, j - 1, 0, 1])
                    dBz_dy = cy * (b_arr[i, j, 0, 3] + b_arr[i - 1, j, 0, 3] - b_arr[i, j - 1, 0, 3] - b_arr[i - 1, j - 1, 0, 3])
                    p1 = by * p_arr[i, j, k, 1] + cy_m * dBx_dy
                    p6 = by * p_arr[i, j, k, 6] + cy_m * dBz_dy
                    p_arr[i, j, k, 1] = p1; p_arr[i, j, k, 6] = p6
                    n_arr[i, j, k, 1] += (iky - 1.0) * dBz_dy + p6
                    n_arr[i, j, k, 3] -= (iky - 1.0) * dBx_dy + p1
                end
            end
        else
            cx = 0.25 * idx; cy = 0.25 * idy; cz = 0.25 * idz
            @inbounds for k in rz, j in ry, i in rx
                xn = lev_plo[1] + i * dx_lev[1]
                yn = lev_plo[2] + j * dx_lev[2]
                zn = lev_plo[3] + k * dx_lev[3]
                ikx, bx, cx_m = _cpml_axis_coeffs(xn, plo[1], phi[1], dx_lev[1], cfg.n_cells_lo[1], cfg.n_cells_hi[1], cfg, dt)
                iky, by, cy_m = _cpml_axis_coeffs(yn, plo[2], phi[2], dx_lev[2], cfg.n_cells_lo[2], cfg.n_cells_hi[2], cfg, dt)
                ikz, bz, cz_m = _cpml_axis_coeffs(zn, plo[3], phi[3], dx_lev[3], cfg.n_cells_lo[3], cfg.n_cells_hi[3], cfg, dt)

                if bx != 1.0 || ikx != 1.0
                    dBy_dx = cx * (
                        (b_arr[i, j, k, 2] + b_arr[i, j - 1, k, 2] + b_arr[i, j, k - 1, 2] + b_arr[i, j - 1, k - 1, 2]) -
                            (b_arr[i - 1, j, k, 2] + b_arr[i - 1, j - 1, k, 2] + b_arr[i - 1, j, k - 1, 2] + b_arr[i - 1, j - 1, k - 1, 2])
                    )
                    dBz_dx = cx * (
                        (b_arr[i, j, k, 3] + b_arr[i, j - 1, k, 3] + b_arr[i, j, k - 1, 3] + b_arr[i, j - 1, k - 1, 3]) -
                            (b_arr[i - 1, j, k, 3] + b_arr[i - 1, j - 1, k, 3] + b_arr[i - 1, j, k - 1, 3] + b_arr[i - 1, j - 1, k - 1, 3])
                    )
                    p3 = bx * p_arr[i, j, k, 3] + cx_m * dBy_dx
                    p5 = bx * p_arr[i, j, k, 5] + cx_m * dBz_dx
                    p_arr[i, j, k, 3] = p3; p_arr[i, j, k, 5] = p5
                    n_arr[i, j, k, 2] -= (ikx - 1.0) * dBz_dx + p5
                    n_arr[i, j, k, 3] += (ikx - 1.0) * dBy_dx + p3
                end
                if by != 1.0 || iky != 1.0
                    dBx_dy = cy * (
                        (b_arr[i, j, k, 1] + b_arr[i - 1, j, k, 1] + b_arr[i, j, k - 1, 1] + b_arr[i - 1, j, k - 1, 1]) -
                            (b_arr[i, j - 1, k, 1] + b_arr[i - 1, j - 1, k, 1] + b_arr[i, j - 1, k - 1, 1] + b_arr[i - 1, j - 1, k - 1, 1])
                    )
                    dBz_dy = cy * (
                        (b_arr[i, j, k, 3] + b_arr[i - 1, j, k, 3] + b_arr[i, j, k - 1, 3] + b_arr[i - 1, j, k - 1, 3]) -
                            (b_arr[i, j - 1, k, 3] + b_arr[i - 1, j - 1, k, 3] + b_arr[i, j - 1, k - 1, 3] + b_arr[i - 1, j - 1, k - 1, 3])
                    )
                    p1 = by * p_arr[i, j, k, 1] + cy_m * dBx_dy
                    p6 = by * p_arr[i, j, k, 6] + cy_m * dBz_dy
                    p_arr[i, j, k, 1] = p1; p_arr[i, j, k, 6] = p6
                    n_arr[i, j, k, 1] += (iky - 1.0) * dBz_dy + p6
                    n_arr[i, j, k, 3] -= (iky - 1.0) * dBx_dy + p1
                end
                if bz != 1.0 || ikz != 1.0
                    dBx_dz = cz * (
                        (b_arr[i, j, k, 1] + b_arr[i - 1, j, k, 1] + b_arr[i, j - 1, k, 1] + b_arr[i - 1, j - 1, k, 1]) -
                            (b_arr[i, j, k - 1, 1] + b_arr[i - 1, j, k - 1, 1] + b_arr[i, j - 1, k - 1, 1] + b_arr[i - 1, j - 1, k - 1, 1])
                    )
                    dBy_dz = cz * (
                        (b_arr[i, j, k, 2] + b_arr[i - 1, j, k, 2] + b_arr[i, j - 1, k, 2] + b_arr[i - 1, j - 1, k, 2]) -
                            (b_arr[i, j, k - 1, 2] + b_arr[i - 1, j, k - 1, 2] + b_arr[i, j - 1, k - 1, 2] + b_arr[i - 1, j - 1, k - 1, 2])
                    )
                    p2 = bz * p_arr[i, j, k, 2] + cz_m * dBx_dz
                    p4 = bz * p_arr[i, j, k, 4] + cz_m * dBy_dz
                    p_arr[i, j, k, 2] = p2; p_arr[i, j, k, 4] = p4
                    n_arr[i, j, k, 1] -= (ikz - 1.0) * dBy_dz + p4
                    n_arr[i, j, k, 2] += (ikz - 1.0) * dBx_dz + p2
                end
            end
        end
    end
    return nothing
end

@inline function _sample_open_face_moments(
        arr_m, d::Int, side::Int, i::Int, j::Int, k::Int, is_fake_2d::Bool,
    )
    in_i = d == 1 ? (side == 1 ? i + 1 : i) : i
    in_j = d == 2 ? (side == 1 ? j + 1 : j) : j
    in_k = is_fake_2d ? k : (d == 3 ? (side == 1 ? k + 1 : k) : k)
    i2 = (d == 1) ? in_i : in_i + 1
    j2 = (d == 2) ? in_j : in_j + 1
    @inbounds if is_fake_2d
        # Average the 2 interior face nodes in 2D (d == 1 varies j, d == 2 varies i)
        i_a, j_a = in_i, in_j
        i_b = d == 1 ? in_i : i2
        j_b = d == 2 ? in_j : j2
        w = 0.5
        return (
            w * (arr_m[i_a, j_a, k, iRho_] + arr_m[i_b, j_b, k, iRho_]),
            w * (arr_m[i_a, j_a, k, iUx_] + arr_m[i_b, j_b, k, iUx_]),
            w * (arr_m[i_a, j_a, k, iUy_] + arr_m[i_b, j_b, k, iUy_]),
            w * (arr_m[i_a, j_a, k, iUz_] + arr_m[i_b, j_b, k, iUz_]),
            w * (arr_m[i_a, j_a, k, iPxx_] + arr_m[i_b, j_b, k, iPxx_]),
            w * (arr_m[i_a, j_a, k, iPyy_] + arr_m[i_b, j_b, k, iPyy_]),
            w * (arr_m[i_a, j_a, k, iPzz_] + arr_m[i_b, j_b, k, iPzz_]),
        )
    else
        # Average the 4 interior face nodes in 3D
        w = 0.25
        if d == 1
            return (
                w * (arr_m[in_i, j, k, iRho_] + arr_m[in_i, j + 1, k, iRho_] + arr_m[in_i, j, k + 1, iRho_] + arr_m[in_i, j + 1, k + 1, iRho_]),
                w * (arr_m[in_i, j, k, iUx_] + arr_m[in_i, j + 1, k, iUx_] + arr_m[in_i, j, k + 1, iUx_] + arr_m[in_i, j + 1, k + 1, iUx_]),
                w * (arr_m[in_i, j, k, iUy_] + arr_m[in_i, j + 1, k, iUy_] + arr_m[in_i, j, k + 1, iUy_] + arr_m[in_i, j + 1, k + 1, iUy_]),
                w * (arr_m[in_i, j, k, iUz_] + arr_m[in_i, j + 1, k, iUz_] + arr_m[in_i, j, k + 1, iUz_] + arr_m[in_i, j + 1, k + 1, iUz_]),
                w * (arr_m[in_i, j, k, iPxx_] + arr_m[in_i, j + 1, k, iPxx_] + arr_m[in_i, j, k + 1, iPxx_] + arr_m[in_i, j + 1, k + 1, iPxx_]),
                w * (arr_m[in_i, j, k, iPyy_] + arr_m[in_i, j + 1, k, iPyy_] + arr_m[in_i, j, k + 1, iPyy_] + arr_m[in_i, j + 1, k + 1, iPyy_]),
                w * (arr_m[in_i, j, k, iPzz_] + arr_m[in_i, j + 1, k, iPzz_] + arr_m[in_i, j, k + 1, iPzz_] + arr_m[in_i, j + 1, k + 1, iPzz_]),
            )
        elseif d == 2
            return (
                w * (arr_m[i, in_j, k, iRho_] + arr_m[i + 1, in_j, k, iRho_] + arr_m[i, in_j, k + 1, iRho_] + arr_m[i + 1, in_j, k + 1, iRho_]),
                w * (arr_m[i, in_j, k, iUx_] + arr_m[i + 1, in_j, k, iUx_] + arr_m[i, in_j, k + 1, iUx_] + arr_m[i + 1, in_j, k + 1, iUx_]),
                w * (arr_m[i, in_j, k, iUy_] + arr_m[i + 1, in_j, k, iUy_] + arr_m[i, in_j, k + 1, iUy_] + arr_m[i + 1, in_j, k + 1, iUy_]),
                w * (arr_m[i, in_j, k, iUz_] + arr_m[i + 1, in_j, k, iUz_] + arr_m[i, in_j, k + 1, iUz_] + arr_m[i + 1, in_j, k + 1, iUz_]),
                w * (arr_m[i, in_j, k, iPxx_] + arr_m[i + 1, in_j, k, iPxx_] + arr_m[i, in_j, k + 1, iPxx_] + arr_m[i + 1, in_j, k + 1, iPxx_]),
                w * (arr_m[i, in_j, k, iPyy_] + arr_m[i + 1, in_j, k, iPyy_] + arr_m[i, in_j, k + 1, iPyy_] + arr_m[i + 1, in_j, k + 1, iPyy_]),
                w * (arr_m[i, in_j, k, iPzz_] + arr_m[i + 1, in_j, k, iPzz_] + arr_m[i, in_j, k + 1, iPzz_] + arr_m[i + 1, in_j, k + 1, iPzz_]),
            )
        else
            return (
                w * (arr_m[i, j, in_k, iRho_] + arr_m[i + 1, j, in_k, iRho_] + arr_m[i, j + 1, in_k, iRho_] + arr_m[i + 1, j + 1, in_k, iRho_]),
                w * (arr_m[i, j, in_k, iUx_] + arr_m[i + 1, j, in_k, iUx_] + arr_m[i, j + 1, in_k, iUx_] + arr_m[i + 1, j + 1, in_k, iUx_]),
                w * (arr_m[i, j, in_k, iUy_] + arr_m[i + 1, j, in_k, iUy_] + arr_m[i, j + 1, in_k, iUy_] + arr_m[i + 1, j + 1, in_k, iUy_]),
                w * (arr_m[i, j, in_k, iUz_] + arr_m[i + 1, j, in_k, iUz_] + arr_m[i, j + 1, in_k, iUz_] + arr_m[i + 1, j + 1, in_k, iUz_]),
                w * (arr_m[i, j, in_k, iPxx_] + arr_m[i + 1, j, in_k, iPxx_] + arr_m[i, j + 1, in_k, iPxx_] + arr_m[i + 1, j + 1, in_k, iPxx_]),
                w * (arr_m[i, j, in_k, iPyy_] + arr_m[i + 1, j, in_k, iPyy_] + arr_m[i, j + 1, in_k, iPyy_] + arr_m[i + 1, j + 1, in_k, iPyy_]),
                w * (arr_m[i, j, in_k, iPzz_] + arr_m[i + 1, j, in_k, iPzz_] + arr_m[i, j + 1, in_k, iPzz_] + arr_m[i + 1, j + 1, in_k, iPzz_]),
            )
        end
    end
end

"""
    inject_open_particles!(sp, grid::PICGrid, pbc::ParticleBCConfig,
                           node_plasma_sp::AMReX.JlMultiFab, dt::Float64;
                           rng=Random.default_rng(), vacuum_density=1e-12,
                           clamp_inward_drift=false) -> Int

Replenish incoming thermal flux across `PBC_OPEN` faces using the multi-node interior face
average of `node_plasma_sp` (2 nodes in 2D, 4 nodes in 3D).
"""
function inject_open_particles!(
        sp, grid::PICGrid, pbc::ParticleBCConfig,
        node_plasma_sp::AMReX.JlMultiFab, dt::Float64;
        rng::AbstractRNG = Random.default_rng(),
        vacuum_density::Float64 = 1.0e-12,
        clamp_inward_drift::Bool = false,
    )::Int
    grid.is_gpu && return _gpu_inject_open_particles!(
        sp, grid, pbc, node_plasma_sp, dt, rng, vacuum_density, clamp_inward_drift,
    )
    dt <= 0.0 && return 0
    lev = 0
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    plo = prob_lo(grid, lev)
    phi = prob_hi(grid, lev)
    dx = cell_size(grid, lev)
    vol_cell = cell_volume(grid, lev)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    my_rank = Int(AMReX.mpi_rank())
    ppc_tot = max(1, sp.config.ppc[1] * sp.config.ppc[2] * (is_fake_2d ? 1 : sp.config.ppc[3]))
    q_sign = sp.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs = abs(sp.config.charge == 0.0 ? 1.0 : sp.config.charge)
    sp_idx = sp.species_id
    sc = sp.sm_scratch
    n_added_ref = Ref(0)

    AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, vbx, _
        rx, ry, rz = AMReX.bounds(vbx)
        gidx = Int(AMReX.grid_index(mfi))
        tidx = Int(AMReX.local_tile_index(mfi))
        arr_m = AMReX.array4(node_plasma_sp, mfi)

        empty!(sc.new_px); empty!(sc.new_py); empty!(sc.new_pz); empty!(sc.new_qp)
        empty!(sc.new_up); empty!(sc.new_vp); empty!(sc.new_wp)

        for d in 1:max_d, side in 1:2
            btype = side == 1 ? pbc.lo[d] : pbc.hi[d]
            btype == PBC_OPEN || continue
            face_idx = side == 1 ? dlo[d] : dhi[d]
            r_d = d == 1 ? rx : (d == 2 ? ry : rz)
            (face_idx in r_d) || continue

            area_face = vol_cell / dx[d]
            sgn_in = side == 1 ? 1.0 : -1.0
            face_coord = side == 1 ? plo[d] : phi[d]
            ir = d == 1 ? (face_idx:face_idx) : rx
            jr = d == 2 ? (face_idx:face_idx) : ry
            kr = d == 3 ? (face_idx:face_idx) : rz

            for k in kr, j in jr, i in ir
                rho_raw, mx_a, my_a, mz_a, pxx_a, pyy_a, pzz_a =
                    _sample_open_face_moments(arr_m, d, side, i, j, k, is_fake_2d)
                rho = abs(rho_raw)
                rho <= vacuum_density && continue
                n_loc = rho / max(sp.config.mass, 1.0e-30)
                inv_rho = 1.0 / rho
                ux0 = mx_a * inv_rho
                uy0 = my_a * inv_rho
                uz0 = mz_a * inv_rho
                vtx = sqrt(max(1.0e-12, pxx_a * inv_rho))
                vty = sqrt(max(1.0e-12, pyy_a * inv_rho))
                vtz = sqrt(max(1.0e-12, pzz_a * inv_rho))
                u_loc = (ux0, uy0, uz0)
                vth_loc = (vtx, vty, vtz)

                u_in_raw = sgn_in * u_loc[d]
                u_in = clamp_inward_drift ? min(0.0, u_in_raw) : u_in_raw
                flux = drifting_maxwellian_inward_flux(n_loc, u_in, vth_loc[d])
                flux <= 0.0 && continue

                w_macro = (n_loc * vol_cell) / ppc_tot
                expected_np = (flux * area_face * dt) / w_macro
                np_inject = floor(Int, expected_np) + (rand(rng) < (expected_np - floor(expected_np)) ? 1 : 0)
                qp_val = q_sign * q_abs * w_macro

                for _ in 1:np_inject
                    vn = sample_drifting_maxwellian_flux(u_in, vth_loc[d], rng)
                    dist = min(vn * rand(rng) * dt, 0.5 * (phi[d] - plo[d]))
                    px = d == 1 ? clamp(face_coord + sgn_in * dist, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                    py = d == 2 ? clamp(face_coord + sgn_in * dist, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                    pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))
                    ux = d == 1 ? (sgn_in * vn) : (u_loc[1] + vth_loc[1] * randn(rng))
                    uy = d == 2 ? (sgn_in * vn) : (u_loc[2] + vth_loc[2] * randn(rng))
                    uz = d == 3 ? (sgn_in * vn) : (u_loc[3] + vth_loc[3] * randn(rng))
                    push!(sc.new_px, px); push!(sc.new_py, py); push!(sc.new_pz, pz)
                    push!(sc.new_up, ux); push!(sc.new_vp, uy); push!(sc.new_wp, uz)
                    push!(sc.new_qp, qp_val)
                end
            end
        end

        n_add = length(sc.new_px)
        if n_add > 0
            AMReX.ensure_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx))
            old_np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            AMReX.resize_tile!(sp.pc, Int32(lev), Int32(gidx), Int32(tidx), old_np + n_add)
            sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(1))
            idv = sv.idcpu
            pxv, pyv, pzv = sv.px, sv.py, sv.pz
            qpv = sv.real[iqp_]
            upv = sv.real[iup_]
            vpv = sv.real[ivp_]
            wpv = sv.real[iwp_]
            supv = sv.int[isupID_]
            sid = Int32(sp_idx)
            @inbounds for m in 1:n_add
                dst = old_np + m
                idv[dst] = AMReX.pack_idcpu(sp.next_id, my_rank)
                sp.next_id += 1
                pxv[dst] = sc.new_px[m]; pyv[dst] = sc.new_py[m]; pzv[dst] = sc.new_pz[m]
                qpv[dst] = sc.new_qp[m]
                upv[dst] = sc.new_up[m]; vpv[dst] = sc.new_vp[m]; wpv[dst] = sc.new_wp[m]
                supv[dst] = sid
            end
            n_added_ref[] += n_add
        end
    end

    n_added_total = n_added_ref[]
    any_added = AMReX.parallel_nprocs() > 1 ?
        (AMReX.parallel_reduce_sum_long(Int64(n_added_total)) > 0) :
        (n_added_total > 0)
    if any_added
        AMReX.redistribute!(sp.pc)
    end
    return n_added_total
end

"""
    inject_open_pairs!(sp_ion, sp_elec, grid, pbc, node_plasma_ion, node_plasma_elec, dt; vacuum_density=1e-12, clamp_inward_drift=false, rng=..., replenish_thermal_electrons=true) -> Int

Inject charge-neutral co-located ion+electron pairs from adjacent interior plasma moments on
`PBC_OPEN` domain faces. Pair counts and injection coordinates are driven by `sp_ion` moments,
with each paired electron placed at the exact same `(px, py, pz)` and neutralizing charge
`qp_elec = -qp_ion`.
When `replenish_thermal_electrons = true` (default), any excess inward thermal electron
return flux ``\\Gamma_{e,\\mathrm{eq}}^{\\mathrm{in}} - (Z_i/|Z_e|)\\,\\Gamma_i^{\\mathrm{in}}``
on subsonic/transverse open faces is also emitted so exiting thermal electrons do not charge
the boundary positive. Set `replenish_thermal_electrons = false` for strict 1:1 pairs only.
"""
function inject_open_pairs!(
        sp_ion, sp_elec, grid::PICGrid, pbc::ParticleBCConfig,
        node_plasma_ion::AMReX.JlMultiFab, node_plasma_elec::AMReX.JlMultiFab, dt::Float64;
        rng::AbstractRNG = Random.default_rng(),
        vacuum_density::Float64 = 1.0e-12,
        clamp_inward_drift::Bool = false,
        replenish_thermal_electrons::Bool = true,
    )::Int
    grid.is_gpu && return _gpu_inject_open_pairs!(
        sp_ion, sp_elec, grid, pbc, node_plasma_ion, node_plasma_elec, dt,
        rng, vacuum_density, clamp_inward_drift, replenish_thermal_electrons,
    )
    dt <= 0.0 && return 0
    _has_open_pbc(pbc, grid.is_fake_2d) || return 0
    lev = 0
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    plo = prob_lo(grid, lev)
    phi = prob_hi(grid, lev)
    dx = cell_size(grid, lev)
    vol_cell = cell_volume(grid, lev)
    is_fake_2d = grid.is_fake_2d
    max_d = is_fake_2d ? 2 : 3
    my_rank = Int(AMReX.mpi_rank())
    ppc_tot = max(1, sp_ion.config.ppc[1] * sp_ion.config.ppc[2] * (is_fake_2d ? 1 : sp_ion.config.ppc[3]))
    ppc_tot_e = max(1, sp_elec.config.ppc[1] * sp_elec.config.ppc[2] * (is_fake_2d ? 1 : sp_elec.config.ppc[3]))
    q_sign_i = sp_ion.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs_i = abs(sp_ion.config.charge == 0.0 ? 1.0 : sp_ion.config.charge)
    q_sign_e = sp_elec.config.charge >= 0.0 ? 1.0 : -1.0
    q_abs_e = abs(sp_elec.config.charge == 0.0 ? 1.0 : sp_elec.config.charge)
    vth_mass_ratio = sqrt(sp_ion.mass / max(sp_elec.mass, 1.0e-30))
    sc_i = sp_ion.sm_scratch
    sc_e = sp_elec.sm_scratch
    n_added_i_ref = Ref(0)
    n_added_e_ref = Ref(0)

    AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, vbx, _
        rx, ry, rz = AMReX.bounds(vbx)
        gidx = Int(AMReX.grid_index(mfi))
        tidx = Int(AMReX.local_tile_index(mfi))
        arr_mi = AMReX.array4(node_plasma_ion, mfi)
        arr_me = AMReX.array4(node_plasma_elec, mfi)

        empty!(sc_i.new_px); empty!(sc_i.new_py); empty!(sc_i.new_pz); empty!(sc_i.new_qp)
        empty!(sc_i.new_up); empty!(sc_i.new_vp); empty!(sc_i.new_wp)
        empty!(sc_e.new_px); empty!(sc_e.new_py); empty!(sc_e.new_pz); empty!(sc_e.new_qp)
        empty!(sc_e.new_up); empty!(sc_e.new_vp); empty!(sc_e.new_wp)

        for d in 1:max_d, side in 1:2
            btype = side == 1 ? pbc.lo[d] : pbc.hi[d]
            btype == PBC_OPEN || continue
            face_idx = side == 1 ? dlo[d] : dhi[d]
            r_d = d == 1 ? rx : (d == 2 ? ry : rz)
            (face_idx in r_d) || continue

            area_face = vol_cell / dx[d]
            sgn_in = side == 1 ? 1.0 : -1.0
            face_coord = side == 1 ? plo[d] : phi[d]
            max_dist = 0.5 * (phi[d] - plo[d])
            ir = d == 1 ? (face_idx:face_idx) : rx
            jr = d == 2 ? (face_idx:face_idx) : ry
            kr = d == 3 ? (face_idx:face_idx) : rz

            for k in kr, j in jr, i in ir
                rho_raw, mxi, myi, mzi, pxxi, pyyi, pzzi =
                    _sample_open_face_moments(arr_mi, d, side, i, j, k, is_fake_2d)
                rho = abs(rho_raw)
                rho <= vacuum_density && continue
                n_loc = rho / max(sp_ion.config.mass, 1.0e-30)
                n_loc > 0.0 || continue
                inv_rho = 1.0 / rho
                ui_loc = (mxi * inv_rho, myi * inv_rho, mzi * inv_rho)
                vthi_loc = (
                    sqrt(max(1.0e-12, pxxi * inv_rho)),
                    sqrt(max(1.0e-12, pyyi * inv_rho)),
                    sqrt(max(1.0e-12, pzzi * inv_rho)),
                )
                u_in_raw = sgn_in * ui_loc[d]
                u_in_i = clamp_inward_drift ? min(0.0, u_in_raw) : u_in_raw
                flux_i = drifting_maxwellian_inward_flux(n_loc, u_in_i, vthi_loc[d])
                (!replenish_thermal_electrons && flux_i <= 0.0) && continue

                rho_e_raw, mxe, mye, mze, pxxe, pyye, pzze =
                    _sample_open_face_moments(arr_me, d, side, i, j, k, is_fake_2d)
                rho_e = abs(rho_e_raw)
                if rho_e > vacuum_density
                    inv_re = 1.0 / rho_e
                    ue_loc = (mxe * inv_re, mye * inv_re, mze * inv_re)
                    vthe_loc = (
                        sqrt(max(1.0e-12, pxxe * inv_re)),
                        sqrt(max(1.0e-12, pyye * inv_re)),
                        sqrt(max(1.0e-12, pzze * inv_re)),
                    )
                else
                    ue_loc = ui_loc
                    vthe_loc = (
                        vthi_loc[1] * vth_mass_ratio,
                        vthi_loc[2] * vth_mass_ratio,
                        vthi_loc[3] * vth_mass_ratio,
                    )
                end
                u_in_e_raw = sgn_in * ue_loc[d]
                u_in_e = clamp_inward_drift ? min(0.0, u_in_e_raw) : u_in_e_raw

                if flux_i > 0.0
                    w_macro = (n_loc * vol_cell) / ppc_tot
                    if w_macro > 0.0
                        expected_np = (flux_i * area_face * dt) / w_macro
                        np_inject = floor(Int, expected_np) + (rand(rng) < (expected_np - floor(expected_np)) ? 1 : 0)
                        if np_inject > 0
                            qp_i = q_sign_i * q_abs_i * w_macro
                            qp_e = -qp_i
                            for _ in 1:np_inject
                                vn_i = sample_drifting_maxwellian_flux(u_in_i, vthi_loc[d], rng)
                                dist = min(vn_i * rand(rng) * dt, max_dist)
                                px = d == 1 ? clamp(face_coord + sgn_in * dist, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                                py = d == 2 ? clamp(face_coord + sgn_in * dist, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                                pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))

                                uxi = d == 1 ? (sgn_in * vn_i) : (ui_loc[1] + vthi_loc[1] * randn(rng))
                                uyi = d == 2 ? (sgn_in * vn_i) : (ui_loc[2] + vthi_loc[2] * randn(rng))
                                uzi = d == 3 ? (sgn_in * vn_i) : (ui_loc[3] + vthi_loc[3] * randn(rng))
                                push!(sc_i.new_px, px); push!(sc_i.new_py, py); push!(sc_i.new_pz, pz)
                                push!(sc_i.new_up, uxi); push!(sc_i.new_vp, uyi); push!(sc_i.new_wp, uzi)
                                push!(sc_i.new_qp, qp_i)

                                vn_e = sample_drifting_maxwellian_flux(u_in_e, vthe_loc[d], rng)
                                uxe = d == 1 ? (sgn_in * vn_e) : (ue_loc[1] + vthe_loc[1] * randn(rng))
                                uye = d == 2 ? (sgn_in * vn_e) : (ue_loc[2] + vthe_loc[2] * randn(rng))
                                uze = d == 3 ? (sgn_in * vn_e) : (ue_loc[3] + vthe_loc[3] * randn(rng))
                                push!(sc_e.new_px, px); push!(sc_e.new_py, py); push!(sc_e.new_pz, pz)
                                push!(sc_e.new_up, uxe); push!(sc_e.new_vp, uye); push!(sc_e.new_wp, uze)
                                push!(sc_e.new_qp, qp_e)
                            end
                        end
                    end
                end

                if replenish_thermal_electrons
                    charge_ratio = q_abs_i / q_abs_e
                    ne_match = charge_ratio * n_loc
                    flux_e_eq = drifting_maxwellian_inward_flux(ne_match, u_in_e, vthe_loc[d])
                    excess_flux_e = max(0.0, flux_e_eq - charge_ratio * max(flux_i, 0.0))
                    if excess_flux_e > 0.0
                        w_macro_e = (ne_match * vol_cell) / ppc_tot_e
                        if w_macro_e > 0.0
                            expected_ex = (excess_flux_e * area_face * dt) / w_macro_e
                            np_ex = floor(Int, expected_ex) + (rand(rng) < (expected_ex - floor(expected_ex)) ? 1 : 0)
                            if np_ex > 0
                                qp_ex = q_sign_e * q_abs_e * w_macro_e
                                for _ in 1:np_ex
                                    vn_e = sample_drifting_maxwellian_flux(u_in_e, vthe_loc[d], rng)
                                    dist_e = min(vn_e * rand(rng) * dt, max_dist)
                                    px = d == 1 ? clamp(face_coord + sgn_in * dist_e, plo[1], prevfloat(phi[1])) : (plo[1] + (i + rand(rng)) * dx[1])
                                    py = d == 2 ? clamp(face_coord + sgn_in * dist_e, plo[2], prevfloat(phi[2])) : (plo[2] + (j + rand(rng)) * dx[2])
                                    pz = is_fake_2d ? 0.0 : (d == 3 ? clamp(face_coord + sgn_in * dist_e, plo[3], prevfloat(phi[3])) : (plo[3] + (k + rand(rng)) * dx[3]))
                                    uxe = d == 1 ? (sgn_in * vn_e) : (ue_loc[1] + vthe_loc[1] * randn(rng))
                                    uye = d == 2 ? (sgn_in * vn_e) : (ue_loc[2] + vthe_loc[2] * randn(rng))
                                    uze = d == 3 ? (sgn_in * vn_e) : (ue_loc[3] + vthe_loc[3] * randn(rng))
                                    push!(sc_e.new_px, px); push!(sc_e.new_py, py); push!(sc_e.new_pz, pz)
                                    push!(sc_e.new_up, uxe); push!(sc_e.new_vp, uye); push!(sc_e.new_wp, uze)
                                    push!(sc_e.new_qp, qp_ex)
                                end
                            end
                        end
                    end
                end
            end
        end

        n_add_i = _append_scratch_to_tile!(sp_ion, lev, gidx, tidx, my_rank, sc_i)
        n_add_e = _append_scratch_to_tile!(sp_elec, lev, gidx, tidx, my_rank, sc_e)
        n_added_i_ref[] += n_add_i
        n_added_e_ref[] += n_add_e
    end

    n_added_i = n_added_i_ref[]
    n_added_e = n_added_e_ref[]
    is_mpi = AMReX.parallel_nprocs() > 1
    any_i = is_mpi ? (AMReX.parallel_reduce_sum_long(Int64(n_added_i)) > 0) : (n_added_i > 0)
    any_e = is_mpi ? (AMReX.parallel_reduce_sum_long(Int64(n_added_e)) > 0) : (n_added_e > 0)
    any_i && AMReX.redistribute!(sp_ion.pc)
    any_e && AMReX.redistribute!(sp_elec.pc)
    return n_added_i + n_added_e
end
