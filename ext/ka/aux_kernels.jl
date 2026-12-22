# GPU KernelAbstractions ports for io.jl (plot packing & kinetic energy),
# diagnostics.jl (VDF 1D/2D/par_perp & virtual satellite), and test_particles.jl.

const _SAT_GPU_CACHE = Dict{Any, Any}()
const _VDF_GPU_CACHE = Dict{Any, Any}()
const _TP_GPU_CACHE = Dict{Any, Any}()

# ---------------------------------------------------------------------------
# 1. I/O: _gpu_pack_plot_multifab! & _gpu_species_ke_and_count
# ---------------------------------------------------------------------------

function _encode_plot_var(v::String, nspec::Int, itot::Int, mom_slot_map::Dict{Int, Int})
    if v == "Bx"
        return (Int32(1), Int32(0))
    elseif v == "By"
        return (Int32(2), Int32(0))
    elseif v == "Bz"
        return (Int32(3), Int32(0))
    elseif v == "B1x"
        return (Int32(4), Int32(0))
    elseif v == "B1y"
        return (Int32(5), Int32(0))
    elseif v == "B1z"
        return (Int32(6), Int32(0))
    elseif v == "Ex"
        return (Int32(7), Int32(0))
    elseif v == "Ey"
        return (Int32(8), Int32(0))
    elseif v == "Ez"
        return (Int32(9), Int32(0))
    elseif v == "Jx"
        return (Int32(10), Int32(0))
    elseif v == "Jy"
        return (Int32(11), Int32(0))
    elseif v == "Jz"
        return (Int32(12), Int32(0))
    elseif v == "Pe"
        return (Int32(13), Int32(0))
    elseif v == "divB"
        return (Int32(14), Int32(0))
    elseif v == "divE"
        return (Int32(15), Int32(0))
    elseif v == "body"
        return (Int32(30), Int32(0))
    elseif v == "bodySurf"
        return (Int32(31), Int32(0))
    elseif v == "bodyInt"
        return (Int32(32), Int32(0))
    elseif v == "bodyNx"
        return (Int32(33), Int32(0))
    elseif v == "bodyNy"
        return (Int32(34), Int32(0))
    elseif v == "bodyNz"
        return (Int32(35), Int32(0))
    end

    base = v
    key = 0
    if v in ("rho", "ux", "uy", "uz", "p")
        key = itot
    else
        parsed_base, sp1 = LP._parse_species_var(v)
        if 1 <= sp1 <= nspec
            base = parsed_base
            key = sp1
        end
    end
    slot = get(mom_slot_map, key, 0)
    slot == 0 && return (Int32(0), Int32(0))

    code = if base == "rho"
        Int32(16)
    elseif base == "ux"
        Int32(17)
    elseif base == "uy"
        Int32(18)
    elseif base == "uz"
        Int32(19)
    elseif base == "p"
        Int32(20)
    elseif base == "pXX"
        Int32(21)
    elseif base == "pYY"
        Int32(22)
    elseif base == "pZZ"
        Int32(23)
    elseif base == "pXY"
        Int32(24)
    elseif base == "pXZ"
        Int32(25)
    elseif base == "pYZ"
        Int32(26)
    elseif base == "pPar"
        Int32(27)
    elseif base == "pPerp"
        Int32(28)
    elseif base == "num"
        Int32(29)
    else
        Int32(0)
    end
    return (code, Int32(slot))
end

@inline function _gpu_avg_n2c(arr, i::Int, j::Int, k::Int, c::Int, is_fake_2d::Bool)::Float64
    if is_fake_2d
        return 0.25 * (
            Float64(arr[i, j, 0, c]) + Float64(arr[i + 1, j, 0, c]) +
                Float64(arr[i, j + 1, 0, c]) + Float64(arr[i + 1, j + 1, 0, c])
        )
    else
        return 0.125 * (
            Float64(arr[i, j, k, c]) + Float64(arr[i + 1, j, k, c]) +
                Float64(arr[i, j + 1, k, c]) + Float64(arr[i + 1, j + 1, k, c]) +
                Float64(arr[i, j, k + 1, c]) + Float64(arr[i + 1, j, k + 1, c]) +
                Float64(arr[i, j + 1, k + 1, c]) + Float64(arr[i + 1, j + 1, k + 1, c])
        )
    end
end

@kernel function _pack_plot_multifab_kernel!(
        d_out, @Const(d_B), @Const(d_E),
        @Const(d_J), @Const(has_J::Bool),
        @Const(d_divB), @Const(has_divB::Bool),
        @Const(d_divE), @Const(has_divE::Bool),
        @Const(d_Pe), @Const(has_Pe::Bool),
        @Const(d_B0), @Const(has_B0::Bool),
        @Const(d_cs), @Const(has_cs::Bool),
        @Const(d_cbn), @Const(has_cbn::Bool),
        @Const(d_mom_arrs), @Const(n_mom::Int),
        @Const(d_op_kind), @Const(d_op_slot), @Const(nvar::Int),
        @Const(nodal::Bool), @Const(is_fake_2d::Bool),
        @Const(mx::Int), @Const(my::Int), @Const(mz::Int), @Const(nf::Int),
    )
    lin = @index(Global, Linear)
    total = mx * my * mz * nf
    if lin <= total
        tx0, ty0, tz0, fab_idx = _decode_4d(lin, mx, my, mz)
        e_out = @inbounds d_out[fab_idx]
        vx = Int(e_out.valid_dims[1]); vy = Int(e_out.valid_dims[2]); vz = Int(e_out.valid_dims[3])
        if tx0 < vx && ty0 < vy && tz0 < vz
            i = Int(e_out.valid_lo[1]) + tx0
            j = Int(e_out.valid_lo[2]) + ty0
            k = Int(e_out.valid_lo[3]) + tz0
            out_arr = e_out.arr
            B_arr = @inbounds d_B[fab_idx].arr
            E_arr = @inbounds d_E[fab_idx].arr
            @inbounds for iv in 1:nvar
                kind = d_op_kind[iv]
                if kind == Int32(1)
                    out_arr[i, j, k, iv] = B_arr[i, j, k, 1] + (has_B0 ? d_B0[fab_idx].arr[i, j, k, 1] : 0.0)
                elseif kind == Int32(2)
                    out_arr[i, j, k, iv] = B_arr[i, j, k, 2] + (has_B0 ? d_B0[fab_idx].arr[i, j, k, 2] : 0.0)
                elseif kind == Int32(3)
                    out_arr[i, j, k, iv] = B_arr[i, j, k, 3] + (has_B0 ? d_B0[fab_idx].arr[i, j, k, 3] : 0.0)
                elseif kind == Int32(4)
                    out_arr[i, j, k, iv] = B_arr[i, j, k, 1]
                elseif kind == Int32(5)
                    out_arr[i, j, k, iv] = B_arr[i, j, k, 2]
                elseif kind == Int32(6)
                    out_arr[i, j, k, iv] = B_arr[i, j, k, 3]
                elseif kind == Int32(7)
                    out_arr[i, j, k, iv] = nodal ? Float64(E_arr[i, j, k, 1]) : _gpu_avg_n2c(E_arr, i, j, k, 1, is_fake_2d)
                elseif kind == Int32(8)
                    out_arr[i, j, k, iv] = nodal ? Float64(E_arr[i, j, k, 2]) : _gpu_avg_n2c(E_arr, i, j, k, 2, is_fake_2d)
                elseif kind == Int32(9)
                    out_arr[i, j, k, iv] = nodal ? Float64(E_arr[i, j, k, 3]) : _gpu_avg_n2c(E_arr, i, j, k, 3, is_fake_2d)
                elseif kind == Int32(10) && has_J
                    J_arr = d_J[fab_idx].arr
                    out_arr[i, j, k, iv] = nodal ? Float64(J_arr[i, j, k, 1]) : _gpu_avg_n2c(J_arr, i, j, k, 1, is_fake_2d)
                elseif kind == Int32(11) && has_J
                    J_arr = d_J[fab_idx].arr
                    out_arr[i, j, k, iv] = nodal ? Float64(J_arr[i, j, k, 2]) : _gpu_avg_n2c(J_arr, i, j, k, 2, is_fake_2d)
                elseif kind == Int32(12) && has_J
                    J_arr = d_J[fab_idx].arr
                    out_arr[i, j, k, iv] = nodal ? Float64(J_arr[i, j, k, 3]) : _gpu_avg_n2c(J_arr, i, j, k, 3, is_fake_2d)
                elseif kind == Int32(13) && has_Pe
                    out_arr[i, j, k, iv] = d_Pe[fab_idx].arr[i, j, k, 1]
                elseif kind == Int32(14) && has_divB
                    out_arr[i, j, k, iv] = d_divB[fab_idx].arr[i, j, k, 1]
                elseif kind == Int32(15) && has_divE
                    out_arr[i, j, k, iv] = d_divE[fab_idx].arr[i, j, k, 1]
                elseif kind == Int32(30) && has_cs
                    out_arr[i, j, k, iv] = Bit.is_body(d_cs[fab_idx].arr[i, j, k, 1]) ? 1.0 : 0.0
                elseif kind == Int32(31) && has_cs
                    st_b = d_cs[fab_idx].arr[i, j, k, 1]
                    out_arr[i, j, k, iv] = (Bit.is_body(st_b) && !Bit.is_body_interior(st_b)) ? 1.0 : 0.0
                elseif kind == Int32(32) && has_cs
                    out_arr[i, j, k, iv] = Bit.is_body_interior(d_cs[fab_idx].arr[i, j, k, 1]) ? 1.0 : 0.0
                elseif kind == Int32(33) && has_cbn
                    out_arr[i, j, k, iv] = d_cbn[fab_idx].arr[i, j, k, 1]
                elseif kind == Int32(34) && has_cbn
                    out_arr[i, j, k, iv] = d_cbn[fab_idx].arr[i, j, k, 2]
                elseif kind == Int32(35) && has_cbn
                    out_arr[i, j, k, iv] = d_cbn[fab_idx].arr[i, j, k, 3]
                elseif kind >= Int32(16) && n_mom > 0
                    slot = Int(d_op_slot[iv])
                    m_arr = d_mom_arrs[(slot - 1) * nf + fab_idx]
                    if kind == Int32(16)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iRho_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iRho_, is_fake_2d)
                    elseif kind == Int32(17)
                        rho = nodal ? Float64(m_arr[i, j, k, LP.iRho_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iRho_, is_fake_2d)
                        mu = nodal ? Float64(m_arr[i, j, k, LP.iUx_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iUx_, is_fake_2d)
                        out_arr[i, j, k, iv] = abs(rho) > 1.0e-30 ? mu / rho : 0.0
                    elseif kind == Int32(18)
                        rho = nodal ? Float64(m_arr[i, j, k, LP.iRho_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iRho_, is_fake_2d)
                        mv = nodal ? Float64(m_arr[i, j, k, LP.iUy_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iUy_, is_fake_2d)
                        out_arr[i, j, k, iv] = abs(rho) > 1.0e-30 ? mv / rho : 0.0
                    elseif kind == Int32(19)
                        rho = nodal ? Float64(m_arr[i, j, k, LP.iRho_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iRho_, is_fake_2d)
                        mw = nodal ? Float64(m_arr[i, j, k, LP.iUz_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iUz_, is_fake_2d)
                        out_arr[i, j, k, iv] = abs(rho) > 1.0e-30 ? mw / rho : 0.0
                    elseif kind == Int32(20)
                        pxx = nodal ? Float64(m_arr[i, j, k, LP.iPxx_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPxx_, is_fake_2d)
                        pyy = nodal ? Float64(m_arr[i, j, k, LP.iPyy_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPyy_, is_fake_2d)
                        pzz = nodal ? Float64(m_arr[i, j, k, LP.iPzz_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPzz_, is_fake_2d)
                        out_arr[i, j, k, iv] = (pxx + pyy + pzz) / 3.0
                    elseif kind == Int32(21)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iPxx_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPxx_, is_fake_2d)
                    elseif kind == Int32(22)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iPyy_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPyy_, is_fake_2d)
                    elseif kind == Int32(23)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iPzz_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPzz_, is_fake_2d)
                    elseif kind == Int32(24)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iPxy_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPxy_, is_fake_2d)
                    elseif kind == Int32(25)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iPxz_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPxz_, is_fake_2d)
                    elseif kind == Int32(26)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iPyz_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPyz_, is_fake_2d)
                    elseif kind == Int32(27)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iPpar_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPpar_, is_fake_2d)
                    elseif kind == Int32(28)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iPperp_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iPperp_, is_fake_2d)
                    elseif kind == Int32(29)
                        out_arr[i, j, k, iv] = nodal ? Float64(m_arr[i, j, k, LP.iNum_]) : _gpu_avg_n2c(m_arr, i, j, k, LP.iNum_, is_fake_2d)
                    end
                end
            end
        end
    end
end

function _fill_mf_device_arrs!(h_out, mf::AMReX.JlMultiFab, base::Int)
    f = 0
    AMReX.each_fab(mf; tiling = false) do mfi, _, _
        f += 1
        @inbounds h_out[base + f] = AMReX.device_array4(mf, mfi)
    end
    return f
end

function LP._gpu_pack_plot_multifab!(
        mf_out::AMReX.JlMultiFab, sim::LP.AbstractSimulation, lev::Int,
        B_src::AMReX.JlMultiFab, E_src::AMReX.JlMultiFab, J_src, divB_src, divE_src, Pe_src, B0_src,
        mom_keys::Vector{Any}, mom_vals::Vector{Any}, varnames::Vector{String};
        nodal::Bool = false, is_fake_2d::Bool = sim.grid.is_fake_2d,
    )::Nothing
    grid = sim.grid
    backend = _grid_backend(grid)
    desc_out = _get_desc(mf_out)
    nf = desc_out.n_fabs
    nf == 0 && return nothing
    nvar = length(varnames)
    nvar == 0 && return nothing
    nspec = length(sim.species)
    itot = nspec + 1

    mom_slot_map = Dict{Int, Int}()
    for idx in eachindex(mom_keys)
        mom_slot_map[Int(mom_keys[idx])] = idx
    end

    h_kind = Vector{Int32}(undef, nvar)
    h_slot = Vector{Int32}(undef, nvar)
    for iv in 1:nvar
        h_kind[iv], h_slot[iv] = _encode_plot_var(varnames[iv], nspec, itot, mom_slot_map)
    end
    d_kind = KA.allocate(backend, Int32, nvar)
    d_slot = KA.allocate(backend, Int32, nvar)
    copyto!(d_kind, 1, h_kind, 1, nvar)
    copyto!(d_slot, 1, h_slot, 1, nvar)

    desc_B = _get_desc(B_src)
    desc_E = _get_desc(E_src)
    desc_J = J_src === nothing ? desc_B : _get_desc(J_src)
    desc_divB = divB_src === nothing ? desc_B : _get_desc(divB_src)
    desc_divE = divE_src === nothing ? desc_B : _get_desc(divE_src)
    desc_Pe = Pe_src === nothing ? desc_B : _get_desc(Pe_src)
    desc_B0 = B0_src === nothing ? desc_B : _get_desc(B0_src)
    need_cs = any(v -> v in ("body", "bodySurf", "bodyInt"), varnames)
    bnorm_vec = nodal ? grid.node_body_normal : grid.cell_body_normal
    need_cbn = grid.config.use_body && !isempty(bnorm_vec) &&
        any(v -> v in ("bodyNx", "bodyNy", "bodyNz"), varnames)
    status_mf = nodal ? grid.node_status[lev + 1] : grid.cell_status[lev + 1]
    desc_cs = _get_desc(status_mf)
    desc_cbn = need_cbn ? _get_desc(bnorm_vec[lev + 1]) : desc_B

    n_mom = length(mom_vals)
    ArrT = fieldtype(eltype(desc_B.entries), :arr)
    d_mom_arrs = if n_mom > 0
        h_arrs = Vector{ArrT}(undef, n_mom * nf)
        for s_idx in 1:n_mom
            _fill_mf_device_arrs!(h_arrs, mom_vals[s_idx], (s_idx - 1) * nf)
        end
        da = KA.allocate(backend, ArrT, n_mom * nf)
        copyto!(da, 1, h_arrs, 1, n_mom * nf)
        da
    else
        h_arrs = Vector{ArrT}(undef, nf)
        _fill_mf_device_arrs!(h_arrs, B_src, 0)
        da = KA.allocate(backend, ArrT, 1)
        copyto!(da, 1, h_arrs, 1, 1)
        da
    end

    _with_ext_stream(; sync_on_exit = true) do
        mx, my, mz = Int(desc_out.max_valid_dims[1]), Int(desc_out.max_valid_dims[2]), Int(desc_out.max_valid_dims[3])
        _launch_3d!(
            _pack_plot_multifab_kernel!, backend,
            mx, my, mz, Int(nf),
            desc_out, desc_B, desc_E,
            desc_J, J_src !== nothing,
            desc_divB, divB_src !== nothing,
            desc_divE, divE_src !== nothing,
            desc_Pe, Pe_src !== nothing,
            desc_B0, B0_src !== nothing,
            desc_cs, need_cs,
            desc_cbn, need_cbn,
            d_mom_arrs, n_mom,
            d_kind, d_slot, nvar,
            nodal, is_fake_2d,
            mx, my, mz, Int(nf),
        )
    end
    return nothing
end

@kernel function _species_ke_count_pass1_kernel!(
        buf, @Const(soa), @Const(np::Int), @Const(inv_qom::Float64),
    )
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    ng = @ndrange()[1] ÷ 256
    smem = @localmem Float64 (256, 2)
    ke_acc = 0.0
    cnt_acc = 0.0
    p = (gid - 1) * 256 + lid
    stride = ng * 256
    @inbounds while p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            cnt_acc += 1.0
            mp = abs(soa.real[LP.iqp_][p]) * inv_qom
            ux = soa.real[LP.iup_][p]
            uy = soa.real[LP.ivp_][p]
            uz = soa.real[LP.iwp_][p]
            ke_acc += 0.5 * mp * (ux * ux + uy * uy + uz * uz)
        end
        p += stride
    end
    @inbounds smem[lid, 1] = ke_acc
    @inbounds smem[lid, 2] = cnt_acc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid, 1] += smem[lid + s, 1]
            smem[lid, 2] += smem[lid + s, 2]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        base = (gid - 1) * 2
        buf[base + 1] = smem[1, 1]
        buf[base + 2] = smem[1, 2]
    end
end

function LP._gpu_species_ke_and_count(sp::LP.PicParticles, grid::LP.PICGrid)::Tuple{Float64, Int}
    backend = _grid_backend(grid)
    sc = _get_red_scratch(backend)
    inv_qom = sp.config.mass / abs(sp.config.charge == 0.0 ? 1.0 : sp.config.charge)
    ke_loc = 0.0
    np_loc = 0.0

    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(LP.n_levels(grid) - 1)
            AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                ng = min(_RED_MAX_GROUPS, cld(np, 256))
                _species_ke_count_pass1_kernel!(backend, 256)(
                    sc.d_buf, soa, np, inv_qom; ndrange = ng * 256,
                )
                _red_sum_pass2_kernel!(backend, 256)(sc.d_buf, ng, 2; ndrange = 2 * 256)
                AMReX.sync_julia_stream!()
                copyto!(sc.h_buf, 1, sc.d_buf, 1, 2)
                ke_loc += sc.h_buf[1]
                np_loc += sc.h_buf[2]
            end
        end
    end

    ke_global = Float64(AMReX.parallel_reduce_sum(ke_loc))
    np_global = round(Int, Float64(AMReX.parallel_reduce_sum(np_loc)))
    return (ke_global, np_global)
end

# ---------------------------------------------------------------------------
# 2. Diagnostics: VDF 1D / 2D / par_perp & Virtual Satellite
# ---------------------------------------------------------------------------

mutable struct _VdfGpuScratch{VF <: AbstractVector{Float64}}
    d_mm::VF
    h_mm::Vector{Float64}
    d_hist::VF
    hist_cap::Int
end

function _get_vdf_scratch(backend, hist_len::Int)
    sc = get(_VDF_GPU_CACHE, backend, nothing)
    if sc === nothing
        cap = max(hist_len, 256)
        sc = _VdfGpuScratch(
            KA.zeros(backend, Float64, _RED_MAX_GROUPS * 4),
            Vector{Float64}(undef, _RED_MAX_GROUPS * 4),
            KA.zeros(backend, Float64, cap),
            cap,
        )
        _VDF_GPU_CACHE[backend] = sc
        return sc
    end
    sc = sc::_VdfGpuScratch
    if sc.hist_cap < hist_len
        sc.d_hist = KA.zeros(backend, Float64, hist_len)
        sc.hist_cap = hist_len
    end
    return sc
end

@inline function _encode_vdf_comp(comp::Symbol)::Int32
    if comp === :vx
        return Int32(1)
    elseif comp === :vy
        return Int32(2)
    elseif comp === :vz
        return Int32(3)
    elseif comp === :v
        return Int32(4)
    elseif comp === :ux
        return Int32(5)
    elseif comp === :uy
        return Int32(6)
    elseif comp === :uz
        return Int32(7)
    elseif comp === :u
        return Int32(8)
    else # :energy
        return Int32(9)
    end
end

@inline function _vdf_scalar_dev(
        code::Int32, up::Float64, vp::Float64, wp::Float64, relativistic::Bool,
    )::Float64
    return if relativistic
        u2 = up * up + vp * vp + wp * wp
        gamma = sqrt(1.0 + u2)
        if code == Int32(5)
            return up
        elseif code == Int32(6)
            return vp
        elseif code == Int32(7)
            return wp
        elseif code == Int32(8)
            return sqrt(u2)
        elseif code == Int32(9)
            return u2 / (gamma + 1.0)
        end
        inv_g = 1.0 / gamma
        if code == Int32(1)
            return up * inv_g
        elseif code == Int32(2)
            return vp * inv_g
        elseif code == Int32(3)
            return wp * inv_g
        else
            return sqrt(u2) * inv_g
        end
    else
        if code == Int32(1) || code == Int32(5)
            return up
        elseif code == Int32(2) || code == Int32(6)
            return vp
        elseif code == Int32(3) || code == Int32(7)
            return wp
        elseif code == Int32(9)
            return 0.5 * (up * up + vp * vp + wp * wp)
        else
            return sqrt(up * up + vp * vp + wp * wp)
        end
    end
end

@kernel function _vdf1d_minmax_kernel!(
        d_mm, @Const(soa), @Const(np::Int), @Const(comp_code::Int32),
        @Const(relativistic::Bool), @Const(is_fake_2d::Bool),
        @Const(region), @Const(has_reg::Bool),
    )
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    ng = @ndrange()[1] ÷ 256
    smem = @localmem Float64 (256, 2)
    mn = Inf
    mx = -Inf
    p = (gid - 1) * 256 + lid
    stride = ng * 256
    @inbounds while p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            inside = true
            if region !== nothing
                zp = is_fake_2d ? 0.0 : Float64(soa.pz[p])
                inside = LP.contains_point(region, Float64(soa.px[p]), Float64(soa.py[p]), zp)
            end
            if inside
                val = _vdf_scalar_dev(
                    comp_code, Float64(soa.real[LP.iup_][p]), Float64(soa.real[LP.ivp_][p]), Float64(soa.real[LP.iwp_][p]), relativistic,
                )
                val < mn && (mn = val)
                val > mx && (mx = val)
            end
        end
        p += stride
    end
    @inbounds smem[lid, 1] = mn
    @inbounds smem[lid, 2] = mx
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            o1 = smem[lid + s, 1]
            o2 = smem[lid + s, 2]
            o1 < smem[lid, 1] && (smem[lid, 1] = o1)
            o2 > smem[lid, 2] && (smem[lid, 2] = o2)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        d_mm[(gid - 1) * 2 + 1] = smem[1, 1]
        d_mm[(gid - 1) * 2 + 2] = smem[1, 2]
    end
end

@kernel function _vdf1d_bin_kernel!(
        d_hist, @Const(soa), @Const(np::Int), @Const(comp_code::Int32),
        @Const(v_lo::Float64), @Const(v_hi::Float64), @Const(inv_dv::Float64), @Const(nbins::Int),
        @Const(relativistic::Bool), @Const(is_fake_2d::Bool),
        @Const(region), @Const(has_reg::Bool),
    )
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            inside = true
            if region !== nothing
                zp = is_fake_2d ? 0.0 : Float64(soa.pz[p])
                inside = LP.contains_point(region, Float64(soa.px[p]), Float64(soa.py[p]), zp)
            end
            if inside
                val = _vdf_scalar_dev(
                    comp_code, Float64(soa.real[LP.iup_][p]), Float64(soa.real[LP.ivp_][p]), Float64(soa.real[LP.iwp_][p]), relativistic,
                )
                if v_lo <= val <= v_hi
                    idx = unsafe_trunc(Int, floor((val - v_lo) * inv_dv)) + 1
                    idx = clamp(idx, 1, nbins)
                    w = Float64(abs(soa.real[LP.iqp_][p]))
                    Atomix.@atomic d_hist[idx] += w
                    Atomix.@atomic d_hist[nbins + 1] += w
                end
            end
        end
    end
end

function _copy_tile_soa_host(pc, backend, lev::Int, gidx::Int, tidx::Int, np::Int)
    idv = Vector{UInt64}(undef, np)
    pxv = Vector{Float64}(undef, np); pyv = Vector{Float64}(undef, np); pzv = Vector{Float64}(undef, np)
    qpv = Vector{Float64}(undef, np)
    upv = Vector{Float64}(undef, np); vpv = Vector{Float64}(undef, np); wpv = Vector{Float64}(undef, np)
    _download_tile_soa!(idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, pc, backend, lev, gidx, tidx, np)
    return (idv, pxv, pyv, pzv, qpv, upv, vpv, wpv)
end

function LP._gpu_compute_vdf_1d(
        sp::LP.PicParticles, grid::LP.PICGrid, component::Symbol, nbins::Int,
        vmin, vmax, region, relativistic::Bool, normalize::Bool,
    )::Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}, Float64}
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    has_reg = region !== nothing
    use_gpu_reg = !has_reg || isbitstype(typeof(region))

    if !use_gpu_reg
        backend = _grid_backend(grid)
        loc_min = Inf
        loc_max = -Inf
        tile_cache = Vector{Any}()
        _with_ext_stream(; sync_on_exit = true) do
            for lev in 0:(nlev - 1)
                AMReX.each_particle_tile(sp.pc, lev) do pti
                    np = Int(AMReX.num_particles(pti))
                    np == 0 && return
                    gidx = Int(AMReX.grid_index(pti))
                    tidx = Int(AMReX.local_tile_index(pti))
                    td = _copy_tile_soa_host(sp.pc, backend, lev, gidx, tidx, np)
                    push!(tile_cache, td)
                    if vmin === nothing || vmax === nothing
                        idv, pxv, pyv, pzv, _, upv, vpv, wpv = td
                        @inbounds for p in 1:np
                            AMReX.is_valid_idcpu(idv[p]) || continue
                            zp = is_fake_2d ? 0.0 : pzv[p]
                            LP.contains_point(region, pxv[p], pyv[p], zp) || continue
                            val = LP._particle_scalar_quantity(component, upv[p], vpv[p], wpv[p], relativistic)
                            val < loc_min && (loc_min = val)
                            val > loc_max && (loc_max = val)
                        end
                    end
                end
            end
        end
        v_lo, v_hi = LP._resolve_bin_bounds(loc_min, loc_max, vmin, vmax)
        inv_dv = nbins / (v_hi - v_lo)
        buf = zeros(Float64, nbins + 1)
        for td in tile_cache
            idv, pxv, pyv, pzv, qpv, upv, vpv, wpv = td
            @inbounds for p in eachindex(idv)
                AMReX.is_valid_idcpu(idv[p]) || continue
                zp = is_fake_2d ? 0.0 : pzv[p]
                LP.contains_point(region, pxv[p], pyv[p], zp) || continue
                val = LP._particle_scalar_quantity(component, upv[p], vpv[p], wpv[p], relativistic)
                if v_lo <= val <= v_hi
                    idx = clamp(unsafe_trunc(Int, floor((val - v_lo) * inv_dv)) + 1, 1, nbins)
                    w = abs(qpv[p])
                    buf[idx] += w
                    buf[nbins + 1] += w
                end
            end
        end
        AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(buf)
        counts = buf[1:nbins]
        weight_sum = buf[nbins + 1]
        edges = collect(range(v_lo, v_hi; length = nbins + 1))
        dv = (v_hi - v_lo) / nbins
        centers = Float64[(edges[i] + edges[i + 1]) * 0.5 for i in 1:nbins]
        if normalize && weight_sum > 0.0
            counts ./= (weight_sum * dv)
        end
        return (centers, edges, counts, weight_sum)
    end

    backend = _grid_backend(grid)
    sc = _get_vdf_scratch(backend, nbins + 1)
    comp_code = _encode_vdf_comp(component)
    loc_min = Inf
    loc_max = -Inf

    _with_ext_stream(; sync_on_exit = true) do
        if vmin === nothing || vmax === nothing
            for lev in 0:(nlev - 1)
                AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, _, _
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && return nothing
                    soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                    ng = min(_RED_MAX_GROUPS, cld(np, 256))
                    _vdf1d_minmax_kernel!(backend, 256)(
                        sc.d_mm, soa, np, comp_code, relativistic, is_fake_2d, region, has_reg;
                        ndrange = ng * 256,
                    )
                    AMReX.sync_julia_stream!()
                    copyto!(sc.h_mm, 1, sc.d_mm, 1, 2 * ng)
                    @inbounds for g in 1:ng
                        mn = sc.h_mm[2 * (g - 1) + 1]
                        mx = sc.h_mm[2 * (g - 1) + 2]
                        mn < loc_min && (loc_min = mn)
                        mx > loc_max && (loc_max = mx)
                    end
                end
            end
        end
    end

    v_lo, v_hi = LP._resolve_bin_bounds(loc_min, loc_max, vmin, vmax)
    inv_dv = nbins / (v_hi - v_lo)
    buf = zeros(Float64, nbins + 1)

    _with_ext_stream(; sync_on_exit = true) do
        fill!(view(sc.d_hist, 1:(nbins + 1)), 0.0)
        for lev in 0:(nlev - 1)
            AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                _vdf1d_bin_kernel!(backend, 256)(
                    sc.d_hist, soa, np, comp_code, v_lo, v_hi, inv_dv, nbins,
                    relativistic, is_fake_2d, region, has_reg; ndrange = np,
                )
            end
        end
        AMReX.sync_julia_stream!()
        copyto!(buf, 1, sc.d_hist, 1, nbins + 1)
    end

    AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(buf)
    counts = buf[1:nbins]
    weight_sum = buf[nbins + 1]
    edges = collect(range(v_lo, v_hi; length = nbins + 1))
    dv = (v_hi - v_lo) / nbins
    centers = Float64[(edges[i] + edges[i + 1]) * 0.5 for i in 1:nbins]
    if normalize && weight_sum > 0.0
        counts ./= (weight_sum * dv)
    end
    return (centers, edges, counts, weight_sum)
end

@kernel function _vdf2d_minmax_kernel!(
        d_mm, @Const(soa), @Const(np::Int), @Const(c1::Int32), @Const(c2::Int32),
        @Const(relativistic::Bool), @Const(is_fake_2d::Bool),
        @Const(region), @Const(has_reg::Bool),
    )
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    ng = @ndrange()[1] ÷ 256
    smem = @localmem Float64 (256, 4)
    mn1, mx1, mn2, mx2 = Inf, -Inf, Inf, -Inf
    p = (gid - 1) * 256 + lid
    stride = ng * 256
    @inbounds while p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            inside = true
            if region !== nothing
                zp = is_fake_2d ? 0.0 : Float64(soa.pz[p])
                inside = LP.contains_point(region, Float64(soa.px[p]), Float64(soa.py[p]), zp)
            end
            if inside
                up = Float64(soa.real[LP.iup_][p])
                vp = Float64(soa.real[LP.ivp_][p])
                wp = Float64(soa.real[LP.iwp_][p])
                v1 = _vdf_scalar_dev(c1, up, vp, wp, relativistic)
                v2 = _vdf_scalar_dev(c2, up, vp, wp, relativistic)
                v1 < mn1 && (mn1 = v1); v1 > mx1 && (mx1 = v1)
                v2 < mn2 && (mn2 = v2); v2 > mx2 && (mx2 = v2)
            end
        end
        p += stride
    end
    @inbounds begin
        smem[lid, 1] = mn1; smem[lid, 2] = mx1
        smem[lid, 3] = mn2; smem[lid, 4] = mx2
    end
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            o1 = smem[lid + s, 1]; o2 = smem[lid + s, 2]
            o3 = smem[lid + s, 3]; o4 = smem[lid + s, 4]
            o1 < smem[lid, 1] && (smem[lid, 1] = o1)
            o2 > smem[lid, 2] && (smem[lid, 2] = o2)
            o3 < smem[lid, 3] && (smem[lid, 3] = o3)
            o4 > smem[lid, 4] && (smem[lid, 4] = o4)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        b = (gid - 1) * 4
        d_mm[b + 1] = smem[1, 1]; d_mm[b + 2] = smem[1, 2]
        d_mm[b + 3] = smem[1, 3]; d_mm[b + 4] = smem[1, 4]
    end
end

@kernel function _vdf2d_bin_kernel!(
        d_hist, @Const(soa), @Const(np::Int), @Const(c1::Int32), @Const(c2::Int32),
        @Const(r1_lo::Float64), @Const(r1_hi::Float64), @Const(inv_d1::Float64), @Const(nx::Int),
        @Const(r2_lo::Float64), @Const(r2_hi::Float64), @Const(inv_d2::Float64), @Const(ny::Int),
        @Const(ncells::Int), @Const(relativistic::Bool), @Const(is_fake_2d::Bool),
        @Const(region), @Const(has_reg::Bool),
    )
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            inside = true
            if region !== nothing
                zp = is_fake_2d ? 0.0 : Float64(soa.pz[p])
                inside = LP.contains_point(region, Float64(soa.px[p]), Float64(soa.py[p]), zp)
            end
            if inside
                up = Float64(soa.real[LP.iup_][p])
                vp = Float64(soa.real[LP.ivp_][p])
                wp = Float64(soa.real[LP.iwp_][p])
                v1 = _vdf_scalar_dev(c1, up, vp, wp, relativistic)
                v2 = _vdf_scalar_dev(c2, up, vp, wp, relativistic)
                if (r1_lo <= v1 <= r1_hi) && (r2_lo <= v2 <= r2_hi)
                    ix = clamp(unsafe_trunc(Int, floor((v1 - r1_lo) * inv_d1)) + 1, 1, nx)
                    iy = clamp(unsafe_trunc(Int, floor((v2 - r2_lo) * inv_d2)) + 1, 1, ny)
                    w = Float64(abs(soa.real[LP.iqp_][p]))
                    Atomix.@atomic d_hist[ix + (iy - 1) * nx] += w
                    Atomix.@atomic d_hist[ncells + 1] += w
                end
            end
        end
    end
end

function LP._gpu_compute_vdf_2d(
        sp::LP.PicParticles, grid::LP.PICGrid, comp1::Symbol, comp2::Symbol, nbins::NTuple{2, Int},
        range1, range2, region, relativistic::Bool, normalize::Bool,
    )::Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64}, Matrix{Float64}, Float64}
    nx, ny = nbins
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    has_reg = region !== nothing
    use_gpu_reg = !has_reg || isbitstype(typeof(region))

    if !use_gpu_reg
        backend = _grid_backend(grid)
        loc1_min, loc1_max, loc2_min, loc2_max = Inf, -Inf, Inf, -Inf
        tile_cache = Vector{Any}()
        _with_ext_stream(; sync_on_exit = true) do
            for lev in 0:(nlev - 1)
                AMReX.each_particle_tile(sp.pc, lev) do pti
                    np = Int(AMReX.num_particles(pti))
                    np == 0 && return
                    gidx = Int(AMReX.grid_index(pti))
                    tidx = Int(AMReX.local_tile_index(pti))
                    td = _copy_tile_soa_host(sp.pc, backend, lev, gidx, tidx, np)
                    push!(tile_cache, td)
                    if range1 === nothing || range2 === nothing
                        idv, pxv, pyv, pzv, _, upv, vpv, wpv = td
                        @inbounds for p in 1:np
                            AMReX.is_valid_idcpu(idv[p]) || continue
                            zp = is_fake_2d ? 0.0 : pzv[p]
                            LP.contains_point(region, pxv[p], pyv[p], zp) || continue
                            v1 = LP._particle_scalar_quantity(comp1, upv[p], vpv[p], wpv[p], relativistic)
                            v2 = LP._particle_scalar_quantity(comp2, upv[p], vpv[p], wpv[p], relativistic)
                            v1 < loc1_min && (loc1_min = v1); v1 > loc1_max && (loc1_max = v1)
                            v2 < loc2_min && (loc2_min = v2); v2 > loc2_max && (loc2_max = v2)
                        end
                    end
                end
            end
        end
        r1_lo, r1_hi = LP._resolve_bin_bounds(
            loc1_min, loc1_max, range1 === nothing ? nothing : range1[1], range1 === nothing ? nothing : range1[2],
        )
        r2_lo, r2_hi = LP._resolve_bin_bounds(
            loc2_min, loc2_max, range2 === nothing ? nothing : range2[1], range2 === nothing ? nothing : range2[2],
        )
        inv_d1 = nx / (r1_hi - r1_lo); inv_d2 = ny / (r2_hi - r2_lo)
        ncells = nx * ny
        buf = zeros(Float64, ncells + 1)
        for td in tile_cache
            idv, pxv, pyv, pzv, qpv, upv, vpv, wpv = td
            @inbounds for p in eachindex(idv)
                AMReX.is_valid_idcpu(idv[p]) || continue
                zp = is_fake_2d ? 0.0 : pzv[p]
                LP.contains_point(region, pxv[p], pyv[p], zp) || continue
                v1 = LP._particle_scalar_quantity(comp1, upv[p], vpv[p], wpv[p], relativistic)
                v2 = LP._particle_scalar_quantity(comp2, upv[p], vpv[p], wpv[p], relativistic)
                if (r1_lo <= v1 <= r1_hi) && (r2_lo <= v2 <= r2_hi)
                    ix = clamp(unsafe_trunc(Int, floor((v1 - r1_lo) * inv_d1)) + 1, 1, nx)
                    iy = clamp(unsafe_trunc(Int, floor((v2 - r2_lo) * inv_d2)) + 1, 1, ny)
                    w = abs(qpv[p])
                    buf[ix + (iy - 1) * nx] += w
                    buf[ncells + 1] += w
                end
            end
        end
        AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(buf)
        hist = reshape(buf[1:ncells], nx, ny)
        weight_sum = buf[ncells + 1]
        edges1 = collect(range(r1_lo, r1_hi; length = nx + 1))
        edges2 = collect(range(r2_lo, r2_hi; length = ny + 1))
        centers1 = Float64[(edges1[i] + edges1[i + 1]) * 0.5 for i in 1:nx]
        centers2 = Float64[(edges2[j] + edges2[j + 1]) * 0.5 for j in 1:ny]
        if normalize && weight_sum > 0.0
            hist ./= (weight_sum * ((r1_hi - r1_lo) / nx) * ((r2_hi - r2_lo) / ny))
        end
        return (centers1, centers2, edges1, edges2, hist, weight_sum)
    end

    ncells = nx * ny
    backend = _grid_backend(grid)
    sc = _get_vdf_scratch(backend, ncells + 1)
    c1 = _encode_vdf_comp(comp1)
    c2 = _encode_vdf_comp(comp2)
    loc1_min, loc1_max, loc2_min, loc2_max = Inf, -Inf, Inf, -Inf

    _with_ext_stream(; sync_on_exit = true) do
        if range1 === nothing || range2 === nothing
            for lev in 0:(nlev - 1)
                AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, _, _
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && return nothing
                    soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                    ng = min(_RED_MAX_GROUPS, cld(np, 256))
                    _vdf2d_minmax_kernel!(backend, 256)(
                        sc.d_mm, soa, np, c1, c2, relativistic, is_fake_2d, region, has_reg;
                        ndrange = ng * 256,
                    )
                    AMReX.sync_julia_stream!()
                    copyto!(sc.h_mm, 1, sc.d_mm, 1, 4 * ng)
                    @inbounds for g in 1:ng
                        b = (g - 1) * 4
                        sc.h_mm[b + 1] < loc1_min && (loc1_min = sc.h_mm[b + 1])
                        sc.h_mm[b + 2] > loc1_max && (loc1_max = sc.h_mm[b + 2])
                        sc.h_mm[b + 3] < loc2_min && (loc2_min = sc.h_mm[b + 3])
                        sc.h_mm[b + 4] > loc2_max && (loc2_max = sc.h_mm[b + 4])
                    end
                end
            end
        end
    end

    r1_lo, r1_hi = LP._resolve_bin_bounds(
        loc1_min, loc1_max, range1 === nothing ? nothing : range1[1], range1 === nothing ? nothing : range1[2],
    )
    r2_lo, r2_hi = LP._resolve_bin_bounds(
        loc2_min, loc2_max, range2 === nothing ? nothing : range2[1], range2 === nothing ? nothing : range2[2],
    )
    inv_d1 = nx / (r1_hi - r1_lo)
    inv_d2 = ny / (r2_hi - r2_lo)
    buf = zeros(Float64, ncells + 1)

    _with_ext_stream(; sync_on_exit = true) do
        fill!(view(sc.d_hist, 1:(ncells + 1)), 0.0)
        for lev in 0:(nlev - 1)
            AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                _vdf2d_bin_kernel!(backend, 256)(
                    sc.d_hist, soa, np, c1, c2,
                    r1_lo, r1_hi, inv_d1, nx, r2_lo, r2_hi, inv_d2, ny, ncells,
                    relativistic, is_fake_2d, region, has_reg; ndrange = np,
                )
            end
        end
        AMReX.sync_julia_stream!()
        copyto!(buf, 1, sc.d_hist, 1, ncells + 1)
    end

    AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(buf)
    hist = reshape(buf[1:ncells], nx, ny)
    weight_sum = buf[ncells + 1]
    edges1 = collect(range(r1_lo, r1_hi; length = nx + 1))
    edges2 = collect(range(r2_lo, r2_hi; length = ny + 1))
    centers1 = Float64[(edges1[i] + edges1[i + 1]) * 0.5 for i in 1:nx]
    centers2 = Float64[(edges2[j] + edges2[j + 1]) * 0.5 for j in 1:ny]
    if normalize && weight_sum > 0.0
        dv1 = (r1_hi - r1_lo) / nx
        dv2 = (r2_hi - r2_lo) / ny
        hist ./= (weight_sum * dv1 * dv2)
    end
    return (centers1, centers2, edges1, edges2, hist, weight_sum)
end

@kernel function _vdf_par_perp_minmax_kernel!(
        d_mm, @Const(soa), @Const(B_arr), @Const(np::Int),
        @Const(plo::NTuple{3, Float64}), @Const(inv_dx::NTuple{3, Float64}),
        @Const(relativistic::Bool), @Const(is_fake_2d::Bool),
        @Const(region), @Const(has_reg::Bool),
    )
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    ng = @ndrange()[1] ÷ 256
    smem = @localmem Float64 (256, 3)
    mn_par, mx_par, mx_perp = Inf, -Inf, -Inf
    p = (gid - 1) * 256 + lid
    stride = ng * 256
    @inbounds while p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            xp = Float64(soa.px[p]); yp = Float64(soa.py[p]); zp = is_fake_2d ? 0.0 : Float64(soa.pz[p])
            inside = region !== nothing ? LP.contains_point(region, xp, yp, zp) : true
            if inside
                up = Float64(soa.real[LP.iup_][p]); vp = Float64(soa.real[LP.ivp_][p]); wp = Float64(soa.real[LP.iwp_][p])
                vx, vy, vz = LP._particle_vel_3d(up, vp, wp, relativistic)
                (i0, j0, k0), _, w_cic = LP.find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                bx, by, bz = LP.interpolate_node_vector_cic(B_arr, i0, j0, k0, w_cic, is_fake_2d)
                babs = sqrt(bx * bx + by * by + bz * bz)
                v2 = vx * vx + vy * vy + vz * vz
                vpar = babs > 1.0e-30 ? ((vx * bx + vy * by + vz * bz) / babs) : 0.0
                vperp = sqrt(max(0.0, v2 - vpar * vpar))
                vpar < mn_par && (mn_par = vpar)
                vpar > mx_par && (mx_par = vpar)
                vperp > mx_perp && (mx_perp = vperp)
            end
        end
        p += stride
    end
    @inbounds begin
        smem[lid, 1] = mn_par; smem[lid, 2] = mx_par; smem[lid, 3] = mx_perp
    end
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            o1 = smem[lid + s, 1]; o2 = smem[lid + s, 2]; o3 = smem[lid + s, 3]
            o1 < smem[lid, 1] && (smem[lid, 1] = o1)
            o2 > smem[lid, 2] && (smem[lid, 2] = o2)
            o3 > smem[lid, 3] && (smem[lid, 3] = o3)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        b = (gid - 1) * 3
        d_mm[b + 1] = smem[1, 1]; d_mm[b + 2] = smem[1, 2]; d_mm[b + 3] = smem[1, 3]
    end
end

@kernel function _vdf_par_perp_bin_kernel!(
        d_hist, @Const(soa), @Const(B_arr), @Const(np::Int),
        @Const(plo::NTuple{3, Float64}), @Const(inv_dx::NTuple{3, Float64}),
        @Const(par_lo::Float64), @Const(par_hi::Float64), @Const(inv_dpar::Float64), @Const(npar::Int),
        @Const(perp_lo::Float64), @Const(perp_hi::Float64), @Const(inv_dperp::Float64), @Const(nperp::Int),
        @Const(ncells::Int), @Const(relativistic::Bool), @Const(is_fake_2d::Bool),
        @Const(region), @Const(has_reg::Bool),
    )
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            xp = Float64(soa.px[p]); yp = Float64(soa.py[p]); zp = is_fake_2d ? 0.0 : Float64(soa.pz[p])
            inside = region !== nothing ? LP.contains_point(region, xp, yp, zp) : true
            if inside
                up = Float64(soa.real[LP.iup_][p]); vp = Float64(soa.real[LP.ivp_][p]); wp = Float64(soa.real[LP.iwp_][p])
                vx, vy, vz = LP._particle_vel_3d(up, vp, wp, relativistic)
                (i0, j0, k0), _, w_cic = LP.find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                bx, by, bz = LP.interpolate_node_vector_cic(B_arr, i0, j0, k0, w_cic, is_fake_2d)
                babs = sqrt(bx * bx + by * by + bz * bz)
                v2 = vx * vx + vy * vy + vz * vz
                vpar = babs > 1.0e-30 ? ((vx * bx + vy * by + vz * bz) / babs) : 0.0
                vperp = sqrt(max(0.0, v2 - vpar * vpar))
                if (par_lo <= vpar <= par_hi) && (perp_lo <= vperp <= perp_hi)
                    ip = clamp(unsafe_trunc(Int, floor((vpar - par_lo) * inv_dpar)) + 1, 1, npar)
                    iq = clamp(unsafe_trunc(Int, floor((vperp - perp_lo) * inv_dperp)) + 1, 1, nperp)
                    w = Float64(abs(soa.real[LP.iqp_][p]))
                    Atomix.@atomic d_hist[ip + (iq - 1) * npar] += w
                    Atomix.@atomic d_hist[ncells + 1] += w
                end
            end
        end
    end
end

function LP._gpu_compute_vdf_par_perp(
        sp::LP.PicParticles, grid::LP.PICGrid, node_B, nbins::NTuple{2, Int},
        vpar_range, vperp_range, region, relativistic::Bool, normalize::Bool,
    )::Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}, Vector{Float64}, Matrix{Float64}, Float64}
    npar, nperp = nbins
    nlev = LP.n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    has_reg = region !== nothing
    use_gpu_reg = !has_reg || isbitstype(typeof(region))

    if !use_gpu_reg
        backend = _grid_backend(grid)
        loc_par_min, loc_par_max, loc_perp_max = Inf, -Inf, -Inf
        tile_cache = Vector{Any}()
        _with_ext_stream(; sync_on_exit = true) do
            for lev in 0:(nlev - 1)
                plo = LP.prob_lo(grid, lev)
                inv_dx = LP.inv_cell_size(grid, lev)
                B_mf = node_B[lev + 1]
                host_B = AMReX.is_host_accessible(B_mf) ? B_mf : AMReX.copy_mf_to_host!(AMReX.pinned_multifab(B_mf), B_mf; nghost = -1, sync = true)
                AMReX.each_fab(host_B) do mfi, _, B_arr
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && return
                    td = _copy_tile_soa_host(sp.pc, backend, lev, gidx, tidx, np)
                    push!(tile_cache, (td, B_arr, plo, inv_dx))
                    if vpar_range === nothing || vperp_range === nothing
                        idv, pxv, pyv, pzv, _, upv, vpv, wpv = td
                        @inbounds for p in 1:np
                            AMReX.is_valid_idcpu(idv[p]) || continue
                            xp, yp, zp = pxv[p], pyv[p], is_fake_2d ? 0.0 : pzv[p]
                            LP.contains_point(region, xp, yp, zp) || continue
                            vx, vy, vz = LP._particle_vel_3d(upv[p], vpv[p], wpv[p], relativistic)
                            (i0, j0, k0), _, w_cic = LP.find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                            bx, by, bz = LP.interpolate_node_vector_cic(B_arr, i0, j0, k0, w_cic, is_fake_2d)
                            babs = sqrt(bx * bx + by * by + bz * bz)
                            v2 = vx * vx + vy * vy + vz * vz
                            vpar = babs > 1.0e-30 ? ((vx * bx + vy * by + vz * bz) / babs) : 0.0
                            vperp = sqrt(max(0.0, v2 - vpar * vpar))
                            vpar < loc_par_min && (loc_par_min = vpar)
                            vpar > loc_par_max && (loc_par_max = vpar)
                            vperp > loc_perp_max && (loc_perp_max = vperp)
                        end
                    end
                end
            end
        end
        par_lo, par_hi = LP._resolve_bin_bounds(
            loc_par_min, loc_par_max,
            vpar_range === nothing ? nothing : vpar_range[1],
            vpar_range === nothing ? nothing : vpar_range[2],
        )
        perp_lo, perp_hi = LP._resolve_bin_bounds(
            0.0, loc_perp_max,
            vperp_range === nothing ? 0.0 : vperp_range[1],
            vperp_range === nothing ? nothing : vperp_range[2];
            default_lo = 0.0, default_hi = 1.0,
        )
        inv_dpar = npar / (par_hi - par_lo); inv_dperp = nperp / (perp_hi - perp_lo)
        ncells = npar * nperp
        buf = zeros(Float64, ncells + 1)
        for (td, B_arr, plo, inv_dx) in tile_cache
            idv, pxv, pyv, pzv, qpv, upv, vpv, wpv = td
            @inbounds for p in eachindex(idv)
                AMReX.is_valid_idcpu(idv[p]) || continue
                xp, yp, zp = pxv[p], pyv[p], is_fake_2d ? 0.0 : pzv[p]
                LP.contains_point(region, xp, yp, zp) || continue
                vx, vy, vz = LP._particle_vel_3d(upv[p], vpv[p], wpv[p], relativistic)
                (i0, j0, k0), _, w_cic = LP.find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                bx, by, bz = LP.interpolate_node_vector_cic(B_arr, i0, j0, k0, w_cic, is_fake_2d)
                babs = sqrt(bx * bx + by * by + bz * bz)
                v2 = vx * vx + vy * vy + vz * vz
                vpar = babs > 1.0e-30 ? ((vx * bx + vy * by + vz * bz) / babs) : 0.0
                vperp = sqrt(max(0.0, v2 - vpar * vpar))
                if (par_lo <= vpar <= par_hi) && (perp_lo <= vperp <= perp_hi)
                    ip = clamp(unsafe_trunc(Int, floor((vpar - par_lo) * inv_dpar)) + 1, 1, npar)
                    iq = clamp(unsafe_trunc(Int, floor((vperp - perp_lo) * inv_dperp)) + 1, 1, nperp)
                    w = abs(qpv[p])
                    buf[ip + (iq - 1) * npar] += w
                    buf[ncells + 1] += w
                end
            end
        end
        AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(buf)
        hist = reshape(buf[1:ncells], npar, nperp)
        weight_sum = buf[ncells + 1]
        vpar_edges = collect(range(par_lo, par_hi; length = npar + 1))
        vperp_edges = collect(range(perp_lo, perp_hi; length = nperp + 1))
        vpar_centers = Float64[(vpar_edges[i] + vpar_edges[i + 1]) * 0.5 for i in 1:npar]
        vperp_centers = Float64[(vperp_edges[j] + vperp_edges[j + 1]) * 0.5 for j in 1:nperp]
        if normalize && weight_sum > 0.0
            hist ./= (weight_sum * ((par_hi - par_lo) / npar) * ((perp_hi - perp_lo) / nperp))
        end
        return (vpar_centers, vperp_centers, vpar_edges, vperp_edges, hist, weight_sum)
    end

    ncells = npar * nperp
    backend = _grid_backend(grid)
    sc = _get_vdf_scratch(backend, ncells + 1)
    loc_par_min, loc_par_max, loc_perp_max = Inf, -Inf, -Inf

    _with_ext_stream(; sync_on_exit = true) do
        if vpar_range === nothing || vperp_range === nothing
            for lev in 0:(nlev - 1)
                plo = LP.prob_lo(grid, lev)
                inv_dx = LP.inv_cell_size(grid, lev)
                B_mf = node_B[lev + 1]
                AMReX.each_fab(B_mf) do mfi, _, _
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && return nothing
                    soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                    B_arr = AMReX.device_array4(B_mf, mfi)
                    ng = min(_RED_MAX_GROUPS, cld(np, 256))
                    _vdf_par_perp_minmax_kernel!(backend, 256)(
                        sc.d_mm, soa, B_arr, np, plo, inv_dx, relativistic, is_fake_2d, region, has_reg;
                        ndrange = ng * 256,
                    )
                    AMReX.sync_julia_stream!()
                    copyto!(sc.h_mm, 1, sc.d_mm, 1, 3 * ng)
                    @inbounds for g in 1:ng
                        b = (g - 1) * 3
                        sc.h_mm[b + 1] < loc_par_min && (loc_par_min = sc.h_mm[b + 1])
                        sc.h_mm[b + 2] > loc_par_max && (loc_par_max = sc.h_mm[b + 2])
                        sc.h_mm[b + 3] > loc_perp_max && (loc_perp_max = sc.h_mm[b + 3])
                    end
                end
            end
        end
    end

    par_lo, par_hi = LP._resolve_bin_bounds(
        loc_par_min, loc_par_max,
        vpar_range === nothing ? nothing : vpar_range[1],
        vpar_range === nothing ? nothing : vpar_range[2],
    )
    perp_lo, perp_hi = LP._resolve_bin_bounds(
        0.0, loc_perp_max,
        vperp_range === nothing ? 0.0 : vperp_range[1],
        vperp_range === nothing ? nothing : vperp_range[2];
        default_lo = 0.0, default_hi = 1.0,
    )
    inv_dpar = npar / (par_hi - par_lo)
    inv_dperp = nperp / (perp_hi - perp_lo)
    buf = zeros(Float64, ncells + 1)

    _with_ext_stream(; sync_on_exit = true) do
        fill!(view(sc.d_hist, 1:(ncells + 1)), 0.0)
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            B_mf = node_B[lev + 1]
            AMReX.each_fab(B_mf) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                soa = AMReX.device_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                B_arr = AMReX.device_array4(B_mf, mfi)
                _vdf_par_perp_bin_kernel!(backend, 256)(
                    sc.d_hist, soa, B_arr, np, plo, inv_dx,
                    par_lo, par_hi, inv_dpar, npar,
                    perp_lo, perp_hi, inv_dperp, nperp, ncells,
                    relativistic, is_fake_2d, region, has_reg; ndrange = np,
                )
            end
        end
        AMReX.sync_julia_stream!()
        copyto!(buf, 1, sc.d_hist, 1, ncells + 1)
    end

    AMReX.parallel_nprocs() > 1 && AMReX.parallel_reduce_sum_real_vec!(buf)
    hist = reshape(buf[1:ncells], npar, nperp)
    weight_sum = buf[ncells + 1]
    vpar_edges = collect(range(par_lo, par_hi; length = npar + 1))
    vperp_edges = collect(range(perp_lo, perp_hi; length = nperp + 1))
    vpar_centers = Float64[(vpar_edges[i] + vpar_edges[i + 1]) * 0.5 for i in 1:npar]
    vperp_centers = Float64[(vperp_edges[j] + vperp_edges[j + 1]) * 0.5 for j in 1:nperp]
    if normalize && weight_sum > 0.0
        dvpar = (par_hi - par_lo) / npar
        dvperp = (perp_hi - perp_lo) / nperp
        hist ./= (weight_sum * dvpar * dvperp)
    end
    return (vpar_centers, vperp_centers, vpar_edges, vperp_edges, hist, weight_sum)
end

@kernel function _sample_virtual_satellite_kernel!(
        d_sat, @Const(d_B), @Const(d_E), @Const(d_M), @Const(d_cs),
        @Const(ix::Int), @Const(iy::Int), @Const(iz::Int),
        @Const(x::Float64), @Const(y::Float64), @Const(z::Float64),
        @Const(plo::NTuple{3, Float64}), @Const(inv_dx::NTuple{3, Float64}),
        @Const(is_fake_2d::Bool), @Const(nf::Int),
    )
    f = @index(Global, Linear)
    @inbounds if f <= nf
        e_cs = d_cs[f]
        lx = Int(e_cs.valid_lo[1]); hx = lx + Int(e_cs.valid_dims[1]) - 1
        ly = Int(e_cs.valid_lo[2]); hy = ly + Int(e_cs.valid_dims[2]) - 1
        lz = Int(e_cs.valid_lo[3]); hz = lz + Int(e_cs.valid_dims[3]) - 1
        if (lx <= ix <= hx) && (ly <= iy <= hy) && (is_fake_2d || (lz <= iz <= hz))
            st = e_cs.arr[ix, iy, iz, 1]
            if !Bit.is_refined(st)
                B_arr = d_B[f].arr
                E_arr = d_E[f].arr
                M_arr = d_M[f].arr
                (i0, j0, k0), _, w_cic = LP.find_node_interpolation_cic(x, y, z, plo, inv_dx, is_fake_2d)
                bx, by, bz = LP.interpolate_node_vector_cic(B_arr, i0, j0, k0, w_cic, is_fake_2d)
                ex, ey, ez = LP.interpolate_node_vector_cic(E_arr, i0, j0, k0, w_cic, is_fake_2d)
                rho = LP._interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, LP.iRho_)
                mx = LP._interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, LP.iMx_)
                my = LP._interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, LP.iMy_)
                mz = LP._interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, LP.iMz_)
                pxx = LP._interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, LP.iPxx_)
                pyy = LP._interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, LP.iPyy_)
                pzz = LP._interp_node_scalar_cic(M_arr, i0, j0, k0, w_cic, is_fake_2d, LP.iPzz_)
                d_sat[1] = 1.0
                d_sat[2] = bx; d_sat[3] = by; d_sat[4] = bz
                d_sat[5] = ex; d_sat[6] = ey; d_sat[7] = ez
                d_sat[8] = rho
                d_sat[9] = mx; d_sat[10] = my; d_sat[11] = mz
                d_sat[12] = pxx; d_sat[13] = pyy; d_sat[14] = pzz
            end
        end
    end
end

function LP._gpu_sample_virtual_satellite!(
        buf::Vector{Float64}, grid::LP.PICGrid, B_mf, E_mf, M_mf, cs_mf, lev::Int,
        x::Float64, y::Float64, z::Float64,
    )::Nothing
    backend = _grid_backend(grid)
    d_sat = get(_SAT_GPU_CACHE, backend, nothing)
    if d_sat === nothing
        d_sat = KA.zeros(backend, Float64, 14)
        _SAT_GPU_CACHE[backend] = d_sat
    end

    plo = LP.prob_lo(grid, lev)
    inv_dx = LP.inv_cell_size(grid, lev)
    is_fake_2d = grid.is_fake_2d
    drx, dry, drz = grid.domain_bounds[lev + 1]
    ix = clamp(unsafe_trunc(Int, floor((x - plo[1]) * inv_dx[1])), first(drx), last(drx))
    iy = clamp(unsafe_trunc(Int, floor((y - plo[2]) * inv_dx[2])), first(dry), last(dry))
    iz = is_fake_2d ? first(drz) : clamp(unsafe_trunc(Int, floor((z - plo[3]) * inv_dx[3])), first(drz), last(drz))

    desc_B = _get_desc(B_mf)
    nf = desc_B.n_fabs
    nf == 0 && return nothing
    desc_E = _get_desc(E_mf)
    desc_M = _get_desc(M_mf)
    desc_cs = _get_desc(cs_mf)

    _with_ext_stream(; sync_on_exit = true) do
        fill!(d_sat, 0.0)
        _sample_virtual_satellite_kernel!(backend, min(64, nf))(
            d_sat, desc_B.entries, desc_E.entries, desc_M.entries, desc_cs.entries,
            ix, iy, iz, x, y, z, plo, inv_dx, is_fake_2d, nf;
            ndrange = nf,
        )
        AMReX.sync_julia_stream!()
        copyto!(buf, 1, d_sat, 1, 14)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 3. Test Particle Tracker: add / step / collect
# ---------------------------------------------------------------------------

mutable struct _TpGpuScratch{VF <: AbstractVector{Float64}}
    d_mu::VF
    h_mu::Vector{Float64}
    h_id::Vector{UInt64}
    h_px::Vector{Float64}
    h_py::Vector{Float64}
    h_pz::Vector{Float64}
    h_qp::Vector{Float64}
    h_up::Vector{Float64}
    h_vp::Vector{Float64}
    h_wp::Vector{Float64}
    cap::Int
end

function _get_tp_scratch(backend, n_needed::Int)
    sc = get(_TP_GPU_CACHE, backend, nothing)
    if sc === nothing
        cap = max(n_needed, 64)
        sc = _TpGpuScratch(
            KA.zeros(backend, Float64, cap),
            Vector{Float64}(undef, cap),
            Vector{UInt64}(undef, cap),
            Vector{Float64}(undef, cap), Vector{Float64}(undef, cap), Vector{Float64}(undef, cap),
            Vector{Float64}(undef, cap),
            Vector{Float64}(undef, cap), Vector{Float64}(undef, cap), Vector{Float64}(undef, cap),
            cap,
        )
        _TP_GPU_CACHE[backend] = sc
        return sc
    end
    sc = sc::_TpGpuScratch
    if sc.cap < n_needed
        sc.d_mu = KA.zeros(backend, Float64, n_needed)
        resize!(sc.h_mu, n_needed); resize!(sc.h_id, n_needed)
        resize!(sc.h_px, n_needed); resize!(sc.h_py, n_needed); resize!(sc.h_pz, n_needed)
        resize!(sc.h_qp, n_needed)
        resize!(sc.h_up, n_needed); resize!(sc.h_vp, n_needed); resize!(sc.h_wp, n_needed)
        sc.cap = n_needed
    end
    return sc
end

function LP._gpu_add_test_particles!(
        tracker::LP.TestParticleTracker,
        positions::Vector{NTuple{3, Float64}},
        velocities::Vector{NTuple{3, Float64}},
        weights,
    )::Vector{Int64}
    n_add = length(positions)
    my_rank = Int(AMReX.mpi_rank())
    backend = _grid_backend(tracker.grid)
    is_f2d = tracker.grid.is_fake_2d

    added_ids = Vector{Int64}(undef, n_add)
    idcpu_h = Vector{UInt64}(undef, n_add)
    px_h = Vector{Float64}(undef, n_add)
    py_h = Vector{Float64}(undef, n_add)
    pz_h = Vector{Float64}(undef, n_add)
    qp_h = Vector{Float64}(undef, n_add)
    up_h = Vector{Float64}(undef, n_add)
    vp_h = Vector{Float64}(undef, n_add)
    wp_h = Vector{Float64}(undef, n_add)
    sup_h = fill(Int32(1), n_add)

    @inbounds for k in 1:n_add
        pid = tracker.next_id
        tracker.next_id += 1
        added_ids[k] = pid
        idcpu_h[k] = AMReX.pack_idcpu(pid, my_rank)
        px_h[k] = positions[k][1]
        py_h[k] = positions[k][2]
        pz_h[k] = is_f2d ? 0.0 : positions[k][3]
        qp_h[k] = weights === nothing ? 1.0 : weights[k]
        up_h[k] = velocities[k][1]
        vp_h[k] = velocities[k][2]
        wp_h[k] = velocities[k][3]

        if tracker.record_history
            tracker.trajectories[pid] = [
                LP.TestParticleState(
                    tracker.time,
                    positions[k][1], positions[k][2], positions[k][3],
                    velocities[k][1], velocities[k][2], velocities[k][3],
                    0.0,
                ),
            ]
        end
    end

    _with_ext_stream(; sync_on_exit = true) do
        _upload_and_scatter_pc!(
            tracker.pc, backend, 0, 0, 0,
            idcpu_h, px_h, py_h, pz_h, qp_h, up_h, vp_h, wp_h, sup_h,
        )
    end
    AMReX.redistribute!(tracker.pc)
    return added_ids
end

@kernel function _step_test_particles_kernel!(
        soa, @Const(np::Int),
        @Const(E_arr), @Const(B_arr), @Const(has_E::Bool), @Const(has_B::Bool),
        @Const(E_fn), @Const(B_fn), @Const(has_E_fn::Bool), @Const(has_B_fn::Bool),
        @Const(plo::NTuple{3, Float64}), @Const(phi::NTuple{3, Float64}), @Const(inv_dx::NTuple{3, Float64}),
        @Const(dt::Float64), @Const(qdto2mc::Float64), @Const(t_eval::Float64),
        @Const(mass::Float64), @Const(relativistic::Bool), @Const(is_fake_2d::Bool),
        @Const(is_per::NTuple{3, Bool}), @Const(use_body::Bool),
        @Const(bcenter::NTuple{3, Float64}), @Const(brad2::Float64),
        @Const(bshape::BS), @Const(bblo::NTuple{3, Float64}), @Const(bbhi::NTuple{3, Float64}),
        @Const(pbc::LP.ParticleBCConfig), @Const(record_history::Bool), d_mu,
    ) where {BS <: Union{Nothing, LP.AbstractGeoShape}}
    p = @index(Global, Linear)
    @inbounds if p <= np
        if AMReX.is_valid_idcpu(soa.idcpu[p])
            PT = eltype(soa.px)
            xp = Float64(soa.px[p]); yp = Float64(soa.py[p]); zp = Float64(soa.pz[p])
            ux = Float64(soa.real[LP.iup_][p]); uy = Float64(soa.real[LP.ivp_][p]); uz = Float64(soa.real[LP.iwp_][p])

            ex, ey, ez = 0.0, 0.0, 0.0
            bx, by, bz = 0.0, 0.0, 0.0
            if E_arr !== nothing || B_arr !== nothing
                (i0, j0, k0), _, weights = LP.find_node_interpolation_cic(
                    xp, yp, is_fake_2d ? 0.0 : zp, plo, inv_dx, is_fake_2d,
                )
                if E_arr !== nothing
                    gex, gey, gez = LP.interpolate_node_vector_cic(E_arr, i0, j0, k0, weights, is_fake_2d)
                    ex += gex; ey += gey; ez += gez
                end
                if B_arr !== nothing
                    gbx, gby, gbz = LP.interpolate_node_vector_cic(B_arr, i0, j0, k0, weights, is_fake_2d)
                    bx += gbx; by += gby; bz += gbz
                end
            end
            if E_fn !== nothing
                aex, aey, aez = E_fn(xp, yp, zp, t_eval)
                ex += aex; ey += aey; ez += aez
            end
            if B_fn !== nothing
                abx, aby, abz = B_fn(xp, yp, zp, t_eval)
                bx += abx; by += aby; bz += abz
            end

            unp1, vnp1, wnp1 = if relativistic
                LP.boris_push_relativistic(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc)
            else
                LP.boris_push_nonrelativistic(ux, uy, uz, ex, ey, ez, bx, by, bz, qdto2mc)
            end

            x_new = xp + unp1 * dt
            y_new = yp + vnp1 * dt
            z_new = is_fake_2d ? 0.0 : (zp + wnp1 * dt)

            soa.real[LP.iup_][p] = unp1
            soa.real[LP.ivp_][p] = vnp1
            soa.real[LP.iwp_][p] = wnp1
            soa.px[p] = x_new
            soa.py[p] = y_new
            soa.pz[p] = z_new

            absorbed = false
            if use_body
                zb = is_fake_2d ? bcenter[3] : z_new
                if LP._point_inside_body(x_new, y_new, zb, bcenter, brad2, bshape, bblo, bbhi, is_fake_2d)
                    soa.idcpu[p] = AMReX.make_invalid_idcpu(soa.idcpu[p])
                    absorbed = true
                end
            end
            if !absorbed
                LP.apply_particle_domain_bc!(
                    soa.px, soa.py, soa.pz,
                    soa.real[LP.iup_], soa.real[LP.ivp_], soa.real[LP.iwp_],
                    soa.idcpu, p, PT.(plo), PT.(phi), is_per, pbc, is_fake_2d,
                )
                if record_history && AMReX.is_valid_idcpu(soa.idcpu[p])
                    d_mu[p] = LP.calc_magnetic_moment(
                        mass, unp1, vnp1, wnp1, bx, by, bz; relativistic = relativistic,
                    )
                end
            end
        end
    end
end

function LP._gpu_step_test_particles!(
        tracker::LP.TestParticleTracker, dt::Float64,
        node_E, node_B, E_fn, B_fn,
    )::Nothing
    grid = tracker.grid
    backend = _grid_backend(grid)
    nlev = LP.n_levels(grid)
    qdto2mc = tracker.qom * 0.5 * dt
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    body_radius = grid.config.body_radius
    brad2 = body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    bshape = grid.body_shape_eff
    t_eval = tracker.time + 0.5 * dt
    t_new = tracker.time + dt
    has_E = node_E !== nothing
    has_B = node_B !== nothing
    has_E_fn = E_fn !== nothing
    has_B_fn = B_fn !== nothing
    mass = tracker.mass
    relativistic = tracker.relativistic
    pbc = tracker.pbc
    record_history = tracker.record_history
    trajectories = tracker.trajectories

    can_gpu = (!has_E_fn || isbitstype(typeof(E_fn))) &&
        (!has_B_fn || isbitstype(typeof(B_fn))) &&
        (!use_body || _can_adapt_body_shape(bshape))

    if !can_gpu
        dummy_arr = AMReX.Array4View{_FT}(Ptr{_FT}(C_NULL), (0, 0, 0), (0, 0, 0, 0))
        _with_ext_stream(; sync_on_exit = true) do
            for lev in 0:(nlev - 1)
                plo = LP.prob_lo(grid, lev)
                phi = LP.prob_hi(grid, lev)
                dx = LP.cell_size(grid, lev)
                dx_min = is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
                inv_dx = LP.inv_cell_size(grid, lev)
                cs = grid.cell_status[lev + 1]
                host_E = if has_E
                    mf = node_E[lev + 1]
                    AMReX.is_host_accessible(mf) ? mf : AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf), mf; nghost = -1, sync = true)
                else
                    nothing
                end
                host_B = if has_B
                    mf = node_B[lev + 1]
                    AMReX.is_host_accessible(mf) ? mf : AMReX.copy_mf_to_host!(AMReX.pinned_multifab(mf), mf; nghost = -1, sync = true)
                else
                    nothing
                end
                AMReX.each_fab(cs) do mfi, _, _
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(tracker.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && return nothing
                    sc = _get_tp_scratch(backend, np)
                    _download_tile_soa!(
                        sc.h_id, sc.h_px, sc.h_py, sc.h_pz, sc.h_qp, sc.h_up, sc.h_vp, sc.h_wp,
                        tracker.pc, backend, lev, gidx, tidx, np,
                    )
                    E_arr = has_E ? AMReX.array4(host_E, mfi) : dummy_arr
                    B_arr = has_B ? AMReX.array4(host_B, mfi) : dummy_arr
                    LP._step_test_particles_tile!(
                        view(sc.h_id, 1:np), view(sc.h_px, 1:np), view(sc.h_py, 1:np), view(sc.h_pz, 1:np),
                        view(sc.h_up, 1:np), view(sc.h_vp, 1:np), view(sc.h_wp, 1:np), np,
                        E_arr, B_arr, has_E, has_B, E_fn, B_fn,
                        plo, phi, inv_dx, dt, qdto2mc, t_eval, t_new,
                        mass, relativistic, is_fake_2d, is_per,
                        use_body, bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                        pbc, record_history, trajectories,
                    )
                    _upload_tile_soa!(
                        tracker.pc, backend, lev, gidx, tidx, np,
                        sc.h_id, sc.h_px, sc.h_py, sc.h_pz, sc.h_qp, sc.h_up, sc.h_vp, sc.h_wp,
                    )
                end
            end
        end
        AMReX.redistribute!(tracker.pc)
        tracker.time = t_new
        tracker.step += 1
        return nothing
    end

    bshape_dev = use_body ? _adapt_body_shape(backend, bshape) : nothing
    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(nlev - 1)
            plo = LP.prob_lo(grid, lev)
            phi = LP.prob_hi(grid, lev)
            inv_dx = LP.inv_cell_size(grid, lev)
            cs = grid.cell_status[lev + 1]
            AMReX.each_fab(cs) do mfi, _, _
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(tracker.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                sc = _get_tp_scratch(backend, np)
                soa = AMReX.device_soa_views(tracker.pc, lev, gidx, tidx, Val(4), Val(0))
                E_arg = has_E ? AMReX.device_array4(node_E[lev + 1], mfi) : nothing
                B_arg = has_B ? AMReX.device_array4(node_B[lev + 1], mfi) : nothing
                _step_test_particles_kernel!(backend, 256)(
                    soa, np, E_arg, B_arg, has_E, has_B, E_fn, B_fn, has_E_fn, has_B_fn,
                    plo, phi, inv_dx, dt, qdto2mc, t_eval,
                    mass, relativistic, is_fake_2d, is_per,
                    use_body, bcenter, brad2, bshape_dev, bblo, bbhi,
                    pbc, record_history, sc.d_mu;
                    ndrange = np,
                )
                if record_history
                    _download_tile_soa!(
                        sc.h_id, sc.h_px, sc.h_py, sc.h_pz, sc.h_qp, sc.h_up, sc.h_vp, sc.h_wp,
                        tracker.pc, backend, lev, gidx, tidx, np,
                    )
                    copyto!(sc.h_mu, 1, sc.d_mu, 1, np)
                    @inbounds for p in 1:np
                        if AMReX.is_valid_idcpu(sc.h_id[p])
                            pid = AMReX.unpack_id(sc.h_id[p])
                            hist = get!(Vector{LP.TestParticleState}, trajectories, pid)
                            push!(
                                hist, LP.TestParticleState(
                                    t_new, sc.h_px[p], sc.h_py[p], sc.h_pz[p],
                                    sc.h_up[p], sc.h_vp[p], sc.h_wp[p], sc.h_mu[p],
                                )
                            )
                        end
                    end
                end
            end
        end
    end
    AMReX.redistribute!(tracker.pc)
    tracker.time = t_new
    tracker.step += 1
    return nothing
end

function LP._gpu_collect_test_particles!(
        positions::Vector{NTuple{3, Float64}},
        velocities::Vector{NTuple{3, Float64}},
        weights::Vector{Float64},
        sp::LP.PicParticles, grid::LP.PICGrid, region, stride::Int, max_particles::Int,
    )::Nothing
    backend = _grid_backend(grid)
    seen_loc = 0
    _with_ext_stream(; sync_on_exit = true) do
        for lev in 0:(LP.n_levels(grid) - 1)
            AMReX.each_fab(grid.cell_status[lev + 1]) do mfi, _, _
                length(positions) >= max_particles && return nothing
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return nothing
                idv, pxv, pyv, pzv, qpv, upv, vpv, wpv = _copy_tile_soa_host(sp.pc, backend, lev, gidx, tidx, np)
                @inbounds for p in 1:np
                    length(positions) >= max_particles && break
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    x, y, z = pxv[p], pyv[p], pzv[p]
                    if region !== nothing && !LP.contains_point(region, x, y, z)
                        continue
                    end
                    seen_loc += 1
                    if (seen_loc - 1) % stride == 0
                        push!(positions, (x, y, z))
                        push!(velocities, (upv[p], vpv[p], wpv[p]))
                        push!(weights, qpv[p])
                    end
                end
            end
        end
    end
    return nothing
end
