module LingXiaoPICExosphereExt

using AMReX
using Exosphere: Exosphere, ExosphereModel, NeutralComponentCode, OpticalDepth,
    ShadowCylinder, build_exosphere_model, integrate_exosphere_box!, n_components
using LinearAlgebra: norm
using LingXiaoBase: AbstractGeoShape, AbstractUnitSystem, Bit, to_code
using LingXiaoPIC: LingXiaoPIC, NeutralComponent, PICGrid, ReactionSet, _cic_scalar,
    _impact_rate, _point_inside_body, _species_of, _vec3, allocate_node_mf, cell_size,
    find_node_interpolation_cic, geometry, inv_cell_size, iMx_, iMy_, iMz_, iPxx_, iPyy_,
    iPzz_, iRho_, n_levels, prob_lo
using StaticArrays: SVector

function LingXiaoPIC.to_config(us::AbstractUnitSystem, c::NeutralComponent)::NeutralComponentCode
    H = c.H === nothing ? 0.0 : to_code(us, :length, c.H)
    T0 = to_code(us, :temperature, c.T)
    return NeutralComponentCode(
        c.profile, to_code(us, :number_density, c.n0), H, c.k, T0, c.name,
    )
end

function LingXiaoPIC.shadow_cylinder(
        us::AbstractUnitSystem; solar_dir, radius, half_height,
    )
    d = SVector{3, Float64}(_vec3(solar_dir))
    norm(d) > 0 || throw(ArgumentError("shadow_cylinder: solar_dir must be non-zero"))
    return ShadowCylinder(
        d / norm(d), to_code(us, :length, radius), to_code(us, :length, half_height),
    )
end

function LingXiaoPIC.optical_depth(
        us::AbstractUnitSystem; cross_sections, solar_dir, scale_heights = nothing,
        chapman::Bool = false, min_production = nothing, tau_floor::Real = 6.0e-3,
        tau_cutoff::Real = 11.5, cos_sza_floor::Real = 5.0e-4,
        chapman_tau_max::Real = 13.8, chapman_component = nothing,
    )
    σ = Float64[to_code(us, :cross_section, s) for s in cross_sections]
    H = scale_heights === nothing ? fill(-1.0, length(σ)) :
        Float64[h === nothing ? -1.0 : to_code(us, :length, h) for h in scale_heights]
    return OpticalDepth(
        ;
        cross_sections = σ,
        solar_dir = _vec3(solar_dir),
        scale_heights = H,
        chapman = chapman,
        min_production = min_production,
        tau_floor = tau_floor,
        tau_cutoff = tau_cutoff,
        cos_sza_floor = cos_sza_floor,
        chapman_tau_max = chapman_tau_max,
        chapman_component = chapman_component,
    )
end

function LingXiaoPIC.exosphere(
        us::AbstractUnitSystem; planet_radius, components, center = (0.0, 0.0, 0.0),
        shadow::Union{Nothing, ShadowCylinder} = nothing,
        optical_depth::Union{Nothing, OpticalDepth} = nothing,
        inner_radius = nothing, photochem_radius = nothing,
    )
    comps = NeutralComponentCode[LingXiaoPIC.to_config(us, c) for c in components]
    return build_exosphere_model(
        ;
        planet_radius = to_code(us, :length, planet_radius),
        components = comps,
        center = to_code(us, :length, _vec3(center)),
        shadow = shadow,
        optical_depth = optical_depth,
        inner_radius = inner_radius === nothing ? 0.0 : to_code(us, :length, inner_radius),
        photochem_radius = photochem_radius === nothing ? 0.0 : to_code(us, :length, photochem_radius),
    )
end

function LingXiaoPIC.build_neutral_average(grid::PICGrid, exo::ExosphereModel)
    nC = n_components(exo)
    out = [allocate_node_mf(grid, l, 3nC + 1) for l in 0:(n_levels(grid) - 1)]
    rcut = max(exo.inner_radius, exo.Rp)
    rprod = max(rcut, exo.photochem_radius)
    sumN = zeros(nC); sumNA = zeros(nC); prodN = zeros(nC); prodNA = zeros(nC)
    dN = zeros(nC); dNA = zeros(nC)
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        ndimf = grid.is_fake_2d ? 2 : 3
        hbox = SVector{3, Float64}(ntuple(d -> d <= ndimf ? dx[d] : 0.0, 3))
        vbox = prod(hbox[1:ndimf])
        dom = AMReX.domain(geometry(grid, lev))
        rxd, ryd, rzd = AMReX.bounds(dom)
        nhi = (last(rxd) + 1, last(ryd) + 1, last(rzd) + 1)
        fill_mf = grid.is_gpu ? AMReX.pinned_multifab(out[lev + 1]; nghost = 0) : out[lev + 1]
        AMReX.each_fab(fill_mf) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            for k in rz, j in ry, i in rx
                idx = (i, j, k)
                idx = ntuple(d -> (grid.config.is_periodic[d] && idx[d] == nhi[d]) ? 0 : idx[d], 3)
                cvec = SVector{3, Float64}(ntuple(d -> d <= ndimf ? plo[d] + idx[d] * dx[d] - exo.center[d] : 0.0, 3))
                fill!(sumN, 0.0); fill!(sumNA, 0.0)
                vout = integrate_exosphere_box!(sumN, sumNA, exo, cvec, hbox, 0, rcut)
                vpl = vout
                if exo.inner_radius <= 0
                    vpl = vbox
                elseif rcut > exo.inner_radius
                    fill!(dN, 0.0); fill!(dNA, 0.0)
                    vpl = integrate_exosphere_box!(dN, dNA, exo, cvec, hbox, 0, exo.inner_radius)
                end
                if rprod > rcut
                    fill!(prodN, 0.0); fill!(prodNA, 0.0)
                    integrate_exosphere_box!(prodN, prodNA, exo, cvec, hbox, 0, rprod)
                else
                    prodN .= sumN
                    prodNA .= sumNA
                end
                for c in 1:nC
                    arr[i, j, k, c] = sumN[c] / vbox
                    arr[i, j, k, nC + c] = prodNA[c] / vbox
                    arr[i, j, k, 2nC + c] = prodN[c] / vbox
                end
                arr[i, j, k, 3nC + 1] = vpl / vbox
            end
        end
        if grid.is_gpu
            AMReX.copy_mf_to_device!(out[lev + 1], fill_mf; nghost = 0, sync = true)
        end
        AMReX.fill_boundary!(out[lev + 1], geometry(grid, lev))
    end
    return out
end

@noinline function _fill_neutral_average_mf!(
        fill_mf::AMReX.JlMultiFab,
        plo::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        exo::Exosphere.AbstractNeutralModel,
        use_body::Bool,
        bc::NTuple{3, Float64},
        br2::Float64,
        bshape::BS,
        bblo::NTuple{3, Float64},
        bbhi::NTuple{3, Float64},
        is_fake_2d::Bool,
        nC::Int,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    AMReX.each_fab(fill_mf) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            xn = plo[1] + i * dx[1]
            yn = plo[2] + j * dx[2]
            zn = is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
            pos = SVector{3, Float64}(xn, yn, zn)
            att = Float64(Exosphere.photo_attenuation(exo, pos))
            zb = is_fake_2d ? bc[3] : zn
            frac = (use_body && _point_inside_body(xn, yn, zb, bc, br2, bshape, bblo, bbhi, is_fake_2d)) ? 0.0 : 1.0
            for c in 1:nC
                ns = Exosphere.neutral_state(exo, pos; species = c)
                nc_val = Float64(ns.n) * frac
                arr[i, j, k, c] = nc_val
                arr[i, j, k, nC + c] = nc_val * att
                arr[i, j, k, 2nC + c] = nc_val
            end
            arr[i, j, k, 3nC + 1] = frac
        end
    end
    return nothing
end

function LingXiaoPIC.build_neutral_average(grid::PICGrid, exo::Exosphere.AbstractNeutralModel)
    nC = n_components(exo)
    out = [allocate_node_mf(grid, l, 3nC + 1) for l in 0:(n_levels(grid) - 1)]
    use_body = grid.config.use_body
    bc = grid.config.body_center
    br2 = grid.config.body_radius^2
    bshape = grid.body_shape_eff
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    is_f2d = grid.is_fake_2d
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        fill_mf = grid.is_gpu ? AMReX.pinned_multifab(out[lev + 1]; nghost = 0) : out[lev + 1]
        _fill_neutral_average_mf!(fill_mf, plo, dx, exo, use_body, bc, br2, bshape, bblo, bbhi, is_f2d, nC)
        if grid.is_gpu
            AMReX.copy_mf_to_device!(out[lev + 1], fill_mf; nghost = 0, sync = true)
        end
        AMReX.fill_boundary!(out[lev + 1], geometry(grid, lev))
    end
    return out
end

function LingXiaoPIC.build_neutral_kinematics(grid::PICGrid, exo::Exosphere.AbstractNeutralModel)
    nC = n_components(exo)
    out = [allocate_node_mf(grid, l, 4 * nC) for l in 0:(n_levels(grid) - 1)]
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        fill_mf = grid.is_gpu ? AMReX.pinned_multifab(out[lev + 1]; nghost = 0) : out[lev + 1]
        AMReX.each_fab(fill_mf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                xn = plo[1] + i * dx[1]
                yn = plo[2] + j * dx[2]
                zn = grid.is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
                pos = SVector{3, Float64}(xn, yn, zn)
                for c in 1:nC
                    ns = Exosphere.neutral_state(exo, pos; species = c)
                    base = 4 * (c - 1)
                    arr[i, j, k, base + 1] = Float64(ns.u[1])
                    arr[i, j, k, base + 2] = Float64(ns.u[2])
                    arr[i, j, k, base + 3] = Float64(ns.u[3])
                    arr[i, j, k, base + 4] = Float64(ns.T)
                end
            end
        end
        if grid.is_gpu
            AMReX.copy_mf_to_device!(out[lev + 1], fill_mf; nghost = 0, sync = true)
        end
        AMReX.fill_boundary!(out[lev + 1], geometry(grid, lev))
    end
    return out
end

@inline LingXiaoPIC._exo_n_components(exo::Exosphere.AbstractNeutralModel)::Int = Int(n_components(exo))

@inline LingXiaoPIC._exo_T0(exo::ExosphereModel) = Float64[c.T0 for c in exo.comps]
@inline function LingXiaoPIC._exo_T0(exo::Exosphere.AbstractNeutralModel)
    nC = n_components(exo)
    return Float64[Float64(Exosphere.neutral_state(exo, SVector(0.0, 0.0, 0.0); species = c).T) for c in 1:nC]
end

@inline LingXiaoPIC._exo_center(exo::ExosphereModel, ::PICGrid) = Tuple(exo.center)
@inline function LingXiaoPIC._exo_center(exo::Exosphere.AbstractNeutralModel, grid::PICGrid)
    hasproperty(exo, :grid) && hasproperty(exo.grid, :center) && return Tuple(exo.grid.center)
    return grid.config.body_center
end

@inline LingXiaoPIC._exo_is_two_way(exo::Exosphere.AbstractNeutralModel)::Bool =
    Exosphere.coupling_mode(exo) === Exosphere.TwoWayCoupling()

function LingXiaoPIC._deposit_pic_neutral_feedback!(rs::ReactionSet, sim, dt::Float64)
    exo = rs.exo
    grid = sim.grid
    nC = n_components(exo)
    nC == 0 && return nothing
    species = _species_of(sim)
    nS = length(species)
    is_fake_2d = grid.is_fake_2d
    has_cx = !isempty(rs.cx)
    has_photo = !isempty(rs.photo)
    has_impact = !isempty(rs.impact)
    eS = rs.electron_species
    mass = rs.scratch.mass
    Z = rs.scratch.Z

    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        cs = grid.cell_status[lev + 1]
        host_cs = AMReX.is_host_accessible(cs) ? cs : AMReX.copy_mf_to_host!(AMReX.pinned_imultifab(cs; nghost = 0), cs; nghost = 0, sync = true)
        host_moms = if AMReX.is_host_accessible(sim.node_plasma[1][lev + 1])
            [sim.node_plasma[s][lev + 1] for s in 1:nS]
        else
            [AMReX.copy_mf_to_host!(AMReX.pinned_multifab(sim.node_plasma[s][lev + 1]), sim.node_plasma[s][lev + 1]; nghost = -1, sync = true) for s in 1:nS]
        end
        AMReX.each_fab(host_cs) do mfi, vbx, status
            rx, ry, rz = AMReX.bounds(vbx)
            mom = [AMReX.array4(host_moms[s], mfi) for s in 1:nS]
            @inbounds for k in rz, j in ry, i in rx
                st = status[i, j, k, 1]
                Bit.is_refined(st) && continue
                Bit.is_body(st) && continue
                rs.active_only && !Bit.is_kinetic_active(st) && continue

                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                zc = is_fake_2d ? 0.0 : plo[3] + (k + 0.5) * dx[3]
                pos = SVector{3, Float64}(xc, yc, zc)
                (i0, j0, k0), _, w = find_node_interpolation_cic(xc, yc, zc, plo, inv_dx, is_fake_2d)

                ne = 0.0
                for s in 1:nS
                    rho_s = _cic_scalar(mom[s], i0, j0, k0, w, iRho_, is_fake_2d)
                    if Z[s] > 0 && rho_s > 0.0
                        ne += Z[s] * (rho_s / mass[s])
                    elseif s == eS && rho_s > 0.0
                        ne = rho_s / mass[s]
                    end
                end
                Te = if eS > 0
                    rho_e = _cic_scalar(mom[eS], i0, j0, k0, w, iRho_, is_fake_2d)
                    ne_loc = rho_e > 0 ? rho_e / mass[eS] : 0.0
                    pe_loc = (
                        _cic_scalar(mom[eS], i0, j0, k0, w, iPxx_, is_fake_2d) +
                            _cic_scalar(mom[eS], i0, j0, k0, w, iPyy_, is_fake_2d) +
                            _cic_scalar(mom[eS], i0, j0, k0, w, iPzz_, is_fake_2d)
                    ) / 3
                    ne_loc > 0 ? max(pe_loc, 0.0) / ne_loc : rs.hybrid_Te
                else
                    rs.hybrid_Te
                end

                att = Float64(Exosphere.photo_attenuation(exo, pos))
                for c in 1:nC
                    ns_c = Exosphere.neutral_state(exo, pos; species = c)
                    dens = Float64(ns_c.n)
                    dens <= 0.0 && continue
                    m_n = Float64(Exosphere.species_mass(exo, c))
                    un = SVector{3, Float64}(ns_c.u[1], ns_c.u[2], ns_c.u[3])
                    Tn = Float64(ns_c.T)
                    un2 = un[1]^2 + un[2]^2 + un[3]^2

                    Sion = 0.0
                    has_photo && (Sion += rs.photo[c] * dens * att)
                    has_impact && (Sion += _impact_rate(rs.impact[c], ne, Te) * dens)
                    dn_tot = -Sion
                    dmom_tot = -(m_n * Sion) * un
                    dE_tot = -Sion * (0.5 * m_n * un2 + 1.5 * Tn)

                    if has_cx
                        for s in 1:nS
                            (Z[s] > 0) || continue
                            rho_s = _cic_scalar(mom[s], i0, j0, k0, w, iRho_, is_fake_2d)
                            rho_s <= 0.0 && continue
                            n_s = rho_s / mass[s]
                            ux_s = _cic_scalar(mom[s], i0, j0, k0, w, iMx_, is_fake_2d) / rho_s
                            uy_s = _cic_scalar(mom[s], i0, j0, k0, w, iMy_, is_fake_2d) / rho_s
                            uz_s = _cic_scalar(mom[s], i0, j0, k0, w, iMz_, is_fake_2d) / rho_s
                            us2 = ux_s^2 + uy_s^2 + uz_s^2
                            ps = (
                                _cic_scalar(mom[s], i0, j0, k0, w, iPxx_, is_fake_2d) +
                                    _cic_scalar(mom[s], i0, j0, k0, w, iPyy_, is_fake_2d) +
                                    _cic_scalar(mom[s], i0, j0, k0, w, iPzz_, is_fake_2d)
                            ) / 3
                            Ts = max(ps, 0.0) / n_s
                            um_s = sqrt(us2)
                            rcx = dens * n_s * rs.cx[c, s] * um_s
                            u_vec_s = SVector{3, Float64}(ux_s, uy_s, uz_s)
                            dmom_tot += rcx * (mass[s] * u_vec_s - m_n * un)
                            dE_tot += rcx * ((0.5 * mass[s] * us2 + 1.5 * Ts) - (0.5 * m_n * un2 + 1.5 * Tn))
                        end
                    end

                    Exosphere.deposit_neutral_source!(
                        exo, pos, Exosphere.MomentSource(dn_tot, dmom_tot, dE_tot), c,
                    )
                end
            end
        end
    end
    return nothing
end

end # module LingXiaoPICExosphereExt
