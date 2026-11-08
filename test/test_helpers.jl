# Shared in-memory diagnostics and physics validators for FLEKS.jl tests
# (Ported from C++ FLEKS tests/_shared/validators.py, hybrid.py, and hyper_resistivity/validate.py)

struct EnergyLogEntry
    step::Int
    time::Float64
    Etot::Float64
    Eb::Float64
    Ee::Float64
    Epart::Float64
    n_particles::Int64
end

function record_hybrid_diag(sim::HybridSimulation, t::Float64 = sim.time)::EnergyLogEntry
    grid = sim.grid
    eb = calc_B_energy(grid, sim.center_B)
    ee = calc_E_energy(grid, sim.node_E)
    ep = sim.total_plasma_energy
    etot = eb + ep
    np = sum((AMReX.total_number_of_particles(sp.pc) for sp in sim.species); init = Int64(0))
    return EnergyLogEntry(sim.step, t, etot, eb, ee, ep, np)
end

function record_implicit_diag(sim::ImplicitPICSimulation, t::Float64 = sim.time)::EnergyLogEntry
    grid = sim.grid
    eb = calc_B_energy(grid, sim.center_B)
    ee = calc_E_energy(grid, sim.node_E)
    ep = sim.total_plasma_energy
    etot = eb + ee + ep
    np = sum((AMReX.total_number_of_particles(sp.pc) for sp in sim.species); init = Int64(0))
    return EnergyLogEntry(sim.step, t, etot, eb, ee, ep, np)
end

"""
    validate_frozen_field(log::Vector{EnergyLogEntry}; rtol_eb=1e-3, max_ee_over_eb=1e-4, rtol_etot=1e-3)

Verify that:
1. All energies (`Etot`, `Eb`, `Ee`, `Epart`) are finite across all steps.
2. Relative magnetic energy drift `|Eb - Eb_0| / Eb_0 <= rtol_eb`.
3. Electric energy ratio `Ee / Eb_0 <= max_ee_over_eb` (field is genuinely frozen).
4. Relative total energy drift `|Etot - Etot_0| / Etot_0 <= rtol_etot`.
"""
function validate_frozen_field(
        log::Vector{EnergyLogEntry};
        rtol_eb::Float64 = 1.0e-3,
        max_ee_over_eb::Float64 = 1.0e-4,
        rtol_etot::Float64 = 1.0e-3
    )
    if length(log) < 2
        return (passed = false, rel_eb = Inf, ee_ratio = Inf, rel_etot = Inf)
    end
    eb0 = log[1].Eb
    e0 = log[1].Etot
    if !(isfinite(eb0) && eb0 > 0.0 && isfinite(e0) && e0 > 0.0)
        return (passed = false, rel_eb = Inf, ee_ratio = Inf, rel_etot = Inf)
    end
    max_rel_eb = 0.0
    max_ee_ratio = 0.0
    max_rel_etot = 0.0
    for entry in log
        if !(isfinite(entry.Etot) && isfinite(entry.Eb) && isfinite(entry.Ee) && isfinite(entry.Epart))
            return (passed = false, rel_eb = Inf, ee_ratio = Inf, rel_etot = Inf)
        end
        max_rel_eb = max(max_rel_eb, abs(entry.Eb - eb0) / eb0)
        max_ee_ratio = max(max_ee_ratio, entry.Ee / eb0)
        max_rel_etot = max(max_rel_etot, abs(entry.Etot - e0) / e0)
    end
    ok = (max_rel_eb <= rtol_eb) && (max_ee_ratio <= max_ee_over_eb) && (max_rel_etot <= rtol_etot)
    return (passed = ok, rel_eb = max_rel_eb, ee_ratio = max_ee_ratio, rel_etot = max_rel_etot)
end

"""
    validate_energy_conservation(log::Vector{EnergyLogEntry}; rtol::Float64=1e-3, check_particles::Bool=true)

Verify finite energies, total energy drift `|Etot - Etot_0| / Etot_0 <= rtol` at every recorded step,
and optionally exact macroparticle count conservation.
"""
function validate_energy_conservation(
        log::Vector{EnergyLogEntry};
        rtol::Float64 = 1.0e-3,
        check_particles::Bool = true
    )
    if length(log) < 2
        return (passed = false, rel_etot = Inf)
    end
    e0 = log[1].Etot
    np0 = log[1].n_particles
    if !(isfinite(e0) && e0 > 0.0)
        return (passed = false, rel_etot = Inf)
    end
    max_rel = 0.0
    for entry in log
        if !(isfinite(entry.Etot) && isfinite(entry.Eb) && isfinite(entry.Ee) && isfinite(entry.Epart))
            return (passed = false, rel_etot = Inf)
        end
        max_rel = max(max_rel, abs(entry.Etot - e0) / e0)
        if check_particles && entry.n_particles != np0
            return (passed = false, rel_etot = max_rel)
        end
    end
    return (passed = (max_rel <= rtol), rel_etot = max_rel)
end

"""
    fit_exponential_decay(times, amps) -> (gamma, max_res, r2)

Fit amplitude decay rate `gamma` where `A(t) = A_0 * exp(-gamma * t)`.
"""
function fit_exponential_decay(
        times::AbstractVector{Float64},
        amps::AbstractVector{Float64}
    )
    n = length(times)
    @assert n == length(amps) && n >= 2
    y = [log(max(v, 1.0e-300)) for v in amps]
    t_mean = sum(times) / n
    y_mean = sum(y) / n
    s_tt = sum((t - t_mean)^2 for t in times)
    s_yy = sum((yi - y_mean)^2 for yi in y)
    s_ty = sum((times[i] - t_mean) * (y[i] - y_mean) for i in 1:n)
    slope = s_ty / s_tt
    gamma = -slope
    intercept = y_mean - slope * t_mean
    ss_res = sum((y[i] - (intercept + slope * times[i]))^2 for i in 1:n)
    max_res = maximum(abs(y[i] - (intercept + slope * times[i])) for i in 1:n)
    r2 = s_yy > 0.0 ? (1.0 - ss_res / s_yy) : 1.0
    return (gamma = gamma, max_res = max_res, r2 = r2)
end

"""
    measure_transverse_fourier_mode(grid::FLEKSGrid, mf_B::AMReX.JlMultiFab, k_wave::Real; lev::Int=0) -> ComplexF64

Compute the complex spatial Fourier coefficient `<(By + i Bz) * exp(-i k_wave * x)>` across all
owned cells on level `lev`.
"""
function measure_transverse_fourier_mode(
        grid::FLEKSGrid, mf_B::AMReX.JlMultiFab, k_wave::Real; lev::Int = 0
    )::ComplexF64
    plo = prob_lo(grid, lev)
    dx = cell_size(grid, lev)
    cs = grid.cell_status[lev + 1]
    kw = Float64(k_wave)
    acc = ComplexF64(0.0, 0.0)
    n_owned = 0
    AMReX.each_fab(mf_B) do mfi, vbx, b_arr
        s_arr = AMReX.iarray4(cs, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            if Bit.is_owner(s_arr[i, j, k, 1]) && !Bit.is_refined(s_arr[i, j, k, 1])
                x = plo[1] + (i + 0.5) * dx[1]
                by = b_arr[i, j, k, 2]
                bz = b_arr[i, j, k, 3]
                acc += ComplexF64(by, bz) * cis(-kw * x)
                n_owned += 1
            end
        end
    end
    return n_owned > 0 ? (acc / n_owned) : ComplexF64(0.0, 0.0)
end

measure_transverse_fourier_mode(mf_B::AMReX.JlMultiFab, grid::FLEKSGrid, k_wave::Real; lev::Int = 0) =
    measure_transverse_fourier_mode(grid, mf_B, k_wave; lev = lev)

"""
    measure_phase_frequency(times::AbstractVector{Float64}, modes::AbstractVector{ComplexF64}) -> Float64

Unwrap the phase of complex Fourier mode history `modes(t)` and return the least-squares angular frequency `|ω|`.
"""
function measure_phase_frequency(
        times::AbstractVector{Float64},
        modes::AbstractVector{ComplexF64}
    )::Float64
    n = length(times)
    @assert n == length(modes) && n >= 3
    phases = Vector{Float64}(undef, n)
    phases[1] = angle(modes[1])
    for i in 2:n
        dphi = angle(modes[i]) - phases[i - 1]
        phases[i] = phases[i - 1] + dphi - 2π * round(dphi / (2π))
    end
    t_mean = sum(times) / n
    p_mean = sum(phases) / n
    s_tt = sum((t - t_mean)^2 for t in times)
    s_tp = sum((times[i] - t_mean) * (phases[i] - p_mean) for i in 1:n)
    return abs(s_tp / s_tt)
end

"""
    max_node_div_B(mf_B::AMReX.JlMultiFab, grid::FLEKSGrid; lev::Int=0) -> Float64

Compute `max |div_center_to_node(B)|` on owned interior nodes of level `lev`.
"""
function max_node_div_B(
        mf_B::AMReX.JlMultiFab, grid::FLEKSGrid; lev::Int = 0
    )::Float64
    nDivB = allocate_node_mf(grid, lev, 1)
    div_center_to_node!(mf_B, nDivB, inv_cell_size(grid, lev); is_fake_2d = grid.is_fake_2d)
    ns = grid.node_status[lev + 1]
    max_d = 0.0
    AMReX.each_fab(nDivB) do mfi, vbx, d_arr
        s_arr = AMReX.iarray4(ns, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for k in rz, j in ry, i in rx
            st = s_arr[i, j, k, 1]
            if Bit.is_owner(st) && !Bit.is_domain_edge(st) && !Bit.is_domain_boundary(st)
                max_d = max(max_d, abs(d_arr[i, j, k, 1]))
            end
        end
    end
    return max_d
end

max_node_div_B(grid::FLEKSGrid, center_B::AbstractVector{<:AMReX.JlMultiFab}; lev::Int = 0) =
    max_node_div_B(center_B[lev + 1], grid; lev = lev)

"""
    total_particle_invariants(sp::PicParticles, grid::FLEKSGrid) -> (mass, px, py, pz, ke)

Compute total mass weight `mass`, momentum `(px, py, pz)`, and kinetic energy `ke` across all levels.
"""
function total_particle_invariants(sp::PicParticles, grid::FLEKSGrid)
    Q = 0.0
    Px, Py, Pz = 0.0, 0.0, 0.0
    K = 0.0
    for lev in 0:(n_levels(grid) - 1)
        AMReX.each_particle_tile(sp.pc, lev) do pti
            np = Int(AMReX.num_particles(pti))
            idv = AMReX.idcpu_vec(pti)
            qpv = AMReX.real_vec(pti, iqp_)
            upv = AMReX.real_vec(pti, iup_)
            vpv = AMReX.real_vec(pti, ivp_)
            wpv = AMReX.real_vec(pti, iwp_)
            for p in 1:np
                if AMReX.is_valid_idcpu(idv[p])
                    m = abs(qpv[p]) * sp.mass / max(abs(sp.charge), 1.0e-30)
                    u, v, w = upv[p], vpv[p], wpv[p]
                    Q += m
                    Px += m * u
                    Py += m * v
                    Pz += m * w
                    K += 0.5 * m * (u * u + v * v + w * w)
                end
            end
        end
    end
    return (mass = Q, px = Px, py = Py, pz = Pz, ke = K)
end

function total_particle_invariants(species::AbstractVector{PicParticles}, grid::FLEKSGrid)
    Q = 0.0
    Px, Py, Pz = 0.0, 0.0, 0.0
    K = 0.0
    for sp in species
        inv_sp = total_particle_invariants(sp, grid)
        Q += inv_sp.mass
        Px += inv_sp.px
        Py += inv_sp.py
        Pz += inv_sp.pz
        K += inv_sp.ke
    end
    return (mass = Q, px = Px, py = Py, pz = Pz, ke = K)
end
