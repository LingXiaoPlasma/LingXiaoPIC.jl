# Full Implicit PIC Solver (θ-Scheme + Matrix-Free Krylov.jl GMRES/BiCGSTAB + Accurate div(E) Cleaning)
# Matching FLEKS ParticlesMassMatrix.cpp, PicFieldSolver.cpp, PicDivE.cpp, and LinearSolver.cpp

@inline function stencil_offset_to_idx(di::Int, dj::Int, dk::Int, is_fake_2d::Bool)::Int
    # Maps (di, dj, dk) in {-1, 0, 1} to 0-based stencil index:
    # Fake-2D (dk == 0): 0..8 (9 points, 81 matrix entries)
    # 3D: 0..26 (27 points, 243 matrix entries)
    if is_fake_2d
        return (dj + 1) * 3 + (di + 1)
    else
        return (dk + 1) * 9 + (dj + 1) * 3 + (di + 1)
    end
end

@inline function rotation_tensor(omx::T, omy::T, omz::T)::SMatrix{3, 3, T, 9} where {T <: AbstractFloat}
    o1 = one(T)
    omsq = omx * omx + omy * omy + omz * omz
    inv_denom = o1 / (o1 + omsq)
    r11 = (o1 + omx * omx) * inv_denom
    r21 = (-omz + omx * omy) * inv_denom
    r31 = (omy + omx * omz) * inv_denom

    r12 = (omz + omx * omy) * inv_denom
    r22 = (o1 + omy * omy) * inv_denom
    r32 = (-omx + omy * omz) * inv_denom

    r13 = (-omy + omx * omz) * inv_denom
    r23 = (omx + omy * omz) * inv_denom
    r33 = (o1 + omz * omz) * inv_denom

    return SMatrix{3, 3, T, 9}(r11, r21, r31, r12, r22, r32, r13, r23, r33)
end

# Lazily allocated workspace for Mode 2 (charge-conserving) nonlinear implicit PIC
mutable struct CCImplicitWorkspace{V <: AbstractVector{Float64}, M <: AbstractMatrix{Float64}}
    b_field::V
    x_curr::V
    res::V
    neg_res::V
    delta::V
    x_best::V
    # Anderson acceleration ring buffers
    g_curr::V
    dF_buf::M
    dG_buf::M
    f_prev::V
    g_prev::V
    x_next::V
    A_aa_buf::M
    b_aa_buf::V
    # JFNK buffers
    x_pert::V
    res_pert::V
    res0::V
    jfnk_ws::Any
end

function _krylov_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoPIC.$fn` requires `Krylov` (`using Krylov`) to load `LingXiaoPICKrylovExt`.",
        ),
    )
end

function _krylov_maxwell_solve!(args...)
    if Base.get_extension(@__MODULE__, :LingXiaoPICKrylovExt) === nothing
        _krylov_ext_missing("ImplicitPICSimulation")
    end
    throw(MethodError(_krylov_maxwell_solve!, args))
end

function _krylov_divE_solve!(args...)
    if Base.get_extension(@__MODULE__, :LingXiaoPICKrylovExt) === nothing
        _krylov_ext_missing("ImplicitPICSimulation")
    end
    throw(MethodError(_krylov_divE_solve!, args))
end

function _krylov_fgmres_solve!(args...)
    if Base.get_extension(@__MODULE__, :LingXiaoPICKrylovExt) === nothing
        _krylov_ext_missing("ImplicitPICSimulation")
    end
    throw(MethodError(_krylov_fgmres_solve!, args))
end

function CCImplicitWorkspace(ndof::Int, m_aa::Int)
    return CCImplicitWorkspace{Vector{Float64}, Matrix{Float64}}(
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Matrix{Float64}(undef, ndof, m_aa),
        Matrix{Float64}(undef, ndof, m_aa),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Matrix{Float64}(undef, m_aa, m_aa),
        Vector{Float64}(undef, m_aa),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        Vector{Float64}(undef, ndof),
        nothing
    )
end

@doc raw"""
    ImplicitPICSimulation(grid::PICGrid, species_cfgs::Vector{SpeciesConfig};
                          solver_cfg=ImplicitSolverConfig(), field_bc=FieldBCConfig(), part_bc=ParticleBCConfig())

Self-contained $\theta$-implicit full-PIC simulation state holding kinetic electron and ion
species (`PicParticles`), staggered `center_B`, `node_B`, `node_E`, `node_E_theta`, `node_J_hat`,
81/243-component nodal mass matrix `node_mm`, preallocated `Krylov.jl` GMRES/BiCGSTAB workspaces,
$\nabla\cdot\mathbf{E}$ cleaning buffers, and a `TimerOutput` profiler.
"""
# Lazily allocated cache for AMReX MLMG variable-coefficient div(E) solve
mutable struct _DivEMlmgCache
    op::AMReX.JlMLABecLaplacianAllocated
    mlmg::AMReX.JlMLMGAllocated
    face_b::Vector{NTuple{3, AMReX.JlMultiFabAllocated}}
    status_ptrs::Vector{Ptr{Cvoid}}
    max_iter::Int
    chi_floor::Float64
end

# Lazily allocated state for FLEKS-exact single-solve cell-centered centerMM div(E) cleaning
mutable struct _DivECenterMMState
    center_mm::Vector{AMReX.JlMultiFabAllocated}
    center_charge_new::Vector{AMReX.JlMultiFabAllocated}
    center_charge_old::Vector{AMReX.JlMultiFabAllocated}
    center_charge_n::Vector{AMReX.JlMultiFabAllocated}
    dive_work::Vector{AMReX.JlMultiFabAllocated}
    dive_diag::Vector{AMReX.JlMultiFabAllocated}
    dive_mask::Vector{AMReX.JliMultiFabAllocated}
    shell_cache::_DivEShellCache
    initialized_old::Bool
end

mutable struct ImplicitPICSimulation <: AbstractTimedObject
    const grid::PICGrid
    const solver_cfg::ImplicitSolverConfig
    const field_bc::FieldBCConfig
    const part_bc::ParticleBCConfig
    const units::AbstractUnitSystem
    b0::Union{Nothing, IntrinsicB0Fields}
    const species::Vector{PicParticles}

    # Electromagnetic fields per level
    center_B::Vector{AMReX.JlMultiFabAllocated}
    node_B::Vector{AMReX.JlMultiFabAllocated}
    node_E::Vector{AMReX.JlMultiFabAllocated}
    node_E_theta::Vector{AMReX.JlMultiFabAllocated}
    node_J_hat::Vector{AMReX.JlMultiFabAllocated}
    node_J_tot::Vector{AMReX.JlMultiFabAllocated}
    node_mm::Vector{AMReX.JlMultiFabAllocated}

    # Scratch MultiFabs for matrix-free Maxwell operator
    node_rhs::Vector{AMReX.JlMultiFabAllocated}
    node_matvec_in::Vector{AMReX.JlMultiFabAllocated}
    node_matvec_out::Vector{AMReX.JlMultiFabAllocated}
    center_curl_E::Vector{AMReX.JlMultiFabAllocated}
    node_curl_curl_E::Vector{AMReX.JlMultiFabAllocated}
    center_div_E::Vector{AMReX.JlMultiFabAllocated}
    node_curl_B::Vector{AMReX.JlMultiFabAllocated}
    node_smooth_E::Vector{AMReX.JlMultiFabAllocated}
    smooth_scratch3::Vector{AMReX.JlMultiFabAllocated}

    # Accurate div(E) cleaning MultiFabs per level
    center_phi::Vector{AMReX.JlMultiFabAllocated}
    center_divE_rhs::Vector{AMReX.JlMultiFabAllocated}
    center_divE_in::Vector{AMReX.JlMultiFabAllocated}
    center_divE_out::Vector{AMReX.JlMultiFabAllocated}
    node_grad_phi::Vector{AMReX.JlMultiFabAllocated}
    node_net_charge::Vector{AMReX.JlMultiFabAllocated}
    node_chi::Vector{AMReX.JlMultiFabAllocated}

    # Mode 2 (charge-conserving) time-centered B^{n+1/2} scratch MultiFabs per level
    center_B_half::Vector{AMReX.JlMultiFabAllocated}
    node_B_half::Vector{AMReX.JlMultiFabAllocated}

    # Hyperbolic div(B) cleaning scalar phi_B per level
    center_hyp_phi::Vector{AMReX.JlMultiFabAllocated}
    node_div_B::Vector{AMReX.JlMultiFabAllocated}

    # Moments per species and total
    node_plasma::Vector{Vector{AMReX.JlMultiFabAllocated}}
    const species_energy::Vector{Float64}
    total_plasma_energy::Float64

    # Preallocated Krylov & DOF workspaces
    const owned_dofs::Vector{Tuple{Int, Int, Int, Int, SMatrix{3, 3, Float64, 9}}}
    const owned_cells::Vector{NTuple{4, Int}}
    const rhs_vec::Vector{Float64}
    const sol_vec::Vector{Float64}
    const divE_rhs_vec::Vector{Float64}
    const dof_idx_ref::Base.RefValue{Int}
    const has_particles_lev::Vector{Bool}
    const lev_has_p_ref::Base.RefValue{Bool}
    const chi_floor_ref::Base.RefValue{Float64}
    gmres_ws::Any
    bicgstab_ws::Any
    divE_gmres_ws::Any
    divE_minres_ws::Any
    divE_mlmg_cache::Union{Nothing, _DivEMlmgCache}
    divE_cmm::Union{Nothing, _DivECenterMMState}
    cc_ws::Union{Nothing, CCImplicitWorkspace{Vector{Float64}, Matrix{Float64}}}

    # Lazily allocated AMR composite / co-moving / upwind stabilization workspaces
    u_bg::Union{Nothing, Vector{AMReX.JlMultiFabAllocated}}
    e_bg::Union{Nothing, Vector{AMReX.JlMultiFabAllocated}}
    node_chi_p::Union{Nothing, Vector{AMReX.JlMultiFabAllocated}}
    u_upwind_E::Union{Nothing, Vector{AMReX.JlMultiFabAllocated}}
    a_vac_upwind_B::Union{Nothing, Vector{AMReX.JlMultiFabAllocated}}
    node_emf::Union{Nothing, Vector{AMReX.JlMultiFabAllocated}}
    comp_state::Any
    relax_state::Union{Nothing, _CoveredBRelaxState}
    nodal_shell_cache::Union{Nothing, _NodalShellCache}

    # Diagnostics from most recent linear / nonlinear solve
    last_krylov_iters::Int
    last_krylov_rnorm::Float64
    last_nl_iters::Int
    last_nl_rnorm::Float64
    time::Float64
    step::Int
    ionosphere::Any
    inflow_cfg::Union{Nothing, InflowBCConfig}
    disc_bc::Union{Nothing, DiscontinuityBC}
    wave_bc::Union{Nothing, WaveBoundaryManager}
    const has_inflow_injection::Bool
    const has_open_injection::Bool
    const has_dirichlet_E_bc::Bool
    const bc_rng::MersenneTwister
    const sheath_state::Union{Nothing, BodySheathState}
    const body_reservoir::Union{Nothing, BodyReservoirConfig}
    const body_collar::Union{Nothing, BodyCollarConfig}
    const timer::TimerOutput
end

@inline function _has_conducting_wall_bc(grid::PICGrid, bc::FieldBCConfig)::Bool
    max_d = grid.is_fake_2d ? 2 : 3
    for d in 1:max_d
        if !grid.config.is_periodic[d] && (bc.lo[d] == BC_CONDUCTING || bc.hi[d] == BC_CONDUCTING)
            return true
        end
    end
    return false
end

@inline function _cond_wall_tangential_mask(
        i::Int, j::Int, k::Int,
        dlo::NTuple{3, Int}, dhi::NTuple{3, Int},
        is_per::NTuple{3, Bool}, bc::FieldBCConfig, max_d::Int,
    )::NTuple{3, Bool}
    t1 = false; t2 = false; t3 = false
    if !is_per[1] && ((bc.lo[1] == BC_CONDUCTING && i == dlo[1]) || (bc.hi[1] == BC_CONDUCTING && i == dhi[1]))
        t2 = true; t3 = true
    end
    if max_d >= 2 && !is_per[2] && ((bc.lo[2] == BC_CONDUCTING && j == dlo[2]) || (bc.hi[2] == BC_CONDUCTING && j == dhi[2]))
        t1 = true; t3 = true
    end
    if max_d >= 3 && !is_per[3] && ((bc.lo[3] == BC_CONDUCTING && k == dlo[3]) || (bc.hi[3] == BC_CONDUCTING && k == dhi[3]))
        t1 = true; t2 = true
    end
    return (t1, t2, t3)
end

@inline function _decouple_cond_wall_3x3(
        a11::Float64, a21::Float64, a31::Float64,
        a12::Float64, a22::Float64, a32::Float64,
        a13::Float64, a23::Float64, a33::Float64,
        t1::Bool, t2::Bool, t3::Bool,
    )::SMatrix{3, 3, Float64, 9}
    if t1
        a11 = 1.0; a21 = 0.0; a31 = 0.0; a12 = 0.0; a13 = 0.0
    end
    if t2
        a22 = 1.0; a12 = 0.0; a32 = 0.0; a21 = 0.0; a23 = 0.0
    end
    if t3
        a33 = 1.0; a13 = 0.0; a23 = 0.0; a31 = 0.0; a32 = 0.0
    end
    return SMatrix{3, 3, Float64, 9}(a11, a21, a31, a12, a22, a32, a13, a23, a33)
end

@inline function _mask_cond_wall_offdiag_3x3(
        A::SMatrix{3, 3, Float64, 9}, t1::Bool, t2::Bool, t3::Bool,
    )::SMatrix{3, 3, Float64, 9}
    r1 = t1 ? 0.0 : 1.0
    r2 = t2 ? 0.0 : 1.0
    r3 = t3 ? 0.0 : 1.0
    return SMatrix{3, 3, Float64, 9}(
        r1 * A[1, 1], r2 * A[2, 1], r3 * A[3, 1],
        r1 * A[1, 2], r2 * A[2, 2], r3 * A[3, 2],
        r1 * A[1, 3], r2 * A[2, 3], r3 * A[3, 3],
    )
end

function _copy_conducting_wall_Et!(
        dst::AMReX.JlMultiFab, src::AMReX.JlMultiFab, grid::PICGrid, lev::Int, bc::FieldBCConfig,
    )
    lev == 0 || return nothing
    grid.is_gpu && return _gpu_copy_conducting_wall_Et!(dst, src, grid, lev, bc)
    max_d = grid.is_fake_2d ? 2 : 3
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    AMReX.each_fab(dst) do mfi, vbx, d_arr
        s_arr = AMReX.array4(src, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        for d in 1:max_d
            grid.config.is_periodic[d] && continue
            if bc.lo[d] == BC_CONDUCTING && (dlo[d] in (d == 1 ? rx : (d == 2 ? ry : rz)))
                ir = d == 1 ? (dlo[1]:dlo[1]) : rx
                jr = d == 2 ? (dlo[2]:dlo[2]) : ry
                kr = d == 3 ? (dlo[3]:dlo[3]) : rz
                @inbounds for c in 1:3
                    c == d && continue
                    for k in kr, j in jr, i in ir
                        d_arr[i, j, k, c] = s_arr[i, j, k, c]
                    end
                end
            end
            if bc.hi[d] == BC_CONDUCTING && (dhi[d] in (d == 1 ? rx : (d == 2 ? ry : rz)))
                ir = d == 1 ? (dhi[1]:dhi[1]) : rx
                jr = d == 2 ? (dhi[2]:dhi[2]) : ry
                kr = d == 3 ? (dhi[3]:dhi[3]) : rz
                @inbounds for c in 1:3
                    c == d && continue
                    for k in kr, j in jr, i in ir
                        d_arr[i, j, k, c] = s_arr[i, j, k, c]
                    end
                end
            end
        end
    end
    return nothing
end

@inline function _has_dirichlet_E_bc(grid::PICGrid, bc::FieldBCConfig)::Bool
    max_d = grid.is_fake_2d ? 2 : 3
    for d in 1:max_d
        if !grid.config.is_periodic[d] && (_is_dirichlet_bc(bc.lo[d]) || _is_dirichlet_bc(bc.hi[d]))
            return true
        end
    end
    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    return grid.config.use_body && (bmode == BODY_IONOSPHERE || bmode == BODY_LINETIED || bmode == BODY_CONDUCTING)
end

@inline function _is_full_dirichlet_body(st::Integer, use_body::Bool, bmode::BodyFieldBCType)::Bool
    use_body || return false
    if bmode == BODY_LINETIED || bmode == BODY_IONOSPHERE
        return Bit.is_body(st)
    elseif bmode == BODY_CONDUCTING
        return Bit.is_body_interior(st)
    end
    return false
end

function ImplicitPICSimulation(
        grid::PICGrid,
        species_cfgs::Vector{SpeciesConfig};
        solver_cfg::ImplicitSolverConfig = ImplicitSolverConfig(),
        field_bc::FieldBCConfig = FieldBCConfig(),
        part_bc::ParticleBCConfig = ParticleBCConfig(),
        units::AbstractUnitSystem = NormalizedUnits(),
        intrinsic_field::Union{Nothing, AbstractMagneticField} = nothing,
        ionosphere = nothing,
        inflow_cfg::Union{Nothing, InflowBCConfig} = nothing,
        disc_bc = nothing,
        wave_bc::Union{Nothing, WaveBoundaryManager} = nothing,
        bc_rng::Union{Nothing, AbstractRNG} = nothing,
        sheath_cfg::Union{Nothing, LogicalSheathConfig} = nothing,
        body_reservoir::Union{Nothing, BodyReservoirConfig} = nothing,
        body_collar::Union{Nothing, BodyCollarConfig} = nothing,
    )
    _is_sheath_body_pbc(part_bc) && _require_spherical_body(
        grid, "BODY_PBC_LOGICAL_SHEATH / BODY_PBC_IONO_SHEATH",
    )
    bmode_eff = field_bc.body_mode != BODY_NONE ? field_bc.body_mode : grid.config.body_field_bc
    bmode_eff == BODY_IONOSPHERE && _require_spherical_body(grid, "BODY_IONOSPHERE")
    solver_cfg.shape_order == 1 || throw(
        ArgumentError("ImplicitPICSimulation ECsim mass matrix currently supports shape_order == 1 (CIC); got $(solver_cfg.shape_order)")
    )
    if solver_cfg.charge_conserving && _has_tapered_theta(body_collar)
        throw(
            ArgumentError(
                "ImplicitPICSimulation with charge_conserving=true requires uniform theta=0.5 (cannot use BodyCollarConfig.taper_theta=true)."
            )
        )
    end
    disc_resolved = _resolve_disc_bc(units, disc_bc, grid, species_cfgs, solver_cfg, field_bc)
    if disc_resolved !== nothing && !_has_inflow_field_bc(field_bc, grid.is_fake_2d) && !_has_inflow_pbc(part_bc, grid.is_fake_2d)
        @warn "ImplicitPICSimulation: `disc_bc` was provided without any `BC_INFLOW` or `PBC_INFLOW` boundary face."
    end
    has_inflow_inj = (disc_resolved !== nothing || inflow_cfg !== nothing) && _has_inflow_pbc(part_bc, grid.is_fake_2d)
    has_open_inj = _has_open_pbc(part_bc, grid.is_fake_2d)
    has_dir_e = _has_dirichlet_E_bc(grid, field_bc)
    rng_main = _make_bc_rng(bc_rng)

    nlev = n_levels(grid)
    nspec = length(species_cfgs)
    species = [PicParticles(grid, species_cfgs[s], s) for s in 1:nspec]
    n_mm_comp = grid.is_fake_2d ? 81 : 243

    center_B = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_B = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_E = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_E_theta = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_J_hat = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_J_tot = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_mm = [allocate_node_mf(grid, l, n_mm_comp) for l in 0:(nlev - 1)]

    node_rhs = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_matvec_in = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_matvec_out = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    center_curl_E = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_curl_curl_E = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    center_div_E = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    node_curl_B = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_smooth_E = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    smooth_scratch3 = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]

    center_phi = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    center_divE_rhs = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    center_divE_in = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    center_divE_out = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    node_grad_phi = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_net_charge = [allocate_node_mf(grid, l, 1) for l in 0:(nlev - 1)]
    node_chi = [allocate_node_mf(grid, l, 1) for l in 0:(nlev - 1)]

    center_B_half = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_B_half = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]

    center_hyp_phi = [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)]
    node_div_B = [allocate_node_mf(grid, l, 1) for l in 0:(nlev - 1)]

    node_plasma = [
        [allocate_node_mf(grid, l, nMoments) for l in 0:(nlev - 1)]
            for _ in 1:(nspec + 1)
    ]

    return ImplicitPICSimulation(
        grid, solver_cfg, field_bc, part_bc, units,
        intrinsic_field === nothing ? nothing : IntrinsicB0Fields(grid, intrinsic_field), species,
        center_B, node_B, node_E, node_E_theta, node_J_hat, node_J_tot, node_mm,
        node_rhs, node_matvec_in, node_matvec_out,
        center_curl_E, node_curl_curl_E, center_div_E, node_curl_B, node_smooth_E, smooth_scratch3,
        center_phi, center_divE_rhs, center_divE_in, center_divE_out,
        node_grad_phi, node_net_charge, node_chi,
        center_B_half, node_B_half,
        center_hyp_phi, node_div_B,
        node_plasma, zeros(Float64, nspec), 0.0,
        Tuple{Int, Int, Int, Int, SMatrix{3, 3, Float64, 9}}[],
        NTuple{4, Int}[],
        Float64[], Float64[], Float64[],
        Ref(1), fill(false, nlev), Ref(false), Ref(0.0),
        nothing, nothing, nothing, nothing, nothing, nothing, nothing,
        nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing,
        0, 0.0, 0, 0.0, 0.0, 0,
        ionosphere,
        inflow_cfg, disc_resolved, wave_bc, has_inflow_inj, has_open_inj, has_dir_e, rng_main,
        _is_sheath_body_pbc(part_bc) ? BodySheathState(something(sheath_cfg, LogicalSheathConfig()), grid) : nothing,
        body_reservoir,
        body_collar,
        TimerOutput("LingXiaoPIC Implicit-PIC")
    )
end

@inline function _apply_sim_node_E_bc!(
        sim::ImplicitPICSimulation, lev::Int, node_E::AMReX.JlMultiFab;
        time::Float64 = sim.time, clamp_lev_boundary::Bool = true,
        homogeneous::Bool = false,
    )
    if sim.ionosphere === nothing || homogeneous
        _apply_node_E_bc_no_iono!(
            sim.grid, lev, node_E, sim.field_bc, time, sim.wave_bc, sim.disc_bc,
            clamp_lev_boundary, homogeneous,
        )
    else
        apply_node_E_bc!(
            sim.grid, lev, node_E, sim.field_bc;
            time = time, wave_bc = sim.wave_bc, disc_bc = sim.disc_bc,
            clamp_lev_boundary = clamp_lev_boundary, ionosphere = sim.ionosphere,
            b0 = sim.b0, homogeneous = homogeneous,
        )
    end
    return nothing
end

function _zero_dirichlet_E_nodes!(
        mf::AMReX.JlMultiFab, grid::PICGrid, lev::Int, bc::FieldBCConfig,
    )
    grid.is_gpu && return _gpu_zero_dirichlet_E_nodes!(mf, grid, lev, bc)
    max_d = grid.is_fake_2d ? 2 : 3
    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    do_full_body = grid.config.use_body && (bmode == BODY_IONOSPHERE || bmode == BODY_LINETIED)
    do_cond_body = grid.config.use_body && bmode == BODY_CONDUCTING && !isempty(grid.node_body_normal)
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    ns_mf = grid.node_status[lev + 1]
    nbn_mf = do_cond_body ? grid.node_body_normal[lev + 1] : nothing
    AMReX.each_fab(mf) do mfi, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        if lev == 0 && !all(grid.config.is_periodic)
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                if _is_dirichlet_bc(bc.lo[d]) && (dlo[d] in (d == 1 ? rx : (d == 2 ? ry : rz)))
                    ir = d == 1 ? (dlo[1]:dlo[1]) : rx
                    jr = d == 2 ? (dlo[2]:dlo[2]) : ry
                    kr = d == 3 ? (dlo[3]:dlo[3]) : rz
                    @inbounds for k in kr, j in jr, i in ir
                        arr[i, j, k, 1] = 0.0; arr[i, j, k, 2] = 0.0; arr[i, j, k, 3] = 0.0
                    end
                end
                if _is_dirichlet_bc(bc.hi[d]) && (dhi[d] in (d == 1 ? rx : (d == 2 ? ry : rz)))
                    ir = d == 1 ? (dhi[1]:dhi[1]) : rx
                    jr = d == 2 ? (dhi[2]:dhi[2]) : ry
                    kr = d == 3 ? (dhi[3]:dhi[3]) : rz
                    @inbounds for k in kr, j in jr, i in ir
                        arr[i, j, k, 1] = 0.0; arr[i, j, k, 2] = 0.0; arr[i, j, k, 3] = 0.0
                    end
                end
            end
        end
        if do_full_body
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                if Bit.is_body(ns_arr[i, j, k, 1])
                    arr[i, j, k, 1] = 0.0; arr[i, j, k, 2] = 0.0; arr[i, j, k, 3] = 0.0
                end
            end
        elseif do_cond_body
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            nbn_arr = AMReX.array4(nbn_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                st = ns_arr[i, j, k, 1]
                Bit.is_body(st) || continue
                if Bit.is_body_interior(st)
                    arr[i, j, k, 1] = 0.0; arr[i, j, k, 2] = 0.0; arr[i, j, k, 3] = 0.0
                else
                    nx = nbn_arr[i, j, k, 1]
                    ny = nbn_arr[i, j, k, 2]
                    nz = nbn_arr[i, j, k, 3]
                    if (nx * nx + ny * ny + nz * nz) > 0.0
                        en = arr[i, j, k, 1] * nx + arr[i, j, k, 2] * ny + arr[i, j, k, 3] * nz
                        arr[i, j, k, 1] = en * nx
                        arr[i, j, k, 2] = en * ny
                        arr[i, j, k, 3] = en * nz
                    else
                        arr[i, j, k, 1] = 0.0; arr[i, j, k, 2] = 0.0; arr[i, j, k, 3] = 0.0
                    end
                end
            end
        end
    end
    return nothing
end

function _copy_dirichlet_E_nodes!(
        dst::AMReX.JlMultiFab, src::AMReX.JlMultiFab, grid::PICGrid, lev::Int, bc::FieldBCConfig,
    )
    grid.is_gpu && return _gpu_copy_dirichlet_E_nodes!(dst, src, grid, lev, bc)
    max_d = grid.is_fake_2d ? 2 : 3
    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    do_full_body = grid.config.use_body && (bmode == BODY_IONOSPHERE || bmode == BODY_LINETIED)
    do_cond_body = grid.config.use_body && bmode == BODY_CONDUCTING && !isempty(grid.node_body_normal)
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    ns_mf = grid.node_status[lev + 1]
    nbn_mf = do_cond_body ? grid.node_body_normal[lev + 1] : nothing
    AMReX.each_fab(dst) do mfi, vbx, d_arr
        s_arr = AMReX.array4(src, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        if lev == 0 && !all(grid.config.is_periodic)
            for d in 1:max_d
                grid.config.is_periodic[d] && continue
                if _is_dirichlet_bc(bc.lo[d]) && (dlo[d] in (d == 1 ? rx : (d == 2 ? ry : rz)))
                    ir = d == 1 ? (dlo[1]:dlo[1]) : rx
                    jr = d == 2 ? (dlo[2]:dlo[2]) : ry
                    kr = d == 3 ? (dlo[3]:dlo[3]) : rz
                    @inbounds for k in kr, j in jr, i in ir
                        d_arr[i, j, k, 1] = s_arr[i, j, k, 1]
                        d_arr[i, j, k, 2] = s_arr[i, j, k, 2]
                        d_arr[i, j, k, 3] = s_arr[i, j, k, 3]
                    end
                end
                if _is_dirichlet_bc(bc.hi[d]) && (dhi[d] in (d == 1 ? rx : (d == 2 ? ry : rz)))
                    ir = d == 1 ? (dhi[1]:dhi[1]) : rx
                    jr = d == 2 ? (dhi[2]:dhi[2]) : ry
                    kr = d == 3 ? (dhi[3]:dhi[3]) : rz
                    @inbounds for k in kr, j in jr, i in ir
                        d_arr[i, j, k, 1] = s_arr[i, j, k, 1]
                        d_arr[i, j, k, 2] = s_arr[i, j, k, 2]
                        d_arr[i, j, k, 3] = s_arr[i, j, k, 3]
                    end
                end
            end
        end
        if do_full_body
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                if Bit.is_body(ns_arr[i, j, k, 1])
                    d_arr[i, j, k, 1] = s_arr[i, j, k, 1]
                    d_arr[i, j, k, 2] = s_arr[i, j, k, 2]
                    d_arr[i, j, k, 3] = s_arr[i, j, k, 3]
                end
            end
        elseif do_cond_body
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            nbn_arr = AMReX.array4(nbn_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                st = ns_arr[i, j, k, 1]
                Bit.is_body(st) || continue
                if Bit.is_body_interior(st)
                    d_arr[i, j, k, 1] = s_arr[i, j, k, 1]
                    d_arr[i, j, k, 2] = s_arr[i, j, k, 2]
                    d_arr[i, j, k, 3] = s_arr[i, j, k, 3]
                else
                    nx = nbn_arr[i, j, k, 1]
                    ny = nbn_arr[i, j, k, 2]
                    nz = nbn_arr[i, j, k, 3]
                    if (nx * nx + ny * ny + nz * nz) > 0.0
                        dn = d_arr[i, j, k, 1] * nx + d_arr[i, j, k, 2] * ny + d_arr[i, j, k, 3] * nz
                        sx = s_arr[i, j, k, 1]; sy = s_arr[i, j, k, 2]; sz = s_arr[i, j, k, 3]
                        sn = sx * nx + sy * ny + sz * nz
                        d_arr[i, j, k, 1] = dn * nx + (sx - sn * nx)
                        d_arr[i, j, k, 2] = dn * ny + (sy - sn * ny)
                        d_arr[i, j, k, 3] = dn * nz + (sz - sn * nz)
                    else
                        d_arr[i, j, k, 1] = s_arr[i, j, k, 1]
                        d_arr[i, j, k, 2] = s_arr[i, j, k, 2]
                        d_arr[i, j, k, 3] = s_arr[i, j, k, 3]
                    end
                end
            end
        end
    end
    return nothing
end

"""
    init_implicit_fields!(sim::ImplicitPICSimulation; B_fn=nothing, E_fn=nothing)

Initialize `center_B`, `node_B`, `node_E`, and deposit initial moments for all species.
"""
function init_implicit_fields!(
        sim::ImplicitPICSimulation;
        B_fn::FB = nothing,
        E_fn::FE = nothing,
    ) where {FB, FE}
    b_init = if B_fn !== nothing
        B_fn
    elseif sim.disc_bc !== nothing
        b1 = sim.disc_bc.b1
        (x, y, z) -> b1
    else
        (x, y, z) -> (0.0, 0.0, 0.0)
    end
    e_init = if E_fn !== nothing
        E_fn
    elseif sim.disc_bc !== nothing
        e1 = _cross3(sim.disc_bc.b1, sim.disc_bc.u_bulk1)
        (x, y, z) -> e1
    else
        (x, y, z) -> (0.0, 0.0, 0.0)
    end
    grid = sim.grid
    nlev = n_levels(grid)

    _with_gpu_stream(grid) do
        for lev in 0:(nlev - 1)
            plo = prob_lo(grid, lev)
            dx = cell_size(grid, lev)
            cB = sim.center_B[lev + 1]
            nE = sim.node_E[lev + 1]

            if grid.is_gpu
                _gpu_fill_mf_fn!(cB, plo, dx, 0.5, grid.is_fake_2d, b_init)
            else
                AMReX.each_fab(cB) do mfi, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        xc = plo[1] + (i + 0.5) * dx[1]
                        yc = plo[2] + (j + 0.5) * dx[2]
                        zc = grid.is_fake_2d ? 0.0 : (plo[3] + (k + 0.5) * dx[3])
                        bx, by, bz = b_init(xc, yc, zc)
                        arr[i, j, k, 1] = bx
                        arr[i, j, k, 2] = by
                        arr[i, j, k, 3] = bz
                    end
                end
            end
            _apply_sim_center_B_bc!(sim, lev, cB; time = sim.time)
            average_center_to_node!(cB, sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
            _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = sim.time)

            if grid.is_gpu
                _gpu_fill_mf_fn!(nE, plo, dx, 0.0, grid.is_fake_2d, e_init)
            else
                AMReX.each_fab(nE) do mfi, vbx, arr
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        xn = plo[1] + i * dx[1]
                        yn = plo[2] + j * dx[2]
                        zn = grid.is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
                        ex, ey, ez = e_init(xn, yn, zn)
                        arr[i, j, k, 1] = ex
                        arr[i, j, k, 2] = ey
                        arr[i, j, k, 3] = ez
                    end
                end
            end
            _apply_sim_node_E_bc!(sim, lev, nE; time = sim.time)
        end

        sum_implicit_species_moments!(sim)
        if sim.solver_cfg.correct_divE && sim.solver_cfg.divE_method === :center_mm
            cmm = _ensure_divE_cmm!(sim)
            if grid.is_gpu
                _gpu_deposit_divE_center_mm!(sim, cmm, true)
            else
                _deposit_divE_center_mm!(sim, cmm; charge_only = true)
            end
            for lev in 0:(nlev - 1)
                AMReX.copy!(cmm.center_charge_old[lev + 1], cmm.center_charge_new[lev + 1], 0, 0, 1, 0)
            end
            cmm.initialized_old = true
        end
    end
    return nothing
end

"""
    sum_implicit_species_moments!(sim::ImplicitPICSimulation)

Deposit and accumulate nodal plasma moments (`node_plasma`) and net charge density (`node_net_charge`)
across all species in `sim`.
"""
function sum_implicit_species_moments!(sim::ImplicitPICSimulation)
    grid = sim.grid
    nlev = n_levels(grid)
    nspec = length(sim.species)
    itot = nspec + 1

    return _with_gpu_stream(grid) do
        for lev in 0:(nlev - 1)
            AMReX.set_val!(sim.node_plasma[itot][lev + 1], 0.0)
            AMReX.set_val!(sim.node_net_charge[lev + 1], 0.0)
        end

        sim.total_plasma_energy = 0.0
        for s in 1:nspec
            sp = sim.species[s]
            # Deposit raw charge-weighted moments first so we can accumulate net charge density rho_q
            e_s = sum_moments!(
                sp, grid, sim.node_plasma[s], lorentz_node_B(sim);
                pbc = sim.part_bc, convert_to_fluid = false,
                relativistic = sim.solver_cfg.relativistic,
            )
            sim.species_energy[s] = e_s
            sim.total_plasma_energy += e_s

            if !sp.config.is_neutral
                for lev in 0:(nlev - 1)
                    ng = Int(AMReX.n_grow(sim.node_net_charge[lev + 1]))
                    AMReX.plus!(sim.node_net_charge[lev + 1], sim.node_plasma[s][lev + 1], 0, 0, 1, ng)
                end
            end

            for lev in 0:(nlev - 1)
                geom = geometry(grid, lev)
                convert_to_fluid_moments!(
                    sp, sim.node_plasma[s][lev + 1];
                    relativistic = sim.solver_cfg.relativistic,
                )
                AMReX.fill_boundary!(sim.node_plasma[s][lev + 1], geom)
                apply_fake2d_k_clamp!(sim.node_plasma[s][lev + 1], grid.is_fake_2d)
                if !sp.config.is_neutral
                    ng = Int(AMReX.n_grow(sim.node_plasma[itot][lev + 1]))
                    AMReX.plus!(sim.node_plasma[itot][lev + 1], sim.node_plasma[s][lev + 1], 0, 0, nMoments, ng)
                end
            end
        end

        for lev in 0:(nlev - 1)
            geom = geometry(grid, lev)
            AMReX.fill_boundary!(sim.node_net_charge[lev + 1], geom)
            apply_fake2d_k_clamp!(sim.node_net_charge[lev + 1], grid.is_fake_2d)
        end
        return sim.total_plasma_energy
    end
end

const _MM_CORNERS = (
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
    (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
)

const _MM_BASE_2D = ntuple(16) do idx
    g = ((idx - 1) >> 2) + 1
    h = ((idx - 1) & 3) + 1
    agx, agy, agz = _MM_CORNERS[g]
    ahx, ahy, ahz = _MM_CORNERS[h]
    stencil_offset_to_idx(ahx - agx, ahy - agy, ahz - agz, true) * 9
end

const _MM_BASE_3D = ntuple(64) do idx
    g = ((idx - 1) >> 3) + 1
    h = ((idx - 1) & 7) + 1
    agx, agy, agz = _MM_CORNERS[g]
    ahx, ahy, ahz = _MM_CORNERS[h]
    stencil_offset_to_idx(ahx - agx, ahy - agy, ahz - agz, false) * 9
end

@inline function apply_ec_smooth!(
        mf::AMReX.JlMultiFab, scratch::AMReX.JlMultiFab,
        grid::PICGrid, lev::Int, n_passes::Int, coef::Float64
    )
    geom = geometry(grid, lev)
    AMReX.fill_boundary!(mf, geom)
    apply_fake2d_k_clamp!(mf, grid.is_fake_2d)
    use_body = grid.config.use_body
    check_dom = if lev == 0
        (
            !grid.config.is_periodic[1],
            !grid.config.is_periodic[2],
            !grid.config.is_periodic[3] && !grid.is_fake_2d,
        )
    else
        (false, false, false)
    end
    use_masked = use_body || check_dom[1] || check_dom[2] || check_dom[3]
    if use_masked
        rx_dom, ry_dom, rz_dom = grid.domain_bounds[lev + 1]
        dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
        ns_mf = grid.node_status[lev + 1]
        for _ in 1:n_passes
            smooth_node_masked!(
                mf, scratch, ns_mf, geom;
                coef = coef, is_fake_2d = grid.is_fake_2d, ndim = grid.ndim,
                dlo = dlo, dhi = dhi, check_dom = check_dom, use_body = use_body,
            )
            apply_fake2d_k_clamp!(mf, grid.is_fake_2d)
        end
    else
        for _ in 1:n_passes
            smooth_multifab!(
                mf, scratch, geom;
                di = 1, coef = coef,
                is_fake_2d = grid.is_fake_2d, ndim = grid.ndim
            )
            apply_fake2d_k_clamp!(mf, grid.is_fake_2d)
        end
    end
    return nothing
end

"""
    calc_mass_matrix!(sim::ImplicitPICSimulation, dt::Float64)

Deposit the implicit mass matrix `node_mm` (81 components in Fake-2D, 243 in 3D) and
predicted current `node_J_hat` across all charged species matching `ParticlesMassMatrix.cpp`.
"""
@inline function _add_ptr!(ptr::Ptr{Float64}, idx::Int, delta::Float64)
    unsafe_store!(ptr, unsafe_load(ptr, idx) + delta, idx)
    return nothing
end

@inline function _deposit_mm_block_ptr!(
        m_ptr::Ptr{Float64}, idx0::Int, m_sc::Int, w_gh::Float64,
        r1::Float64, r2::Float64, r3::Float64,
        r4::Float64, r5::Float64, r6::Float64,
        r7::Float64, r8::Float64, r9::Float64
    )
    _add_ptr!(m_ptr, idx0, w_gh * r1)
    _add_ptr!(m_ptr, idx0 + m_sc, w_gh * r2)
    _add_ptr!(m_ptr, idx0 + 2 * m_sc, w_gh * r3)
    _add_ptr!(m_ptr, idx0 + 3 * m_sc, w_gh * r4)
    _add_ptr!(m_ptr, idx0 + 4 * m_sc, w_gh * r5)
    _add_ptr!(m_ptr, idx0 + 5 * m_sc, w_gh * r6)
    _add_ptr!(m_ptr, idx0 + 6 * m_sc, w_gh * r7)
    _add_ptr!(m_ptr, idx0 + 7 * m_sc, w_gh * r8)
    _add_ptr!(m_ptr, idx0 + 8 * m_sc, w_gh * r9)
    return nothing
end

@inline function _calc_mass_matrix_tile!(
        j_arr::AMReX.Array4View{T}, B_arr::AMReX.Array4View{T},
        E_arr::AMReX.Array4View{T}, m_arr::AMReX.Array4View{T},
        idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np::Int,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64}, inv_vol::Float64,
        qdto2mc::Float64, q_factor::Float64, is_fake_2d::Bool, relativistic::Bool, pusher::PusherType,
        use_E_pred::Bool = false,
    ) where {T}
    m_ptr = pointer(m_arr)
    m_ox, m_oy, m_oz = m_arr.lo
    m_sy = m_arr.dims[1]
    m_sz = m_sy * m_arr.dims[2]
    m_sc = m_sz * m_arr.dims[3]

    @inbounds for p in 1:np
        if !AMReX.is_valid_idcpu(idv[p])
            continue
        end
        up = upv[p]
        vp = vpv[p]
        wp = wpv[p]
        x_bar = pxv[p]
        y_bar = pyv[p]
        z_bar = is_fake_2d ? 0.0 : pzv[p]

        (i0, j0, k0), _, weights = find_node_interpolation_cic(
            x_bar, y_bar, z_bar, plo, inv_dx, is_fake_2d
        )
        bx, by, bz = interpolate_node_vector_cic(B_arr, i0, j0, k0, weights, is_fake_2d)

        if relativistic
            g0 = sqrt(1.0 + up * up + vp * vp + wp * wp)
            if use_E_pred
                ex_n, ey_n, ez_n = interpolate_node_vector_cic(E_arr, i0, j0, k0, weights, is_fake_2d)
                up_p, vp_p, wp_p = push_velocity_4vel(pusher, up, vp, wp, ex_n, ey_n, ez_n, bx, by, bz, qdto2mc)
                g1 = sqrt(1.0 + up_p * up_p + vp_p * vp_p + wp_p * wp_p)
                inv_gbar = 2.0 / (g0 + g1)
            else
                inv_gbar = 1.0 / g0
            end
            qdto2mc_eff = qdto2mc * inv_gbar
            vx = up * inv_gbar
            vy = vp * inv_gbar
            vz = wp * inv_gbar
        else
            qdto2mc_eff = qdto2mc
            vx = up
            vy = vp
            vz = wp
        end

        R = rotation_tensor(qdto2mc_eff * bx, qdto2mc_eff * by, qdto2mc_eff * bz)
        r1 = R[1]; r2 = R[2]; r3 = R[3]
        r4 = R[4]; r5 = R[5]; r6 = R[6]
        r7 = R[7]; r8 = R[8]; r9 = R[9]
        u_rot_x = r1 * vx + r4 * vy + r7 * vz
        u_rot_y = r2 * vx + r5 * vy + r8 * vz
        u_rot_z = r3 * vx + r6 * vy + r9 * vz

        q_dens = q_factor * qpv[p] * inv_vol
        mm_scale = q_dens * qdto2mc_eff

        w_lo, w_hi = weights
        if is_fake_2d
            w_tuple4 = w_lo
            for g in 1:4
                wg = w_tuple4[g]
                if wg == 0.0
                    continue
                end
                agx, agy, agz = _MM_CORNERS[g]
                ig = i0 + agx
                jg = j0 + agy
                kg = k0 + agz

                jg_w = q_dens * wg
                j_arr[ig, jg, kg, 1] += jg_w * u_rot_x
                j_arr[ig, jg, kg, 2] += jg_w * u_rot_y
                j_arr[ig, jg, kg, 3] += jg_w * u_rot_z

                lin_g = 1 + (ig - m_ox) + m_sy * (jg - m_oy) + m_sz * (kg - m_oz)
                row_off = (g - 1) << 2
                mm_wg = mm_scale * wg
                for h in 1:4
                    wh = w_tuple4[h]
                    if wh == 0.0
                        continue
                    end
                    base_comp = _MM_BASE_2D[row_off + h]
                    idx0 = lin_g + base_comp * m_sc
                    _deposit_mm_block_ptr!(m_ptr, idx0, m_sc, mm_wg * wh, r1, r2, r3, r4, r5, r6, r7, r8, r9)
                end
            end
        else
            w_tuple = (
                w_lo[1], w_lo[2], w_lo[3], w_lo[4],
                w_hi[1], w_hi[2], w_hi[3], w_hi[4],
            )
            for g in 1:8
                wg = w_tuple[g]
                if wg == 0.0
                    continue
                end
                agx, agy, agz = _MM_CORNERS[g]
                ig = i0 + agx
                jg = j0 + agy
                kg = k0 + agz

                jg_w = q_dens * wg
                j_arr[ig, jg, kg, 1] += jg_w * u_rot_x
                j_arr[ig, jg, kg, 2] += jg_w * u_rot_y
                j_arr[ig, jg, kg, 3] += jg_w * u_rot_z

                lin_g = 1 + (ig - m_ox) + m_sy * (jg - m_oy) + m_sz * (kg - m_oz)
                row_off = (g - 1) << 3
                mm_wg = mm_scale * wg
                for h in 1:8
                    wh = w_tuple[h]
                    if wh == 0.0
                        continue
                    end
                    base_comp = _MM_BASE_3D[row_off + h]
                    idx0 = lin_g + base_comp * m_sc
                    _deposit_mm_block_ptr!(m_ptr, idx0, m_sc, mm_wg * wh, r1, r2, r3, r4, r5, r6, r7, r8, r9)
                end
            end
        end
    end
    return nothing
end

@inline function _calc_mass_matrix_tile!(
        j_arr, B_arr, E_arr, m_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np::Int,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64}, inv_vol::Float64,
        qdto2mc::Float64, q_factor::Float64, is_fake_2d::Bool, relativistic::Bool, pusher::PusherType,
        use_E_pred::Bool = false, u_bg_arr = nothing,
    )
    m_raw = parent(m_arr)
    m_ax = axes(m_arr)
    m_ox = first(m_ax[1])
    m_oy = first(m_ax[2])
    m_oz = first(m_ax[3])
    m_sy = size(m_raw, 1)
    m_sz = m_sy * size(m_raw, 2)
    m_sc = m_sz * size(m_raw, 3)

    @inbounds for p in 1:np
        if !AMReX.is_valid_idcpu(idv[p])
            continue
        end
        up = upv[p]
        vp = vpv[p]
        wp = wpv[p]
        x_bar = pxv[p]
        y_bar = pyv[p]
        z_bar = is_fake_2d ? 0.0 : pzv[p]

        (i0, j0, k0), _, weights = find_node_interpolation_cic(
            x_bar, y_bar, z_bar, plo, inv_dx, is_fake_2d
        )
        bx, by, bz = interpolate_node_vector_cic(B_arr, i0, j0, k0, weights, is_fake_2d)

        if u_bg_arr !== nothing
            u0x, u0y, u0z = interpolate_node_vector_cic(u_bg_arr, i0, j0, k0, weights, is_fake_2d)
        else
            u0x = 0.0; u0y = 0.0; u0z = 0.0
        end

        if relativistic
            g0 = sqrt(1.0 + up * up + vp * vp + wp * wp)
            if use_E_pred
                ex_n, ey_n, ez_n = interpolate_node_vector_cic(E_arr, i0, j0, k0, weights, is_fake_2d)
                up_p, vp_p, wp_p = push_velocity_4vel(pusher, up, vp, wp, ex_n, ey_n, ez_n, bx, by, bz, qdto2mc)
                g1 = sqrt(1.0 + up_p * up_p + vp_p * vp_p + wp_p * wp_p)
                inv_gbar = 2.0 / (g0 + g1)
            else
                inv_gbar = 1.0 / g0
            end
            qdto2mc_eff = qdto2mc * inv_gbar
            vx = (up - u0x) * inv_gbar
            vy = (vp - u0y) * inv_gbar
            vz = (wp - u0z) * inv_gbar
        else
            qdto2mc_eff = qdto2mc
            vx = up - u0x
            vy = vp - u0y
            vz = wp - u0z
        end

        R = rotation_tensor(qdto2mc_eff * bx, qdto2mc_eff * by, qdto2mc_eff * bz)
        r1 = R[1]; r2 = R[2]; r3 = R[3]
        r4 = R[4]; r5 = R[5]; r6 = R[6]
        r7 = R[7]; r8 = R[8]; r9 = R[9]
        u_rot_x = r1 * vx + r4 * vy + r7 * vz
        u_rot_y = r2 * vx + r5 * vy + r8 * vz
        u_rot_z = r3 * vx + r6 * vy + r9 * vz

        q_dens = q_factor * qpv[p] * inv_vol
        mm_scale = q_dens * qdto2mc_eff

        w_lo, w_hi = weights
        if is_fake_2d
            w_tuple4 = w_lo
            for g in 1:4
                wg = w_tuple4[g]
                wg == 0.0 && continue
                agx, agy, agz = _MM_CORNERS[g]
                ig = i0 + agx; jg = j0 + agy; kg = k0 + agz
                jg_w = q_dens * wg
                j_arr[ig, jg, kg, 1] += jg_w * u_rot_x
                j_arr[ig, jg, kg, 2] += jg_w * u_rot_y
                j_arr[ig, jg, kg, 3] += jg_w * u_rot_z
                lin_g = 1 + (ig - m_ox) + m_sy * (jg - m_oy) + m_sz * (kg - m_oz)
                row_off = (g - 1) << 2
                mm_wg = mm_scale * wg
                for h in 1:4
                    wh = w_tuple4[h]
                    wh == 0.0 && continue
                    base_comp = _MM_BASE_2D[row_off + h]
                    w_gh = mm_wg * wh
                    idx0 = lin_g + base_comp * m_sc
                    m_raw[idx0] += w_gh * r1; m_raw[idx0 + m_sc] += w_gh * r2; m_raw[idx0 + 2 * m_sc] += w_gh * r3
                    m_raw[idx0 + 3 * m_sc] += w_gh * r4; m_raw[idx0 + 4 * m_sc] += w_gh * r5; m_raw[idx0 + 5 * m_sc] += w_gh * r6
                    m_raw[idx0 + 6 * m_sc] += w_gh * r7; m_raw[idx0 + 7 * m_sc] += w_gh * r8; m_raw[idx0 + 8 * m_sc] += w_gh * r9
                end
            end
        else
            w_tuple = (w_lo[1], w_lo[2], w_lo[3], w_lo[4], w_hi[1], w_hi[2], w_hi[3], w_hi[4])
            for g in 1:8
                wg = w_tuple[g]
                wg == 0.0 && continue
                agx, agy, agz = _MM_CORNERS[g]
                ig = i0 + agx; jg = j0 + agy; kg = k0 + agz
                jg_w = q_dens * wg
                j_arr[ig, jg, kg, 1] += jg_w * u_rot_x
                j_arr[ig, jg, kg, 2] += jg_w * u_rot_y
                j_arr[ig, jg, kg, 3] += jg_w * u_rot_z
                lin_g = 1 + (ig - m_ox) + m_sy * (jg - m_oy) + m_sz * (kg - m_oz)
                row_off = (g - 1) << 3
                mm_wg = mm_scale * wg
                for h in 1:8
                    wh = w_tuple[h]
                    wh == 0.0 && continue
                    base_comp = _MM_BASE_3D[row_off + h]
                    w_gh = mm_wg * wh
                    idx0 = lin_g + base_comp * m_sc
                    m_raw[idx0] += w_gh * r1; m_raw[idx0 + m_sc] += w_gh * r2; m_raw[idx0 + 2 * m_sc] += w_gh * r3
                    m_raw[idx0 + 3 * m_sc] += w_gh * r4; m_raw[idx0 + 4 * m_sc] += w_gh * r5; m_raw[idx0 + 5 * m_sc] += w_gh * r6
                    m_raw[idx0 + 6 * m_sc] += w_gh * r7; m_raw[idx0 + 7 * m_sc] += w_gh * r8; m_raw[idx0 + 8 * m_sc] += w_gh * r9
                end
            end
        end
    end
    return nothing
end

function calc_mass_matrix!(sim::ImplicitPICSimulation, dt::Float64; E_pred = nothing)
    grid = sim.grid
    grid.is_gpu && return _gpu_calc_mass_matrix!(sim, dt, E_pred)
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    relativistic = sim.solver_cfg.relativistic
    pusher = sim.solver_cfg.pusher
    use_E_pred = (E_pred !== nothing)
    use_threads = Threads.nthreads() > 1

    for lev in 0:(nlev - 1)
        AMReX.set_val!(sim.node_J_hat[lev + 1], 0.0)
        AMReX.set_val!(sim.node_mm[lev + 1], 0.0)
        if relativistic && use_E_pred
            AMReX.fill_boundary!(E_pred[lev + 1], geometry(grid, lev))
            apply_fake2d_k_clamp!(E_pred[lev + 1], is_fake_2d)
        end
    end

    node_B_lorentz = lorentz_node_B(sim)
    has_particles_lev = sim.has_particles_lev
    length(has_particles_lev) == nlev || resize!(has_particles_lev, nlev)
    fill!(has_particles_lev, false)
    lev_has_p = sim.lev_has_p_ref

    for sp in sim.species
        if sp.config.is_neutral
            continue
        end
        qdto2mc = sp.qom * 0.5 * dt
        # `qp` already stores signed `sp.charge * n * vol / npcel`.
        q_factor = 1.0

        for lev in 0:(nlev - 1)
            plo = prob_lo(grid, lev)
            inv_dx = inv_cell_size(grid, lev)
            inv_vol = inv_cell_volume(grid, lev)
            B_mf = node_B_lorentz[lev + 1]
            E_mf = use_E_pred ? E_pred[lev + 1] : sim.node_E[lev + 1]
            J_mf = sim.node_J_hat[lev + 1]
            M_mf = sim.node_mm[lev + 1]
            use_comov = sim.solver_cfg.solve_in_comoving && sim.u_bg !== nothing && lev < length(sim.u_bg)
            u_bg_mf = use_comov ? sim.u_bg[lev + 1] : nothing
            lev_has_p[] = false

            if !use_threads
                if !use_comov
                    AMReX.each_fab(J_mf) do mfi, vbx, j_arr
                        gidx = Int(AMReX.grid_index(mfi))
                        tidx = Int(AMReX.local_tile_index(mfi))
                        np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                        np == 0 && return
                        lev_has_p[] = true
                        B_arr = AMReX.array4(B_mf, mfi)
                        E_arr = AMReX.array4(E_mf, mfi)
                        m_arr = AMReX.array4(M_mf, mfi)
                        sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                        _calc_mass_matrix_tile!(
                            j_arr, B_arr, E_arr, m_arr, sv.idcpu, sv.px, sv.py, sv.pz,
                            sv.real[1], sv.real[2], sv.real[3], sv.real[4], np,
                            plo, inv_dx, inv_vol, qdto2mc, q_factor, is_fake_2d, relativistic, pusher,
                            use_E_pred, nothing,
                        )
                    end
                else
                    u_mf_c = u_bg_mf::AMReX.JlMultiFabAllocated
                    AMReX.each_fab(J_mf) do mfi, vbx, j_arr
                        gidx = Int(AMReX.grid_index(mfi))
                        tidx = Int(AMReX.local_tile_index(mfi))
                        np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                        np == 0 && return
                        lev_has_p[] = true
                        B_arr = AMReX.array4(B_mf, mfi)
                        E_arr = AMReX.array4(E_mf, mfi)
                        m_arr = AMReX.array4(M_mf, mfi)
                        u_arr = AMReX.array4(u_mf_c, mfi)
                        sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                        _calc_mass_matrix_tile!(
                            j_arr, B_arr, E_arr, m_arr, sv.idcpu, sv.px, sv.py, sv.pz,
                            sv.real[1], sv.real[2], sv.real[3], sv.real[4], np,
                            plo, inv_dx, inv_vol, qdto2mc, q_factor, is_fake_2d, relativistic, pusher,
                            use_E_pred, u_arr,
                        )
                    end
                end
            else
                Arr4 = AMReX.Array4View{AMReX.AMREX_REAL_TYPE}
                UArr = Union{Nothing, Arr4}
                TileDesc = Tuple{
                    Arr4, Arr4, Arr4, Arr4, UArr,
                    AMReX.PtrVector{UInt64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64},
                    AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, Int,
                }
                tiles = TileDesc[]
                AMReX.each_fab(J_mf) do mfi, vbx, j_arr
                    gidx = Int(AMReX.grid_index(mfi))
                    tidx = Int(AMReX.local_tile_index(mfi))
                    np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                    np == 0 && return
                    lev_has_p[] = true
                    B_arr = AMReX.array4(B_mf, mfi)
                    E_arr = AMReX.array4(E_mf, mfi)
                    m_arr = AMReX.array4(M_mf, mfi)
                    u_arr = u_bg_mf === nothing ? nothing : AMReX.array4(u_bg_mf, mfi)
                    sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                    push!(
                        tiles, (
                            j_arr, B_arr, E_arr, m_arr, u_arr, sv.idcpu, sv.px, sv.py, sv.pz,
                            sv.real[1], sv.real[2], sv.real[3], sv.real[4], np,
                        )
                    )
                end
                if !isempty(tiles)
                    if Threads.nthreads() > 1 && length(tiles) > 1
                        Threads.@threads :static for t in eachindex(tiles)
                            j_arr, B_arr, E_arr, m_arr, u_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np = tiles[t]
                            _calc_mass_matrix_tile!(
                                j_arr, B_arr, E_arr, m_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np,
                                plo, inv_dx, inv_vol, qdto2mc, q_factor, is_fake_2d, relativistic, pusher,
                                use_E_pred, u_arr,
                            )
                        end
                    else
                        for t in eachindex(tiles)
                            j_arr, B_arr, E_arr, m_arr, u_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np = tiles[t]
                            _calc_mass_matrix_tile!(
                                j_arr, B_arr, E_arr, m_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np,
                                plo, inv_dx, inv_vol, qdto2mc, q_factor, is_fake_2d, relativistic, pusher,
                                use_E_pred, u_arr,
                            )
                        end
                    end
                end
            end
            if lev_has_p[]
                has_particles_lev[lev + 1] = true
            end
        end
    end

    for lev in 0:(nlev - 1)
        has_global_p = AMReX.parallel_nprocs() > 1 ?
            (AMReX.parallel_reduce_sum_long(Int64(has_particles_lev[lev + 1])) > 0) :
            has_particles_lev[lev + 1]
        if !has_global_p
            continue
        end
        geom = geometry(grid, lev)
        fold_wall_ghost_nodes!(grid, lev, sim.node_J_hat[lev + 1], sim.part_bc; is_vector = true, zero_normal = false)
        AMReX.sum_boundary!(sim.node_J_hat[lev + 1], geom)
        AMReX.fill_boundary!(sim.node_J_hat[lev + 1], geom)
        apply_fake2d_k_clamp!(sim.node_J_hat[lev + 1], is_fake_2d)

        if sim.solver_cfg.smooth_E && sim.solver_cfg.n_smooth_E > 0
            apply_ec_smooth!(
                sim.node_J_hat[lev + 1], sim.smooth_scratch3[lev + 1],
                grid, lev, sim.solver_cfg.n_smooth_E, sim.solver_cfg.coef_smooth_E
            )
        end

        apply_mass_matrix_mirror!(grid, lev, sim.node_mm[lev + 1], sim.part_bc; zero_normal = false)
        AMReX.sum_boundary!(sim.node_mm[lev + 1], geom)
        apply_fake2d_k_clamp!(sim.node_mm[lev + 1], is_fake_2d)
    end
    _add_body_collar_mm!(sim, dt)
    return nothing
end

"""
    assemble_implicit_rhs!(sim::ImplicitPICSimulation, dt::Float64)

Compute the RHS of the implicit Maxwell equation:
`RHS = E^n + θ * dt * (curl(B^n) - 4π * J_hat)`
and apply electric field boundary conditions.
"""
@noinline function _assemble_implicit_rhs_tapered!(
        rhs::AMReX.JlMultiFab, nE::AMReX.JlMultiFab, nCurlB::AMReX.JlMultiFab, nJ::AMReX.JlMultiFab,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        is_fake_2d::Bool, theta::Float64, dt::Float64, bc::BodyCollarConfig,
    )
    z_mid = plo[3] + 0.5 * dx[3]
    AMReX.each_fab(rhs) do mfi, vbx, r_arr
        e_arr = AMReX.array4(nE, mfi)
        cb_arr = AMReX.array4(nCurlB, mfi)
        j_arr = AMReX.array4(nJ, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            w = _collar_weight_at(x, y, z, bcenter, is_fake_2d, bc)
            th_dt_loc = _collar_theta(w, theta, bc) * dt
            for c in 1:3
                r_arr[i, j, k, c] = e_arr[i, j, k, c] +
                    th_dt_loc * (cb_arr[i, j, k, c] - fourPI * j_arr[i, j, k, c])
            end
        end
    end
    return nothing
end

function assemble_implicit_rhs!(sim::ImplicitPICSimulation, dt::Float64)
    grid = sim.grid
    grid.is_gpu && return _gpu_assemble_implicit_rhs!(sim, dt)
    nlev = n_levels(grid)
    theta = sim.solver_cfg.theta
    th_dt = theta * dt
    t_theta = sim.time + th_dt
    bc = sim.body_collar
    is_fake_2d = grid.is_fake_2d

    for lev in 0:(nlev - 1)
        inv_dx = inv_cell_size(grid, lev)
        cB = sim.center_B[lev + 1]
        nCurlB = sim.node_curl_B[lev + 1]
        nE = sim.node_E[lev + 1]
        nJ = sim.node_J_hat[lev + 1]
        rhs = sim.node_rhs[lev + 1]

        _apply_sim_center_B_bc!(sim, lev, cB; time = sim.time, clamp_lev_boundary = (lev == 0))
        curl_center_to_node!(cB, nCurlB, inv_dx; is_fake_2d = is_fake_2d)

        if bc !== nothing && _has_tapered_theta(bc)
            _assemble_implicit_rhs_tapered!(
                rhs, nE, nCurlB, nJ, prob_lo(grid, lev), cell_size(grid, lev),
                grid.config.body_center, is_fake_2d, theta, dt, bc,
            )
        else
            AMReX.each_fab(rhs) do mfi, vbx, r_arr
                e_arr = AMReX.array4(nE, mfi)
                cb_arr = AMReX.array4(nCurlB, mfi)
                j_arr = AMReX.array4(nJ, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for c in 1:3, k in rz, j in ry, i in rx
                    r_arr[i, j, k, c] = e_arr[i, j, k, c] +
                        th_dt * (cb_arr[i, j, k, c] - fourPI * j_arr[i, j, k, c])
                end
            end
        end
        if sim.solver_cfg.solve_in_comoving && sim.e_bg !== nothing && lev < length(sim.e_bg)
            c_mm_ebg = fourPI * th_dt
            e_bg_mf = sim.e_bg[lev + 1]
            M_mf = sim.node_mm[lev + 1]
            AMReX.each_fab(rhs) do mfi, vbx, r_arr
                ebg_arr = AMReX.array4(e_bg_mf, mfi)
                m_arr = AMReX.array4(M_mf, mfi)
                m_ptr = pointer(m_arr)
                m_ox, m_oy, m_oz = m_arr.lo
                m_sy = m_arr.dims[1]
                m_sz = m_sy * m_arr.dims[2]
                m_sc = m_sz * m_arr.dims[3]
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    lin_ijk = 1 + (i - m_ox) + m_sy * (j - m_oy) + m_sz * (k - m_oz)
                    mx, my, mz = _mass_matrix_node_mul(m_ptr, lin_ijk, m_sc, ebg_arr, i, j, k, is_fake_2d)
                    r_arr[i, j, k, 1] += c_mm_ebg * mx
                    r_arr[i, j, k, 2] += c_mm_ebg * my
                    r_arr[i, j, k, 3] += c_mm_ebg * mz
                end
            end
        end
        _apply_sim_node_E_bc!(
            sim, lev, rhs;
            time = t_theta, clamp_lev_boundary = (lev == 0), homogeneous = sim.has_dirichlet_E_bc,
        )
    end
    return nothing
end

"""
    apply_maxwell_matvec!(sim::ImplicitPICSimulation, dt::Float64)

Evaluate the matrix-free implicit Maxwell operator on `sim.node_matvec_in` into `sim.node_matvec_out`:
`A(E) = E + (θ*dt)^2 * curl(curl(E)) + 4π * θ * dt * (S ⋅ M ⋅ S ⋅ E)` with `θ = 0.5`,
where `S` is the symmetric binomial smoothing operator (Lapenta 2023) when `smooth_E` is enabled,
or the identity `I` otherwise.
"""
@inline function _mass_matrix_node_mul(
        m_ptr::Ptr{Float64}, lin_ijk::Int, m_sc::Int,
        e_arr, i::Int, j::Int, k::Int, is_fake_2d::Bool
    )::NTuple{3, Float64}
    mx = 0.0
    my = 0.0
    mz = 0.0
    idx0 = lin_ijk
    if is_fake_2d
        @inbounds for dj in -1:1, di in -1:1
            ex_n = e_arr[i + di, j + dj, k, 1]
            ey_n = e_arr[i + di, j + dj, k, 2]
            ez_n = e_arr[i + di, j + dj, k, 3]
            m11 = unsafe_load(m_ptr, idx0)
            m21 = unsafe_load(m_ptr, idx0 + m_sc)
            m31 = unsafe_load(m_ptr, idx0 + 2 * m_sc)
            m12 = unsafe_load(m_ptr, idx0 + 3 * m_sc)
            m22 = unsafe_load(m_ptr, idx0 + 4 * m_sc)
            m32 = unsafe_load(m_ptr, idx0 + 5 * m_sc)
            m13 = unsafe_load(m_ptr, idx0 + 6 * m_sc)
            m23 = unsafe_load(m_ptr, idx0 + 7 * m_sc)
            m33 = unsafe_load(m_ptr, idx0 + 8 * m_sc)
            mx += m11 * ex_n + m12 * ey_n + m13 * ez_n
            my += m21 * ex_n + m22 * ey_n + m23 * ez_n
            mz += m31 * ex_n + m32 * ey_n + m33 * ez_n
            idx0 += 9 * m_sc
        end
    else
        @inbounds for dk in -1:1, dj in -1:1, di in -1:1
            ex_n = e_arr[i + di, j + dj, k + dk, 1]
            ey_n = e_arr[i + di, j + dj, k + dk, 2]
            ez_n = e_arr[i + di, j + dj, k + dk, 3]
            m11 = unsafe_load(m_ptr, idx0)
            m21 = unsafe_load(m_ptr, idx0 + m_sc)
            m31 = unsafe_load(m_ptr, idx0 + 2 * m_sc)
            m12 = unsafe_load(m_ptr, idx0 + 3 * m_sc)
            m22 = unsafe_load(m_ptr, idx0 + 4 * m_sc)
            m32 = unsafe_load(m_ptr, idx0 + 5 * m_sc)
            m13 = unsafe_load(m_ptr, idx0 + 6 * m_sc)
            m23 = unsafe_load(m_ptr, idx0 + 7 * m_sc)
            m33 = unsafe_load(m_ptr, idx0 + 8 * m_sc)
            mx += m11 * ex_n + m12 * ey_n + m13 * ez_n
            my += m21 * ex_n + m22 * ey_n + m23 * ez_n
            mz += m31 * ex_n + m32 * ey_n + m33 * ez_n
            idx0 += 9 * m_sc
        end
    end
    return (mx, my, mz)
end

@inline function _cb_stab_coeff(
        di::Int, dj::Int, dk::Int,
        idx2::Float64, idy2::Float64, idz2::Float64, is_fake_2d::Bool,
    )::Float64
    sx = di == 0 ? 2.0 : -1.0
    sy = dj == 0 ? 2.0 : -1.0
    wx = di == 0 ? 0.5 : 0.25
    wy = dj == 0 ? 0.5 : 0.25
    if is_fake_2d
        return sx * idx2 * ((dj == 0 ? 1.0 : 0.0) - wy) +
            sy * idy2 * ((di == 0 ? 1.0 : 0.0) - wx)
    end
    sz = dk == 0 ? 2.0 : -1.0
    wz = dk == 0 ? 0.5 : 0.25
    cx = sx * idx2 * ((dj == 0 && dk == 0 ? 1.0 : 0.0) - wy * wz)
    cy = sy * idy2 * ((di == 0 && dk == 0 ? 1.0 : 0.0) - wx * wz)
    cz = sz * idz2 * ((di == 0 && dj == 0 ? 1.0 : 0.0) - wx * wy)
    return cx + cy + cz
end

function _add_checkerboard_stab!(
        nCC_E::AMReX.JlMultiFab, E_in::AMReX.JlMultiFab,
        ratio::Float64, inv_dx::NTuple{3, Float64}, geom::AMReX.JlGeometry, is_fake_2d::Bool,
    )
    ratio > 0.0 || return nothing
    AMReX.fill_boundary!(E_in, geom)
    apply_fake2d_k_clamp!(E_in, is_fake_2d)
    idx2 = inv_dx[1]^2
    idy2 = inv_dx[2]^2
    idz2 = is_fake_2d ? 0.0 : inv_dx[3]^2

    AMReX.each_fab(nCC_E) do mfi, vbx, cc_arr
        in_arr = AMReX.array4(E_in, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        if is_fake_2d
            @inbounds for c in 1:3, k in rz, j in ry, i in rx
                l1x_0 = in_arr[i + 1, j, 0, c] - 2.0 * in_arr[i, j, 0, c] + in_arr[i - 1, j, 0, c]
                l1x_m = in_arr[i + 1, j - 1, 0, c] - 2.0 * in_arr[i, j - 1, 0, c] + in_arr[i - 1, j - 1, 0, c]
                l1x_p = in_arr[i + 1, j + 1, 0, c] - 2.0 * in_arr[i, j + 1, 0, c] + in_arr[i - 1, j + 1, 0, c]
                l1y_0 = in_arr[i, j + 1, 0, c] - 2.0 * in_arr[i, j, 0, c] + in_arr[i, j - 1, 0, c]
                l1y_m = in_arr[i - 1, j + 1, 0, c] - 2.0 * in_arr[i - 1, j, 0, c] + in_arr[i - 1, j - 1, 0, c]
                l1y_p = in_arr[i + 1, j + 1, 0, c] - 2.0 * in_arr[i + 1, j, 0, c] + in_arr[i + 1, j - 1, 0, c]
                dcb_x = idx2 * (-0.5 * l1x_0 + 0.25 * (l1x_m + l1x_p))
                dcb_y = idy2 * (-0.5 * l1y_0 + 0.25 * (l1y_m + l1y_p))
                cc_arr[i, j, k, c] += ratio * (dcb_x + dcb_y)
            end
        else
            @inbounds for c in 1:3, k in rz, j in ry, i in rx
                l1x_0 = in_arr[i + 1, j, k, c] - 2.0 * in_arr[i, j, k, c] + in_arr[i - 1, j, k, c]
                l1y_0 = in_arr[i, j + 1, k, c] - 2.0 * in_arr[i, j, k, c] + in_arr[i, j - 1, k, c]
                l1z_0 = in_arr[i, j, k + 1, c] - 2.0 * in_arr[i, j, k, c] + in_arr[i, j, k - 1, c]
                stag_x = 0.0
                stag_y = 0.0
                stag_z = 0.0
                for b in -1:1, a in -1:1
                    wt = (a == 0 ? 0.5 : 0.25) * (b == 0 ? 0.5 : 0.25)
                    stag_x += wt * (in_arr[i + 1, j + a, k + b, c] - 2.0 * in_arr[i, j + a, k + b, c] + in_arr[i - 1, j + a, k + b, c])
                    stag_y += wt * (in_arr[i + a, j + 1, k + b, c] - 2.0 * in_arr[i + a, j, k + b, c] + in_arr[i + a, j - 1, k + b, c])
                    stag_z += wt * (in_arr[i + a, j + b, k + 1, c] - 2.0 * in_arr[i + a, j + b, k, c] + in_arr[i + a, j + b, k - 1, c])
                end
                cc_arr[i, j, k, c] += ratio * (idx2 * (stag_x - l1x_0) + idy2 * (stag_y - l1y_0) + idz2 * (stag_z - l1z_0))
            end
        end
    end
    return nothing
end

@noinline function _matvec_combine_smooth_tapered!(
        E_out::AMReX.JlMultiFab, E_in::AMReX.JlMultiFab, nCC_E::AMReX.JlMultiFab,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        is_fake_2d::Bool, theta::Float64, dt::Float64, bc::BodyCollarConfig,
    )
    z_mid = plo[3] + 0.5 * dx[3]
    AMReX.each_fab(E_out) do mfi, vbx, out_arr
        in_arr = AMReX.array4(E_in, mfi)
        cc_arr = AMReX.array4(nCC_E, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            th_dt_loc = _collar_theta(_collar_weight_at(x, y, z, bcenter, is_fake_2d, bc), theta, bc) * dt
            c_curl2_loc = th_dt_loc * th_dt_loc
            c_mm_loc = fourPI * th_dt_loc
            for c in 1:3
                out_arr[i, j, k, c] = in_arr[i, j, k, c] + c_curl2_loc * cc_arr[i, j, k, c] + c_mm_loc * out_arr[i, j, k, c]
            end
        end
    end
    return nothing
end

@noinline function _matvec_apply_fused_tapered!(
        E_out::AMReX.JlMultiFab, E_in::AMReX.JlMultiFab, nCC_E::AMReX.JlMultiFab, M_mf::AMReX.JlMultiFab,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        is_fake_2d::Bool, theta::Float64, dt::Float64, bc::BodyCollarConfig,
    )
    z_mid = plo[3] + 0.5 * dx[3]
    AMReX.each_fab(E_out) do mfi, vbx, out_arr
        in_arr = AMReX.array4(E_in, mfi)
        cc_arr = AMReX.array4(nCC_E, mfi)
        m_arr = AMReX.array4(M_mf, mfi)
        m_ptr = pointer(m_arr)
        m_ox, m_oy, m_oz = m_arr.lo
        m_sy = m_arr.dims[1]
        m_sz = m_sy * m_arr.dims[2]
        m_sc = m_sz * m_arr.dims[3]
        rx, ry, rz = AMReX.bounds(vbx)

        @inbounds for k in rz, j in ry, i in rx
            lin_ijk = 1 + (i - m_ox) + m_sy * (j - m_oy) + m_sz * (k - m_oz)
            mx, my, mz = _mass_matrix_node_mul(m_ptr, lin_ijk, m_sc, in_arr, i, j, k, is_fake_2d)
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
            th_dt_loc = _collar_theta(_collar_weight_at(x, y, z, bcenter, is_fake_2d, bc), theta, bc) * dt
            c_curl2_loc = th_dt_loc * th_dt_loc
            c_mm_loc = fourPI * th_dt_loc
            out_arr[i, j, k, 1] = in_arr[i, j, k, 1] + c_curl2_loc * cc_arr[i, j, k, 1] + c_mm_loc * mx
            out_arr[i, j, k, 2] = in_arr[i, j, k, 2] + c_curl2_loc * cc_arr[i, j, k, 2] + c_mm_loc * my
            out_arr[i, j, k, 3] = in_arr[i, j, k, 3] + c_curl2_loc * cc_arr[i, j, k, 3] + c_mm_loc * mz
        end
    end
    return nothing
end

function apply_maxwell_matvec!(
        sim::ImplicitPICSimulation, dt::Float64;
        raw_input::Bool = false,
        t_eval::Float64 = sim.time + sim.solver_cfg.theta * dt,
    )
    grid = sim.grid
    grid.is_gpu && return _gpu_apply_maxwell_matvec!(sim, dt, raw_input, t_eval)
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    theta = cfg.theta
    th_dt = theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = fourPI * th_dt
    do_smooth = cfg.smooth_E && cfg.n_smooth_E > 0
    has_dir = sim.has_dirichlet_E_bc
    has_cond = _has_conducting_wall_bc(grid, sim.field_bc)
    ratio_cb = cfg.ratio_div_c2c
    bc = sim.body_collar

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        E_in = sim.node_matvec_in[lev + 1]
        E_out = sim.node_matvec_out[lev + 1]
        cCurlE = sim.center_curl_E[lev + 1]
        nCC_E = sim.node_curl_curl_E[lev + 1]
        M_mf = sim.node_mm[lev + 1]

        if !raw_input
            if cfg.use_upwind_E
                add_upwind_E_matvec!(sim, E_in, E_out, lev, dt)
            end

            if has_dir || has_cond
                AMReX.copy!(sim.node_B_half[lev + 1], E_in, 0, 0, 3, 0)
            end
            if cfg.use_upwind_E
                add_upwind_E_matvec!(sim, E_in, E_out, lev, dt)
            end

            if has_dir
                _apply_sim_node_E_bc!(
                    sim, lev, E_in;
                    time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = true,
                )
            else
                apply_node_E_bc!(grid, lev, E_in, sim.field_bc; clamp_lev_boundary = (lev == 0))
            end
        end

        # 1. curl(curl(E_in)) + optional checkerboard stabilizer on unsmoothed E_in
        curl_node_to_center!(E_in, cCurlE, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.fill_boundary!(cCurlE, geom)
        apply_fake2d_k_clamp!(cCurlE, is_fake_2d)
        curl_center_to_node!(cCurlE, nCC_E, inv_dx; is_fake_2d = is_fake_2d)
        if ratio_cb > 0.0
            _add_checkerboard_stab!(nCC_E, E_in, ratio_cb, inv_dx, geom, is_fake_2d)
        end

        # 2. Mass-matrix action: M ⋅ E_in (or S ⋅ M ⋅ S ⋅ E_in for Lapenta 2023 energy-conserving smoothing)
        if do_smooth
            E_sm = sim.node_smooth_E[lev + 1]
            AMReX.copy!(E_sm, E_in, 0, 0, 3, Int(AMReX.n_grow(E_in)))
            apply_ec_smooth!(E_sm, sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)
            if cfg.use_upwind_E
                add_upwind_E_matvec!(sim, E_in, E_out, lev, dt)
            end

            if has_dir
                _apply_sim_node_E_bc!(
                    sim, lev, E_sm;
                    time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = !raw_input,
                )
            else
                apply_node_E_bc!(grid, lev, E_sm, sim.field_bc; clamp_lev_boundary = (lev == 0))
            end

            AMReX.each_fab(E_out) do mfi, vbx, out_arr
                sm_arr = AMReX.array4(E_sm, mfi)
                m_arr = AMReX.array4(M_mf, mfi)
                m_ptr = pointer(m_arr)
                m_ox, m_oy, m_oz = m_arr.lo
                m_sy = m_arr.dims[1]
                m_sz = m_sy * m_arr.dims[2]
                m_sc = m_sz * m_arr.dims[3]
                rx, ry, rz = AMReX.bounds(vbx)

                @inbounds for k in rz, j in ry, i in rx
                    lin_ijk = 1 + (i - m_ox) + m_sy * (j - m_oy) + m_sz * (k - m_oz)
                    mx, my, mz = _mass_matrix_node_mul(m_ptr, lin_ijk, m_sc, sm_arr, i, j, k, is_fake_2d)
                    out_arr[i, j, k, 1] = mx
                    out_arr[i, j, k, 2] = my
                    out_arr[i, j, k, 3] = mz
                end
            end

            apply_ec_smooth!(E_out, sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)

            if bc !== nothing && _has_tapered_theta(bc)
                _matvec_combine_smooth_tapered!(
                    E_out, E_in, nCC_E, prob_lo(grid, lev), cell_size(grid, lev),
                    grid.config.body_center, is_fake_2d, theta, dt, bc,
                )
            else
                AMReX.each_fab(E_out) do mfi, vbx, out_arr
                    in_arr = AMReX.array4(E_in, mfi)
                    cc_arr = AMReX.array4(nCC_E, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for c in 1:3, k in rz, j in ry, i in rx
                        out_arr[i, j, k, c] = in_arr[i, j, k, c] + c_curl2 * cc_arr[i, j, k, c] + c_mm * out_arr[i, j, k, c]
                    end
                end
            end
        else
            if bc !== nothing && _has_tapered_theta(bc)
                _matvec_apply_fused_tapered!(
                    E_out, E_in, nCC_E, M_mf, prob_lo(grid, lev), cell_size(grid, lev),
                    grid.config.body_center, is_fake_2d, theta, dt, bc,
                )
            else
                AMReX.each_fab(E_out) do mfi, vbx, out_arr
                    in_arr = AMReX.array4(E_in, mfi)
                    cc_arr = AMReX.array4(nCC_E, mfi)
                    m_arr = AMReX.array4(M_mf, mfi)
                    m_ptr = pointer(m_arr)
                    m_ox, m_oy, m_oz = m_arr.lo
                    m_sy = m_arr.dims[1]
                    m_sz = m_sy * m_arr.dims[2]
                    m_sc = m_sz * m_arr.dims[3]
                    rx, ry, rz = AMReX.bounds(vbx)

                    @inbounds for k in rz, j in ry, i in rx
                        lin_ijk = 1 + (i - m_ox) + m_sy * (j - m_oy) + m_sz * (k - m_oz)
                        mx, my, mz = _mass_matrix_node_mul(m_ptr, lin_ijk, m_sc, in_arr, i, j, k, is_fake_2d)
                        out_arr[i, j, k, 1] = in_arr[i, j, k, 1] + c_curl2 * cc_arr[i, j, k, 1] + c_mm * mx
                        out_arr[i, j, k, 2] = in_arr[i, j, k, 2] + c_curl2 * cc_arr[i, j, k, 2] + c_mm * my
                        out_arr[i, j, k, 3] = in_arr[i, j, k, 3] + c_curl2 * cc_arr[i, j, k, 3] + c_mm * mz
                    end
                end
            end
        end

        if cfg.use_upwind_E
            add_upwind_E_matvec!(sim, E_in, E_out, lev, dt)
        end

        if has_dir
            _apply_sim_node_E_bc!(
                sim, lev, E_out;
                time = t_eval, clamp_lev_boundary = (lev == 0), homogeneous = true,
            )
            if !raw_input
                _copy_dirichlet_E_nodes!(E_out, sim.node_B_half[lev + 1], grid, lev, sim.field_bc)
                if has_cond
                    _copy_conducting_wall_Et!(E_out, sim.node_B_half[lev + 1], grid, lev, sim.field_bc)
                end
            end
        else
            apply_node_E_bc!(grid, lev, E_out, sim.field_bc; clamp_lev_boundary = (lev == 0))
            if !raw_input && has_cond
                _copy_conducting_wall_Et!(E_out, sim.node_B_half[lev + 1], grid, lev, sim.field_bc)
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Flat DOFs <-> MultiFab Packing and Preconditioner for Krylov.jl
# ---------------------------------------------------------------------------

@noinline function _collect_owned_node_dofs_tapered!(
        dofs::Vector{Tuple{Int, Int, Int, Int, SMatrix{3, 3, Float64, 9}}},
        m_mf::AMReX.JlMultiFab, ns_mf::AMReX.JliMultiFab, lev::Int,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        is_fake_2d::Bool, theta::Float64, dt::Float64, bc::BodyCollarConfig,
        d_cc_x::Float64, d_cc_y::Float64, d_cc_z::Float64,
        base0::Int, ptype::PrecondType, use_body::Bool, bmode::BodyFieldBCType,
        active_only::Bool, I3::SMatrix{3, 3, Float64, 9},
        has_cond_lev::Bool, dlo_w::NTuple{3, Int}, dhi_w::NTuple{3, Int},
        is_per_w::NTuple{3, Bool}, fbc_w::FieldBCConfig, max_d_w::Int,
    )
    z_mid = plo[3] + 0.5 * dx[3]
    AMReX.each_fab(m_mf) do mfi, vbx, m_arr
        ns_arr = AMReX.iarray4(ns_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            st = ns_arr[i, j, k, 1]
            if Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st))
                x = plo[1] + i * dx[1]
                y = plo[2] + j * dx[2]
                z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
                th_dt_loc = _collar_theta(_collar_weight_at(x, y, z, bcenter, is_fake_2d, bc), theta, bc) * dt
                c_curl2_loc = th_dt_loc * th_dt_loc
                c_mm_loc = fourPI * th_dt_loc
                if ptype == PRECOND_NONE || _is_full_dirichlet_body(st, use_body, bmode)
                    inv_B = I3
                elseif ptype == PRECOND_DIAG
                    d1 = 1.0 + c_curl2_loc * d_cc_x + c_mm_loc * m_arr[i, j, k, base0 + 1]
                    d2 = 1.0 + c_curl2_loc * d_cc_y + c_mm_loc * m_arr[i, j, k, base0 + 5]
                    d3 = 1.0 + c_curl2_loc * d_cc_z + c_mm_loc * m_arr[i, j, k, base0 + 9]
                    if has_cond_lev
                        t1, t2, t3 = _cond_wall_tangential_mask(i, j, k, dlo_w, dhi_w, is_per_w, fbc_w, max_d_w)
                        t1 && (d1 = 1.0)
                        t2 && (d2 = 1.0)
                        t3 && (d3 = 1.0)
                    end
                    inv_B = SMatrix{3, 3, Float64, 9}(
                        1.0 / d1, 0.0, 0.0,
                        0.0, 1.0 / d2, 0.0,
                        0.0, 0.0, 1.0 / d3
                    )
                else
                    a11 = 1.0 + c_curl2_loc * d_cc_x + c_mm_loc * m_arr[i, j, k, base0 + 1]
                    a21 = c_mm_loc * m_arr[i, j, k, base0 + 2]
                    a31 = c_mm_loc * m_arr[i, j, k, base0 + 3]
                    a12 = c_mm_loc * m_arr[i, j, k, base0 + 4]
                    a22 = 1.0 + c_curl2_loc * d_cc_y + c_mm_loc * m_arr[i, j, k, base0 + 5]
                    a32 = c_mm_loc * m_arr[i, j, k, base0 + 6]
                    a13 = c_mm_loc * m_arr[i, j, k, base0 + 7]
                    a23 = c_mm_loc * m_arr[i, j, k, base0 + 8]
                    a33 = 1.0 + c_curl2_loc * d_cc_z + c_mm_loc * m_arr[i, j, k, base0 + 9]
                    if has_cond_lev
                        t1, t2, t3 = _cond_wall_tangential_mask(i, j, k, dlo_w, dhi_w, is_per_w, fbc_w, max_d_w)
                        blk = _decouple_cond_wall_3x3(a11, a21, a31, a12, a22, a32, a13, a23, a33, t1, t2, t3)
                    else
                        blk = SMatrix{3, 3, Float64, 9}(a11, a21, a31, a12, a22, a32, a13, a23, a33)
                    end
                    inv_B = inv(blk)
                end
                push!(dofs, (lev, i, j, k, inv_B))
            end
        end
    end
    return nothing
end

function collect_owned_node_dofs(sim::ImplicitPICSimulation, dt::Float64; active_only::Bool = false)
    grid = sim.grid
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    theta = sim.solver_cfg.theta
    th_dt = theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = fourPI * th_dt
    center_s_idx = stencil_offset_to_idx(0, 0, 0, is_fake_2d)
    base0 = center_s_idx * 9
    ptype = sim.solver_cfg.precond_type
    ratio_cb = sim.solver_cfg.ratio_div_c2c
    bc = sim.body_collar
    bcenter = grid.config.body_center

    dofs = sim.owned_dofs
    empty!(dofs)

    for lev in 0:(nlev - 1)
        ns_mf = grid.node_status[lev + 1]
        m_mf = sim.node_mm[lev + 1]
        inv_dx = inv_cell_size(grid, lev)
        idx2 = inv_dx[1]^2
        idy2 = inv_dx[2]^2
        idz2 = is_fake_2d ? 0.0 : inv_dx[3]^2
        d_cb_0 = ratio_cb * _cb_stab_coeff(0, 0, 0, idx2, idy2, idz2, is_fake_2d)

        # Diagonal of curl(curl(E)) (+ checkerboard stabilizer) at node (i,j,k)
        c_wt = is_fake_2d ? 1.0 : 0.5
        d_cc_x = c_wt * (idy2 + idz2) + d_cb_0
        d_cc_y = c_wt * (idx2 + idz2) + d_cb_0
        d_cc_z = c_wt * (idx2 + idy2) + d_cb_0
        use_body = grid.config.use_body
        bmode = sim.field_bc.body_mode != BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
        I3 = SMatrix{3, 3, Float64, 9}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        has_cond_lev = (lev == 0) && _has_conducting_wall_bc(grid, sim.field_bc)
        rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
        dlo_w = (first(rx_dom), first(ry_dom), first(rz_dom))
        dhi_w = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
        is_per_w = grid.config.is_periodic
        fbc_w = sim.field_bc
        max_d_w = is_fake_2d ? 2 : 3

        use_upw_E = sim.solver_cfg.use_upwind_E
        upw_dx0 = cell_size(grid, 0)[1]
        upw_coe = use_upw_E ? (0.5 * th_dt / cell_size(grid, lev)[1]) : 0.0
        upw_cmax = sim.solver_cfg.c_max_E
        upw_floor = (sim.solver_cfg.use_upwind_B && sim.solver_cfg.fixed_upwind_vel > 0.0) ? sim.solver_cfg.fixed_upwind_vel : 0.0
        upw_use_field = use_upw_E && upw_cmax <= 0.0 && sim.u_upwind_E !== nothing && lev < length(sim.u_upwind_E)
        upw_speed_mf = upw_use_field ? sim.u_upwind_E[lev + 1] : nothing
        upw_u_mf = (use_upw_E && !upw_use_field && upw_cmax <= 0.0 && sim.u_bg !== nothing && lev < length(sim.u_bg)) ? sim.u_bg[lev + 1] : nothing
        upw_lim_E_mf = (use_upw_E && sim.solver_cfg.use_lagged_limiter) ? sim.node_E[lev + 1] : nothing
        upw_lim_th = sim.solver_cfg.limiter_theta_E

        if bc !== nothing && _has_tapered_theta(bc)
            _collect_owned_node_dofs_tapered!(
                dofs, m_mf, ns_mf, lev, prob_lo(grid, lev), cell_size(grid, lev),
                bcenter, is_fake_2d, theta, dt, bc,
                d_cc_x, d_cc_y, d_cc_z, base0, ptype, use_body, bmode, active_only, I3,
                has_cond_lev, dlo_w, dhi_w, is_per_w, fbc_w, max_d_w,
            )
        elseif !use_upw_E
            AMReX.each_fab(m_mf) do mfi, vbx, m_arr
                ns_arr = AMReX.iarray4(ns_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = ns_arr[i, j, k, 1]
                    if Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st))
                        if ptype == PRECOND_NONE || _is_full_dirichlet_body(st, use_body, bmode)
                            inv_B = I3
                        elseif ptype == PRECOND_DIAG
                            d1 = 1.0 + c_curl2 * d_cc_x + c_mm * m_arr[i, j, k, base0 + 1]
                            d2 = 1.0 + c_curl2 * d_cc_y + c_mm * m_arr[i, j, k, base0 + 5]
                            d3 = 1.0 + c_curl2 * d_cc_z + c_mm * m_arr[i, j, k, base0 + 9]
                            if has_cond_lev
                                t1, t2, t3 = _cond_wall_tangential_mask(i, j, k, dlo_w, dhi_w, is_per_w, fbc_w, max_d_w)
                                t1 && (d1 = 1.0)
                                t2 && (d2 = 1.0)
                                t3 && (d3 = 1.0)
                            end
                            inv_B = SMatrix{3, 3, Float64, 9}(
                                1.0 / d1, 0.0, 0.0,
                                0.0, 1.0 / d2, 0.0,
                                0.0, 0.0, 1.0 / d3
                            )
                        else
                            a11 = 1.0 + c_curl2 * d_cc_x + c_mm * m_arr[i, j, k, base0 + 1]
                            a21 = c_mm * m_arr[i, j, k, base0 + 2]
                            a31 = c_mm * m_arr[i, j, k, base0 + 3]
                            a12 = c_mm * m_arr[i, j, k, base0 + 4]
                            a22 = 1.0 + c_curl2 * d_cc_y + c_mm * m_arr[i, j, k, base0 + 5]
                            a32 = c_mm * m_arr[i, j, k, base0 + 6]
                            a13 = c_mm * m_arr[i, j, k, base0 + 7]
                            a23 = c_mm * m_arr[i, j, k, base0 + 8]
                            a33 = 1.0 + c_curl2 * d_cc_z + c_mm * m_arr[i, j, k, base0 + 9]
                            if has_cond_lev
                                t1, t2, t3 = _cond_wall_tangential_mask(i, j, k, dlo_w, dhi_w, is_per_w, fbc_w, max_d_w)
                                blk = _decouple_cond_wall_3x3(a11, a21, a31, a12, a22, a32, a13, a23, a33, t1, t2, t3)
                            else
                                blk = SMatrix{3, 3, Float64, 9}(a11, a21, a31, a12, a22, a32, a13, a23, a33)
                            end
                            inv_B = inv(blk)
                        end
                        push!(dofs, (lev, i, j, k, inv_B))
                    end
                end
            end
        else
            AMReX.each_fab(m_mf) do mfi, vbx, m_arr
                ns_arr = AMReX.iarray4(ns_mf, mfi)
                cs_arr = upw_speed_mf === nothing ? nothing : AMReX.array4(upw_speed_mf, mfi)
                ub_arr = upw_u_mf === nothing ? nothing : AMReX.array4(upw_u_mf, mfi)
                le_arr = upw_lim_E_mf === nothing ? nothing : AMReX.array4(upw_lim_E_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = ns_arr[i, j, k, 1]
                    if Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st))
                        if ptype == PRECOND_NONE || _is_full_dirichlet_body(st, use_body, bmode)
                            inv_B = I3
                        elseif ptype == PRECOND_DIAG
                            u1, u2, u3 = _upwind_E_diag_at(i, j, k, cs_arr, ub_arr, le_arr, upw_coe, upw_cmax, upw_floor, upw_lim_th, is_fake_2d)
                            d1 = 1.0 + c_curl2 * d_cc_x + c_mm * m_arr[i, j, k, base0 + 1] + u1
                            d2 = 1.0 + c_curl2 * d_cc_y + c_mm * m_arr[i, j, k, base0 + 5] + u2
                            d3 = 1.0 + c_curl2 * d_cc_z + c_mm * m_arr[i, j, k, base0 + 9] + u3
                            if has_cond_lev
                                t1, t2, t3 = _cond_wall_tangential_mask(i, j, k, dlo_w, dhi_w, is_per_w, fbc_w, max_d_w)
                                t1 && (d1 = 1.0)
                                t2 && (d2 = 1.0)
                                t3 && (d3 = 1.0)
                            end
                            inv_B = SMatrix{3, 3, Float64, 9}(
                                1.0 / d1, 0.0, 0.0,
                                0.0, 1.0 / d2, 0.0,
                                0.0, 0.0, 1.0 / d3
                            )
                        else
                            u1, u2, u3 = _upwind_E_diag_at(i, j, k, cs_arr, ub_arr, le_arr, upw_coe, upw_cmax, upw_floor, upw_lim_th, is_fake_2d)
                            a11 = 1.0 + c_curl2 * d_cc_x + c_mm * m_arr[i, j, k, base0 + 1] + u1
                            a21 = c_mm * m_arr[i, j, k, base0 + 2]
                            a31 = c_mm * m_arr[i, j, k, base0 + 3]
                            a12 = c_mm * m_arr[i, j, k, base0 + 4]
                            a22 = 1.0 + c_curl2 * d_cc_y + c_mm * m_arr[i, j, k, base0 + 5] + u2
                            a32 = c_mm * m_arr[i, j, k, base0 + 6]
                            a13 = c_mm * m_arr[i, j, k, base0 + 7]
                            a23 = c_mm * m_arr[i, j, k, base0 + 8]
                            a33 = 1.0 + c_curl2 * d_cc_z + c_mm * m_arr[i, j, k, base0 + 9] + u3
                            if has_cond_lev
                                t1, t2, t3 = _cond_wall_tangential_mask(i, j, k, dlo_w, dhi_w, is_per_w, fbc_w, max_d_w)
                                blk = _decouple_cond_wall_3x3(a11, a21, a31, a12, a22, a32, a13, a23, a33, t1, t2, t3)
                            else
                                blk = SMatrix{3, 3, Float64, 9}(a11, a21, a31, a12, a22, a32, a13, a23, a33)
                            end
                            inv_B = inv(blk)
                        end
                        push!(dofs, (lev, i, j, k, inv_B))
                    end
                end
            end
        end
    end
    return dofs
end

function pack_node_mf_to_vec!(
        vec::AbstractVector{Float64}, mf_vec::AbstractVector{<:AMReX.JlMultiFab}, grid::PICGrid,
        idx_ref::Base.RefValue{Int} = Ref(1);
        active_only::Bool = false,
    )
    nlev = n_levels(grid)
    idx_ref[] = 1
    for lev in 0:(nlev - 1)
        mf = mf_vec[lev + 1]
        ns = grid.node_status[lev + 1]
        AMReX.each_fab(mf) do mfi, vbx, arr
            ns_arr = AMReX.iarray4(ns, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            k_idx = idx_ref[]
            @inbounds for k in rz, j in ry, i in rx
                st = ns_arr[i, j, k, 1]
                if Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st))
                    vec[k_idx] = arr[i, j, k, 1]
                    vec[k_idx + 1] = arr[i, j, k, 2]
                    vec[k_idx + 2] = arr[i, j, k, 3]
                    k_idx += 3
                end
            end
            idx_ref[] = k_idx
        end
    end
    return vec
end

function unpack_vec_to_node_mf!(
        mf_vec::AbstractVector{<:AMReX.JlMultiFab}, vec::AbstractVector{Float64},
        grid::PICGrid, field_bc::FieldBCConfig; apply_bc::Bool = true,
        idx_ref::Base.RefValue{Int} = Ref(1),
        active_only::Bool = false,
    )
    nlev = n_levels(grid)
    idx_ref[] = 1
    for lev in 0:(nlev - 1)
        mf = mf_vec[lev + 1]
        ns = grid.node_status[lev + 1]
        geom = AMReX.geometry(grid, lev)
        AMReX.set_val!(mf, 0.0)
        AMReX.each_fab(mf) do mfi, vbx, arr
            ns_arr = AMReX.iarray4(ns, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            k_idx = idx_ref[]
            @inbounds for k in rz, j in ry, i in rx
                st = ns_arr[i, j, k, 1]
                if Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st))
                    arr[i, j, k, 1] = vec[k_idx]
                    arr[i, j, k, 2] = vec[k_idx + 1]
                    arr[i, j, k, 3] = vec[k_idx + 2]
                    k_idx += 3
                end
            end
            idx_ref[] = k_idx
        end
        AMReX.sum_boundary!(mf, geom)
        if apply_bc
            apply_node_E_bc!(grid, lev, mf, field_bc; clamp_lev_boundary = (lev == 0))
        end
    end
    return nothing
end

struct _MaxwellLinearOp
    sim::ImplicitPICSimulation
    dt::Float64
    ndof::Int
    active_only::Bool
end
_MaxwellLinearOp(sim::ImplicitPICSimulation, dt::Float64, ndof::Int) = _MaxwellLinearOp(sim, dt, ndof, false)
Base.eltype(::Type{_MaxwellLinearOp}) = Float64
Base.eltype(::_MaxwellLinearOp) = Float64
Base.size(op::_MaxwellLinearOp) = (op.ndof, op.ndof)
Base.size(op::_MaxwellLinearOp, ::Integer) = op.ndof
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_MaxwellLinearOp, x::AbstractVector{Float64})
    sim = op.sim
    @timeit sim.timer "apply_maxwell_matvec!" begin
        unpack_vec_to_node_mf!(
            sim.node_matvec_in, x, sim.grid, sim.field_bc;
            apply_bc = false, idx_ref = sim.dof_idx_ref, active_only = op.active_only,
        )
        apply_maxwell_matvec!(sim, op.dt)
        pack_node_mf_to_vec!(
            y, sim.node_matvec_out, sim.grid, sim.dof_idx_ref;
            active_only = op.active_only,
        )
    end
    return y
end

@inline function _curl_curl_block(
        di::Int, dj::Int, dk::Int,
        idx2::Float64, idy2::Float64, idz2::Float64,
        idx::Float64, idy::Float64, idz::Float64,
        is_fake_2d::Bool,
    )::SMatrix{3, 3, Float64, 9}
    lx = (di == 0 ? 2.0 : -1.0) * idx2
    ly = (dj == 0 ? 2.0 : -1.0) * idy2
    mx = di == 0 ? 0.5 : 0.25
    my = dj == 0 ? 0.5 : 0.25
    gx = (di == 0 ? 0.0 : (di > 0 ? 0.5 : -0.5)) * idx
    gy = (dj == 0 ? 0.0 : (dj > 0 ? 0.5 : -0.5)) * idy
    if is_fake_2d
        mz = 1.0; lz = 0.0; gz = 0.0
    else
        mz = dk == 0 ? 0.5 : 0.25
        lz = (dk == 0 ? 2.0 : -1.0) * idz2
        gz = (dk == 0 ? 0.0 : (dk > 0 ? 0.5 : -0.5)) * idz
    end
    c11 = ly * mx * mz + lz * mx * my
    c22 = lx * my * mz + lz * mx * my
    c33 = lx * my * mz + ly * mx * mz
    c12 = gx * gy * mz
    c13 = gx * my * gz
    c23 = mx * gy * gz
    return SMatrix{3, 3, Float64, 9}(
        c11, c12, c13,
        c12, c22, c23,
        c13, c23, c33
    )
end

struct _BlockILUFactors
    invD::Vector{SMatrix{3, 3, Float64, 9}}
    L_ptr::Vector{Int}
    L_col::Vector{Int}
    L_val::Vector{SMatrix{3, 3, Float64, 9}}
    U_ptr::Vector{Int}
    U_col::Vector{Int}
    U_val::Vector{SMatrix{3, 3, Float64, 9}}
    tmp::Vector{Float64}
    is_dilu::Bool
end

@inline function _find_sorted_col(cols::Vector{Int}, lo::Int, hi::Int, target::Int)::Int
    while lo <= hi
        mid = (lo + hi) >>> 1
        @inbounds c = cols[mid]
        if c == target
            return mid
        elseif c < target
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return 0
end

@inline function _safe_inv_3x3(
        B::SMatrix{3, 3, Float64, 9}, fallback::SMatrix{3, 3, Float64, 9}
    )::SMatrix{3, 3, Float64, 9}
    d = det(B)
    if isfinite(d) && abs(d) > 1.0e-18
        return inv(B)
    end
    return inv(fallback)
end

@noinline function _build_block_ilu_core(
        sim::ImplicitPICSimulation, dt::Float64,
        dofs::Vector{Tuple{Int, Int, Int, Int, SMatrix{3, 3, Float64, 9}}},
        ptype::PrecondType, active_only::Bool,
    )::_BlockILUFactors
    n_nodes = length(dofs)

    grid = sim.grid
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    theta = sim.solver_cfg.theta
    th_dt = theta * dt
    c_curl2 = th_dt * th_dt
    c_mm = fourPI * th_dt
    is_per = grid.config.is_periodic

    dof_map = Dict{NTuple{4, Int}, Int}()
    sizehint!(dof_map, n_nodes)
    @inbounds for u in 1:n_nodes
        lev, i, j, k, _ = dofs[u]
        dof_map[(lev, i, j, k)] = u
    end

    # Domain cell counts per level (periodic nodal wrap period = nx_c, etc.)
    dom_lo = Vector{NTuple{3, Int}}(undef, nlev)
    dom_n = Vector{NTuple{3, Int}}(undef, nlev)
    lev_inv_dx = Vector{NTuple{3, Float64}}(undef, nlev)
    for lev in 0:(nlev - 1)
        drx, dry, drz = grid.domain_bounds[lev + 1]
        dom_lo[lev + 1] = (first(drx), first(dry), first(drz))
        dom_n[lev + 1] = (length(drx), length(dry), length(drz))
        lev_inv_dx[lev + 1] = inv_cell_size(grid, lev)
    end

    # Build L and U pattern + block values in compressed row order
    D_orig = Vector{SMatrix{3, 3, Float64, 9}}(undef, n_nodes)
    D_tilde = Vector{SMatrix{3, 3, Float64, 9}}(undef, n_nodes)
    L_ptr = Vector{Int}(undef, n_nodes + 1)
    U_ptr = Vector{Int}(undef, n_nodes + 1)
    L_col = Int[]
    U_col = Int[]
    L_val = SMatrix{3, 3, Float64, 9}[]
    U_val = SMatrix{3, 3, Float64, 9}[]
    sizehint!(L_col, 6 * n_nodes)
    sizehint!(U_col, 6 * n_nodes)
    sizehint!(L_val, 6 * n_nodes)
    sizehint!(U_val, 6 * n_nodes)

    nbr_l = Vector{Tuple{Int, SMatrix{3, 3, Float64, 9}}}()
    nbr_u = Vector{Tuple{Int, SMatrix{3, 3, Float64, 9}}}()
    I3 = SMatrix{3, 3, Float64, 9}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    k_range = is_fake_2d ? (0:0) : (-1:1)
    use_body = grid.config.use_body
    bmode = sim.field_bc.body_mode != BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    is_dir_body = falses(n_nodes)
    if use_body && (bmode == BODY_LINETIED || bmode == BODY_IONOSPHERE || bmode == BODY_CONDUCTING)
        for lev in 0:(nlev - 1)
            ns_mf = grid.node_status[lev + 1]
            AMReX.each_fab(ns_mf) do _, vbx, ns_arr
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = ns_arr[i, j, k, 1]
                    if Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st)) &&
                            _is_full_dirichlet_body(st, true, bmode)
                        is_dir_body[dof_map[(lev, i, j, k)]] = true
                    end
                end
            end
        end
    end

    ratio_cb = sim.solver_cfg.ratio_div_c2c
    bc_raw = sim.body_collar
    has_taper_th = bc_raw !== nothing && _has_tapered_theta(bc_raw)
    bc_val::BodyCollarConfig = has_taper_th ? bc_raw : BodyCollarConfig()
    theta = sim.solver_cfg.theta
    bcenter = grid.config.body_center

    for lev in 0:(nlev - 1)
        m_mf = sim.node_mm[lev + 1]
        ns_mf = grid.node_status[lev + 1]
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        z_mid = plo[3] + 0.5 * dx[3]
        idx, idy, idz = lev_inv_dx[lev + 1]
        idx2 = idx * idx; idy2 = idy * idy; idz2 = is_fake_2d ? 0.0 : (idz * idz)
        xlo_d, ylo_d, zlo_d = dom_lo[lev + 1]
        nx_d, ny_d, nz_d = dom_n[lev + 1]
        has_cond_lev = (lev == 0) && _has_conducting_wall_bc(grid, sim.field_bc)
        dlo_w = (xlo_d, ylo_d, zlo_d)
        dhi_w = (xlo_d + nx_d, ylo_d + ny_d, zlo_d + nz_d)
        fbc_w = sim.field_bc
        max_d_w = is_fake_2d ? 2 : 3

        AMReX.each_fab(m_mf) do mfi, vbx, m_arr
            ns_arr = AMReX.iarray4(ns_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = ns_arr[i, j, k, 1]
                (Bit.is_owner(st) && (!active_only || Bit.is_kinetic_active(st))) || continue
                u = dof_map[(lev, i, j, k)]
                L_ptr[u] = length(L_col) + 1
                U_ptr[u] = length(U_col) + 1
                empty!(nbr_l)
                empty!(nbr_u)
                if is_dir_body[u]
                    D_orig[u] = I3
                    D_tilde[u] = I3
                    continue
                end
                if has_taper_th
                    x = plo[1] + i * dx[1]
                    y = plo[2] + j * dx[2]
                    z = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
                    th_dt_loc = _collar_theta(_collar_weight_at(x, y, z, bcenter, is_fake_2d, bc_val), theta, bc_val) * dt
                    c_curl2_loc = th_dt_loc * th_dt_loc
                    c_mm_loc = fourPI * th_dt_loc
                else
                    c_curl2_loc = c_curl2
                    c_mm_loc = c_mm
                end
                t1, t2, t3 = has_cond_lev ?
                    _cond_wall_tangential_mask(i, j, k, dlo_w, dhi_w, is_per, fbc_w, max_d_w) :
                    (false, false, false)
                is_cond_row = t1 || t2 || t3

                for dk in k_range, dj in -1:1, di in -1:1
                    base = stencil_offset_to_idx(di, dj, dk, is_fake_2d) * 9
                    M_blk = SMatrix{3, 3, Float64, 9}(
                        m_arr[i, j, k, base + 1], m_arr[i, j, k, base + 2], m_arr[i, j, k, base + 3],
                        m_arr[i, j, k, base + 4], m_arr[i, j, k, base + 5], m_arr[i, j, k, base + 6],
                        m_arr[i, j, k, base + 7], m_arr[i, j, k, base + 8], m_arr[i, j, k, base + 9],
                    )
                    C_blk = _curl_curl_block(di, dj, dk, idx2, idy2, idz2, idx, idy, idz, is_fake_2d)
                    if ratio_cb > 0.0
                        dcb = ratio_cb * _cb_stab_coeff(di, dj, dk, idx2, idy2, idz2, is_fake_2d)
                        C_blk = C_blk + dcb * I3
                    end
                    A_blk = c_curl2_loc * C_blk + c_mm_loc * M_blk
                    if di == 0 && dj == 0 && dk == 0
                        D_blk = I3 + A_blk
                        if is_cond_row
                            D_blk = _decouple_cond_wall_3x3(
                                D_blk[1, 1], D_blk[2, 1], D_blk[3, 1],
                                D_blk[1, 2], D_blk[2, 2], D_blk[3, 2],
                                D_blk[1, 3], D_blk[2, 3], D_blk[3, 3],
                                t1, t2, t3,
                            )
                        end
                        D_orig[u] = D_blk
                        D_tilde[u] = D_blk
                    else
                        if is_cond_row
                            A_blk = _mask_cond_wall_offdiag_3x3(A_blk, t1, t2, t3)
                        end
                        ni = (lev == 0 && is_per[1]) ? (xlo_d + mod(i + di - xlo_d, nx_d)) : (i + di)
                        nj = (lev == 0 && is_per[2]) ? (ylo_d + mod(j + dj - ylo_d, ny_d)) : (j + dj)
                        nk = is_fake_2d ? k : ((lev == 0 && is_per[3]) ? (zlo_d + mod(k + dk - zlo_d, nz_d)) : (k + dk))
                        v = get(dof_map, (lev, ni, nj, nk), 0)
                        if v > 0 && v != u && !is_dir_body[v]
                            if v < u
                                push!(nbr_l, (v, A_blk))
                            else
                                push!(nbr_u, (v, A_blk))
                            end
                        end
                    end
                end

                # Sort neighbors by column index and merge duplicate wrapped offsets (e.g. small periodic dims)
                if length(nbr_l) > 1
                    sort!(nbr_l; by = first)
                end
                for idx_l in eachindex(nbr_l)
                    col_l, val_l = nbr_l[idx_l]
                    if !isempty(L_col) && length(L_col) >= L_ptr[u] && L_col[end] == col_l
                        L_val[end] = L_val[end] + val_l
                    else
                        push!(L_col, col_l)
                        push!(L_val, val_l)
                    end
                end
                if length(nbr_u) > 1
                    sort!(nbr_u; by = first)
                end
                for idx_u in eachindex(nbr_u)
                    col_u, val_u = nbr_u[idx_u]
                    if !isempty(U_col) && length(U_col) >= U_ptr[u] && U_col[end] == col_u
                        U_val[end] = U_val[end] + val_u
                    else
                        push!(U_col, col_u)
                        push!(U_val, val_u)
                    end
                end
            end
        end
    end
    L_ptr[n_nodes + 1] = length(L_col) + 1
    U_ptr[n_nodes + 1] = length(U_col) + 1

    invD = Vector{SMatrix{3, 3, Float64, 9}}(undef, n_nodes)
    is_dilu = (ptype == PRECOND_DILU)
    omega_mbilu = ptype == PRECOND_MBILU ? 0.5 : 0.0

    @inbounds if is_dilu
        # Block-DILU: keep L and U unmodified, update diagonal Schur approximations forward
        for u in 1:n_nodes
            invD_u = _safe_inv_3x3(D_tilde[u], D_orig[u])
            invD[u] = invD_u
            for pu in U_ptr[u]:(U_ptr[u + 1] - 1)
                v = U_col[pu]
                pl = _find_sorted_col(L_col, L_ptr[v], L_ptr[v + 1] - 1, u)
                if pl != 0
                    D_tilde[v] = D_tilde[v] - L_val[pl] * invD_u * U_val[pu]
                end
            end
        end
    else
        # Real 3x3 Block-ILU(0) (DILU-free full zero-fill block LU in place)
        for u in 1:n_nodes
            for pk in L_ptr[u]:(L_ptr[u + 1] - 1)
                k = L_col[pk]
                Lk = L_val[pk] * invD[k]
                L_val[pk] = Lk
                for pj in U_ptr[k]:(U_ptr[k + 1] - 1)
                    j = U_col[pj]
                    prod = Lk * U_val[pj]
                    if j == u
                        D_tilde[u] = D_tilde[u] - prod
                    elseif j < u
                        pl = _find_sorted_col(L_col, L_ptr[u], L_ptr[u + 1] - 1, j)
                        if pl != 0
                            L_val[pl] = L_val[pl] - prod
                        elseif omega_mbilu > 0.0
                            D_tilde[u] = D_tilde[u] - omega_mbilu * prod
                        end
                    else
                        pu = _find_sorted_col(U_col, U_ptr[u], U_ptr[u + 1] - 1, j)
                        if pu != 0
                            U_val[pu] = U_val[pu] - prod
                        elseif omega_mbilu > 0.0
                            D_tilde[u] = D_tilde[u] - omega_mbilu * prod
                        end
                    end
                end
            end
            invD[u] = _safe_inv_3x3(D_tilde[u], D_orig[u])
        end
    end

    return _BlockILUFactors(invD, L_ptr, L_col, L_val, U_ptr, U_col, U_val, Vector{Float64}(undef, 3 * n_nodes), is_dilu)
end

function _build_block_ilu(
        sim::ImplicitPICSimulation, dt::Float64,
        dofs::Vector{Tuple{Int, Int, Int, Int, SMatrix{3, 3, Float64, 9}}},
        ptype::PrecondType; active_only::Bool = false,
    )::Union{Nothing, _BlockILUFactors}
    (ptype == PRECOND_DILU || ptype == PRECOND_MBILU || ptype == PRECOND_BILU) || return nothing
    isempty(dofs) && return nothing
    return _build_block_ilu_core(sim, dt, dofs, ptype, active_only)
end

struct _ImplicitPrecondOp
    dofs::Vector{Tuple{Int, Int, Int, Int, SMatrix{3, 3, Float64, 9}}}
    precond_type::PrecondType
    ndof::Int
    ilu::Union{Nothing, _BlockILUFactors}
end
_ImplicitPrecondOp(dofs, precond_type::PrecondType, ndof::Int) = _ImplicitPrecondOp(dofs, precond_type, ndof, nothing)
Base.eltype(::Type{_ImplicitPrecondOp}) = Float64
Base.eltype(::_ImplicitPrecondOp) = Float64
Base.size(op::_ImplicitPrecondOp) = (op.ndof, op.ndof)
Base.size(op::_ImplicitPrecondOp, ::Integer) = op.ndof

@inline function _mul_block3_sub(
        B::SMatrix{3, 3, Float64, 9}, x::AbstractVector{Float64}, off::Int,
        v1::Float64, v2::Float64, v3::Float64
    )::NTuple{3, Float64}
    @inbounds begin
        z1 = x[off + 1]; z2 = x[off + 2]; z3 = x[off + 3]
        return (
            v1 - (B[1, 1] * z1 + B[1, 2] * z2 + B[1, 3] * z3),
            v2 - (B[2, 1] * z1 + B[2, 2] * z2 + B[2, 3] * z3),
            v3 - (B[3, 1] * z1 + B[3, 2] * z2 + B[3, 3] * z3),
        )
    end
end

function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_ImplicitPrecondOp, x::AbstractVector{Float64})
    ptype = op.precond_type
    if ptype == PRECOND_NONE
        copyto!(y, x)
        return y
    end
    ilu = op.ilu
    if ilu === nothing
        dofs = op.dofs
        @inbounds for n in eachindex(dofs)
            inv_B = dofs[n][5]
            base = 3 * (n - 1)
            x1 = x[base + 1]; x2 = x[base + 2]; x3 = x[base + 3]
            y[base + 1] = inv_B[1, 1] * x1 + inv_B[1, 2] * x2 + inv_B[1, 3] * x3
            y[base + 2] = inv_B[2, 1] * x1 + inv_B[2, 2] * x2 + inv_B[2, 3] * x3
            y[base + 3] = inv_B[3, 1] * x1 + inv_B[3, 2] * x2 + inv_B[3, 3] * x3
        end
        return y
    end

    invD = ilu.invD
    L_ptr = ilu.L_ptr; L_col = ilu.L_col; L_val = ilu.L_val
    U_ptr = ilu.U_ptr; U_col = ilu.U_col; U_val = ilu.U_val
    tmp = ilu.tmp
    n_nodes = length(invD)

    @inbounds if ilu.is_dilu
        # (D + L) D^{-1} (D + U) y = x
        # 1. w_u = D^{-1} (x_u - sum_{c < u} L_{uc} w_c)
        for u in 1:n_nodes
            bu = 3 * (u - 1)
            r1 = x[bu + 1]; r2 = x[bu + 2]; r3 = x[bu + 3]
            for pl in L_ptr[u]:(L_ptr[u + 1] - 1)
                c = L_col[pl]
                r1, r2, r3 = _mul_block3_sub(L_val[pl], tmp, 3 * (c - 1), r1, r2, r3)
            end
            invD_u = invD[u]
            tmp[bu + 1] = invD_u[1, 1] * r1 + invD_u[1, 2] * r2 + invD_u[1, 3] * r3
            tmp[bu + 2] = invD_u[2, 1] * r1 + invD_u[2, 2] * r2 + invD_u[2, 3] * r3
            tmp[bu + 3] = invD_u[3, 1] * r1 + invD_u[3, 2] * r2 + invD_u[3, 3] * r3
        end
        # 2. y_u = w_u - D^{-1} sum_{j > u} U_{uj} y_j
        for u in n_nodes:-1:1
            bu = 3 * (u - 1)
            r1 = 0.0; r2 = 0.0; r3 = 0.0
            for pu in U_ptr[u]:(U_ptr[u + 1] - 1)
                j = U_col[pu]
                r1, r2, r3 = _mul_block3_sub(U_val[pu], y, 3 * (j - 1), r1, r2, r3) # r = -sum U y
            end
            invD_u = invD[u]
            y[bu + 1] = tmp[bu + 1] + (invD_u[1, 1] * r1 + invD_u[1, 2] * r2 + invD_u[1, 3] * r3)
            y[bu + 2] = tmp[bu + 2] + (invD_u[2, 1] * r1 + invD_u[2, 2] * r2 + invD_u[2, 3] * r3)
            y[bu + 3] = tmp[bu + 3] + (invD_u[3, 1] * r1 + invD_u[3, 2] * r2 + invD_u[3, 3] * r3)
        end
    else
        # (I + L_tilde) (D + U) y = x
        # 1. z_u = x_u - sum_{c < u} L_tilde_{uc} z_c
        for u in 1:n_nodes
            bu = 3 * (u - 1)
            r1 = x[bu + 1]; r2 = x[bu + 2]; r3 = x[bu + 3]
            for pl in L_ptr[u]:(L_ptr[u + 1] - 1)
                c = L_col[pl]
                r1, r2, r3 = _mul_block3_sub(L_val[pl], tmp, 3 * (c - 1), r1, r2, r3)
            end
            tmp[bu + 1] = r1
            tmp[bu + 2] = r2
            tmp[bu + 3] = r3
        end
        # 2. y_u = D^{-1} (z_u - sum_{j > u} U_{uj} y_j)
        for u in n_nodes:-1:1
            bu = 3 * (u - 1)
            r1 = tmp[bu + 1]; r2 = tmp[bu + 2]; r3 = tmp[bu + 3]
            for pu in U_ptr[u]:(U_ptr[u + 1] - 1)
                j = U_col[pu]
                r1, r2, r3 = _mul_block3_sub(U_val[pu], y, 3 * (j - 1), r1, r2, r3)
            end
            invD_u = invD[u]
            y[bu + 1] = invD_u[1, 1] * r1 + invD_u[1, 2] * r2 + invD_u[1, 3] * r3
            y[bu + 2] = invD_u[2, 1] * r1 + invD_u[2, 2] * r2 + invD_u[2, 3] * r3
            y[bu + 3] = invD_u[3, 1] * r1 + invD_u[3, 2] * r2 + invD_u[3, 3] * r3
        end
    end
    return y
end

"""
    solve_implicit_E!(sim::ImplicitPICSimulation, dt::Float64)

Solve the implicit Maxwell system for `sim.node_E_theta` using `Krylov.gmres` or `Krylov.bicgstab`
with matrix-free operator and block-diagonal preconditioning.
"""
function solve_implicit_E!(
        sim::ImplicitPICSimulation, dt::Float64;
        active_only::Bool = false,
        boundary_E_theta::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    if cfg.composite_amr && nlev > 1
        grid.is_gpu && throw(ArgumentError("Composite AMR implicit Maxwell solver (composite_amr=true) is currently CPU-only."))
        active_only && throw(ArgumentError("active_only region Dirichlet lifting is not supported with composite_amr=true."))
        return solve_implicit_E_composite!(sim, dt)
    end
    grid.is_gpu && return _gpu_solve_implicit_E!(sim, dt, active_only, boundary_E_theta)
    t_theta = sim.time + cfg.theta * dt

    assemble_implicit_rhs!(sim, dt)
    if active_only && boundary_E_theta !== nothing
        # Step 1 (Dirichlet lifting): subtract A(0_active, E_MHD_boundary) from active RHS
        for lev in 0:(nlev - 1)
            AMReX.copy!(
                sim.node_matvec_in[lev + 1], boundary_E_theta[lev + 1],
                0, 0, 3, Int(AMReX.n_grow(sim.node_matvec_in[lev + 1])),
            )
            ns = grid.node_status[lev + 1]
            AMReX.each_fab(sim.node_matvec_in[lev + 1]) do mfi, vbx, arr
                ns_arr = AMReX.iarray4(ns, mfi)
                frx, fry, frz = axes(arr)[1:3]
                @inbounds for k in frz, j in fry, i in frx
                    if Bit.is_kinetic_active(ns_arr[i, j, k, 1])
                        arr[i, j, k, 1] = 0.0
                        arr[i, j, k, 2] = 0.0
                        arr[i, j, k, 3] = 0.0
                    end
                end
            end
        end
        apply_maxwell_matvec!(sim, dt; raw_input = true, t_eval = t_theta)
        for lev in 0:(nlev - 1)
            AMReX.saxpy!(sim.node_rhs[lev + 1], -1.0, sim.node_matvec_out[lev + 1], 0, 0, 3, 0)
        end
    elseif sim.has_dirichlet_E_bc
        # Lift inhomogeneous domain / ionospheric Dirichlet E(t_theta) into RHS so A_op is strictly linear
        for lev in 0:(nlev - 1)
            AMReX.set_val!(sim.node_matvec_in[lev + 1], 0.0)
            _apply_sim_node_E_bc!(
                sim, lev, sim.node_matvec_in[lev + 1];
                time = t_theta, clamp_lev_boundary = (lev == 0),
            )
        end
        apply_maxwell_matvec!(sim, dt; raw_input = true, t_eval = t_theta)
        for lev in 0:(nlev - 1)
            AMReX.saxpy!(sim.node_rhs[lev + 1], -1.0, sim.node_matvec_out[lev + 1], 0, 0, 3, 0)
            _zero_dirichlet_E_nodes!(sim.node_rhs[lev + 1], grid, lev, sim.field_bc)
        end
    end

    dofs = collect_owned_node_dofs(sim, dt; active_only = active_only)
    ndof = 3 * length(dofs)
    total_ndof = AMReX.parallel_nprocs() > 1 ? AMReX.parallel_reduce_sum_long(Int64(ndof)) : Int64(ndof)
    if total_ndof == 0
        if active_only && boundary_E_theta !== nothing
            for lev in 0:(nlev - 1)
                AMReX.copy!(
                    sim.node_E_theta[lev + 1], boundary_E_theta[lev + 1],
                    0, 0, 3, Int(AMReX.n_grow(sim.node_E_theta[lev + 1])),
                )
            end
        end
        return nothing
    end

    b_vec = sim.rhs_vec
    x0_vec = sim.sol_vec
    if length(b_vec) != ndof
        resize!(b_vec, ndof)
        resize!(x0_vec, ndof)
    end
    pack_node_mf_to_vec!(b_vec, sim.node_rhs, grid, sim.dof_idx_ref; active_only = active_only)
    if sim.has_dirichlet_E_bc && !(active_only && boundary_E_theta !== nothing)
        for lev in 0:(nlev - 1)
            AMReX.copy!(sim.node_matvec_in[lev + 1], sim.node_E[lev + 1], 0, 0, 3, 0)
            _zero_dirichlet_E_nodes!(sim.node_matvec_in[lev + 1], grid, lev, sim.field_bc)
        end
        pack_node_mf_to_vec!(x0_vec, sim.node_matvec_in, grid, sim.dof_idx_ref; active_only = active_only)
    else
        pack_node_mf_to_vec!(x0_vec, sim.node_E, grid, sim.dof_idx_ref; active_only = active_only)
    end

    # Step 2 (Homogeneous matvec): operator keeps Dirichlet / non-active nodes homogeneous
    A_op = _MaxwellLinearOp(sim, dt, ndof, active_only)
    ilu_factors = _build_block_ilu(sim, dt, dofs, cfg.precond_type; active_only = active_only)
    P_op = _ImplicitPrecondOp(dofs, cfg.precond_type, ndof, ilu_factors)
    b_dist = MPIDistVector(b_vec)
    x0_dist = MPIDistVector(x0_vec)

    use_bicgstab = cfg.krylov_type == SOLVER_BICGSTAB
    niter, rnorm = _krylov_maxwell_solve!(
        sim, A_op, b_dist, x0_dist, P_op, use_bicgstab, cfg.tol, cfg.max_iter, sim.sol_vec,
        cfg.gmres_restart,
    )
    sim.last_krylov_iters = niter
    sim.last_krylov_rnorm = rnorm
    sol = MPIDistVector(sim.sol_vec)
    unpack_vec_to_node_mf!(
        sim.node_E_theta, sol, grid, sim.field_bc;
        apply_bc = false,
        idx_ref = sim.dof_idx_ref,
        active_only = active_only,
    )
    if active_only && boundary_E_theta !== nothing
        # Step 3 (Boundary insertion): restore exterior E_MHD_theta on non-active nodes and sync ghosts
        for lev in 0:(nlev - 1)
            nEth = sim.node_E_theta[lev + 1]
            bEth = boundary_E_theta[lev + 1]
            ns = grid.node_status[lev + 1]
            AMReX.each_fab(nEth) do mfi, _, arr
                b_arr = AMReX.array4(bEth, mfi)
                ns_arr = AMReX.iarray4(ns, mfi)
                frx, fry, frz = axes(arr)[1:3]
                @inbounds for k in frz, j in fry, i in frx
                    if !Bit.is_kinetic_active(ns_arr[i, j, k, 1])
                        arr[i, j, k, 1] = b_arr[i, j, k, 1]
                        arr[i, j, k, 2] = b_arr[i, j, k, 2]
                        arr[i, j, k, 3] = b_arr[i, j, k, 3]
                    end
                end
            end
            _apply_sim_node_E_bc!(sim, lev, nEth; time = t_theta, clamp_lev_boundary = (lev == 0))
        end
    else
        for lev in 0:(nlev - 1)
            _apply_sim_node_E_bc!(sim, lev, sim.node_E_theta[lev + 1]; time = t_theta, clamp_lev_boundary = (lev == 0))
        end
    end
    return nothing
end

"""
    push_particles_implicit_pc!(sp::PicParticles, grid::PICGrid,
                                node_E_theta::Vector{AMReX.JlMultiFab}, node_B::Vector{AMReX.JlMultiFab},
                                dt::Float64; n_pc_iter::Int=2, pbc::ParticleBCConfig=ParticleBCConfig(),
                                current_mf=nothing)

Implicit midpoint particle mover (`ParticlesMover.cpp`): iterates `n_pc_iter` times on each particle's
time-centered position `x_bar = x^n + 0.5 * v_bar * dt` and velocity `v^{n+1}` in `(E^θ, B^n)`.
"""
@inline function _implicit_pc_step(
        E_arr, B_arr, xp::Float64, yp::Float64, zp::Float64,
        u0::Float64, v0::Float64, w0::Float64,
        dt::Float64, qdto2mc::Float64,
        plo::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        n_pc_iter::Int, is_fake_2d::Bool, relativistic::Bool, pusher::PusherType,
        ex_lo::Int, ex_hi::Int, ey_lo::Int, ey_hi::Int, ez_lo::Int, ez_hi::Int,
    )
    if relativistic
        inv_g0 = 1.0 / sqrt(1.0 + u0 * u0 + v0 * v0 + w0 * w0)
        vx0 = u0 * inv_g0; vy0 = v0 * inv_g0; vz0 = w0 * inv_g0
        u_bar = vx0; v_bar = vy0; w_bar = vz0
        unp1 = u0; vnp1 = v0; wnp1 = w0
        for iter in 1:n_pc_iter
            x_eval = iter == 1 ? xp : (xp + 0.5 * u_bar * dt)
            y_eval = iter == 1 ? yp : (yp + 0.5 * v_bar * dt)
            z_eval = is_fake_2d ? 0.0 : (iter == 1 ? zp : (zp + 0.5 * w_bar * dt))
            (i0, j0, k0), _, weights = find_node_interpolation_cic(x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d)
            i0 = clamp(i0, ex_lo, ex_hi); j0 = clamp(j0, ey_lo, ey_hi)
            k0 = is_fake_2d ? k0 : clamp(k0, ez_lo, ez_hi)
            ex, ey, ez = interpolate_node_vector_cic(E_arr, i0, j0, k0, weights, is_fake_2d)
            bx, by, bz = interpolate_node_vector_cic(B_arr, i0, j0, k0, weights, is_fake_2d)
            unp1, vnp1, wnp1 = push_velocity_4vel(pusher, u0, v0, w0, ex, ey, ez, bx, by, bz, qdto2mc)
            inv_g1 = 1.0 / sqrt(1.0 + unp1 * unp1 + vnp1 * vnp1 + wnp1 * wnp1)
            u_bar = 0.5 * (vx0 + unp1 * inv_g1)
            v_bar = 0.5 * (vy0 + vnp1 * inv_g1)
            w_bar = 0.5 * (vz0 + wnp1 * inv_g1)
        end
        return (unp1, vnp1, wnp1, u_bar, v_bar, w_bar)
    else
        u_bar = u0; v_bar = v0; w_bar = w0
        unp1 = u0; vnp1 = v0; wnp1 = w0
        for iter in 1:n_pc_iter
            x_eval = iter == 1 ? xp : (xp + 0.5 * u_bar * dt)
            y_eval = iter == 1 ? yp : (yp + 0.5 * v_bar * dt)
            z_eval = is_fake_2d ? 0.0 : (iter == 1 ? zp : (zp + 0.5 * w_bar * dt))
            (i0, j0, k0), _, weights = find_node_interpolation_cic(x_eval, y_eval, z_eval, plo, inv_dx, is_fake_2d)
            i0 = clamp(i0, ex_lo, ex_hi); j0 = clamp(j0, ey_lo, ey_hi)
            k0 = is_fake_2d ? k0 : clamp(k0, ez_lo, ez_hi)
            ex, ey, ez = interpolate_node_vector_cic(E_arr, i0, j0, k0, weights, is_fake_2d)
            bx, by, bz = interpolate_node_vector_cic(B_arr, i0, j0, k0, weights, is_fake_2d)
            unp1, vnp1, wnp1 = boris_push_nonrelativistic(u0, v0, w0, ex, ey, ez, bx, by, bz, qdto2mc)
            u_bar = 0.5 * (u0 + unp1)
            v_bar = 0.5 * (v0 + vnp1)
            w_bar = 0.5 * (w0 + wnp1)
        end
        return (unp1, vnp1, wnp1, u_bar, v_bar, w_bar)
    end
end

@inline function _push_particles_implicit_tile!(
        E_arr, B_arr, j_arr, has_current::Bool,
        idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np::Int,
        plo::NTuple{3, Float64}, phi::NTuple{3, Float64},
        dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64}, inv_vol::Float64,
        dt::Float64, inv_dt::Float64, qdto2mc::Float64, q_factor::Float64,
        n_pc_iter::Int, is_neutral::Bool, is_fake_2d::Bool, is_per::NTuple{3, Bool},
        use_body::Bool, bcenter::NTuple{3, Float64}, body_radius::Float64, brad2::Float64,
        bshape::BS, bblo::NTuple{3, Float64}, bbhi::NTuple{3, Float64}, dx_min::Float64,
        pbc::ParticleBCConfig, relativistic::Bool, pusher::PusherType,
        defer_body_bc::Bool = false,
        max_subcycles::Int = 1,
        wc_dt_max::Float64 = 0.25,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    e_ax = axes(E_arr)
    ex_lo = first(e_ax[1]); ex_hi = last(e_ax[1]) - 1
    ey_lo = first(e_ax[2]); ey_hi = last(e_ax[2]) - 1
    ez_lo = first(e_ax[3]); ez_hi = last(e_ax[3]) - 1

    @inbounds for p in 1:np
        if !AMReX.is_valid_idcpu(idv[p])
            continue
        end
        xp = pxv[p]
        yp = pyv[p]
        zp = is_fake_2d ? 0.0 : pzv[p]
        u0 = upv[p]
        v0 = vpv[p]
        w0 = wpv[p]

        if is_neutral
            if relativistic
                inv_g0 = 1.0 / sqrt(1.0 + u0 * u0 + v0 * v0 + w0 * w0)
                pxv[p] = xp + (u0 * inv_g0) * dt
                pyv[p] = yp + (v0 * inv_g0) * dt
                if !is_fake_2d
                    pzv[p] = zp + (w0 * inv_g0) * dt
                end
            else
                pxv[p] = xp + u0 * dt
                pyv[p] = yp + v0 * dt
                if !is_fake_2d
                    pzv[p] = zp + w0 * dt
                end
            end
            apply_particle_domain_bc!(
                pxv, pyv, pzv, upv, vpv, wpv, idv, p,
                plo, phi, is_per, pbc, is_fake_2d
            )
            continue
        end

        n_sub = 1
        if max_subcycles > 1
            (i0_b, j0_b, k0_b), _, w_b = find_node_interpolation_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
            i0_b = clamp(i0_b, ex_lo, ex_hi); j0_b = clamp(j0_b, ey_lo, ey_hi)
            k0_b = is_fake_2d ? k0_b : clamp(k0_b, ez_lo, ez_hi)
            bx0, by0, bz0 = interpolate_node_vector_cic(B_arr, i0_b, j0_b, k0_b, w_b, is_fake_2d)
            bmag = sqrt(bx0 * bx0 + by0 * by0 + bz0 * bz0)
            wcdt = abs(2.0 * qdto2mc) * bmag
            if relativistic
                wcdt /= sqrt(1.0 + u0 * u0 + v0 * v0 + w0 * w0)
            end
            n_sub = clamp(ceil(Int, wcdt / max(wc_dt_max, 0.05)), 1, max_subcycles)
        end

        if n_sub == 1
            unp1, vnp1, wnp1, u_bar, v_bar, w_bar = _implicit_pc_step(
                E_arr, B_arr, xp, yp, zp, u0, v0, w0, dt, qdto2mc,
                plo, inv_dx, n_pc_iter, is_fake_2d, relativistic, pusher,
                ex_lo, ex_hi, ey_lo, ey_hi, ez_lo, ez_hi,
            )
            if n_pc_iter == 1
                if relativistic
                    inv_g1 = 1.0 / sqrt(1.0 + unp1 * unp1 + vnp1 * vnp1 + wnp1 * wnp1)
                    u_drift = unp1 * inv_g1; v_drift = vnp1 * inv_g1; w_drift = wnp1 * inv_g1
                else
                    u_drift = unp1; v_drift = vnp1; w_drift = wnp1
                end
            else
                u_drift = u_bar; v_drift = v_bar; w_drift = w_bar
            end
            x_new = xp + u_drift * dt
            y_new = yp + v_drift * dt
            z_new = is_fake_2d ? 0.0 : (zp + w_drift * dt)

            if has_current
                deposit_esirkepov!(
                    j_arr, (xp, yp, zp), (x_new, y_new, z_new),
                    q_factor * qpv[p], w_drift,
                    plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d
                )
            end
            u_fin = unp1; v_fin = vnp1; w_fin = wnp1
        else
            inv_nsub = 1.0 / n_sub
            dt_sub = dt * inv_nsub
            qdto2mc_sub = qdto2mc * inv_nsub
            x_cur = xp; y_cur = yp; z_cur = zp
            u_cur = u0; v_cur = v0; w_cur = w0
            qp_p = q_factor * qpv[p]
            was_absorbed = false
            for _sub in 1:n_sub
                unp1, vnp1, wnp1, u_bar, v_bar, w_bar = _implicit_pc_step(
                    E_arr, B_arr, x_cur, y_cur, z_cur, u_cur, v_cur, w_cur, dt_sub, qdto2mc_sub,
                    plo, inv_dx, n_pc_iter, is_fake_2d, relativistic, pusher,
                    ex_lo, ex_hi, ey_lo, ey_hi, ez_lo, ez_hi,
                )
                if n_pc_iter == 1
                    if relativistic
                        inv_g1 = 1.0 / sqrt(1.0 + unp1 * unp1 + vnp1 * vnp1 + wnp1 * wnp1)
                        u_drift = unp1 * inv_g1; v_drift = vnp1 * inv_g1; w_drift = wnp1 * inv_g1
                    else
                        u_drift = unp1; v_drift = vnp1; w_drift = wnp1
                    end
                else
                    u_drift = u_bar; v_drift = v_bar; w_drift = w_bar
                end
                x_s = x_cur + u_drift * dt_sub
                y_s = y_cur + v_drift * dt_sub
                z_s = is_fake_2d ? 0.0 : (z_cur + w_drift * dt_sub)
                if has_current
                    deposit_esirkepov!(
                        j_arr, (x_cur, y_cur, z_cur), (x_s, y_s, z_s),
                        qp_p, w_drift * inv_nsub,
                        plo, inv_dx, dx, inv_dt, inv_vol, is_fake_2d
                    )
                end
                x_cur = x_s; y_cur = y_s; z_cur = z_s
                u_cur = unp1; v_cur = vnp1; w_cur = wnp1
                if use_body && !(defer_body_bc && !is_neutral)
                    absorbed_s, xb, yb, zb, ub, vb, wb = _apply_particle_body_bc(
                        x_cur, y_cur, z_cur, u_cur, v_cur, w_cur,
                        bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                        _body_pbc_absorbs(pbc), is_fake_2d,
                    )
                    if absorbed_s
                        idv[p] = AMReX.make_invalid_idcpu(idv[p])
                        was_absorbed = true
                        break
                    end
                    x_cur = xb; y_cur = yb; z_cur = zb
                    u_cur = ub; v_cur = vb; w_cur = wb
                end
            end
            was_absorbed && continue
            x_new = x_cur; y_new = y_cur; z_new = z_cur
            u_fin = u_cur; v_fin = v_cur; w_fin = w_cur
        end

        upv[p] = u_fin
        vpv[p] = v_fin
        wpv[p] = w_fin
        pxv[p] = x_new
        pyv[p] = y_new
        if !is_fake_2d
            pzv[p] = z_new
        end

        if n_sub == 1 && use_body && !(defer_body_bc && !is_neutral)
            absorbed_b, xb, yb, zb, ub, vb, wb = _apply_particle_body_bc(
                x_new, y_new, z_new, u_fin, v_fin, w_fin,
                bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                _body_pbc_absorbs(pbc), is_fake_2d,
            )
            if absorbed_b
                idv[p] = AMReX.make_invalid_idcpu(idv[p])
                continue
            end
            pxv[p] = xb
            pyv[p] = yb
            if !is_fake_2d
                pzv[p] = zb
            end
            upv[p] = ub
            vpv[p] = vb
            wpv[p] = wb
        end

        apply_particle_domain_bc!(
            pxv, pyv, pzv, upv, vpv, wpv, idv, p,
            plo, phi, is_per, pbc, is_fake_2d
        )
    end
    return nothing
end

function push_particles_implicit_pc!(
        sp::PicParticles, grid::PICGrid,
        node_E_theta::AbstractVector{<:AMReX.JlMultiFab}, node_B::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64; n_pc_iter::Int = 1, pbc::ParticleBCConfig = ParticleBCConfig(),
        current_mf::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
        relativistic::Bool = false, pusher::PusherType = PUSHER_BORIS,
        defer_body_bc::Bool = false, do_redistribute::Bool = true,
        max_subcycles::Int = 1, wc_dt_max::Float64 = 0.25,
    )
    grid.is_gpu && return _gpu_push_particles_implicit_pc!(
        sp, grid, node_E_theta, node_B, dt, n_pc_iter, pbc, current_mf, relativistic, pusher,
        defer_body_bc, do_redistribute, max_subcycles, wc_dt_max,
    )
    return _push_particles_implicit_pc_typed!(
        sp, grid, node_E_theta, node_B, dt, n_pc_iter, pbc, current_mf, relativistic, pusher,
        defer_body_bc, do_redistribute, max_subcycles, wc_dt_max, grid.body_shape_eff,
    )
end

@noinline function _push_particles_implicit_pc_typed!(
        sp::PicParticles, grid::PICGrid,
        node_E_theta::AbstractVector{<:AMReX.JlMultiFab}, node_B::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64, n_pc_iter::Int, pbc::ParticleBCConfig,
        current_mf::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}},
        relativistic::Bool, pusher::PusherType,
        defer_body_bc::Bool, do_redistribute::Bool,
        max_subcycles::Int, wc_dt_max::Float64,
        bshape::BS,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    nlev = n_levels(grid)
    qdto2mc = sp.qom * 0.5 * dt
    inv_dt = 1.0 / dt
    # `qp` already stores signed `sp.charge * n * vol / npcel`.
    q_factor = sp.config.is_neutral ? 0.0 : 1.0
    is_neutral = sp.config.is_neutral
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    body_radius = grid.config.body_radius
    brad2 = body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    has_current = current_mf !== nothing
    use_threads = Threads.nthreads() > 1

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        phi = prob_hi(grid, lev)
        dx = cell_size(grid, lev)
        dx_min = is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
        inv_dx = inv_cell_size(grid, lev)
        inv_vol = inv_cell_volume(grid, lev)
        E_mf = node_E_theta[lev + 1]
        B_mf = node_B[lev + 1]

        if !use_threads
            AMReX.each_fab(E_mf) do mfi, vbx, E_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return
                B_arr = AMReX.array4(B_mf, mfi)
                j_arr = has_current ? AMReX.array4(current_mf[lev + 1], mfi) : E_arr
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                _push_particles_implicit_tile!(
                    E_arr, B_arr, j_arr, has_current,
                    sv.idcpu, sv.px, sv.py, sv.pz,
                    sv.real[1], sv.real[2], sv.real[3], sv.real[4], np,
                    plo, phi, dx, inv_dx, inv_vol,
                    dt, inv_dt, qdto2mc, q_factor,
                    n_pc_iter, is_neutral, is_fake_2d, is_per,
                    use_body, bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                    pbc, relativistic, pusher, defer_body_bc,
                    max_subcycles, wc_dt_max,
                )
            end
        else
            Arr4 = AMReX.Array4View{AMReX.AMREX_REAL_TYPE}
            TileDesc = Tuple{
                Arr4, Arr4, Arr4,
                AMReX.PtrVector{UInt64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64},
                AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, AMReX.PtrVector{Float64}, Int,
            }
            tiles = TileDesc[]
            AMReX.each_fab(E_mf) do mfi, vbx, E_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return
                B_arr = AMReX.array4(B_mf, mfi)
                j_arr = has_current ? AMReX.array4(current_mf[lev + 1], mfi) : E_arr
                sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
                push!(
                    tiles, (
                        E_arr, B_arr, j_arr, sv.idcpu, sv.px, sv.py, sv.pz,
                        sv.real[1], sv.real[2], sv.real[3], sv.real[4], np,
                    )
                )
            end
            if !isempty(tiles)
                if Threads.nthreads() > 1 && length(tiles) > 1
                    Threads.@threads :static for t in eachindex(tiles)
                        E_arr, B_arr, j_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np = tiles[t]
                        _push_particles_implicit_tile!(
                            E_arr, B_arr, j_arr, has_current,
                            idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np,
                            plo, phi, dx, inv_dx, inv_vol,
                            dt, inv_dt, qdto2mc, q_factor,
                            n_pc_iter, is_neutral, is_fake_2d, is_per,
                            use_body, bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                            pbc, relativistic, pusher, defer_body_bc,
                            max_subcycles, wc_dt_max,
                        )
                    end
                else
                    for t in eachindex(tiles)
                        E_arr, B_arr, j_arr, idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np = tiles[t]
                        _push_particles_implicit_tile!(
                            E_arr, B_arr, j_arr, has_current,
                            idv, pxv, pyv, pzv, qpv, upv, vpv, wpv, np,
                            plo, phi, dx, inv_dx, inv_vol,
                            dt, inv_dt, qdto2mc, q_factor,
                            n_pc_iter, is_neutral, is_fake_2d, is_per,
                            use_body, bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                            pbc, relativistic, pusher, defer_body_bc,
                            max_subcycles, wc_dt_max,
                        )
                    end
                end
            end
        end
    end

    if do_redistribute
        AMReX.redistribute!(sp.pc)
    end
    return nothing
end

"""
    update_fields_from_E_theta!(sim::ImplicitPICSimulation, dt::Float64)

Advance `center_B` via `B^{n+1} = B^n - dt * curl(E^θ)`, update `node_B`, and update `node_E`
via `E^{n+1} = (1/θ) * E^θ - ((1-θ)/θ) * E^n` matching `PicFieldSolver.cpp`.
"""
@noinline function _update_E_tapered_theta_cpu!(
        nE::AMReX.JlMultiFab, nEth::AMReX.JlMultiFab,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, bcenter::NTuple{3, Float64},
        is_f2d::Bool, theta::Float64, bc::BodyCollarConfig,
    )
    z_mid = plo[3] + 0.5 * dx[3]
    AMReX.each_fab(nE) do mfi, vbx, e_arr
        eth_arr = AMReX.array4(nEth, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            x = plo[1] + i * dx[1]
            y = plo[2] + j * dx[2]
            z = is_f2d ? z_mid : (plo[3] + k * dx[3])
            th_loc = _collar_theta(_collar_weight_at(x, y, z, bcenter, is_f2d, bc), theta, bc)
            inv_th_loc = 1.0 / th_loc
            c_old_loc = 1.0 - inv_th_loc
            for c in 1:3
                e_arr[i, j, k, c] = inv_th_loc * eth_arr[i, j, k, c] + c_old_loc * e_arr[i, j, k, c]
            end
        end
    end
    return nothing
end

function update_fields_from_E_theta!(sim::ImplicitPICSimulation, dt::Float64)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    theta = cfg.theta
    inv_th = 1.0 / theta
    c_old = 1.0 - inv_th
    t_theta = sim.time + theta * dt
    t_end = sim.time + dt
    bc_raw = sim.body_collar
    has_taper_th = bc_raw !== nothing && _has_tapered_theta(bc_raw)
    bc_val::BodyCollarConfig = has_taper_th ? bc_raw : BodyCollarConfig()

    use_amr_divfree = !grid.is_gpu && (cfg.use_curl_upwind_B || (cfg.composite_amr && nlev > 1))
    bmode = sim.field_bc.body_mode != BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    freeze_body_B = grid.config.use_body && (bmode == BODY_LINETIED || bmode == BODY_CONDUCTING || bmode == BODY_IONOSPHERE)

    _with_gpu_stream(grid) do
        if use_amr_divfree
            if cfg.use_upwind_B && cfg.use_curl_upwind_B
                prepare_curl_upwind_vac_speed!(sim)
            end
            ng_node = Int(AMReX.n_grow(sim.node_E_theta[1]))
            node_emf = _ensure_node_mf_vec(sim.node_emf, grid, 3, ng_node)
            sim.node_emf = node_emf
            cache = _ensure_nodal_shell_cache!(sim)

            for lev in 0:(nlev - 1)
                geom = geometry(grid, lev)
                AMReX.copy!(node_emf[lev + 1], sim.node_E_theta[lev + 1], 0, 0, 3, ng_node)
                if cfg.use_upwind_B && cfg.use_curl_upwind_B
                    add_curl_upwind_E!(sim, node_emf[lev + 1], lev, dt)
                end
                AMReX.override_sync!(node_emf[lev + 1], grid.node_status[lev + 1], Bit.is_owner, geom; ncomp = 3)
                AMReX.fill_boundary!(node_emf[lev + 1], geom)
                apply_fake2d_k_clamp!(node_emf[lev + 1], grid.is_fake_2d)
                _apply_sim_node_E_bc!(sim, lev, node_emf[lev + 1]; time = t_theta, clamp_lev_boundary = (lev == 0))
            end

            if nlev > 1
                fill_interface_and_ghost_emf_from_coarse!(
                    node_emf, grid, cache;
                    apply_bc_cb = (mf, flev) -> _apply_sim_node_E_bc!(sim, flev, mf; time = t_theta, clamp_lev_boundary = false),
                )
                if cfg.use_upwind_B && cfg.use_curl_upwind_B
                    for lev in 1:(nlev - 1)
                        add_ghost_curl_upwind_E!(sim, node_emf[lev + 1], lev, dt)
                    end
                end
            end

            for lev in 0:(nlev - 1)
                geom = geometry(grid, lev)
                inv_dx = inv_cell_size(grid, lev)
                cCurlE = sim.center_curl_E[lev + 1]
                cB = sim.center_B[lev + 1]
                curl_node_to_center!(node_emf[lev + 1], cCurlE, inv_dx; is_fake_2d = grid.is_fake_2d)
                if freeze_body_B
                    cs_mf = grid.cell_status[lev + 1]
                    g_z = grid.is_fake_2d ? 0 : 1
                    AMReX.each_fab(cCurlE) do mfi, vbx, arr
                        st_arr = AMReX.iarray4(cs_mf, mfi)
                        rx0, ry0, rz0 = AMReX.bounds(vbx)
                        gx = (first(rx0) - 1):(last(rx0) + 1)
                        gy = (first(ry0) - 1):(last(ry0) + 1)
                        gz = (first(rz0) - g_z):(last(rz0) + g_z)
                        @inbounds for k in gz, j in gy, i in gx
                            if Bit.is_body_interior(st_arr[i, j, k, 1])
                                arr[i, j, k, 1] = 0.0
                                arr[i, j, k, 2] = 0.0
                                arr[i, j, k, 3] = 0.0
                            end
                        end
                    end
                end
                ng_upd = min(1, min(Int(AMReX.n_grow(cB)), Int(AMReX.n_grow(cCurlE))))
                AMReX.saxpy!(cB, -dt, cCurlE, 0, 0, 3, ng_upd)
                AMReX.fill_boundary!(cB, geom)
                apply_fake2d_k_clamp!(cB, grid.is_fake_2d)
            end

            if nlev > 1
                rs = _ensure_relax_state!(sim)
                for clev in (nlev - 2):-1:0
                    relax_covered_B_to_fine!(
                        sim.center_B, grid, clev, rs;
                        relax_weight = 1.0, vac_relax_weight = 0.02,
                        node_chi_p = sim.node_chi_p,
                    )
                end
            end

            for lev in 0:(nlev - 1)
                cB = sim.center_B[lev + 1]
                nE = sim.node_E[lev + 1]
                nEth = sim.node_E_theta[lev + 1]
                if lev == 0
                    _apply_sim_center_B_bc!(sim, lev, cB; time = t_end, clamp_lev_boundary = true)
                else
                    # Preserve evolved layer-1 coarse-fine ghosts on fine levels
                    AMReX.fill_boundary!(cB, geometry(grid, lev))
                    apply_fake2d_k_clamp!(cB, grid.is_fake_2d)
                    _apply_sim_center_B_bc!(sim, lev, cB; time = t_end, clamp_lev_boundary = false)
                end
                average_center_to_node!(cB, sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
                _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = t_end, clamp_lev_boundary = (lev == 0))

                if has_taper_th
                    _update_E_tapered_theta_cpu!(
                        nE, nEth, prob_lo(grid, lev), cell_size(grid, lev),
                        grid.config.body_center, grid.is_fake_2d, theta, bc_val,
                    )
                else
                    AMReX.lincomb!(nE, inv_th, nEth, 0, c_old, nE, 0, 0, 3, Int(AMReX.n_grow(nE)))
                end
                _apply_sim_node_E_bc!(sim, lev, nE; time = t_end, clamp_lev_boundary = (lev == 0))
            end

            if cfg.composite_amr && nlev > 1
                st = composite_setup!(sim)
                _composite_fill_ghost!(sim.node_E, sim, st, :final, t_end)
            end
        else
            for lev in 0:(nlev - 1)
                inv_dx = inv_cell_size(grid, lev)
                cCurlE = sim.center_curl_E[lev + 1]
                cB = sim.center_B[lev + 1]
                nE = sim.node_E[lev + 1]
                nEth = sim.node_E_theta[lev + 1]

                # Optional Rusanov curl-upwind B stabilization (Pic::add_curl_upwind_E)
                if cfg.use_curl_upwind_B || cfg.use_upwind_B
                    a_up = cfg.fixed_upwind_vel > 0.0 ? cfg.fixed_upwind_vel : 0.25
                    AMReX.copy!(sim.node_matvec_in[lev + 1], nEth, 0, 0, 3, Int(AMReX.n_grow(nEth)))
                    cs_mf = grid.cell_status[lev + 1]
                    use_body = grid.config.use_body
                    if grid.is_gpu
                        _gpu_add_curl_upwind_E!(
                            sim.node_matvec_in[lev + 1], cB, cs_mf, a_up, grid.is_fake_2d, use_body,
                        )
                    else
                        AMReX.each_fab(sim.node_matvec_in[lev + 1]) do mfi, vbx, arr_e
                            arr_b = AMReX.array4(cB, mfi)
                            cs_arr = AMReX.iarray4(cs_mf, mfi)
                            rx, ry, rz = AMReX.bounds(vbx)
                            is_f2d = grid.is_fake_2d
                            @inbounds for k in rz, j in ry, i in rx
                                # First-order Rusanov jump e_d × (B^R - B^L), masked across body cells
                                body_c = use_body && Bit.is_body(cs_arr[i, j, k, 1])
                                mx = !(body_c || (use_body && Bit.is_body(cs_arr[i - 1, j, k, 1])))
                                my = !(body_c || (use_body && Bit.is_body(cs_arr[i, j - 1, k, 1])))
                                db_x_y = mx ? (arr_b[i, j, k, 2] - arr_b[i - 1, j, k, 2]) : 0.0
                                db_x_z = mx ? (arr_b[i, j, k, 3] - arr_b[i - 1, j, k, 3]) : 0.0
                                db_y_x = my ? (arr_b[i, j, k, 1] - arr_b[i, j - 1, k, 1]) : 0.0
                                db_y_z = my ? (arr_b[i, j, k, 3] - arr_b[i, j - 1, k, 3]) : 0.0
                                if !is_f2d
                                    mz = !(body_c || (use_body && Bit.is_body(cs_arr[i, j, k - 1, 1])))
                                    db_z_x = mz ? (arr_b[i, j, k, 1] - arr_b[i, j, k - 1, 1]) : 0.0
                                    db_z_y = mz ? (arr_b[i, j, k, 2] - arr_b[i, j, k - 1, 2]) : 0.0
                                    arr_e[i, j, k, 1] += 0.5 * a_up * (db_y_z - db_z_y)
                                    arr_e[i, j, k, 2] += 0.5 * a_up * (db_z_x - db_x_z)
                                else
                                    arr_e[i, j, k, 1] += 0.5 * a_up * db_y_z
                                    arr_e[i, j, k, 2] += -0.5 * a_up * db_x_z
                                end
                                arr_e[i, j, k, 3] += 0.5 * a_up * (db_x_y - db_y_x)
                            end
                        end
                    end
                    _apply_sim_node_E_bc!(sim, lev, sim.node_matvec_in[lev + 1]; time = t_theta, clamp_lev_boundary = (lev == 0))
                    curl_node_to_center!(sim.node_matvec_in[lev + 1], cCurlE, inv_dx; is_fake_2d = grid.is_fake_2d)
                else
                    curl_node_to_center!(nEth, cCurlE, inv_dx; is_fake_2d = grid.is_fake_2d)
                end

                AMReX.saxpy!(cB, -dt, cCurlE, 0, 0, 3, 0)
                _apply_sim_center_B_bc!(sim, lev, cB; time = t_end, clamp_lev_boundary = (lev == 0))
                average_center_to_node!(cB, sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
                _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = t_end, clamp_lev_boundary = (lev == 0))

                if has_taper_th
                    if grid.is_gpu
                        _gpu_update_E_tapered_theta!(nE, nEth, grid, lev, theta, bc_val)
                    else
                        _update_E_tapered_theta_cpu!(
                            nE, nEth, prob_lo(grid, lev), cell_size(grid, lev),
                            grid.config.body_center, grid.is_fake_2d, theta, bc_val,
                        )
                    end
                else
                    AMReX.lincomb!(nE, inv_th, nEth, 0, c_old, nE, 0, 0, 3, Int(AMReX.n_grow(nE)))
                end
                _apply_sim_node_E_bc!(sim, lev, nE; time = t_end, clamp_lev_boundary = (lev == 0))
            end
        end

        if cfg.use_hyperbolic_divB_cleaning
            solve_hyp_divB!(sim, dt; time = t_end)
        end
    end
    return nothing
end

"""
    solve_hyp_divB!(sim::ImplicitPICSimulation, dt::Float64)

Dedner-style hyperbolic `∇⋅B` cleaning on `sim.center_B` using `sim.center_hyp_phi`.
"""
function solve_hyp_divB!(sim::ImplicitPICSimulation, dt::Float64; time::Float64 = sim.time + dt)
    dt <= 0.0 && return nothing
    sim.grid.is_gpu && return _gpu_solve_hyp_divB!(sim, dt, time)
    grid = sim.grid
    decay = 1.0 - clamp(sim.solver_cfg.hyp_decay, 0.0, 1.0)
    is_fake_2d = grid.is_fake_2d

    for lev in 0:(n_levels(grid) - 1)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        ch = 0.8 * min(dx[1], dx[2]) / dt
        coef = -dt * ch * ch
        cB = sim.center_B[lev + 1]
        cPhi = sim.center_hyp_phi[lev + 1]
        cDivB = sim.center_div_E[lev + 1] # reuse 1-comp cell scratch

        div_center_to_center!(cB, cDivB, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.each_fab(cPhi) do mfi, vbx, arr_phi
            arr_db = AMReX.array4(cDivB, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                arr_phi[i, j, k, 1] = (arr_phi[i, j, k, 1] + coef * arr_db[i, j, k, 1]) * decay
            end
        end
        apply_pe_zero_gradient_bc!(grid, lev, cPhi)

        AMReX.each_fab(cB) do mfi, vbx, arr_b
            arr_phi = AMReX.array4(cPhi, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                arr_b[i, j, k, 1] -= dt * 0.5 * inv_dx[1] * (arr_phi[i + 1, j, k, 1] - arr_phi[i - 1, j, k, 1])
                arr_b[i, j, k, 2] -= dt * 0.5 * inv_dx[2] * (arr_phi[i, j + 1, k, 1] - arr_phi[i, j - 1, k, 1])
                if !is_fake_2d
                    arr_b[i, j, k, 3] -= dt * 0.5 * inv_dx[3] * (arr_phi[i, j, k + 1, 1] - arr_phi[i, j, k - 1, 1])
                end
            end
        end
        _apply_sim_center_B_bc!(sim, lev, cB; time = time)
        average_center_to_node!(cB, sim.node_B[lev + 1]; is_fake_2d = is_fake_2d)
        _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = time)
    end
    return nothing
end

"""
    calc_implicit_dt(sim::ImplicitPICSimulation; prev_dt::Float64 = 0.0) -> Float64

Compute adaptive CFL timestep `dt = cfl * dx_min / u_max` across all species and levels,
skipping body nodes and vacuum nodes (`rho <= vacuum_density`), clamping speed by `c = 1`
when `relativistic=true` and `umax_cap` when positive, and limiting step growth by
`dt_growth_max * prev_dt`.
"""
function calc_implicit_dt(sim::ImplicitPICSimulation; prev_dt::Float64 = 0.0)::Float64
    grid = sim.grid
    grid.is_gpu && return _gpu_calc_implicit_dt(sim, prev_dt)
    cfg = sim.solver_cfg
    use_body = grid.config.use_body
    vac_rho = max(0.0, cfg.vacuum_density)
    relativistic = cfg.relativistic
    umax_cap = cfg.umax_cap
    dt_min = Inf
    u_max_ref = Ref(0.0)
    is_mpi = AMReX.parallel_nprocs() > 1
    for lev in 0:(n_levels(grid) - 1)
        dx = cell_size(grid, lev)
        dx_min = grid.is_fake_2d ? min(dx[1], dx[2]) : min(dx[1], dx[2], dx[3])
        if cfg.fixed_umax > 0.0
            u_max = cfg.fixed_umax
        else
            u_max_ref[] = 0.0
            ns_mf = grid.node_status[lev + 1]
            for s in 1:length(sim.species)
                AMReX.each_fab(sim.node_plasma[s][lev + 1]) do mfi, vbx, arr_m
                    ns_arr = AMReX.iarray4(ns_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    u_fab = 0.0
                    @inbounds for k in rz, j in ry, i in rx
                        (use_body && Bit.is_body(ns_arr[i, j, k, 1])) && continue
                        rho = abs(arr_m[i, j, k, iRho_])
                        if rho > vac_rho
                            inv_r = 1.0 / rho
                            ux = arr_m[i, j, k, iMx_] * inv_r
                            uy = arr_m[i, j, k, iMy_] * inv_r
                            uz = arr_m[i, j, k, iMz_] * inv_r
                            vth = sqrt(max(0.0, (arr_m[i, j, k, iPxx_] + arr_m[i, j, k, iPyy_] + arr_m[i, j, k, iPzz_]) * inv_r / 3.0))
                            um = sqrt(ux * ux + uy * uy + uz * uz) + 3.0 * vth
                            relativistic && (um = min(um, 1.0))
                            umax_cap > 0.0 && (um = min(um, umax_cap))
                            um > u_fab && (u_fab = um)
                        end
                    end
                    u_fab > u_max_ref[] && (u_max_ref[] = u_fab)
                end
            end
            u_max = is_mpi ? Float64(AMReX.parallel_reduce_max_real(u_max_ref[])) : u_max_ref[]
        end
        if u_max > 1.0e-12
            dt_min = min(dt_min, cfg.cfl * dx_min / u_max)
        end
    end
    dt_glob = is_mpi ? Float64(AMReX.parallel_reduce_min_real(dt_min)) : dt_min
    dt_out = isfinite(dt_glob) ? dt_glob : 0.05
    if prev_dt > 0.0 && cfg.dt_growth_max > 0.0
        dt_out = min(dt_out, cfg.dt_growth_max * prev_dt)
    end
    return dt_out
end

# ---------------------------------------------------------------------------
# Energy-Conserving Div(E) Cleaning via Particle Position Adjustment
# (GL-ECSIM, Chen & Tóth 2019; PicDivE.cpp)
# ---------------------------------------------------------------------------

@inline function _collar_divE_mask(
        x::Float64, y::Float64, z::Float64,
        bcenter::NTuple{3, Float64}, is_fake_2d::Bool,
        bc::BodyCollarConfig, thresh::Float64,
    )::Float64
    w = _collar_weight_at(x, y, z, bcenter, is_fake_2d, bc)
    w <= 0.0 && return 1.0
    (thresh <= 0.0 || w >= thresh) && return 0.0
    return 0.5 * (1.0 + cos(π * (w / thresh)))
end

@inline function _divE_outer_axes_active(grid::PICGrid)::NTuple{3, Bool}
    is_per = grid.config.is_periodic
    is_f2d = grid.is_fake_2d
    rx_c, ry_c, rz_c = grid.domain_bounds[1]
    ax1 = !is_per[1] && (last(rx_c) - first(rx_c) + 1 >= 3)
    ax2 = !is_per[2] && (last(ry_c) - first(ry_c) + 1 >= 3)
    ax3 = !is_f2d && !is_per[3] && (last(rz_c) - first(rz_c) + 1 >= 3)
    return (ax1, ax2, ax3)
end

@inline function _is_divE_outer_zero_cell(
        i::Int, j::Int, k::Int,
        dlo_c::NTuple{3, Int}, dhi_c::NTuple{3, Int},
        outer_ax::NTuple{3, Bool},
    )::Bool
    (outer_ax[1] && (i == dlo_c[1] || i == dhi_c[1])) && return true
    (outer_ax[2] && (j == dlo_c[2] || j == dhi_c[2])) && return true
    (outer_ax[3] && (k == dlo_c[3] || k == dhi_c[3])) && return true
    return false
end

@noinline function _zero_divE_outer_normal!(gphi_mf::AMReX.JlMultiFab, grid::PICGrid, lev::Int)
    lev == 0 || return nothing
    outer_ax = _divE_outer_axes_active(grid)
    (outer_ax[1] || outer_ax[2] || outer_ax[3]) || return nothing
    rx_c, ry_c, rz_c = grid.domain_bounds[1]
    dlo_n = (first(rx_c), first(ry_c), first(rz_c))
    dhi_n = (last(rx_c) + 1, last(ry_c) + 1, last(rz_c) + 1)
    AMReX.each_fab(gphi_mf) do _, _, arr
        frx, fry, frz = axes(arr)[1:3]
        if outer_ax[1]
            i_lo_hi = min(last(frx), dlo_n[1] + 1)
            i_hi_lo = max(first(frx), dhi_n[1] - 1)
            @inbounds for k in frz, j in fry, i in first(frx):i_lo_hi
                arr[i, j, k, 1] = 0.0
            end
            @inbounds for k in frz, j in fry, i in i_hi_lo:last(frx)
                arr[i, j, k, 1] = 0.0
            end
        end
        if outer_ax[2]
            j_lo_hi = min(last(fry), dlo_n[2] + 1)
            j_hi_lo = max(first(fry), dhi_n[2] - 1)
            @inbounds for k in frz, j in first(fry):j_lo_hi, i in frx
                arr[i, j, k, 2] = 0.0
            end
            @inbounds for k in frz, j in j_hi_lo:last(fry), i in frx
                arr[i, j, k, 2] = 0.0
            end
        end
        if outer_ax[3]
            k_lo_hi = min(last(frz), dlo_n[3] + 1)
            k_hi_lo = max(first(frz), dhi_n[3] - 1)
            @inbounds for k in first(frz):k_lo_hi, j in fry, i in frx
                arr[i, j, k, 3] = 0.0
            end
            @inbounds for k in k_hi_lo:last(frz), j in fry, i in frx
                arr[i, j, k, 3] = 0.0
            end
        end
    end
    return nothing
end

function _deposit_divE_charge_and_chi!(sim::ImplicitPICSimulation)::Float64
    grid = sim.grid
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    use_sign_shift = sim.solver_cfg.divE_shift_mode === :sign

    for lev in 0:(nlev - 1)
        AMReX.set_val!(sim.node_net_charge[lev + 1], 0.0)
        AMReX.set_val!(sim.node_chi[lev + 1], 0.0)
    end

    for sp in sim.species
        if sp.config.is_neutral
            continue
        end
        shift_coef = use_sign_shift ? Float64(sp.qom_sign) : sp.qom
        for lev in 0:(nlev - 1)
            plo = prob_lo(grid, lev)
            inv_dx = inv_cell_size(grid, lev)
            inv_vol = inv_cell_volume(grid, lev)
            rho_mf = sim.node_net_charge[lev + 1]
            chi_mf = sim.node_chi[lev + 1]

            AMReX.each_fab(rho_mf) do mfi, vbx, rho_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return
                chi_arr = AMReX.array4(chi_mf, mfi)
                idv = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
                pxv, pyv, pzv = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)
                qpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iqp_)

                @inbounds for p in 1:np
                    if !AMReX.is_valid_idcpu(idv[p])
                        continue
                    end
                    xp = pxv[p]
                    yp = pyv[p]
                    zp = is_fake_2d ? 0.0 : pzv[p]
                    q = qpv[p] * inv_vol
                    chi_p = shift_coef * q

                    (i0, j0, k0), _, weights = find_node_interpolation_cic(
                        xp, yp, zp, plo, inv_dx, is_fake_2d
                    )
                    w_lo, w_hi = weights
                    w000, w100, w010, w110 = w_lo
                    rho_arr[i0, j0, k0, 1] += w000 * q
                    rho_arr[i0 + 1, j0, k0, 1] += w100 * q
                    rho_arr[i0, j0 + 1, k0, 1] += w010 * q
                    rho_arr[i0 + 1, j0 + 1, k0, 1] += w110 * q

                    chi_arr[i0, j0, k0, 1] += w000 * chi_p
                    chi_arr[i0 + 1, j0, k0, 1] += w100 * chi_p
                    chi_arr[i0, j0 + 1, k0, 1] += w010 * chi_p
                    chi_arr[i0 + 1, j0 + 1, k0, 1] += w110 * chi_p

                    if !is_fake_2d
                        w001, w101, w011, w111 = w_hi
                        k1 = k0 + 1
                        rho_arr[i0, j0, k1, 1] += w001 * q
                        rho_arr[i0 + 1, j0, k1, 1] += w101 * q
                        rho_arr[i0, j0 + 1, k1, 1] += w011 * q
                        rho_arr[i0 + 1, j0 + 1, k1, 1] += w111 * q

                        chi_arr[i0, j0, k1, 1] += w001 * chi_p
                        chi_arr[i0 + 1, j0, k1, 1] += w101 * chi_p
                        chi_arr[i0, j0 + 1, k1, 1] += w011 * chi_p
                        chi_arr[i0 + 1, j0 + 1, k1, 1] += w111 * chi_p
                    end
                end
            end
        end
    end

    bc_div = sim.body_collar
    mask_collar = bc_div !== nothing && _has_active_collar(bc_div) && bc_div.mask_divE
    mask_thresh = mask_collar ? bc_div.mask_divE_threshold : 1.0
    bc_val_div::BodyCollarConfig = mask_collar ? bc_div : BodyCollarConfig()
    bcenter = grid.config.body_center

    chi_max = 0.0
    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        for mf in (sim.node_net_charge[lev + 1], sim.node_chi[lev + 1])
            fold_wall_ghost_nodes!(grid, lev, mf, sim.part_bc)
            AMReX.sum_boundary!(mf, geom)
            AMReX.fill_boundary!(mf, geom)
            apply_fake2d_k_clamp!(mf, is_fake_2d)
        end
        if mask_collar
            plo = prob_lo(grid, lev)
            dx = cell_size(grid, lev)
            z_mid = plo[3]
            AMReX.each_fab(sim.node_chi[lev + 1]) do _, _, chi_arr
                frx, fry, frz = axes(chi_arr)[1:3]
                @inbounds for k in frz, j in fry, i in frx
                    xn = plo[1] + i * dx[1]
                    yn = plo[2] + j * dx[2]
                    zn = is_fake_2d ? z_mid : (plo[3] + k * dx[3])
                    chi_arr[i, j, k, 1] *= _collar_divE_mask(xn, yn, zn, bcenter, is_fake_2d, bc_val_div, mask_thresh)
                end
            end
        end
        chi_max = max(chi_max, AMReX.norm0(sim.node_chi[lev + 1], Int32(0), Int32(0)))
    end
    return chi_max
end

@inline function _wrap_or_clamp_pos(
        x_new::FT, y_new::FT, z_new::FT,
        plo::NTuple{3, FT}, phi::NTuple{3, FT},
        is_per::NTuple{3, Bool}, is_fake_2d::Bool,
    ) where {FT <: AbstractFloat}
    if is_per[1]
        if x_new < plo[1] || x_new >= phi[1]
            x_new = clamp(plo[1] + mod(x_new - plo[1], phi[1] - plo[1]), plo[1], prevfloat(phi[1]))
        end
    else
        x_new = clamp(x_new, plo[1], prevfloat(phi[1]))
    end
    if is_per[2]
        if y_new < plo[2] || y_new >= phi[2]
            y_new = clamp(plo[2] + mod(y_new - plo[2], phi[2] - plo[2]), plo[2], prevfloat(phi[2]))
        end
    else
        y_new = clamp(y_new, plo[2], prevfloat(phi[2]))
    end
    if !is_fake_2d
        if is_per[3]
            if z_new < plo[3] || z_new >= phi[3]
                z_new = clamp(plo[3] + mod(z_new - plo[3], phi[3] - plo[3]), plo[3], prevfloat(phi[3]))
            end
        else
            z_new = clamp(z_new, plo[3], prevfloat(phi[3]))
        end
    end
    return (x_new, y_new, z_new)
end

@inline function _divE_project_shift_body(
        xp::FT, yp::FT, zp::FT, x_new::FT, y_new::FT, z_new::FT,
        sx::FT, sy::FT, sz::FT,
        bcenter::NTuple{3, FT}, brad2::FT, ::Nothing,
        ::NTuple{3, FT}, ::NTuple{3, FT},
        plo::NTuple{3, FT}, phi::NTuple{3, FT}, is_per::NTuple{3, Bool}, is_fake_2d::Bool,
    )::Tuple{Bool, FT, FT, FT} where {FT <: AbstractFloat}
    zb = is_fake_2d ? bcenter[3] : z_new
    (x_new - bcenter[1])^2 + (y_new - bcenter[2])^2 + (zb - bcenter[3])^2 < brad2 || return (true, x_new, y_new, z_new)
    rx_p = xp - bcenter[1]
    ry_p = yp - bcenter[2]
    rz_p = is_fake_2d ? zero(FT) : (zp - bcenter[3])
    r_p = sqrt(rx_p * rx_p + ry_p * ry_p + rz_p * rz_p)
    r_p > FT(1.0e-15) || return (false, x_new, y_new, z_new)
    inv_rp = one(FT) / r_p
    nx = rx_p * inv_rp
    ny = ry_p * inv_rp
    nz = is_fake_2d ? zero(FT) : rz_p * inv_rp
    sn = sx * nx + sy * ny + sz * nz
    sn < zero(FT) || return (false, x_new, y_new, z_new)
    x_t, y_t, z_t = _wrap_or_clamp_pos(
        xp + (sx - sn * nx), yp + (sy - sn * ny),
        is_fake_2d ? zp : (zp + (sz - sn * nz)),
        plo, phi, is_per, is_fake_2d,
    )
    zb_t = is_fake_2d ? bcenter[3] : z_t
    (x_t - bcenter[1])^2 + (y_t - bcenter[2])^2 + (zb_t - bcenter[3])^2 < brad2 && return (false, x_new, y_new, z_new)
    return (true, x_t, y_t, z_t)
end

@inline function _divE_project_shift_body(
        xp::FT, yp::FT, zp::FT, x_new::FT, y_new::FT, z_new::FT,
        sx::FT, sy::FT, sz::FT,
        bcenter::NTuple{3, FT}, brad2::FT, bshape::BS,
        bblo::NTuple{3, FT}, bbhi::NTuple{3, FT},
        plo::NTuple{3, FT}, phi::NTuple{3, FT}, is_per::NTuple{3, Bool}, is_fake_2d::Bool,
    )::Tuple{Bool, FT, FT, FT} where {FT <: AbstractFloat, BS <: AbstractGeoShape}
    zb = is_fake_2d ? bcenter[3] : z_new
    _point_inside_body(x_new, y_new, zb, bcenter, brad2, bshape, bblo, bbhi, is_fake_2d) || return (true, x_new, y_new, z_new)
    dim = is_fake_2d ? 2 : 3
    q = shape_query(bshape, xp, yp, is_fake_2d ? bcenter[3] : zp, dim)
    nx = FT(q.normal[1])
    ny = FT(q.normal[2])
    nz = is_fake_2d ? zero(FT) : FT(q.normal[3])
    (nx * nx + ny * ny + nz * nz) > FT(1.0e-24) || return (false, x_new, y_new, z_new)
    sn = sx * nx + sy * ny + sz * nz
    sn < zero(FT) || return (false, x_new, y_new, z_new)
    x_t, y_t, z_t = _wrap_or_clamp_pos(
        xp + (sx - sn * nx), yp + (sy - sn * ny),
        is_fake_2d ? zp : (zp + (sz - sn * nz)),
        plo, phi, is_per, is_fake_2d,
    )
    zb_t = is_fake_2d ? bcenter[3] : z_t
    _point_inside_body(x_t, y_t, zb_t, bcenter, brad2, bshape, bblo, bbhi, is_fake_2d) && return (false, x_new, y_new, z_new)
    return (true, x_t, y_t, z_t)
end

function _shift_particles_divE!(
        sp::PicParticles, grid::PICGrid,
        node_grad_phi::AbstractVector{<:AMReX.JlMultiFab},
        shift_mode::Symbol = :sign,
        max_shift::Float64 = 0.1;
        body_collar::Union{Nothing, BodyCollarConfig} = nothing,
    )
    if sp.config.is_neutral
        return nothing
    end
    return _shift_particles_divE_typed!(
        sp, grid, node_grad_phi, shift_mode, max_shift, body_collar, grid.body_shape_eff,
    )
end

@noinline function _shift_particles_divE_typed!(
        sp::PicParticles, grid::PICGrid,
        node_grad_phi::AbstractVector{<:AMReX.JlMultiFab},
        shift_mode::Symbol,
        max_shift::Float64,
        body_collar::Union{Nothing, BodyCollarConfig},
        bshape::BS,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    nlev = n_levels(grid)
    shift_coef = shift_mode === :sign ? Float64(sp.qom_sign) : sp.qom
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    body_radius = grid.config.body_radius
    brad2 = body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    mask_collar = body_collar !== nothing && _has_active_collar(body_collar) && body_collar.mask_divE
    mask_thresh = mask_collar ? body_collar.mask_divE_threshold : 1.0
    bc_val::BodyCollarConfig = mask_collar ? body_collar : BodyCollarConfig()
    drx, dry, drz = grid.domain_bounds[1]
    dlo = (first(drx), first(dry), first(drz))
    dhi = (last(drx) + 1, last(dry) + 1, last(drz) + 1)
    outer_ax = _divE_outer_axes_active(grid)

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        phi = prob_hi(grid, lev)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        gphi_mf = node_grad_phi[lev + 1]

        AMReX.each_fab(gphi_mf) do mfi, vbx, gphi_arr
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return
            idv = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
            pxv, pyv, pzv = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)

            @inbounds for p in 1:np
                if !AMReX.is_valid_idcpu(idv[p])
                    continue
                end
                xp = pxv[p]
                yp = pyv[p]
                zp = is_fake_2d ? 0.0 : pzv[p]
                m_p = 1.0
                if mask_collar
                    m_p = _collar_divE_mask(xp, yp, zp, bcenter, is_fake_2d, bc_val, mask_thresh)
                    m_p == 0.0 && continue
                end

                (i0, j0, k0), _, weights = find_node_interpolation_cic(
                    xp, yp, zp, plo, inv_dx, is_fake_2d
                )
                gx, gy, gz = interpolate_node_vector_cic(gphi_arr, i0, j0, k0, weights, is_fake_2d)

                sx = -shift_coef * m_p * gx
                sy = -shift_coef * m_p * gy
                sz = is_fake_2d ? 0.0 : (-shift_coef * m_p * gz)

                # Skip shifting across outer non-periodic physical-boundary stencils (ParticlesMover.cpp)
                if lev == 0
                    !is_per[1] && (i0 <= dlo[1] || i0 + 1 >= dhi[1]) && (sx = 0.0)
                    !is_per[2] && (j0 <= dlo[2] || j0 + 1 >= dhi[2]) && (sy = 0.0)
                    !is_fake_2d && !is_per[3] && (k0 <= dlo[3] || k0 + 1 >= dhi[3]) && (sz = 0.0)
                end

                r_max = max(abs(sx) * inv_dx[1], abs(sy) * inv_dx[2], is_fake_2d ? 0.0 : abs(sz) * inv_dx[3])
                if r_max > max_shift
                    sc = max_shift / r_max
                    sx *= sc
                    sy *= sc
                    sz *= sc
                end

                x_new, y_new, z_new = _wrap_or_clamp_pos(
                    xp + sx, yp + sy, is_fake_2d ? zp : (zp + sz),
                    plo, phi, is_per, is_fake_2d,
                )
                if lev == 0
                    if outer_ax[1]
                        x_lo_g = plo[1] + dx[1]
                        x_hi_g = phi[1] - dx[1]
                        (xp >= x_lo_g && x_new < x_lo_g) && (x_new = x_lo_g)
                        (xp <= x_hi_g && x_new > x_hi_g) && (x_new = x_hi_g)
                    end
                    if outer_ax[2]
                        y_lo_g = plo[2] + dx[2]
                        y_hi_g = phi[2] - dx[2]
                        (yp >= y_lo_g && y_new < y_lo_g) && (y_new = y_lo_g)
                        (yp <= y_hi_g && y_new > y_hi_g) && (y_new = y_hi_g)
                    end
                    if outer_ax[3]
                        z_lo_g = plo[3] + dx[3]
                        z_hi_g = phi[3] - dx[3]
                        (zp >= z_lo_g && z_new < z_lo_g) && (z_new = z_lo_g)
                        (zp <= z_hi_g && z_new > z_hi_g) && (z_new = z_hi_g)
                    end
                end

                # Project out inward normal shift at body surface or masked collar boundary (zero ratchet)
                if use_body
                    ok_body, x_new, y_new, z_new = _divE_project_shift_body(
                        xp, yp, zp, x_new, y_new, z_new, sx, sy, sz,
                        bcenter, brad2, bshape, bblo, bbhi, plo, phi, is_per, is_fake_2d,
                    )
                    ok_body || continue
                end
                if mask_collar && _collar_weight_at(x_new, y_new, z_new, bcenter, is_fake_2d, bc_val) >= mask_thresh
                    rx_p = xp - bcenter[1]
                    ry_p = yp - bcenter[2]
                    rz_p = is_fake_2d ? 0.0 : (zp - bcenter[3])
                    r_p = sqrt(rx_p * rx_p + ry_p * ry_p + rz_p * rz_p)
                    if r_p > 1.0e-15
                        inv_rp = 1.0 / r_p
                        nx = rx_p * inv_rp
                        ny = ry_p * inv_rp
                        nz = is_fake_2d ? 0.0 : rz_p * inv_rp
                        sn = sx * nx + sy * ny + sz * nz
                        if sn < 0.0
                            x_t, y_t, z_t = _wrap_or_clamp_pos(
                                xp + (sx - sn * nx), yp + (sy - sn * ny),
                                is_fake_2d ? zp : (zp + (sz - sn * nz)),
                                plo, phi, is_per, is_fake_2d,
                            )
                            if _collar_weight_at(x_t, y_t, z_t, bcenter, is_fake_2d, bc_val) >= mask_thresh
                                continue
                            end
                            x_new = x_t; y_new = y_t; z_new = z_t
                        else
                            continue
                        end
                    else
                        continue
                    end
                end

                pxv[p] = x_new
                pyv[p] = y_new
                if !is_fake_2d
                    pzv[p] = z_new
                end
            end
        end
    end

    AMReX.redistribute!(sp.pc)
    return nothing
end

@inline function _mpi_sum(x::Float64)::Float64
    return AMReX.parallel_nprocs() > 1 ? Float64(AMReX.parallel_reduce_sum_real(x)) : x
end

"""
    divE_cleaning!(sim::ImplicitPICSimulation, dt::Float64 = 0.0)

Enforce Gauss's Law `div(E) = 4π ρ_q` (or `4π S(ρ_q)` when `smooth_E = true`) via
**GL-ECSIM particle-position adjustment** (Chen & Tóth 2019, *JCP* 386, 632–652; C++ FLEKS
`PicDivE.cpp`).

In each fixed-point iteration (up to `solver_cfg.n_divE_iter`, exiting early when the global
L2 Gauss residual falls below `solver_cfg.divE_tol`), solves the variable-coefficient SPD
Poisson equation `-div(4π χ grad(φ)) = 4π ρ_c - div(E)` where `χ = ∑_s (q_s/m_s) ρ_s ≥ 0`
and shifts charged particle positions by `δx_p = -(q_s/m_s) grad(φ)(x_p)` without modifying
`node_E`, `center_B`, or particle velocities. Because total discrete energy depends only on
`(E, B, v_p)`, exact discrete energy conservation at `θ = 0.5` is strictly preserved.
"""
const _DIVE_SMOOTH_REG_CC = 0.05
const _DIVE_SMOOTH_REG_MODE1 = 0.5

@inline _divE_smooth_reg(cfg::ImplicitSolverConfig)::Float64 =
    cfg.charge_conserving ? _DIVE_SMOOTH_REG_CC : _DIVE_SMOOTH_REG_MODE1

struct _DivELinearOp
    sim::ImplicitPICSimulation
    ncells::Int
    active_only::Bool
    exclude_body::Bool
end
_DivELinearOp(sim::ImplicitPICSimulation, ncells::Int) = _DivELinearOp(sim, ncells, false, false)
_DivELinearOp(sim::ImplicitPICSimulation, ncells::Int, active_only::Bool) =
    _DivELinearOp(sim, ncells, active_only, false)
Base.eltype(::Type{_DivELinearOp}) = Float64
Base.eltype(::_DivELinearOp) = Float64
Base.size(op::_DivELinearOp) = (op.ncells, op.ncells)
Base.size(op::_DivELinearOp, ::Integer) = op.ncells

struct _DivEDiagPrecondOp
    d_inv::Vector{Float64}
    ncells::Int
end
Base.eltype(::Type{_DivEDiagPrecondOp}) = Float64
Base.eltype(::_DivEDiagPrecondOp) = Float64
Base.size(op::_DivEDiagPrecondOp) = (op.ncells, op.ncells)
Base.size(op::_DivEDiagPrecondOp, ::Integer) = op.ncells
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_DivEDiagPrecondOp, x::AbstractVector{Float64})
    d = op.d_inv
    @inbounds for i in 1:op.ncells
        y[i] = d[i] * x[i]
    end
    return y
end

function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_DivELinearOp, x::AbstractVector{Float64})
    sim = op.sim
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    do_smooth = cfg.smooth_E && cfg.n_smooth_E > 0
    chi_floor = sim.chi_floor_ref[]
    k_ref = sim.dof_idx_ref
    k_ref[] = 1
    active_only = op.active_only
    exclude_body = op.exclude_body
    outer_ax = _divE_outer_axes_active(grid)
    has_outer = outer_ax[1] || outer_ax[2] || outer_ax[3]
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo_c = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi_c = (last(rx_dom), last(ry_dom), last(rz_dom))
    # Solve Tikhonov-blended -div((1-α) S(4π χ S(grad φ)) + α 4π χ grad φ) = 4π S(ρ) - div(E)
    # with smoothed shift S(grad φ): prevents high-k 1/S deconvolution while keeping all modes contractive.
    for lev in 0:(nlev - 1)
        phi_mf = sim.center_divE_in[lev + 1]
        cs = grid.cell_status[lev + 1]
        AMReX.set_val!(phi_mf, 0.0)
        AMReX.each_fab(phi_mf) do mfi, vbx, p_arr
            st_arr = AMReX.iarray4(cs, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            k_idx = k_ref[]
            @inbounds for k in rz, j in ry, i in rx
                st = st_arr[i, j, k, 1]
                if Bit.is_owner(st) && !Bit.is_refined(st) &&
                        (!active_only || Bit.is_kinetic_active(st)) &&
                        (!exclude_body || !Bit.is_body(st))
                    p_arr[i, j, k, 1] = x[k_idx]
                    k_idx += 1
                end
            end
            k_ref[] = k_idx
        end
        apply_pe_zero_gradient_bc!(grid, lev, phi_mf)
        inv_dx = inv_cell_size(grid, lev)
        gphi_mf = sim.node_grad_phi[lev + 1]
        chi_mf = sim.node_chi[lev + 1]
        grad_center_to_node!(phi_mf, gphi_mf, inv_dx; is_fake_2d = is_fake_2d)
        apply_node_E_bc!(grid, lev, gphi_mf, sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
        _zero_divE_outer_normal!(gphi_mf, grid, lev)

        if do_smooth
            g_reg = sim.node_matvec_in[lev + 1]
            ng = Int(AMReX.n_grow(gphi_mf))
            AMReX.copy!(g_reg, gphi_mf, 0, 0, 3, ng)
            apply_ec_smooth!(gphi_mf, sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)
            apply_node_E_bc!(grid, lev, gphi_mf, sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
            _zero_divE_outer_normal!(gphi_mf, grid, lev)

            AMReX.each_fab(gphi_mf) do mfi, vbx, g_arr
                chi_arr = AMReX.array4(chi_mf, mfi)
                r_arr = AMReX.array4(g_reg, mfi)
                frx, fry, frz = axes(g_arr)[1:3]
                @inbounds for k in frz, j in fry, i in frx
                    w = fourPI * max(chi_arr[i, j, k, 1], chi_floor)
                    g_arr[i, j, k, 1] *= w
                    g_arr[i, j, k, 2] *= w
                    g_arr[i, j, k, 3] *= w
                    r_arr[i, j, k, 1] *= w
                    r_arr[i, j, k, 2] *= w
                    r_arr[i, j, k, 3] *= w
                end
            end

            reg = _divE_smooth_reg(cfg)
            apply_ec_smooth!(gphi_mf, sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)
            apply_node_E_bc!(grid, lev, gphi_mf, sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
            AMReX.lincomb!(gphi_mf, 1.0 - reg, gphi_mf, 0, reg, g_reg, 0, 0, 3, ng)
            apply_node_E_bc!(grid, lev, gphi_mf, sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
            _zero_divE_outer_normal!(gphi_mf, grid, lev)
        else
            # Weight nodal grad(phi) by 4π * max(chi, chi_floor) so -div(4π χ grad(φ)) is SPD
            AMReX.each_fab(gphi_mf) do mfi, vbx, g_arr
                chi_arr = AMReX.array4(chi_mf, mfi)
                frx, fry, frz = axes(g_arr)[1:3]
                @inbounds for k in frz, j in fry, i in frx
                    w = fourPI * max(chi_arr[i, j, k, 1], chi_floor)
                    g_arr[i, j, k, 1] *= w
                    g_arr[i, j, k, 2] *= w
                    g_arr[i, j, k, 3] *= w
                end
            end
        end

        div_node_to_center!(gphi_mf, sim.center_divE_out[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
    end

    k_ref[] = 1
    for lev in 0:(nlev - 1)
        out_mf = sim.center_divE_out[lev + 1]
        cs = grid.cell_status[lev + 1]
        is_lev0 = (lev == 0) && has_outer
        AMReX.each_fab(out_mf) do mfi, vbx, o_arr
            st_arr = AMReX.iarray4(cs, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            k_idx = k_ref[]
            @inbounds for k in rz, j in ry, i in rx
                st = st_arr[i, j, k, 1]
                if Bit.is_owner(st) && !Bit.is_refined(st) &&
                        (!active_only || Bit.is_kinetic_active(st)) &&
                        (!exclude_body || !Bit.is_body(st))
                    if is_lev0 && _is_divE_outer_zero_cell(i, j, k, dlo_c, dhi_c, outer_ax)
                        y[k_idx] = x[k_idx]
                    else
                        y[k_idx] = -o_arr[i, j, k, 1]
                    end
                    k_idx += 1
                end
            end
            k_ref[] = k_idx
        end
    end
    return y
end

function _get_divE_mlmg_cache!(sim::ImplicitPICSimulation)::_DivEMlmgCache
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    sptrs = Ptr{Cvoid}[grid.cell_status[lev + 1].cpp_object for lev in 0:(nlev - 1)]
    c = sim.divE_mlmg_cache
    if c !== nothing && c.max_iter == cfg.divE_max_iter && c.status_ptrs == sptrs
        return c
    end
    info = AMReX.LPInfo()
    op = AMReX.MLABecLaplacian(grid.amr; info = info, ncomp = 1)
    bc_axis(d::Int) = (is_per[d] || (is_fake_2d && d == 3)) ? AMReX.LOPeriodic : AMReX.LONeumann
    lo_bc = (bc_axis(1), bc_axis(2), bc_axis(3))
    AMReX.set_domain_bc!(op, lo_bc, lo_bc)
    AMReX.set_scalars!(op, 0.0, 1.0)
    chi_floor = sim.chi_floor_ref[]
    face_b = Vector{NTuple{3, AMReX.JlMultiFabAllocated}}(undef, nlev)
    for lev in 0:(nlev - 1)
        bfx = AMReX.allocate_face_mf(grid.amr, lev, 1, 1, 0; init_val = 0.0)
        bfy = AMReX.allocate_face_mf(grid.amr, lev, 2, 1, 0; init_val = 0.0)
        bfz = AMReX.allocate_face_mf(grid.amr, lev, 3, 1, 0; init_val = fourPI * chi_floor)
        face_b[lev + 1] = (bfx, bfy, bfz)
        AMReX.set_a_coeffs!(op, lev, 0.0)
        AMReX.set_level_bc!(op, lev, nothing)
    end
    mlmg = AMReX.MLMG(op; verbose = 0, max_iter = cfg.divE_max_iter)
    c_new = _DivEMlmgCache(op, mlmg, face_b, sptrs, cfg.divE_max_iter, chi_floor)
    sim.divE_mlmg_cache = c_new
    return c_new
end

function _solve_divE_mlmg!(sim::ImplicitPICSimulation)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    chi_floor = sim.chi_floor_ref[]
    cache = _get_divE_mlmg_cache!(sim)
    op = cache.op
    mlmg = cache.mlmg

    for lev in 0:(nlev - 1)
        chi_mf = sim.node_chi[lev + 1]
        bfx, bfy, bfz = cache.face_b[lev + 1]

        AMReX.each_fab(bfx) do mfi, vbx, arr_x
            chi_arr = AMReX.array4(chi_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            if is_fake_2d
                @inbounds for k in rz, j in ry, i in rx
                    c1 = max(chi_arr[i, j, 0, 1], chi_floor)
                    c2 = max(chi_arr[i, j + 1, 0, 1], chi_floor)
                    arr_x[i, j, k, 1] = fourPI * 0.5 * (c1 + c2)
                end
            else
                @inbounds for k in rz, j in ry, i in rx
                    c1 = max(chi_arr[i, j, k, 1], chi_floor)
                    c2 = max(chi_arr[i, j + 1, k, 1], chi_floor)
                    c3 = max(chi_arr[i, j, k + 1, 1], chi_floor)
                    c4 = max(chi_arr[i, j + 1, k + 1, 1], chi_floor)
                    arr_x[i, j, k, 1] = fourPI * 0.25 * (c1 + c2 + c3 + c4)
                end
            end
        end

        AMReX.each_fab(bfy) do mfi, vbx, arr_y
            chi_arr = AMReX.array4(chi_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            if is_fake_2d
                @inbounds for k in rz, j in ry, i in rx
                    c1 = max(chi_arr[i, j, 0, 1], chi_floor)
                    c2 = max(chi_arr[i + 1, j, 0, 1], chi_floor)
                    arr_y[i, j, k, 1] = fourPI * 0.5 * (c1 + c2)
                end
            else
                @inbounds for k in rz, j in ry, i in rx
                    c1 = max(chi_arr[i, j, k, 1], chi_floor)
                    c2 = max(chi_arr[i + 1, j, k, 1], chi_floor)
                    c3 = max(chi_arr[i, j, k + 1, 1], chi_floor)
                    c4 = max(chi_arr[i + 1, j, k + 1, 1], chi_floor)
                    arr_y[i, j, k, 1] = fourPI * 0.25 * (c1 + c2 + c3 + c4)
                end
            end
        end

        if !is_fake_2d
            AMReX.each_fab(bfz) do mfi, vbx, arr_z
                chi_arr = AMReX.array4(chi_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    c1 = max(chi_arr[i, j, k, 1], chi_floor)
                    c2 = max(chi_arr[i + 1, j, k, 1], chi_floor)
                    c3 = max(chi_arr[i, j + 1, k, 1], chi_floor)
                    c4 = max(chi_arr[i + 1, j + 1, k, 1], chi_floor)
                    arr_z[i, j, k, 1] = fourPI * 0.25 * (c1 + c2 + c3 + c4)
                end
            end
        elseif cache.chi_floor != chi_floor
            AMReX.set_val!(bfz, fourPI * chi_floor)
        end

        AMReX.set_b_coeffs!(op, lev, (bfx, bfy, bfz))
        AMReX.set_val!(sim.center_phi[lev + 1], 0.0)
    end
    cache.chi_floor = chi_floor

    AMReX.solve!(mlmg, sim.center_phi, sim.center_divE_rhs; reltol = cfg.divE_tol, abstol = 0.0)
    return nothing
end

# ---------------------------------------------------------------------------
# FLEKS-Exact Cell-Centered centerMM div(E) Cleaning (Chen & Toth 2019)
# ---------------------------------------------------------------------------

function _ensure_divE_cmm!(sim::ImplicitPICSimulation)::_DivECenterMMState
    cmm = sim.divE_cmm
    grid = sim.grid
    nlev = n_levels(grid)
    if cmm !== nothing && length(cmm.center_mm) == nlev
        return cmm
    end
    n_cmm = grid.is_fake_2d ? 9 : 27
    cmm_new = _DivECenterMMState(
        [allocate_cell_mf(grid, l, n_cmm) for l in 0:(nlev - 1)],
        [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)],
        [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)],
        [allocate_cell_mf(grid, l, 1) for l in 0:(nlev - 1)],
        [allocate_cell_mf(grid, l, 1, 1) for l in 0:(nlev - 1)],
        [allocate_cell_mf(grid, l, 1, 0) for l in 0:(nlev - 1)],
        [allocate_cell_imf(grid, l, 1, 0) for l in 0:(nlev - 1)],
        _DivEShellCache(nlev),
        false,
    )
    sim.divE_cmm = cmm_new
    return cmm_new
end

@inline function _find_cell_cic(
        x::FT, y::FT, z::FT,
        plo::NTuple{3, FT}, inv_dx::NTuple{3, FT}, is_fake_2d::Bool,
    ) where {FT <: AbstractFloat}
    half = FT(0.5)
    sx = (x - plo[1]) * inv_dx[1] - half
    sy = (y - plo[2]) * inv_dx[2] - half
    i0 = floor(Int, sx)
    j0 = floor(Int, sy)
    fx = sx - FT(i0)
    fy = sy - FT(j0)
    if is_fake_2d
        return (i0, j0, 0), (fx, fy, zero(FT))
    end
    sz = (z - plo[3]) * inv_dx[3] - half
    k0 = floor(Int, sz)
    fz = sz - FT(k0)
    return (i0, j0, k0), (fx, fy, fz)
end

@inline function _zero_outer_cell_ghosts!(mf::AMReX.JlMultiFab, grid::PICGrid, lev::Int)
    lev == 0 || return nothing
    all(grid.config.is_periodic) && return nothing
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    is_per = grid.config.is_periodic
    max_d = grid.is_fake_2d ? 2 : 3
    nc = Int(AMReX.n_comp(mf))
    AMReX.each_fab(mf) do _, _, arr
        frx, fry, frz = axes(arr)[1:3]
        @inbounds for d in 1:max_d
            is_per[d] && continue
            if d == 1
                if first(frx) < dlo[1]
                    for n in 1:nc, k in frz, j in fry, i in first(frx):(dlo[1] - 1)
                        arr[i, j, k, n] = 0.0
                    end
                end
                if last(frx) > dhi[1]
                    for n in 1:nc, k in frz, j in fry, i in (dhi[1] + 1):last(frx)
                        arr[i, j, k, n] = 0.0
                    end
                end
            elseif d == 2
                if first(fry) < dlo[2]
                    for n in 1:nc, k in frz, j in first(fry):(dlo[2] - 1), i in frx
                        arr[i, j, k, n] = 0.0
                    end
                end
                if last(fry) > dhi[2]
                    for n in 1:nc, k in frz, j in (dhi[2] + 1):last(fry), i in frx
                        arr[i, j, k, n] = 0.0
                    end
                end
            else
                if first(frz) < dlo[3]
                    for n in 1:nc, k in first(frz):(dlo[3] - 1), j in fry, i in frx
                        arr[i, j, k, n] = 0.0
                    end
                end
                if last(frz) > dhi[3]
                    for n in 1:nc, k in (dhi[3] + 1):last(frz), j in fry, i in frx
                        arr[i, j, k, n] = 0.0
                    end
                end
            end
        end
    end
    return nothing
end

const _CMM_OFF_2D = (0, 1, 3, 4)

function _deposit_divE_center_mm!(sim::ImplicitPICSimulation, cmm::_DivECenterMMState; charge_only::Bool = false)
    grid = sim.grid
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    use_sign_shift = sim.solver_cfg.divE_shift_mode === :sign
    rho_theta = sim.solver_cfg.divE_rho_theta

    for lev in 0:(nlev - 1)
        AMReX.set_val!(cmm.center_charge_new[lev + 1], 0.0)
        charge_only || AMReX.set_val!(cmm.center_mm[lev + 1], 0.0)
    end

    for sp in sim.species
        sp.config.is_neutral && continue
        shift_abs_fac = use_sign_shift ? 1.0 : abs(sp.qom)
        for lev in 0:(nlev - 1)
            plo = prob_lo(grid, lev)
            dx = cell_size(grid, lev)
            inv_dx = inv_cell_size(grid, lev)
            inv_vol = inv_cell_volume(grid, lev)
            q_mf = cmm.center_charge_new[lev + 1]
            mm_mf = cmm.center_mm[lev + 1]

            AMReX.each_fab(q_mf) do mfi, _, q_arr
                gidx = Int(AMReX.grid_index(mfi))
                tidx = Int(AMReX.local_tile_index(mfi))
                np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
                np == 0 && return
                mm_arr = AMReX.array4(mm_mf, mfi)
                idv = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
                pxv, pyv, pzv = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)
                qpv = AMReX.tile_real_vec(sp.pc, lev, gidx, tidx, iqp_)

                @inbounds for p in 1:np
                    AMReX.is_valid_idcpu(idv[p]) || continue
                    xp = pxv[p]
                    yp = pyv[p]
                    zp = is_fake_2d ? 0.0 : pzv[p]
                    qp = qpv[p]
                    (i0, j0, k0), (fx, fy, fz) = _find_cell_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)
                    q_v = qp * inv_vol
                    if is_fake_2d
                        wx1 = 1.0 - fx; wx2 = fx
                        wy1 = 1.0 - fy; wy2 = fy
                        q_arr[i0, j0, 0, 1] += wx1 * wy1 * q_v
                        q_arr[i0, j0 + 1, 0, 1] += wx1 * wy2 * q_v
                        q_arr[i0 + 1, j0, 0, 1] += wx2 * wy1 * q_v
                        q_arr[i0 + 1, j0 + 1, 0, 1] += wx2 * wy2 * q_v
                        if !charge_only
                            xi0 = fx * dx[1]; xi1 = dx[1] - xi0
                            eta0 = fy * dx[2]; eta1 = dx[2] - eta0
                            wx = (-eta1 * inv_vol, -eta0 * inv_vol, eta1 * inv_vol, eta0 * inv_vol)
                            wy = (-xi1 * inv_vol, xi1 * inv_vol, -xi0 * inv_vol, xi0 * inv_vol)
                            coef = abs(qp) * shift_abs_fac * inv_vol
                            for n1 in 1:4
                                di1 = (n1 - 1) >> 1
                                dj1 = (n1 - 1) & 1
                                ci = i0 + di1
                                cj = j0 + dj1
                                wx1c = coef * wx[n1]
                                wy1c = coef * wy[n1]
                                base = 5 - _CMM_OFF_2D[n1]
                                for n2 in 1:4
                                    gp = base + _CMM_OFF_2D[n2]
                                    mm_arr[ci, cj, 0, gp] += wx1c * wx[n2] + wy1c * wy[n2]
                                end
                            end
                        end
                    else
                        wx1 = 1.0 - fx; wx2 = fx
                        wy1 = 1.0 - fy; wy2 = fy
                        wz1 = 1.0 - fz; wz2 = fz
                        q_arr[i0, j0, k0, 1] += wx1 * wy1 * wz1 * q_v
                        q_arr[i0, j0, k0 + 1, 1] += wx1 * wy1 * wz2 * q_v
                        q_arr[i0, j0 + 1, k0, 1] += wx1 * wy2 * wz1 * q_v
                        q_arr[i0, j0 + 1, k0 + 1, 1] += wx1 * wy2 * wz2 * q_v
                        q_arr[i0 + 1, j0, k0, 1] += wx2 * wy1 * wz1 * q_v
                        q_arr[i0 + 1, j0, k0 + 1, 1] += wx2 * wy1 * wz2 * q_v
                        q_arr[i0 + 1, j0 + 1, k0, 1] += wx2 * wy2 * wz1 * q_v
                        q_arr[i0 + 1, j0 + 1, k0 + 1, 1] += wx2 * wy2 * wz2 * q_v
                        if !charge_only
                            xi0 = fx * dx[1]; xi1 = dx[1] - xi0
                            eta0 = fy * dx[2]; eta1 = dx[2] - eta0
                            zeta0 = fz * dx[3]; zeta1 = dx[3] - zeta0
                            zeta0V = zeta0 * inv_vol; zeta1V = zeta1 * inv_vol
                            wxg = (
                                -eta1 * zeta1V, -eta1 * zeta0V, -eta0 * zeta1V, -eta0 * zeta0V,
                                eta1 * zeta1V, eta1 * zeta0V, eta0 * zeta1V, eta0 * zeta0V,
                            )
                            wyg = (
                                -xi1 * zeta1V, -xi1 * zeta0V, xi1 * zeta1V, xi1 * zeta0V,
                                -xi0 * zeta1V, -xi0 * zeta0V, xi0 * zeta1V, xi0 * zeta0V,
                            )
                            wzg = (
                                -xi1 * eta1 * inv_vol, xi1 * eta1 * inv_vol, -xi1 * eta0 * inv_vol, xi1 * eta0 * inv_vol,
                                -xi0 * eta1 * inv_vol, xi0 * eta1 * inv_vol, -xi0 * eta0 * inv_vol, xi0 * eta0 * inv_vol,
                            )
                            coef = abs(qp) * shift_abs_fac * inv_vol
                            for n1 in 1:8
                                m1 = n1 - 1
                                di1 = (m1 >> 2) & 1
                                dj1 = (m1 >> 1) & 1
                                dk1 = m1 & 1
                                ci = i0 + di1; cj = j0 + dj1; ck = k0 + dk1
                                wx1c = coef * wxg[n1]; wy1c = coef * wyg[n1]; wz1c = coef * wzg[n1]
                                for n2 in 1:8
                                    m2 = n2 - 1
                                    di2 = (m2 >> 2) & 1
                                    dj2 = (m2 >> 1) & 1
                                    dk2 = m2 & 1
                                    gp = (di2 - di1 + 1) * 9 + (dj2 - dj1 + 1) * 3 + (dk2 - dk1 + 1) + 1
                                    mm_arr[ci, cj, ck, gp] += wx1c * wxg[n2] + wy1c * wyg[n2] + wz1c * wzg[n2]
                                end
                            end
                        end
                    end
                end
            end
        end
    end

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        if !charge_only
            AMReX.sum_boundary!(cmm.center_mm[lev + 1], geom)
        end
        AMReX.sum_boundary!(cmm.center_charge_new[lev + 1], geom)
    end
    if nlev > 1
        g_z = is_fake_2d ? 0 : 1
        for lev in 0:(nlev - 1)
            vol = cell_volume(grid, lev)
            AMReX.each_fab(cmm.center_charge_new[lev + 1]) do _, vbx, arr
                rx0, ry0, rz0 = AMReX.bounds(vbx)
                gx = (first(rx0) - 1):(last(rx0) + 1)
                gy = (first(ry0) - 1):(last(ry0) + 1)
                gz = (first(rz0) - g_z):(last(rz0) + g_z)
                @inbounds for k in gz, j in gy, i in gx
                    arr[i, j, k, 1] *= vol
                end
            end
        end
        dive_fold!(cmm.center_charge_new, grid, cmm.shell_cache)
        for lev in 0:(nlev - 1)
            inv_vol = inv_cell_volume(grid, lev)
            AMReX.each_fab(cmm.center_charge_new[lev + 1]) do _, vbx, arr
                rx0, ry0, rz0 = AMReX.bounds(vbx)
                @inbounds for k in rz0, j in ry0, i in rx0
                    arr[i, j, k, 1] *= inv_vol
                end
            end
        end
    end
    for lev in 0:(nlev - 1)
        _zero_outer_cell_ghosts!(cmm.center_charge_new[lev + 1], grid, lev)
        if !cmm.initialized_old
            AMReX.copy!(cmm.center_charge_old[lev + 1], cmm.center_charge_new[lev + 1], 0, 0, 1, 0)
        end
        AMReX.lincomb!(
            cmm.center_charge_n[lev + 1],
            1.0 - rho_theta, cmm.center_charge_old[lev + 1], 0,
            rho_theta, cmm.center_charge_new[lev + 1], 0,
            0, 1, 0,
        )
        if charge_only
            AMReX.copy!(cmm.center_charge_old[lev + 1], cmm.center_charge_new[lev + 1], 0, 0, 1, 0)
        end
    end
    cmm.initialized_old = true
    return nothing
end

function _build_single_solve_divE_mask_and_diag!(
        sim::ImplicitPICSimulation, cmm::_DivECenterMMState,
        active_only::Bool, exclude_body::Bool,
    )::Int
    grid = sim.grid
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    center_gp = is_fake_2d ? 5 : 14
    factor = fourPI * fourPI

    for lev in 0:(nlev - 1)
        coef = factor * cell_volume(grid, lev)
        work_mf = cmm.dive_work[lev + 1]
        mm_mf = cmm.center_mm[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        AMReX.set_val!(work_mf, 0.0)
        AMReX.each_fab(work_mf) do mfi, vbx, out_arr
            mm_arr = AMReX.array4(mm_mf, mfi)
            st_arr = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            ilo, ihi = first(rx0), last(rx0)
            jlo, jhi = first(ry0), last(ry0)
            klo, khi = first(rz0), last(rz0)
            gx = (ilo - 1):(ihi + 1)
            gy = (jlo - 1):(jhi + 1)
            gz = (klo - g_z):(khi + g_z)
            @inbounds for k in gz, j in gy, i in gx
                st = st_arr[i, j, k, 1]
                in_vbox = (ilo <= i <= ihi) && (jlo <= j <= jhi) && (klo <= k <= khi)
                if !in_vbox && !_is_outer_ghost(st)
                    continue
                end
                # Valid leaf masked-body cells are never read by gather or fold;
                # refined and outer-ghost cells stay active to preserve F = T^T.
                if in_vbox && !Bit.is_refined(st) && exclude_body && Bit.is_body(st)
                    continue
                end
                diag = mm_arr[i, j, k, center_gp]
                out_arr[i, j, k, 1] = diag > 0.0 ? diag * coef : 0.0
            end
        end
    end

    if nlev > 1
        dive_fold!(cmm.dive_work, grid, cmm.shell_cache)
    end

    ncells = 0
    for lev in 0:(nlev - 1)
        work_mf = cmm.dive_work[lev + 1]
        diag_mf = cmm.dive_diag[lev + 1]
        msk_mf = cmm.dive_mask[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        AMReX.copy!(diag_mf, work_mf, 0, 0, 1, 0)
        count_ref = Ref(0)
        AMReX.each_fab(msk_mf) do mfi, vbx, m_arr
            d_arr = AMReX.array4(diag_mf, mfi)
            st_arr = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            loc = 0
            @inbounds for k in rz0, j in ry0, i in rx0
                st = st_arr[i, j, k, 1]
                active = Bit.is_owner(st) && !Bit.is_refined(st) &&
                    (!active_only || Bit.is_kinetic_active(st)) &&
                    (!exclude_body || !Bit.is_body(st)) &&
                    (d_arr[i, j, k, 1] > 0.0)
                m_arr[i, j, k, 1] = active ? Int32(1) : Int32(0)
                loc += active ? 1 : 0
            end
            count_ref[] += loc
        end
        ncells += count_ref[]
    end
    return ncells
end

function _dive_scatter!(
        mfs::AbstractVector{<:AMReX.JlMultiFab}, x::AbstractVector{Float64},
        grid::PICGrid, cmm::_DivECenterMMState,
    )
    nlev = n_levels(grid)
    k_ref = Ref(1)
    for lev in 0:(nlev - 1)
        mf = mfs[lev + 1]
        msk_mf = cmm.dive_mask[lev + 1]
        AMReX.set_val!(mf, 0.0)
        AMReX.each_fab(mf) do mfi, vbx, arr
            m_arr = AMReX.iarray4(msk_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            k_idx = k_ref[]
            @inbounds for k in rz0, j in ry0, i in rx0
                if m_arr[i, j, k, 1] != 0
                    arr[i, j, k, 1] = x[k_idx]
                    k_idx += 1
                end
            end
            k_ref[] = k_idx
        end
    end
    return nothing
end

function _dive_gather!(
        y::AbstractVector{Float64}, mfs::AbstractVector{<:AMReX.JlMultiFab},
        grid::PICGrid, cmm::_DivECenterMMState,
    )
    nlev = n_levels(grid)
    k_ref = Ref(1)
    for lev in 0:(nlev - 1)
        mf = mfs[lev + 1]
        msk_mf = cmm.dive_mask[lev + 1]
        AMReX.each_fab(mf) do mfi, vbx, arr
            m_arr = AMReX.iarray4(msk_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            k_idx = k_ref[]
            @inbounds for k in rz0, j in ry0, i in rx0
                if m_arr[i, j, k, 1] != 0
                    y[k_idx] = arr[i, j, k, 1]
                    k_idx += 1
                end
            end
            k_ref[] = k_idx
        end
    end
    return y
end

function _single_solve_divE_matvec_core!(
        sim::ImplicitPICSimulation, cmm::_DivECenterMMState, exclude_body::Bool,
    )
    grid = sim.grid
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    dk_max = is_fake_2d ? 0 : 1
    factor = fourPI * fourPI

    if nlev > 1
        dive_extend!(sim.center_divE_in, grid, cmm.shell_cache)
        _zero_outer_cell_ghosts!(sim.center_divE_in[1], grid, 0)
    else
        AMReX.fill_boundary!(sim.center_divE_in[1], geometry(grid, 0))
        _zero_outer_cell_ghosts!(sim.center_divE_in[1], grid, 0)
    end

    for lev in 0:(nlev - 1)
        coef = factor * cell_volume(grid, lev)
        phi_mf = sim.center_divE_in[lev + 1]
        work_mf = cmm.dive_work[lev + 1]
        mm_mf = cmm.center_mm[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        AMReX.set_val!(work_mf, 0.0)
        AMReX.each_fab(work_mf) do mfi, vbx, out_arr
            p_arr = AMReX.array4(phi_mf, mfi)
            mm_arr = AMReX.array4(mm_mf, mfi)
            st_arr = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            ilo, ihi = first(rx0), last(rx0)
            jlo, jhi = first(ry0), last(ry0)
            klo, khi = first(rz0), last(rz0)
            frx, fry, frz = axes(p_arr)[1:3]
            filo, fihi = first(frx), last(frx)
            fjlo, fjhi = first(fry), last(fry)
            fklo, fkhi = first(frz), last(frz)
            gx = (ilo - 1):(ihi + 1)
            gy = (jlo - 1):(jhi + 1)
            gz = (klo - g_z):(khi + g_z)
            @inbounds for k in gz, j in gy, i in gx
                st = st_arr[i, j, k, 1]
                in_vbox = (ilo <= i <= ihi) && (jlo <= j <= jhi) && (klo <= k <= khi)
                if !in_vbox && !_is_outer_ghost(st)
                    continue
                end
                if in_vbox && !Bit.is_refined(st) && exclude_body && Bit.is_body(st)
                    continue
                end
                s = 0.0
                if is_fake_2d
                    for di in -1:1
                        ii = i + di
                        (filo <= ii <= fihi) || continue
                        for dj in -1:1
                            jj = j + dj
                            (fjlo <= jj <= fjhi) || continue
                            gp = (di + 1) * 3 + (dj + 1) + 1
                            s += p_arr[ii, jj, 0, 1] * mm_arr[i, j, 0, gp]
                        end
                    end
                else
                    for di in -1:1
                        ii = i + di
                        (filo <= ii <= fihi) || continue
                        for dj in -1:1
                            jj = j + dj
                            (fjlo <= jj <= fjhi) || continue
                            for dk in -dk_max:dk_max
                                kk = k + dk
                                (fklo <= kk <= fkhi) || continue
                                gp = (di + 1) * 9 + (dj + 1) * 3 + (dk + 1) + 1
                                s += p_arr[ii, jj, kk, 1] * mm_arr[i, j, k, gp]
                            end
                        end
                    end
                end
                out_arr[i, j, k, 1] = s * coef
            end
        end
    end

    if nlev > 1
        dive_fold!(cmm.dive_work, grid, cmm.shell_cache)
    end
    return nothing
end

struct _DivECenterMMLinearOp
    sim::ImplicitPICSimulation
    cmm::_DivECenterMMState
    ncells::Int
    exclude_body::Bool
end
Base.eltype(::Type{_DivECenterMMLinearOp}) = Float64
Base.eltype(::_DivECenterMMLinearOp) = Float64
Base.size(op::_DivECenterMMLinearOp) = (op.ncells, op.ncells)
Base.size(op::_DivECenterMMLinearOp, ::Integer) = op.ncells

function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_DivECenterMMLinearOp, x::AbstractVector{Float64})
    _dive_scatter!(op.sim.center_divE_in, x, op.sim.grid, op.cmm)
    _single_solve_divE_matvec_core!(op.sim, op.cmm, op.exclude_body)
    _dive_gather!(y, op.cmm.dive_work, op.sim.grid, op.cmm)
    return y
end

function _shift_particles_divE_center_mm!(
        sp::PicParticles, grid::PICGrid, phi_mfs,
        shift_mode::Symbol, max_shift::Float64;
        body_collar::Union{Nothing, BodyCollarConfig} = nothing,
    )
    sp.config.is_neutral && return nothing
    nlev = n_levels(grid)
    shift_coef = shift_mode === :sign ? Float64(sp.qom_sign) : sp.qom
    is_fake_2d = grid.is_fake_2d
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    brad2 = grid.config.body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi
    bshape = grid.body_shape_eff
    mask_collar = _has_active_collar(body_collar) && body_collar.mask_divE
    mask_thresh = mask_collar ? body_collar.mask_divE_threshold : 1.0
    bc_val::BodyCollarConfig = mask_collar ? body_collar : BodyCollarConfig()
    drx, dry, drz = grid.domain_bounds[1]
    dlo_c = (first(drx), first(dry), first(drz))
    dhi_c = (last(drx), last(dry), last(drz))

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        phi_hi = prob_hi(grid, lev)
        dx = cell_size(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        inv_vol = inv_cell_volume(grid, lev)
        phi_mf = phi_mfs[lev + 1]

        AMReX.each_fab(phi_mf) do mfi, _, phi_arr
            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            np = Int(AMReX.tile_num_particles(sp.pc, Int32(lev), Int32(gidx), Int32(tidx)))
            np == 0 && return
            idv = AMReX.tile_idcpu_vec(sp.pc, lev, gidx, tidx)
            pxv, pyv, pzv = AMReX.tile_pos_vecs(sp.pc, lev, gidx, tidx)

            @inbounds for p in 1:np
                if !AMReX.is_valid_idcpu(idv[p])
                    continue
                end
                xp = pxv[p]
                yp = pyv[p]
                zp = is_fake_2d ? 0.0 : pzv[p]
                m_p = 1.0
                if mask_collar
                    m_p = _collar_divE_mask(xp, yp, zp, bcenter, is_fake_2d, bc_val, mask_thresh)
                    m_p == 0.0 && continue
                end

                (i0, j0, k0), (fx, fy, fz) = _find_cell_cic(xp, yp, zp, plo, inv_dx, is_fake_2d)

                # Skip half-cell stencil touching non-periodic outer physical boundary (ParticlesMover.cpp:705)
                if lev == 0
                    skip_b = false
                    !is_per[1] && (i0 < dlo_c[1] || i0 + 1 > dhi_c[1]) && (skip_b = true)
                    !skip_b && !is_per[2] && (j0 < dlo_c[2] || j0 + 1 > dhi_c[2]) && (skip_b = true)
                    !skip_b && !is_fake_2d && !is_per[3] && (k0 < dlo_c[3] || k0 + 1 > dhi_c[3]) && (skip_b = true)
                    skip_b && continue
                end

                xi0 = fx * dx[1]; xi1 = dx[1] - xi0
                eta0 = fy * dx[2]; eta1 = dx[2] - eta0
                ex = 0.0; ey = 0.0; ez = 0.0
                if is_fake_2d
                    p00 = phi_arr[i0, j0, 0, 1]
                    p01 = phi_arr[i0, j0 + 1, 0, 1]
                    p10 = phi_arr[i0 + 1, j0, 0, 1]
                    p11 = phi_arr[i0 + 1, j0 + 1, 0, 1]
                    ex = ((-eta1) * p00 + (-eta0) * p01 + eta1 * p10 + eta0 * p11) * inv_vol
                    ey = ((-xi1) * p00 + xi1 * p01 + (-xi0) * p10 + xi0 * p11) * inv_vol
                else
                    zeta0 = fz * dx[3]; zeta1 = dx[3] - zeta0
                    z1V = zeta1 * inv_vol; z0V = zeta0 * inv_vol
                    p000 = phi_arr[i0, j0, k0, 1]; p001 = phi_arr[i0, j0, k0 + 1, 1]
                    p010 = phi_arr[i0, j0 + 1, k0, 1]; p011 = phi_arr[i0, j0 + 1, k0 + 1, 1]
                    p100 = phi_arr[i0 + 1, j0, k0, 1]; p101 = phi_arr[i0 + 1, j0, k0 + 1, 1]
                    p110 = phi_arr[i0 + 1, j0 + 1, k0, 1]; p111 = phi_arr[i0 + 1, j0 + 1, k0 + 1, 1]
                    ex = (-eta1 * z1V) * p000 + (-eta1 * z0V) * p001 + (-eta0 * z1V) * p010 + (-eta0 * z0V) * p011 +
                        (eta1 * z1V) * p100 + (eta1 * z0V) * p101 + (eta0 * z1V) * p110 + (eta0 * z0V) * p111
                    ey = (-xi1 * z1V) * p000 + (-xi1 * z0V) * p001 + (xi1 * z1V) * p010 + (xi1 * z0V) * p011 +
                        (-xi0 * z1V) * p100 + (-xi0 * z0V) * p101 + (xi0 * z1V) * p110 + (xi0 * z0V) * p111
                    e1V = eta1 * inv_vol; e0V = eta0 * inv_vol
                    ez = (-xi1 * e1V) * p000 + (xi1 * e1V) * p001 + (-xi1 * e0V) * p010 + (xi1 * e0V) * p011 +
                        (-xi0 * e1V) * p100 + (xi0 * e1V) * p101 + (-xi0 * e0V) * p110 + (xi0 * e0V) * p111
                end

                sc_p = shift_coef * fourPI * m_p
                sx = sc_p * ex
                sy = sc_p * ey
                sz = is_fake_2d ? 0.0 : (sc_p * ez)

                r_max = max(abs(sx) * inv_dx[1], abs(sy) * inv_dx[2], is_fake_2d ? 0.0 : abs(sz) * inv_dx[3])
                if r_max > max_shift
                    dl = sqrt(sx * sx + sy * sy + sz * sz)
                    if dl > 0.0
                        sc = max_shift * dx[1] / dl
                        sx *= sc; sy *= sc; sz *= sc
                    end
                end

                x_cand = xp + sx
                y_cand = yp + sy
                z_cand = is_fake_2d ? zp : (zp + sz)

                # Reject move if particle leaves non-periodic physical domain
                if (!is_per[1] && (x_cand < plo[1] || x_cand >= phi_hi[1])) ||
                        (!is_per[2] && (y_cand < plo[2] || y_cand >= phi_hi[2])) ||
                        (!is_fake_2d && !is_per[3] && (z_cand < plo[3] || z_cand >= phi_hi[3]))
                    continue
                end
                x_new, y_new, z_new = _wrap_or_clamp_pos(x_cand, y_cand, z_cand, plo, phi_hi, is_per, is_fake_2d)

                if use_body
                    ok_body, x_new, y_new, z_new = _divE_project_shift_body(
                        xp, yp, zp, x_new, y_new, z_new, sx, sy, sz,
                        bcenter, brad2, bshape, bblo, bbhi, plo, phi_hi, is_per, is_fake_2d,
                    )
                    ok_body || continue
                end
                if mask_collar && _collar_weight_at(x_new, y_new, z_new, bcenter, is_fake_2d, bc_val) >= mask_thresh
                    continue
                end

                pxv[p] = x_new
                pyv[p] = y_new
                if !is_fake_2d
                    pzv[p] = z_new
                end
            end
        end
    end
    AMReX.redistribute!(sp.pc)
    return nothing
end

function _divE_cleaning_center_mm!(sim::ImplicitPICSimulation, dt::Float64, active_only::Bool)
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    if grid.is_gpu && nlev > 1
        throw(ArgumentError("Multi-level single-solve center_mm div(E) cleaning is currently CPU-only."))
    end
    is_fake_2d = grid.is_fake_2d
    cmm = _ensure_divE_cmm!(sim)
    bmode = sim.field_bc.body_mode != BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    exclude_body = grid.config.use_body && bmode != BODY_INSULATING && bmode != BODY_NONE

    for lev in 0:(nlev - 1)
        inv_dx = inv_cell_size(grid, lev)
        div_node_to_center!(sim.node_E[lev + 1], sim.center_div_E[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
    end

    inv_rho_th = 1.0 / cfg.divE_rho_theta
    idx_ref = sim.dof_idx_ref
    bc_div = sim.body_collar
    mask_collar = bc_div !== nothing && _has_active_collar(bc_div) && bc_div.mask_divE
    mask_thresh = mask_collar ? bc_div.mask_divE_threshold : 1.0
    bc_val_div::BodyCollarConfig = mask_collar ? bc_div : BodyCollarConfig()
    bcenter = grid.config.body_center
    b_vec = sim.divE_rhs_vec

    for _ in 1:cfg.n_divE_iter
        _deposit_divE_center_mm!(sim, cmm; charge_only = false)
        ncells = _build_single_solve_divE_mask_and_diag!(sim, cmm, active_only, exclude_body)
        total_ncells = AMReX.parallel_nprocs() > 1 ? AMReX.parallel_reduce_sum_long(Int64(ncells)) : Int64(ncells)
        total_ncells == 0 && break

        length(b_vec) == ncells || resize!(b_vec, ncells)
        d_inv = Vector{Float64}(undef, ncells)

        idx_ref[] = 1
        for lev in 0:(nlev - 1)
            vol = cell_volume(grid, lev)
            cDivE = sim.center_div_E[lev + 1]
            cRho = cmm.center_charge_n[lev + 1]
            diag_mf = cmm.dive_diag[lev + 1]
            msk_mf = cmm.dive_mask[lev + 1]
            plo_d = prob_lo(grid, lev)
            dx_d = cell_size(grid, lev)
            z_mid = plo_d[3] + 0.5 * dx_d[3]
            AMReX.each_fab(cDivE) do mfi, vbx, de_arr
                rho_arr = AMReX.array4(cRho, mfi)
                d_arr = AMReX.array4(diag_mf, mfi)
                m_arr = AMReX.iarray4(msk_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                k_idx = idx_ref[]
                @inbounds for k in rz, j in ry, i in rx
                    if m_arr[i, j, k, 1] != 0
                        m_c = 1.0
                        if mask_collar
                            xc = plo_d[1] + (i + 0.5) * dx_d[1]
                            yc = plo_d[2] + (j + 0.5) * dx_d[2]
                            zc = is_fake_2d ? z_mid : (plo_d[3] + (k + 0.5) * dx_d[3])
                            m_c = _collar_divE_mask(xc, yc, zc, bcenter, is_fake_2d, bc_val_div, mask_thresh)
                        end
                        b_vec[k_idx] = vol * m_c * inv_rho_th * (de_arr[i, j, k, 1] - fourPI * rho_arr[i, j, k, 1])
                        diag = d_arr[i, j, k, 1]
                        d_inv[k_idx] = diag > 0.0 ? (1.0 / diag) : 1.0
                        k_idx += 1
                    end
                end
                idx_ref[] = k_idx
            end
        end

        b_norm = sqrt(_mpi_sum(dot(b_vec, b_vec)))
        if b_norm <= cfg.divE_tol
            break
        end

        A_div = _DivECenterMMLinearOp(sim, cmm, ncells, exclude_body)
        P_div = _DivEDiagPrecondOp(d_inv, ncells)
        phi_sol = _krylov_divE_solve!(
            sim, A_div, MPIDistVector(b_vec), P_div,
            true, cfg.divE_tol, cfg.divE_max_iter, 20, true,
        )

        _dive_scatter!(sim.center_phi, phi_sol, grid, cmm)
        if nlev > 1
            dive_extend!(sim.center_phi, grid, cmm.shell_cache)
            _zero_outer_cell_ghosts!(sim.center_phi[1], grid, 0)
        else
            AMReX.fill_boundary!(sim.center_phi[1], geometry(grid, 0))
            _zero_outer_cell_ghosts!(sim.center_phi[1], grid, 0)
        end

        for sp in sim.species
            _shift_particles_divE_center_mm!(
                sp, grid, sim.center_phi, cfg.divE_shift_mode, cfg.divE_max_shift;
                body_collar = sim.body_collar,
            )
        end
    end

    _deposit_divE_center_mm!(sim, cmm; charge_only = true)
    return nothing
end

"""
    verify_single_solve_divE_operators(sim::ImplicitPICSimulation; active_only::Bool = false)

Algebraically verify the single-solve extensive-form `center_mm` `div(E)` operators:
1. Exact adjointness `<y, T x> == <T^T y, x>` between `dive_extend!` and `dive_fold!`.
2. Symmetry `<u, K_ext v> == <v, K_ext u>` and positive semidefiniteness `uAu >= 0, vAv >= 0`.

Returns a named tuple `(; adjoint_rel, sym_rel, uAu, vAv)`.
"""
function verify_single_solve_divE_operators(sim::ImplicitPICSimulation; active_only::Bool = false)
    grid = sim.grid
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    g_z = is_fake_2d ? 0 : 1
    cmm = _ensure_divE_cmm!(sim)
    bmode = sim.field_bc.body_mode != BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    exclude_body = grid.config.use_body && bmode != BODY_INSULATING && bmode != BODY_NONE

    _deposit_divE_center_mm!(sim, cmm; charge_only = false)
    ncells = _build_single_solve_divE_mask_and_diag!(sim, cmm, active_only, exclude_body)

    hash_val(lev, i, j, k, seed) = sin(12.9898 * (i + 1) + 78.233 * (j + 1) + 37.719 * (k + 1) + 93.173 * (lev + 1) + 51.317 * seed)

    x_mf = [allocate_cell_mf(grid, l, 1, 1) for l in 0:(nlev - 1)]
    y_mf = [allocate_cell_mf(grid, l, 1, 1) for l in 0:(nlev - 1)]
    tx_mf = [allocate_cell_mf(grid, l, 1, 1) for l in 0:(nlev - 1)]
    tty_mf = [allocate_cell_mf(grid, l, 1, 1) for l in 0:(nlev - 1)]

    for lev in 0:(nlev - 1)
        AMReX.set_val!(x_mf[lev + 1], 0.0)
        AMReX.set_val!(y_mf[lev + 1], 0.0)
        msk_mf = cmm.dive_mask[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        AMReX.each_fab(x_mf[lev + 1]) do mfi, vbx, xa
            ya = AMReX.array4(y_mf[lev + 1], mfi)
            ma = AMReX.iarray4(msk_mf, mfi)
            sa = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            ilo, ihi = first(rx0), last(rx0)
            jlo, jhi = first(ry0), last(ry0)
            klo, khi = first(rz0), last(rz0)
            gx = (ilo - 1):(ihi + 1)
            gy = (jlo - 1):(jhi + 1)
            gz = (klo - g_z):(khi + g_z)
            @inbounds for k in gz, j in gy, i in gx
                in_vbox = (ilo <= i <= ihi) && (jlo <= j <= jhi) && (klo <= k <= khi)
                if in_vbox && ma[i, j, k, 1] != 0
                    xa[i, j, k, 1] = hash_val(lev, i, j, k, 1)
                end
                if in_vbox || _is_outer_ghost(sa[i, j, k, 1])
                    ya[i, j, k, 1] = hash_val(lev, i, j, k, 2)
                end
            end
        end
        AMReX.copy!(tx_mf[lev + 1], x_mf[lev + 1], 0, 0, 1, 1)
        AMReX.copy!(tty_mf[lev + 1], y_mf[lev + 1], 0, 0, 1, 1)
    end

    if nlev > 1
        dive_extend!(tx_mf, grid, cmm.shell_cache)
        dive_fold!(tty_mf, grid, cmm.shell_cache)
    else
        AMReX.fill_boundary!(tx_mf[1], geometry(grid, 0))
    end

    dot_yTx = 0.0
    dot_TTyx = 0.0
    for lev in 0:(nlev - 1)
        msk_mf = cmm.dive_mask[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        s1_ref = Ref(0.0); s2_ref = Ref(0.0)
        AMReX.each_fab(y_mf[lev + 1]) do mfi, vbx, ya
            txa = AMReX.array4(tx_mf[lev + 1], mfi)
            ttya = AMReX.array4(tty_mf[lev + 1], mfi)
            xa = AMReX.array4(x_mf[lev + 1], mfi)
            ma = AMReX.iarray4(msk_mf, mfi)
            sa = AMReX.iarray4(cs_mf, mfi)
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            ilo, ihi = first(rx0), last(rx0)
            jlo, jhi = first(ry0), last(ry0)
            klo, khi = first(rz0), last(rz0)
            gx = (ilo - 1):(ihi + 1)
            gy = (jlo - 1):(jhi + 1)
            gz = (klo - g_z):(khi + g_z)
            l1 = 0.0; l2 = 0.0
            @inbounds for k in gz, j in gy, i in gx
                in_vbox = (ilo <= i <= ihi) && (jlo <= j <= jhi) && (klo <= k <= khi)
                if in_vbox || _is_outer_ghost(sa[i, j, k, 1])
                    l1 += ya[i, j, k, 1] * txa[i, j, k, 1]
                end
                if in_vbox && ma[i, j, k, 1] != 0
                    l2 += ttya[i, j, k, 1] * xa[i, j, k, 1]
                end
            end
            s1_ref[] += l1
            s2_ref[] += l2
        end
        dot_yTx += s1_ref[]
        dot_TTyx += s2_ref[]
    end
    dot_yTx = _mpi_sum(dot_yTx)
    dot_TTyx = _mpi_sum(dot_TTyx)
    adj_denom = max(abs(dot_yTx), abs(dot_TTyx), 1.0e-30)
    adjoint_rel = abs(dot_yTx - dot_TTyx) / adj_denom

    u = Vector{Float64}(undef, ncells)
    v = Vector{Float64}(undef, ncells)
    Au = Vector{Float64}(undef, ncells)
    Av = Vector{Float64}(undef, ncells)
    k = 1
    for lev in 0:(nlev - 1)
        msk_mf = cmm.dive_mask[lev + 1]
        k_ref = Ref(k)
        AMReX.each_fab(msk_mf) do mfi, vbx, ma
            rx0, ry0, rz0 = AMReX.bounds(vbx)
            kk = k_ref[]
            @inbounds for kz in rz0, jy in ry0, ix in rx0
                if ma[ix, jy, kz, 1] != 0
                    u[kk] = hash_val(lev, ix, jy, kz, 3)
                    v[kk] = hash_val(lev, ix, jy, kz, 4)
                    kk += 1
                end
            end
            k_ref[] = kk
        end
        k = k_ref[]
    end

    op = _DivECenterMMLinearOp(sim, cmm, ncells, exclude_body)
    mul!(Au, op, u)
    mul!(Av, op, v)
    uAv = _mpi_sum(dot(u, Av))
    vAu = _mpi_sum(dot(v, Au))
    uAu = _mpi_sum(dot(u, Au))
    vAv = _mpi_sum(dot(v, Av))
    sym_denom = max(abs(uAv), abs(vAu), 1.0e-30)
    sym_rel = abs(uAv - vAu) / sym_denom

    return (; adjoint_rel, sym_rel, uAu, vAv)
end

function _divE_is_symmetric(grid::PICGrid, bc::FieldBCConfig, do_smooth::Bool)::Bool
    do_smooth && return false
    outer_ax = _divE_outer_axes_active(grid)
    (outer_ax[1] || outer_ax[2] || outer_ax[3]) && return false
    bmode = bc.body_mode != BODY_NONE ? bc.body_mode : grid.config.body_field_bc
    if grid.config.use_body && bmode == BODY_IONOSPHERE
        return false
    end
    max_d = grid.is_fake_2d ? 2 : 3
    @inbounds for d in 1:max_d
        if !grid.config.is_periodic[d]
            blo = bc.lo[d]
            bhi = bc.hi[d]
            if blo == BC_FIXED || blo == BC_INFLOW || blo == BC_WAVE ||
                    bhi == BC_FIXED || bhi == BC_INFLOW || bhi == BC_WAVE
                return false
            end
        end
    end
    return true
end

function divE_cleaning!(sim::ImplicitPICSimulation, dt::Float64 = 0.0; active_only::Bool = false)
    grid = sim.grid
    grid.is_gpu && return _gpu_divE_cleaning!(sim, dt, active_only)
    cfg = sim.solver_cfg
    if cfg.divE_method === :center_mm
        return _divE_cleaning_center_mm!(sim, dt, active_only)
    end
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    do_smooth = cfg.smooth_E && cfg.n_smooth_E > 0

    bmode = sim.field_bc.body_mode != BODY_NONE ? sim.field_bc.body_mode : grid.config.body_field_bc
    exclude_body = grid.config.use_body && bmode != BODY_INSULATING && bmode != BODY_NONE

    # Compute div(E) and owned cell list once (node_E is never modified)
    owned_cells = sim.owned_cells
    empty!(owned_cells)
    for lev in 0:(nlev - 1)
        inv_dx = inv_cell_size(grid, lev)
        cDivE = sim.center_div_E[lev + 1]
        div_node_to_center!(sim.node_E[lev + 1], cDivE, inv_dx; is_fake_2d = is_fake_2d)

        cs = grid.cell_status[lev + 1]
        AMReX.each_fab(cDivE) do mfi, vbx, _
            st_arr = AMReX.iarray4(cs, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                st = st_arr[i, j, k, 1]
                if Bit.is_owner(st) && !Bit.is_refined(st) &&
                        (!active_only || Bit.is_kinetic_active(st)) &&
                        (!exclude_body || !Bit.is_body(st))
                    push!(owned_cells, (lev, i, j, k))
                end
            end
        end
    end

    ncells = length(owned_cells)
    total_ncells = AMReX.parallel_nprocs() > 1 ? AMReX.parallel_reduce_sum_long(Int64(ncells)) : Int64(ncells)
    if total_ncells == 0
        return nothing
    end

    b_vec = sim.divE_rhs_vec
    if length(b_vec) != ncells
        resize!(b_vec, ncells)
    end
    d_inv = Vector{Float64}(undef, ncells)

    A_div = _DivELinearOp(sim, ncells, active_only, exclude_body)
    P_div = _DivEDiagPrecondOp(d_inv, ncells)
    is_sym = _divE_is_symmetric(grid, sim.field_bc, do_smooth)

    did_shift = false
    idx_ref = sim.dof_idx_ref
    outer_ax = _divE_outer_axes_active(grid)
    has_outer = outer_ax[1] || outer_ax[2] || outer_ax[3]
    rx_dom, ry_dom, rz_dom = grid.domain_bounds[1]
    dlo_c = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi_c = (last(rx_dom), last(ry_dom), last(rz_dom))
    use_mlmg = (cfg.divE_solver === :mlmg && !active_only)

    for _ in 1:cfg.n_divE_iter
        chi_max = _deposit_divE_charge_and_chi!(sim)
        if chi_max <= 0.0
            return nothing
        end
        sim.chi_floor_ref[] = 1.0e-12 * chi_max

        # Assemble cell-centered RHS = 4π * average_node_to_center(S(rho_q)) - div_node_to_center(E)
        idx_ref[] = 1
        active_sum = 0.0
        active_count = 0
        bc_div = sim.body_collar
        mask_collar = bc_div !== nothing && _has_active_collar(bc_div) && bc_div.mask_divE
        mask_thresh = mask_collar ? bc_div.mask_divE_threshold : 1.0
        bc_val_div::BodyCollarConfig = mask_collar ? bc_div : BodyCollarConfig()
        bcenter = grid.config.body_center
        for lev in 0:(nlev - 1)
            cDivE = sim.center_div_E[lev + 1]
            cRhs = sim.center_divE_rhs[lev + 1]
            plo_d = prob_lo(grid, lev)
            dx_d = cell_size(grid, lev)
            z_mid = plo_d[3] + 0.5 * dx_d[3]
            is_lev0 = (lev == 0) && has_outer

            if do_smooth
                n_sm = sim.node_smooth_E[lev + 1]
                AMReX.set_val!(n_sm, 0.0)
                AMReX.copy!(n_sm, sim.node_net_charge[lev + 1], 0, 0, 1, Int(AMReX.n_grow(n_sm)))
                apply_ec_smooth!(n_sm, sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)
                average_node_to_center!(n_sm, cRhs; is_fake_2d = is_fake_2d)
            else
                average_node_to_center!(sim.node_net_charge[lev + 1], cRhs; is_fake_2d = is_fake_2d)
            end

            cs = grid.cell_status[lev + 1]
            AMReX.each_fab(cRhs) do mfi, vbx, r_arr
                de_arr = AMReX.array4(cDivE, mfi)
                st_arr = AMReX.iarray4(cs, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                k_idx = idx_ref[]
                @inbounds for k in rz, j in ry, i in rx
                    st = st_arr[i, j, k, 1]
                    zero_cell = (exclude_body && Bit.is_body(st)) ||
                        (is_lev0 && _is_divE_outer_zero_cell(i, j, k, dlo_c, dhi_c, outer_ax))
                    m_c = 1.0
                    if !zero_cell && mask_collar
                        xc = plo_d[1] + (i + 0.5) * dx_d[1]
                        yc = plo_d[2] + (j + 0.5) * dx_d[2]
                        zc = is_fake_2d ? z_mid : (plo_d[3] + (k + 0.5) * dx_d[3])
                        m_c = _collar_divE_mask(xc, yc, zc, bcenter, is_fake_2d, bc_val_div, mask_thresh)
                    end
                    r_val = (zero_cell || m_c == 0.0) ? 0.0 : m_c * (fourPI * r_arr[i, j, k, 1] - de_arr[i, j, k, 1])
                    r_arr[i, j, k, 1] = r_val
                    if Bit.is_owner(st) && !Bit.is_refined(st) &&
                            (!active_only || Bit.is_kinetic_active(st)) &&
                            (!exclude_body || !Bit.is_body(st))
                        b_vec[k_idx] = r_val
                        is_act = !zero_cell && (m_c > 0.0)
                        d_inv[k_idx] = is_act ? 1.0 : 0.0
                        if is_act
                            active_sum += r_val
                            active_count += 1
                        end
                        k_idx += 1
                    end
                end
                idx_ref[] = k_idx
            end
        end

        # Subtract global mean over active DOFs in singular Periodic / no-flux Neumann Poisson systems
        glob_act = AMReX.parallel_nprocs() > 1 ? AMReX.parallel_reduce_sum_long(Int64(active_count)) : Int64(active_count)
        if !active_only && (all(grid.config.is_periodic) || use_mlmg || has_outer || mask_collar) && glob_act > 0
            b_mean = _mpi_sum(active_sum) / glob_act
            @inbounds for k_i in 1:ncells
                if d_inv[k_i] != 0.0
                    b_vec[k_i] -= b_mean
                end
            end
            if use_mlmg
                for lev in 0:(nlev - 1)
                    cRhs = sim.center_divE_rhs[lev + 1]
                    cs = grid.cell_status[lev + 1]
                    plo_d = prob_lo(grid, lev)
                    dx_d = cell_size(grid, lev)
                    z_mid = plo_d[3] + 0.5 * dx_d[3]
                    is_lev0 = (lev == 0) && has_outer
                    AMReX.each_fab(cRhs) do mfi, vbx, r_arr
                        st_arr = AMReX.iarray4(cs, mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        @inbounds for k in rz, j in ry, i in rx
                            zero_cell = (exclude_body && Bit.is_body(st_arr[i, j, k, 1])) ||
                                (is_lev0 && _is_divE_outer_zero_cell(i, j, k, dlo_c, dhi_c, outer_ax))
                            if zero_cell
                                r_arr[i, j, k, 1] = 0.0
                            elseif mask_collar
                                xc = plo_d[1] + (i + 0.5) * dx_d[1]
                                yc = plo_d[2] + (j + 0.5) * dx_d[2]
                                zc = is_fake_2d ? z_mid : (plo_d[3] + (k + 0.5) * dx_d[3])
                                if _collar_divE_mask(xc, yc, zc, bcenter, is_fake_2d, bc_val_div, mask_thresh) == 0.0
                                    r_arr[i, j, k, 1] = 0.0
                                else
                                    r_arr[i, j, k, 1] -= b_mean
                                end
                            else
                                r_arr[i, j, k, 1] -= b_mean
                            end
                        end
                    end
                end
            end
        end

        # Early exit if Gauss's law residual is already within tolerance
        b_norm = sqrt(_mpi_sum(dot(b_vec, b_vec)))
        if b_norm <= cfg.divE_tol
            did_shift = false
            break
        end

        if use_mlmg
            _solve_divE_mlmg!(sim)
            for lev in 0:(nlev - 1)
                phi_mf = sim.center_phi[lev + 1]
                apply_pe_zero_gradient_bc!(grid, lev, phi_mf)
                inv_dx = inv_cell_size(grid, lev)
                grad_center_to_node!(phi_mf, sim.node_grad_phi[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
                apply_node_E_bc!(grid, lev, sim.node_grad_phi[lev + 1], sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                _zero_divE_outer_normal!(sim.node_grad_phi[lev + 1], grid, lev)
                if do_smooth
                    apply_ec_smooth!(sim.node_grad_phi[lev + 1], sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)
                    apply_node_E_bc!(grid, lev, sim.node_grad_phi[lev + 1], sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                    _zero_divE_outer_normal!(sim.node_grad_phi[lev + 1], grid, lev)
                end
            end
        else
            chi_floor = sim.chi_floor_ref[]
            c_wt_div = is_fake_2d ? 1.0 : 0.5
            idx_ref[] = 1
            for lev in 0:(nlev - 1)
                inv_dx = inv_cell_size(grid, lev)
                inv_dx2_sum = inv_dx[1]^2 + inv_dx[2]^2 + (is_fake_2d ? 0.0 : inv_dx[3]^2)
                chi_mf = sim.node_chi[lev + 1]
                cs = grid.cell_status[lev + 1]
                is_lev0 = (lev == 0) && has_outer
                AMReX.each_fab(cs) do mfi, vbx, st_arr
                    chi_arr = AMReX.array4(chi_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    k_idx = idx_ref[]
                    @inbounds for k in rz, j in ry, i in rx
                        st = st_arr[i, j, k, 1]
                        if Bit.is_owner(st) && !Bit.is_refined(st) &&
                                (!active_only || Bit.is_kinetic_active(st)) &&
                                (!exclude_body || !Bit.is_body(st))
                            if is_lev0 && _is_divE_outer_zero_cell(i, j, k, dlo_c, dhi_c, outer_ax)
                                d_inv[k_idx] = 1.0
                            else
                                if is_fake_2d
                                    chi_avg = 0.25 * (
                                        max(chi_arr[i, j, 0, 1], chi_floor) +
                                            max(chi_arr[i + 1, j, 0, 1], chi_floor) +
                                            max(chi_arr[i, j + 1, 0, 1], chi_floor) +
                                            max(chi_arr[i + 1, j + 1, 0, 1], chi_floor)
                                    )
                                else
                                    chi_avg = 0.125 * (
                                        max(chi_arr[i, j, k, 1], chi_floor) +
                                            max(chi_arr[i + 1, j, k, 1], chi_floor) +
                                            max(chi_arr[i, j + 1, k, 1], chi_floor) +
                                            max(chi_arr[i + 1, j + 1, k, 1], chi_floor) +
                                            max(chi_arr[i, j, k + 1, 1], chi_floor) +
                                            max(chi_arr[i + 1, j, k + 1, 1], chi_floor) +
                                            max(chi_arr[i, j + 1, k + 1, 1], chi_floor) +
                                            max(chi_arr[i + 1, j + 1, k + 1, 1], chi_floor)
                                    )
                                end
                                d_inv[k_idx] = 1.0 / max(fourPI * c_wt_div * chi_avg * inv_dx2_sum, 1.0e-30)
                            end
                            k_idx += 1
                        end
                    end
                    idx_ref[] = k_idx
                end
            end

            phi_sol = _krylov_divE_solve!(
                sim, A_div, MPIDistVector(b_vec), P_div,
                is_sym, cfg.divE_tol, cfg.divE_max_iter, 0, false,
            )

            # Unpack phi_sol and compute nodal grad(phi)
            idx_ref[] = 1
            for lev in 0:(nlev - 1)
                phi_mf = sim.center_phi[lev + 1]
                cs = grid.cell_status[lev + 1]
                AMReX.set_val!(phi_mf, 0.0)
                AMReX.each_fab(phi_mf) do mfi, vbx, p_arr
                    st_arr = AMReX.iarray4(cs, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    k_idx = idx_ref[]
                    @inbounds for k in rz, j in ry, i in rx
                        st = st_arr[i, j, k, 1]
                        if Bit.is_owner(st) && !Bit.is_refined(st) &&
                                (!active_only || Bit.is_kinetic_active(st)) &&
                                (!exclude_body || !Bit.is_body(st))
                            p_arr[i, j, k, 1] = phi_sol[k_idx]
                            k_idx += 1
                        end
                    end
                    idx_ref[] = k_idx
                end
                apply_pe_zero_gradient_bc!(grid, lev, phi_mf)
                inv_dx = inv_cell_size(grid, lev)
                grad_center_to_node!(phi_mf, sim.node_grad_phi[lev + 1], inv_dx; is_fake_2d = is_fake_2d)
                apply_node_E_bc!(grid, lev, sim.node_grad_phi[lev + 1], sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                _zero_divE_outer_normal!(sim.node_grad_phi[lev + 1], grid, lev)
                if do_smooth
                    apply_ec_smooth!(sim.node_grad_phi[lev + 1], sim.smooth_scratch3[lev + 1], grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E)
                    apply_node_E_bc!(grid, lev, sim.node_grad_phi[lev + 1], sim.field_bc; clamp_lev_boundary = (lev == 0), homogeneous = true)
                    _zero_divE_outer_normal!(sim.node_grad_phi[lev + 1], grid, lev)
                end
            end
        end

        # Shift charged particle positions instead of modifying node_E
        for sp in sim.species
            _shift_particles_divE!(
                sp, grid, sim.node_grad_phi, cfg.divE_shift_mode, cfg.divE_max_shift;
                body_collar = sim.body_collar,
            )
        end
        did_shift = true
    end

    # Ensure node_net_charge reflects final shifted particle positions
    if did_shift
        _deposit_divE_charge_and_chi!(sim)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Mode 2: Exact Energy- & Charge-Conserving Nonlinear Implicit PIC
# (Segment-Split Esirkepov + Exact Adjoint Gather + Adaptive Orbit Sub-Cycling
#  + ECsim-Preconditioned Anderson-Accelerated Quasi-Newton / JFNK Fallback)
# ---------------------------------------------------------------------------

@inline function _in_safe_fab(
        x::FT, y::FT, z::FT,
        safe_xlo::FT, safe_xhi::FT, safe_ylo::FT, safe_yhi::FT, safe_zlo::FT, safe_zhi::FT,
        is_fake_2d::Bool,
    )::Bool where {FT <: AbstractFloat}
    (isfinite(x) && isfinite(y) && (is_fake_2d || isfinite(z))) || return false
    (safe_xlo <= x <= safe_xhi && safe_ylo <= y <= safe_yhi) || return false
    return is_fake_2d || (safe_zlo <= z <= safe_zhi)
end

function _push_particles_esirkepov_subcycled!(
        sp::PicParticles, grid::PICGrid,
        node_E_push::AbstractVector{<:AMReX.JlMultiFab},
        node_B_half::AbstractVector{<:AMReX.JlMultiFab},
        current_mf::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64;
        commit::Bool = false,
        pbc::ParticleBCConfig = ParticleBCConfig(),
        defer_body_bc::Bool = false,
        do_redistribute::Bool = true,
        cfl_max::Float64 = 0.5,
        wc_dt_max::Float64 = 0.25,
        picard_tol::Float64 = 1.0e-13,
        picard_max_iter::Int = 16,
        max_substeps::Int = 64,
        relativistic::Bool = false,
        pusher::PusherType = PUSHER_BORIS,
        ok_ref::Base.RefValue{Bool} = Ref(true),
    )
    return _push_particles_esirkepov_subcycled_typed!(
        sp, grid, node_E_push, node_B_half, current_mf, dt,
        commit, pbc, defer_body_bc, do_redistribute,
        cfl_max, wc_dt_max, picard_tol, picard_max_iter,
        max_substeps, relativistic, pusher, ok_ref,
        grid.body_shape_eff,
    )
end

@noinline function _push_particles_esirkepov_subcycled_typed!(
        sp::PicParticles, grid::PICGrid,
        node_E_push::AbstractVector{<:AMReX.JlMultiFab},
        node_B_half::AbstractVector{<:AMReX.JlMultiFab},
        current_mf::AbstractVector{<:AMReX.JlMultiFab},
        dt::Float64,
        commit::Bool,
        pbc::ParticleBCConfig,
        defer_body_bc::Bool,
        do_redistribute::Bool,
        cfl_max::Float64,
        wc_dt_max::Float64,
        picard_tol::Float64,
        picard_max_iter::Int,
        max_substeps::Int,
        relativistic::Bool,
        pusher::PusherType,
        ok_ref::Base.RefValue{Bool},
        bshape::BS,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    qom = sp.qom
    is_neutral = sp.config.is_neutral
    # `qp` already stores signed `sp.charge * n * vol / npcel`.
    q_factor = is_neutral ? 0.0 : 1.0
    is_per = grid.config.is_periodic
    use_body = grid.config.use_body
    bcenter = grid.config.body_center
    body_radius = grid.config.body_radius
    brad2 = body_radius^2
    bblo = grid.body_aabb_lo
    bbhi = grid.body_aabb_hi

    for lev in 0:(nlev - 1)
        plo = prob_lo(grid, lev)
        phi = prob_hi(grid, lev)
        L = (phi[1] - plo[1], phi[2] - plo[2], phi[3] - plo[3])
        dx_c = cell_size(grid, lev)
        dx_min = is_fake_2d ? min(dx_c[1], dx_c[2]) : min(dx_c[1], dx_c[2], dx_c[3])
        inv_dx = inv_cell_size(grid, lev)
        inv_vol = inv_cell_volume(grid, lev)
        E_mf = node_E_push[lev + 1]
        B_mf = node_B_half[lev + 1]
        J_mf = current_mf[lev + 1]
        ng = Int(AMReX.n_grow(E_mf))

        AMReX.each_fab(E_mf) do mfi, vbx, E_arr
            ok_ref[] || return
            B_arr = AMReX.array4(B_mf, mfi)
            j_arr = AMReX.array4(J_mf, mfi)
            ax1, ax2, ax3 = axes(j_arr, 1), axes(j_arr, 2), axes(j_arr, 3)
            safe_xlo = plo[1] + (first(ax1) + 1.0) / inv_dx[1]
            safe_xhi = plo[1] + (last(ax1) - 0.5) / inv_dx[1]
            safe_ylo = plo[2] + (first(ax2) + 1.0) / inv_dx[2]
            safe_yhi = plo[2] + (last(ax2) - 0.5) / inv_dx[2]
            safe_zlo = plo[3] + (first(ax3) + 1.0) / inv_dx[3]
            safe_zhi = plo[3] + (last(ax3) - 0.5) / inv_dx[3]
            rx, ry, rz = AMReX.bounds(vbx)
            # Safe periodic-wrap bounds inside this FAB's valid box (with 1-cell margin inside ghosts)
            fab_xlo = plo[1] + (first(rx) - max(ng - 1, 0)) / inv_dx[1]
            fab_xhi = plo[1] + (last(rx) + max(ng - 1, 0)) / inv_dx[1]
            fab_ylo = plo[2] + (first(ry) - max(ng - 1, 0)) / inv_dx[2]
            fab_yhi = plo[2] + (last(ry) + max(ng - 1, 0)) / inv_dx[2]
            fab_zlo = plo[3] + (first(rz) - max(ng - 1, 0)) / inv_dx[3]
            fab_zhi = plo[3] + (last(rz) + max(ng - 1, 0)) / inv_dx[3]

            gidx = Int(AMReX.grid_index(mfi))
            tidx = Int(AMReX.local_tile_index(mfi))
            sv = AMReX.tile_soa_views(sp.pc, lev, gidx, tidx, Val(4), Val(0))
            np = sv.np
            if np == 0
                return
            end

            idv = sv.idcpu
            pxv, pyv, pzv = sv.px, sv.py, sv.pz
            qpv = sv.real[iqp_]
            upv = sv.real[iup_]
            vpv = sv.real[ivp_]
            wpv = sv.real[iwp_]

            @inbounds for p in 1:np
                if !AMReX.is_valid_idcpu(idv[p])
                    continue
                end
                x_cur = pxv[p]
                y_cur = pyv[p]
                z_cur = is_fake_2d ? 0.0 : pzv[p]
                u_cur = upv[p]
                v_cur = vpv[p]
                w_cur = wpv[p]

                if sp.config.is_neutral
                    if commit
                        if relativistic
                            inv_g0 = 1.0 / sqrt(1.0 + u_cur * u_cur + v_cur * v_cur + w_cur * w_cur)
                            pxv[p] = x_cur + (u_cur * inv_g0) * dt
                            pyv[p] = y_cur + (v_cur * inv_g0) * dt
                            if !is_fake_2d
                                pzv[p] = z_cur + (w_cur * inv_g0) * dt
                            end
                        else
                            pxv[p] = x_cur + u_cur * dt
                            pyv[p] = y_cur + v_cur * dt
                            if !is_fake_2d
                                pzv[p] = z_cur + w_cur * dt
                            end
                        end
                        apply_particle_domain_bc!(
                            pxv, pyv, pzv, upv, vpv, wpv, idv, p,
                            plo, phi, is_per, pbc, is_fake_2d
                        )
                    end
                    continue
                end

                if !_in_safe_fab(x_cur, y_cur, z_cur, safe_xlo, safe_xhi, safe_ylo, safe_yhi, safe_zlo, safe_zhi, is_fake_2d)
                    if !commit
                        ok_ref[] = false
                        return
                    end
                    continue
                end

                q_p = q_factor * qpv[p]

                # Estimate initial adaptive substep count from particle speed and local cyclotron frequency
                (i0_b, j0_b, k0_b), _, w_b = find_node_interpolation_cic(
                    x_cur, y_cur, z_cur, plo, inv_dx, is_fake_2d
                )
                bx0, by0, bz0 = interpolate_node_vector_cic(B_arr, i0_b, j0_b, k0_b, w_b, is_fake_2d)
                bmag = sqrt(bx0 * bx0 + by0 * by0 + bz0 * bz0)
                if relativistic
                    inv_g0 = 1.0 / sqrt(1.0 + u_cur * u_cur + v_cur * v_cur + w_cur * w_cur)
                    cfl_est = max(abs(u_cur * inv_g0) * inv_dx[1], abs(v_cur * inv_g0) * inv_dx[2]) * dt
                    if !is_fake_2d
                        cfl_est = max(cfl_est, abs(w_cur * inv_g0) * inv_dx[3] * dt)
                    end
                else
                    cfl_est = max(abs(u_cur) * inv_dx[1], abs(v_cur) * inv_dx[2]) * dt
                    if !is_fake_2d
                        cfl_est = max(cfl_est, abs(w_cur) * inv_dx[3] * dt)
                    end
                end
                if !(isfinite(cfl_est) && isfinite(bmag))
                    if !commit
                        ok_ref[] = false
                        return
                    end
                    continue
                end
                n_sub = max(
                    1,
                    ceil(Int, min(cfl_est / max(cfl_max, 0.1), Float64(max_substeps))),
                    ceil(Int, min(abs(qom) * bmag * dt / max(wc_dt_max, 0.05), Float64(max_substeps)))
                )
                n_sub = min(n_sub, max_substeps)

                t_rem = dt
                dt_sub = dt / n_sub
                sub_count = 0
                was_absorbed = false

                while t_rem > 1.0e-15 * dt && sub_count < max_substeps
                    dt_try = min(dt_sub, t_rem)
                    converged = false
                    u_bar = u_cur
                    v_bar = v_cur
                    w_bar = w_cur
                    u_new = u_cur
                    v_new = v_cur
                    w_new = w_cur
                    x_next = x_cur
                    y_next = y_cur
                    z_next = z_cur
                    step_bad = false

                    while !converged
                        qdto2m_sub = 0.5 * qom * dt_try
                        if relativistic
                            inv_gc = 1.0 / sqrt(1.0 + u_cur * u_cur + v_cur * v_cur + w_cur * w_cur)
                            vx_c = u_cur * inv_gc
                            vy_c = v_cur * inv_gc
                            vz_c = w_cur * inv_gc
                            u_bar = vx_c
                            v_bar = vy_c
                            w_bar = vz_c
                        else
                            vx_c = u_cur
                            vy_c = v_cur
                            vz_c = w_cur
                            u_bar = u_cur
                            v_bar = v_cur
                            w_bar = w_cur
                        end
                        step_bad = false
                        for _ in 1:picard_max_iter
                            x_next = x_cur + u_bar * dt_try
                            y_next = y_cur + v_bar * dt_try
                            z_next = is_fake_2d ? 0.0 : (z_cur + w_bar * dt_try)
                            if !_in_safe_fab(x_next, y_next, z_next, safe_xlo, safe_xhi, safe_ylo, safe_yhi, safe_zlo, safe_zhi, is_fake_2d)
                                step_bad = true
                                break
                            end

                            ex, ey, ez = gather_esirkepov_adjoint(
                                E_arr, (x_cur, y_cur, z_cur), (x_next, y_next, z_next),
                                plo, inv_dx, is_fake_2d
                            )
                            xm = 0.5 * (x_cur + x_next)
                            ym = 0.5 * (y_cur + y_next)
                            zm = is_fake_2d ? 0.0 : 0.5 * (z_cur + z_next)
                            (ib, jb, kb), _, wb = find_node_interpolation_cic(
                                xm, ym, zm, plo, inv_dx, is_fake_2d
                            )
                            bx, by, bz = interpolate_node_vector_cic(B_arr, ib, jb, kb, wb, is_fake_2d)

                            if relativistic
                                u_new, v_new, w_new = push_velocity_4vel(
                                    pusher, u_cur, v_cur, w_cur, ex, ey, ez, bx, by, bz, qdto2m_sub
                                )
                                if !(isfinite(u_new) && isfinite(v_new) && isfinite(w_new))
                                    step_bad = true
                                    break
                                end
                                inv_gn = 1.0 / sqrt(1.0 + u_new * u_new + v_new * v_new + w_new * w_new)
                                ub_n = 0.5 * (vx_c + u_new * inv_gn)
                                vb_n = 0.5 * (vy_c + v_new * inv_gn)
                                wb_n = 0.5 * (vz_c + w_new * inv_gn)
                            else
                                u_new, v_new, w_new = boris_push_nonrelativistic(
                                    u_cur, v_cur, w_cur, ex, ey, ez, bx, by, bz, qdto2m_sub
                                )
                                if !(isfinite(u_new) && isfinite(v_new) && isfinite(w_new))
                                    step_bad = true
                                    break
                                end
                                ub_n = 0.5 * (u_cur + u_new)
                                vb_n = 0.5 * (v_cur + v_new)
                                wb_n = 0.5 * (w_cur + w_new)
                            end

                            du = max(abs(ub_n - u_bar), max(abs(vb_n - v_bar), abs(wb_n - w_bar)))
                            u_bar = ub_n
                            v_bar = vb_n
                            w_bar = wb_n
                            scale = 1.0 + max(abs(u_bar), max(abs(v_bar), abs(w_bar)))
                            if du <= picard_tol * scale
                                converged = true
                                break
                            end
                        end

                        if !converged && dt_try > dt / max_substeps
                            dt_try *= 0.5
                            dt_sub = dt_try
                        else
                            break
                        end
                    end

                    if step_bad
                        if !commit
                            ok_ref[] = false
                            return
                        end
                        break
                    end

                    x_next = x_cur + u_bar * dt_try
                    y_next = y_cur + v_bar * dt_try
                    z_next = is_fake_2d ? 0.0 : (z_cur + w_bar * dt_try)
                    if !_in_safe_fab(x_next, y_next, z_next, safe_xlo, safe_xhi, safe_ylo, safe_yhi, safe_zlo, safe_zhi, is_fake_2d)
                        if !commit
                            ok_ref[] = false
                            return
                        end
                        break
                    end

                    deposit_esirkepov_split!(
                        j_arr, (x_cur, y_cur, z_cur), (x_next, y_next, z_next),
                        q_p, u_bar, v_bar, w_bar, dt_try / dt,
                        plo, inv_dx, inv_vol, is_fake_2d
                    )

                    x_cur = x_next
                    y_cur = y_next
                    z_cur = z_next
                    u_cur = u_new
                    v_cur = v_new
                    w_cur = w_new
                    t_rem -= dt_try
                    sub_count += 1

                    if use_body && !(commit && defer_body_bc && !is_neutral)
                        abs_flag = (!commit && defer_body_bc && !is_neutral) ? (sp.charge > 0.0) : _body_pbc_absorbs(pbc)
                        abs_b, xb, yb, zb, ub, vb, wb = _apply_particle_body_bc(
                            x_cur, y_cur, z_cur, u_cur, v_cur, w_cur,
                            bcenter, body_radius, brad2, bshape, bblo, bbhi, dx_min,
                            abs_flag, is_fake_2d,
                        )
                        if abs_b
                            was_absorbed = true
                            break
                        end
                        x_cur = xb; y_cur = yb; z_cur = zb
                        u_cur = ub; v_cur = vb; w_cur = wb
                    end

                    # Wrap periodic coordinates when they stay inside this FAB's safe ghost range
                    if is_per[1]
                        xw = x_cur < plo[1] ? x_cur + L[1] : (x_cur >= phi[1] ? x_cur - L[1] : x_cur)
                        if xw != x_cur && fab_xlo <= xw <= fab_xhi && safe_xlo <= xw <= safe_xhi
                            x_cur = xw
                        end
                    end
                    if is_per[2]
                        yw = y_cur < plo[2] ? y_cur + L[2] : (y_cur >= phi[2] ? y_cur - L[2] : y_cur)
                        if yw != y_cur && fab_ylo <= yw <= fab_yhi && safe_ylo <= yw <= safe_yhi
                            y_cur = yw
                        end
                    end
                    if !is_fake_2d && is_per[3]
                        zw = z_cur < plo[3] ? z_cur + L[3] : (z_cur >= phi[3] ? z_cur - L[3] : z_cur)
                        if zw != z_cur && fab_zlo <= zw <= fab_zhi && safe_zlo <= zw <= safe_zhi
                            z_cur = zw
                        end
                    end
                end

                if commit
                    if was_absorbed
                        idv[p] = AMReX.make_invalid_idcpu(idv[p])
                        continue
                    end
                    upv[p] = u_cur
                    vpv[p] = v_cur
                    wpv[p] = w_cur
                    pxv[p] = x_cur
                    pyv[p] = y_cur
                    if !is_fake_2d
                        pzv[p] = z_cur
                    end

                    apply_particle_domain_bc!(
                        pxv, pyv, pzv, upv, vpv, wpv, idv, p,
                        plo, phi, is_per, pbc, is_fake_2d
                    )
                end
            end
        end
    end

    if commit && do_redistribute
        AMReX.redistribute!(sp.pc)
    end
    return nothing
end

function _solve_ecsim_linear_rhs!(
        sol_out::AbstractVector{Float64}, sim::ImplicitPICSimulation,
        rhs_in::AbstractVector{Float64}, dt::Float64;
        tol::Float64 = sim.solver_cfg.tol,
        max_iter::Int = sim.solver_cfg.max_iter
    )
    cfg = sim.solver_cfg
    dofs = sim.owned_dofs
    ndof = length(rhs_in)

    A_op = _MaxwellLinearOp(sim, dt, ndof)
    ilu_factors = _build_block_ilu(sim, dt, dofs, cfg.precond_type; active_only = false)
    P_op = _ImplicitPrecondOp(dofs, cfg.precond_type, ndof, ilu_factors)

    rhs_dist = MPIDistVector(rhs_in)
    use_bicgstab = cfg.krylov_type == SOLVER_BICGSTAB
    _krylov_maxwell_solve!(sim, A_op, rhs_dist, nothing, P_op, use_bicgstab, tol, max_iter, sol_out)
    return sol_out
end

function _eval_cc_residual!(
        res_vec::AbstractVector{Float64}, x_vec::AbstractVector{Float64},
        sim::ImplicitPICSimulation, b_field::AbstractVector{Float64}, dt::Float64;
        commit::Bool = false, picard_tol::Float64 = 1.0e-13
    )
    grid = sim.grid
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    is_fake_2d = grid.is_fake_2d
    th_dt = 0.5 * dt
    t_theta = sim.time + th_dt
    c_curl2 = th_dt * th_dt
    c_j = fourPI * th_dt
    do_smooth = cfg.smooth_E && cfg.n_smooth_E > 0
    ndof = length(b_field)
    has_dir = sim.has_dirichlet_E_bc
    has_cond = _has_conducting_wall_bc(grid, sim.field_bc)

    unpack_vec_to_node_mf!(
        sim.node_E_theta, x_vec, grid, sim.field_bc;
        apply_bc = false, idx_ref = sim.dof_idx_ref,
    )
    for lev in 0:(nlev - 1)
        if (has_dir || has_cond) && !commit
            AMReX.copy!(sim.node_matvec_in[lev + 1], sim.node_E_theta[lev + 1], 0, 0, 3, 0)
        end
        _apply_sim_node_E_bc!(sim, lev, sim.node_E_theta[lev + 1]; time = t_theta, clamp_lev_boundary = (lev == 0))
    end

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        inv_dx = inv_cell_size(grid, lev)
        nEth = sim.node_E_theta[lev + 1]
        cCurlE = sim.center_curl_E[lev + 1]
        cBhalf = sim.center_B_half[lev + 1]
        nBhalf = sim.node_B_half[lev + 1]

        curl_node_to_center!(nEth, cCurlE, inv_dx; is_fake_2d = is_fake_2d)
        AMReX.fill_boundary!(cCurlE, geom)
        apply_fake2d_k_clamp!(cCurlE, is_fake_2d)
        curl_center_to_node!(cCurlE, sim.node_curl_curl_E[lev + 1], inv_dx; is_fake_2d = is_fake_2d)

        # B^{n+1/2} = B^n - (dt/2) * curl(E^{n+1/2})
        AMReX.copy!(cBhalf, sim.center_B[lev + 1], 0, 0, 3, Int(AMReX.n_grow(cBhalf)))
        AMReX.saxpy!(cBhalf, -th_dt, cCurlE, 0, 0, 3, 0)
        _apply_sim_center_B_bc!(sim, lev, cBhalf; time = t_theta)
        average_center_to_node!(cBhalf, nBhalf; is_fake_2d = is_fake_2d)
        _apply_sim_node_B_bc!(sim, lev, nBhalf; time = t_theta)
        if sim.b0 !== nothing
            AMReX.plus!(nBhalf, sim.b0.node_B0[lev + 1], 0, 0, 3, Int(AMReX.n_grow(nBhalf)))
        end

        AMReX.set_val!(sim.node_J_tot[lev + 1], 0.0)
    end

    E_push = sim.node_E_theta
    if do_smooth
        for lev in 0:(nlev - 1)
            AMReX.copy!(
                sim.node_smooth_E[lev + 1], sim.node_E_theta[lev + 1],
                0, 0, 3, Int(AMReX.n_grow(sim.node_E_theta[lev + 1]))
            )
            apply_ec_smooth!(
                sim.node_smooth_E[lev + 1], sim.smooth_scratch3[lev + 1],
                grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E
            )
            _apply_sim_node_E_bc!(
                sim, lev, sim.node_smooth_E[lev + 1];
                time = t_theta, clamp_lev_boundary = (lev == 0),
            )
        end
        E_push = sim.node_smooth_E
    end

    defer_sheath = sim.sheath_state !== nothing && grid.config.use_body && _is_sheath_body_pbc(sim.part_bc)
    sim.lev_has_p_ref[] = true
    for sp in sim.species
        _push_particles_esirkepov_subcycled!(
            sp, grid, E_push, sim.node_B_half, sim.node_J_tot, dt;
            commit = commit, pbc = sim.part_bc,
            defer_body_bc = defer_sheath, do_redistribute = !defer_sheath,
            cfl_max = cfg.subcycle_cfl, wc_dt_max = cfg.subcycle_wc_dt,
            picard_tol = picard_tol,
            relativistic = cfg.relativistic, pusher = cfg.pusher,
            ok_ref = sim.lev_has_p_ref,
        )
    end

    if commit
        return res_vec
    end

    all_ok = AMReX.parallel_nprocs() > 1 ?
        (AMReX.parallel_reduce_min_real(sim.lev_has_p_ref[] ? 1.0 : 0.0) > 0.5) :
        sim.lev_has_p_ref[]
    if !all_ok
        fill!(res_vec, Inf)
        return res_vec
    end

    for lev in 0:(nlev - 1)
        geom = geometry(grid, lev)
        fold_wall_ghost_nodes!(grid, lev, sim.node_J_tot[lev + 1], sim.part_bc)
        AMReX.sum_boundary!(sim.node_J_tot[lev + 1], geom)
        AMReX.fill_boundary!(sim.node_J_tot[lev + 1], geom)
        apply_fake2d_k_clamp!(sim.node_J_tot[lev + 1], is_fake_2d)
        if do_smooth
            apply_ec_smooth!(
                sim.node_J_tot[lev + 1], sim.smooth_scratch3[lev + 1],
                grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E
            )
        end
        if _has_collar_sigma(sim.body_collar)
            _add_body_collar_J_level!(sim, lev, sim.node_E_theta[lev + 1], sim.node_J_tot[lev + 1], dt)
        end

        nEth = sim.node_E_theta[lev + 1]
        nCC = sim.node_curl_curl_E[lev + 1]
        nJ = sim.node_J_tot[lev + 1]
        out = sim.node_matvec_out[lev + 1]
        AMReX.each_fab(out) do mfi, vbx, o_arr
            e_arr = AMReX.array4(nEth, mfi)
            cc_arr = AMReX.array4(nCC, mfi)
            j_arr = AMReX.array4(nJ, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:3, k in rz, j in ry, i in rx
                o_arr[i, j, k, c] = e_arr[i, j, k, c] + c_curl2 * cc_arr[i, j, k, c] + c_j * j_arr[i, j, k, c]
            end
        end
        if cfg.use_upwind_E
            add_upwind_E_matvec!(sim, E_in, E_out, lev, dt)
        end

        if has_dir
            _copy_dirichlet_E_nodes!(out, sim.node_matvec_in[lev + 1], grid, lev, sim.field_bc)
        end
        if has_cond
            _copy_conducting_wall_Et!(out, sim.node_matvec_in[lev + 1], grid, lev, sim.field_bc)
        end
    end

    pack_node_mf_to_vec!(res_vec, sim.node_matvec_out, grid, sim.dof_idx_ref)
    @inbounds for i in 1:ndof
        res_vec[i] -= b_field[i]
    end
    return res_vec
end

struct _ECsimPrecondOp
    sim::ImplicitPICSimulation
    dt::Float64
    ndof::Int
end
Base.eltype(::Type{_ECsimPrecondOp}) = Float64
Base.eltype(::_ECsimPrecondOp) = Float64
Base.size(op::_ECsimPrecondOp) = (op.ndof, op.ndof)
Base.size(op::_ECsimPrecondOp, ::Integer) = op.ndof
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_ECsimPrecondOp, z::AbstractVector{Float64})
    _solve_ecsim_linear_rhs!(y, op.sim, z, op.dt; tol = 1.0e-2, max_iter = 6)
    return y
end

struct _JFNKLinearOp
    sim::ImplicitPICSimulation
    ws::CCImplicitWorkspace
    x_curr::Vector{Float64}
    dt::Float64
    ndof::Int
    x_norm_ref::Base.RefValue{Float64}
end
Base.eltype(::Type{_JFNKLinearOp}) = Float64
Base.eltype(::_JFNKLinearOp) = Float64
Base.size(op::_JFNKLinearOp) = (op.ndof, op.ndof)
Base.size(op::_JFNKLinearOp, ::Integer) = op.ndof
function LinearAlgebra.mul!(y::AbstractVector{Float64}, op::_JFNKLinearOp, v::AbstractVector{Float64})
    v_norm = norm(v)
    if !(v_norm > 0.0) || !isfinite(v_norm)
        fill!(y, 0.0)
        return y
    end
    sim = op.sim
    ws = op.ws
    x_curr = op.x_curr
    x_pert = ws.x_pert
    res_pert = ws.res_pert
    res0 = ws.res0
    eps_fd = sim.solver_cfg.jfnk_eps * (op.x_norm_ref[] + 1.0) / v_norm
    @. x_pert = x_curr + eps_fd * v
    _eval_cc_residual!(res_pert, x_pert, sim, ws.b_field, op.dt; picard_tol = 1.0e-13)
    inv_eps = 1.0 / eps_fd
    @inbounds for i in 1:op.ndof
        y[i] = (res_pert[i] - res0[i]) * inv_eps
    end
    return y
end

function _step_implicit_pic_cc!(sim::ImplicitPICSimulation, dt::Float64)
    grid = sim.grid
    if grid.is_gpu
        if sim.sheath_state !== nothing || sim.body_reservoir !== nothing || _has_active_collar(sim.body_collar)
            throw(ArgumentError("GPU charge-conserving Mode 2 does not yet support logical sheath, body reservoir, or body collar."))
        end
        return _gpu_step_implicit_pic_cc!(sim, dt)
    end
    cfg = sim.solver_cfg
    nlev = n_levels(grid)
    th_dt = 0.5 * dt

    # 1. Assemble ECsim mass matrix & linear solve for initial guess + physics preconditioner
    @timeit sim.timer "calc_mass_matrix!" begin
        calc_mass_matrix!(sim, dt)
    end
    @timeit sim.timer "solve_implicit_E!" begin
        solve_implicit_E!(sim, dt)
    end

    dofs = sim.owned_dofs
    ndof = 3 * length(dofs)
    if ndof == 0
        update_fields_from_E_theta!(sim, dt)
        sum_implicit_species_moments!(sim)
        sim.time += dt
        sim.step += 1
        return nothing
    end

    # Pure field RHS: b_field = E^n + (dt/2) * curl(B^n)
    # Note: node_curl_B was just computed by assemble_implicit_rhs! inside solve_implicit_E!
    for lev in 0:(nlev - 1)
        nE = sim.node_E[lev + 1]
        nCurlB = sim.node_curl_B[lev + 1]
        out = sim.node_matvec_out[lev + 1]
        AMReX.each_fab(out) do mfi, vbx, o_arr
            e_arr = AMReX.array4(nE, mfi)
            cb_arr = AMReX.array4(nCurlB, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for c in 1:3, k in rz, j in ry, i in rx
                o_arr[i, j, k, c] = e_arr[i, j, k, c] + th_dt * cb_arr[i, j, k, c]
            end
        end
        if sim.has_dirichlet_E_bc
            _copy_dirichlet_E_nodes!(out, sim.node_E_theta[lev + 1], grid, lev, sim.field_bc)
        end
        if _has_conducting_wall_bc(grid, sim.field_bc)
            _copy_conducting_wall_Et!(out, sim.node_E_theta[lev + 1], grid, lev, sim.field_bc)
        end
    end
    m_aa = max(cfg.anderson_m, 0)
    ws = sim.cc_ws
    if ws === nothing || length(ws.b_field) != ndof || size(ws.dF_buf, 2) != m_aa
        ws = CCImplicitWorkspace(ndof, m_aa)
        sim.cc_ws = ws
    end

    b_field = ws.b_field
    pack_node_mf_to_vec!(b_field, sim.node_matvec_out, grid, sim.dof_idx_ref)
    b_norm = norm(b_field)
    abs_tol = cfg.nl_tol * (1.0 + b_norm)

    x_curr = ws.x_curr
    pack_node_mf_to_vec!(x_curr, sim.node_E_theta, grid, sim.dof_idx_ref)

    res = ws.res
    neg_res = ws.neg_res
    delta = ws.delta

    _eval_cc_residual!(res, x_curr, sim, b_field, dt; picard_tol = 1.0e-13)
    rnorm = norm(res)
    rnorm_best = rnorm
    x_best = ws.x_best
    copyto!(x_best, x_curr)
    nl_iter = 0
    need_jfnk = cfg.use_jfnk

    # 2a. ECsim-preconditioned Anderson-accelerated quasi-Newton (with inexact preconditioning
    #     and adaptive inner Picard tolerance)
    if !need_jfnk && rnorm > abs_tol
        g_curr = ws.g_curr
        dF_buf = ws.dF_buf
        dG_buf = ws.dG_buf
        f_prev = ws.f_prev
        g_prev = ws.g_prev
        x_next = ws.x_next
        A_aa_buf = ws.A_aa_buf
        b_aa_buf = ws.b_aa_buf

        has_prev = false
        hist_written = 0
        rnorm_m2 = rnorm
        rnorm_m1 = rnorm

        aa_max = min(cfg.nl_max_iter, 6)
        aa_lin_tol = min(cfg.tol, max(1.0e-11, 0.01 * cfg.nl_tol))
        for k in 1:aa_max
            nl_iter = k
            @. neg_res = -res
            _solve_ecsim_linear_rhs!(delta, sim, neg_res, dt; tol = aa_lin_tol, max_iter = cfg.max_iter)
            @. g_curr = x_curr + delta

            if m_aa > 0 && has_prev
                hist_written += 1
                slot = mod1(hist_written, m_aa)
                m_cur = min(hist_written, m_aa)
                @inbounds for idx in 1:ndof
                    dF_buf[idx, slot] = delta[idx] - f_prev[idx]
                    dG_buf[idx, slot] = g_curr[idx] - g_prev[idx]
                end
                # Solve min_gamma || delta - dF * gamma ||_2
                A_aa = @view A_aa_buf[1:m_cur, 1:m_cur]
                b_aa = @view b_aa_buf[1:m_cur]
                for j in 1:m_cur
                    b_aa[j] = @views dot(dF_buf[:, j], delta)
                    for i in 1:j
                        val = @views dot(dF_buf[:, i], dF_buf[:, j])
                        A_aa[i, j] = val
                        A_aa[j, i] = val
                    end
                    A_aa[j, j] += 1.0e-14 * (A_aa[j, j] + 1.0)
                end
                F_chol = cholesky!(Symmetric(A_aa); check = false)
                if issuccess(F_chol)
                    ldiv!(F_chol, b_aa)
                else
                    copyto!(b_aa, A_aa \ b_aa)
                end
                copyto!(x_next, g_curr)
                for j in 1:m_cur
                    gj = b_aa[j]
                    @inbounds for idx in 1:ndof
                        x_next[idx] -= gj * dG_buf[idx, j]
                    end
                end
                copyto!(f_prev, delta)
                copyto!(g_prev, g_curr)
                copyto!(x_curr, x_next)
            else
                if m_aa > 0
                    copyto!(f_prev, delta)
                    copyto!(g_prev, g_curr)
                    has_prev = true
                end
                copyto!(x_curr, g_curr)
            end

            _eval_cc_residual!(res, x_curr, sim, b_field, dt; picard_tol = 1.0e-13)
            rnorm_m2 = rnorm_m1
            rnorm_m1 = rnorm
            rnorm = norm(res)
            if rnorm < rnorm_best
                rnorm_best = rnorm
                copyto!(x_best, x_curr)
            end
            if rnorm <= abs_tol
                break
            end
            # Fast handoff to FGMRES-JFNK when 2-step AA contraction is slow (e.g., large dt)
            if (k >= 4 && rnorm > 0.5 * rnorm_m2) || k == aa_max
                need_jfnk = true
                copyto!(x_curr, x_best)
                _eval_cc_residual!(res, x_curr, sim, b_field, dt; picard_tol = 1.0e-13)
                rnorm = norm(res)
                break
            end
        end
    end

    # 2b. Flexible right-preconditioned JFNK (FGMRES with loose ECsim preconditioner)
    if need_jfnk && rnorm > abs_tol
        x_pert = ws.x_pert
        res_pert = ws.res_pert
        res0 = ws.res0
        rnorm0 = rnorm

        N_op = _ECsimPrecondOp(sim, dt, ndof)
        x_norm_ref = Ref(0.0)
        J_op = _JFNKLinearOp(sim, ws, x_curr, dt, ndof, x_norm_ref)

        for _ in 1:cfg.nl_max_iter
            nl_iter += 1
            x_norm_ref[] = norm(x_curr)
            copyto!(res0, res)

            @. neg_res = -res0
            eta = clamp(0.05 * (rnorm / max(rnorm0, 1.0e-30)), max(1.0e-12, 0.1 * cfg.nl_tol), 0.1)
            _krylov_fgmres_solve!(ws, J_op, neg_res, N_op, eta * rnorm, eta, 20, delta)
            if !all(isfinite, delta)
                copyto!(x_curr, x_best)
                _eval_cc_residual!(res, x_curr, sim, b_field, dt; picard_tol = 1.0e-13)
                rnorm = norm(res)
                break
            end

            # Backtracking line search
            alpha = 1.0
            accepted = false
            for _ in 1:6
                @. x_pert = x_curr + alpha * delta
                _eval_cc_residual!(res_pert, x_pert, sim, b_field, dt; picard_tol = 1.0e-13)
                rn_try = norm(res_pert)
                if isfinite(rn_try) && (rn_try < (1.0 - 1.0e-4 * alpha) * rnorm || rn_try <= abs_tol)
                    copyto!(x_curr, x_pert)
                    copyto!(res, res_pert)
                    rnorm = rn_try
                    accepted = true
                    break
                end
                alpha *= 0.5
            end
            if !accepted
                rn_try = norm(res_pert)
                if isfinite(rn_try) && rn_try < rnorm
                    copyto!(x_curr, x_pert)
                    copyto!(res, res_pert)
                    rnorm = rn_try
                else
                    copyto!(x_curr, x_best)
                    _eval_cc_residual!(res, x_curr, sim, b_field, dt; picard_tol = 1.0e-13)
                    rnorm = norm(res)
                    break
                end
            end
            if rnorm < rnorm_best
                rnorm_best = rnorm
                copyto!(x_best, x_curr)
            end
            if rnorm <= abs_tol
                break
            end
        end
    end

    sim.last_nl_iters = nl_iter
    sim.last_nl_rnorm = rnorm

    # 3. Commit particle positions/velocities using converged E^{n+1/2} and B^{n+1/2}
    _eval_cc_residual!(res, x_best, sim, b_field, dt; commit = true, picard_tol = 1.0e-13)
    if sim.sheath_state !== nothing && grid.config.use_body && _is_sheath_body_pbc(sim.part_bc)
        apply_body_logical_sheath!(
            sim.sheath_state, sim.species, grid, dt;
            current_mf = sim.node_J_tot, center_B = sim.center_B,
            pbc = sim.part_bc, relativistic = cfg.relativistic,
            sum_current_boundary = true, rng = sim.bc_rng,
        )
    end
    if sim.has_inflow_injection
        _inject_sim_inflow_particles!(sim, dt, sim.time + th_dt)
    end
    if sim.has_open_injection
        _inject_sim_open_particles!(
            sim, dt;
            vacuum_density = max(1.0e-12, sim.solver_cfg.vacuum_density),
        )
    end

    # 4. Advance B^{n+1} and E^{n+1}
    @timeit sim.timer "update_fields_from_E_theta!" begin
        update_fields_from_E_theta!(sim, dt)
    end
    if nlev > 1
        sync_amr_fields!(
            grid, sim.center_B, sim.node_B, sim.node_E, sim.field_bc;
            time = sim.time + dt, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, b0 = sim.b0,
            ionosphere = sim.ionosphere,
        )
    end

    if sim.body_reservoir !== nothing && (sim.step + 1) % max(1, sim.body_reservoir.cadence) == 0
        dt_res = max(1, sim.body_reservoir.cadence) * dt
        apply_body_reservoir!(
            sim.body_reservoir, sim.species, grid, dt_res;
            node_E = sim.node_E, node_B = lorentz_node_B(sim), rng = sim.bc_rng,
        )
    end

    # 5. Refresh moments and total kinetic energy at t^{n+1}
    @timeit sim.timer "sum_implicit_species_moments!" begin
        sum_implicit_species_moments!(sim)
    end

    sim.time += dt
    sim.step += 1
    return nothing
end

"""
    step_implicit_pic!(sim::ImplicitPICSimulation, dt::Float64)

Execute a complete Implicit-PIC timestep (`θ = 0.5`):
- **Mode 1 (`charge_conserving = false`, default)**: Linear energy-conserving ECsim
  (mass matrix + single Krylov solve + implicit midpoint particle push + field update).
- **Mode 2 (`charge_conserving = true`)**: Exact simultaneous energy- and charge-conserving
  implicit PIC using segment-split nodal Esirkepov current, exact adjoint field gather,
  adaptive particle orbit sub-cycling, and ECsim-preconditioned Anderson-accelerated
  quasi-Newton with automatic JFNK fallback.
"""
function step_implicit_pic!(
        sim::ImplicitPICSimulation, dt::Float64;
        active_only::Bool = false,
        boundary_E_theta::Union{Nothing, AbstractVector{<:AMReX.JlMultiFab}} = nothing,
        boundary_pin_cb::F = nothing,
    ) where {F}
    @timeit sim.timer "step_implicit_pic!" _with_gpu_stream(sim.grid) do
        grid = sim.grid
        cfg = sim.solver_cfg
        t_theta = sim.time + cfg.theta * dt
        if sim.ionosphere !== nothing
            update_ionosphere!(sim.ionosphere, sim)
        end

        defer_sheath = sim.sheath_state !== nothing && grid.config.use_body && _is_sheath_body_pbc(sim.part_bc)

        if !cfg.solve_em
            # Frozen electromagnetic fields: push particles directly in (node_E, node_B)
            for lev in 0:(n_levels(grid) - 1)
                AMReX.set_val!(sim.node_J_tot[lev + 1], 0.0)
            end
            @timeit sim.timer "push_particles_implicit_pc!" begin
                for sp in sim.species
                    push_particles_implicit_pc!(
                        sp, grid, sim.node_E, lorentz_node_B(sim), dt;
                        n_pc_iter = 1, pbc = sim.part_bc, current_mf = sim.node_J_tot,
                        relativistic = cfg.relativistic, pusher = cfg.pusher,
                        defer_body_bc = defer_sheath, do_redistribute = !defer_sheath,
                        max_subcycles = cfg.max_mode1_subcycles, wc_dt_max = cfg.subcycle_wc_dt,
                    )
                end
                if sim.has_inflow_injection
                    _inject_sim_inflow_particles!(sim, dt, sim.time + 0.5 * dt)
                end
                if sim.has_open_injection
                    _inject_sim_open_particles!(
                        sim, dt;
                        vacuum_density = max(1.0e-12, sim.solver_cfg.vacuum_density),
                    )
                end
                if defer_sheath
                    apply_body_logical_sheath!(
                        sim.sheath_state, sim.species, grid, dt;
                        current_mf = sim.node_J_tot, center_B = sim.center_B,
                        pbc = sim.part_bc, relativistic = cfg.relativistic,
                        sum_current_boundary = false, rng = sim.bc_rng,
                    )
                end
            end
            for lev in 0:(n_levels(grid) - 1)
                geom = geometry(grid, lev)
                fold_wall_ghost_nodes!(grid, lev, sim.node_J_tot[lev + 1], sim.part_bc; is_vector = true)
                AMReX.sum_boundary!(sim.node_J_tot[lev + 1], geom)
                AMReX.fill_boundary!(sim.node_J_tot[lev + 1], geom)
                apply_fake2d_k_clamp!(sim.node_J_tot[lev + 1], grid.is_fake_2d)
            end
            if sim.body_reservoir !== nothing && (sim.step + 1) % max(1, sim.body_reservoir.cadence) == 0
                dt_res = max(1, sim.body_reservoir.cadence) * dt
                apply_body_reservoir!(
                    sim.body_reservoir, sim.species, grid, dt_res;
                    node_E = sim.node_E, node_B = lorentz_node_B(sim), rng = sim.bc_rng,
                )
            end
            sum_implicit_species_moments!(sim)
            sim.time += dt
            sim.step += 1
            return nothing
        end

        if cfg.charge_conserving
            active_only && throw(
                ArgumentError("active_only region Dirichlet lifting requires charge_conserving = false")
            )
            _step_implicit_pic_cc!(sim, dt)
            return nothing
        end

        # 0. Co-moving background velocity u_bg and convection E field e_bg
        if !grid.is_gpu && (cfg.solve_in_comoving || cfg.use_upwind_B || (cfg.use_upwind_E && cfg.c_max_E <= 0.0))
            if sim.step == 0
                sum_implicit_species_moments!(sim)
            end
            @timeit sim.timer "update_u_bg_e_bg!" begin
                update_u_bg_e_bg!(sim)
            end
        end

        # 1. Mass matrix and J_hat
        @timeit sim.timer "calc_mass_matrix!" begin
            calc_mass_matrix!(sim, dt)
        end

        if !grid.is_gpu
            prepare_node_chi_p!(sim, dt)
            prepare_upwind_E_speed!(sim, dt)
        end

        # 2. Implicit Maxwell solve for E^{1/2}
        @timeit sim.timer "solve_implicit_E!" begin
            solve_implicit_E!(sim, dt; active_only = active_only, boundary_E_theta = boundary_E_theta)
        end

        # 3. Implicit midpoint particle mover (with S(E^{1/2}) when energy-conserving smoothing is active)
        E_push = sim.node_E_theta
        if cfg.smooth_E && cfg.n_smooth_E > 0
            for lev in 0:(n_levels(grid) - 1)
                AMReX.copy!(
                    sim.node_smooth_E[lev + 1], sim.node_E_theta[lev + 1],
                    0, 0, 3, Int(AMReX.n_grow(sim.node_E_theta[lev + 1]))
                )
                apply_ec_smooth!(
                    sim.node_smooth_E[lev + 1], sim.smooth_scratch3[lev + 1],
                    grid, lev, cfg.n_smooth_E, cfg.coef_smooth_E
                )
                if active_only && boundary_E_theta !== nothing
                    bEth = boundary_E_theta[lev + 1]
                    ns = grid.node_status[lev + 1]
                    if grid.is_gpu
                        _gpu_mask_non_active_nodes!(sim.node_smooth_E[lev + 1], bEth, ns)
                    else
                        AMReX.each_fab(sim.node_smooth_E[lev + 1]) do mfi, _, arr
                            b_arr = AMReX.array4(bEth, mfi)
                            ns_arr = AMReX.iarray4(ns, mfi)
                            frx, fry, frz = axes(arr)[1:3]
                            @inbounds for k in frz, j in fry, i in frx
                                if !Bit.is_kinetic_active(ns_arr[i, j, k, 1])
                                    arr[i, j, k, 1] = b_arr[i, j, k, 1]
                                    arr[i, j, k, 2] = b_arr[i, j, k, 2]
                                    arr[i, j, k, 3] = b_arr[i, j, k, 3]
                                end
                            end
                        end
                    end
                end
                _apply_sim_node_E_bc!(sim, lev, sim.node_smooth_E[lev + 1]; time = t_theta, clamp_lev_boundary = (lev == 0))
            end
            E_push = sim.node_smooth_E
        end

        for lev in 0:(n_levels(grid) - 1)
            AMReX.set_val!(sim.node_J_tot[lev + 1], 0.0)
        end
        @timeit sim.timer "push_particles_implicit_pc!" begin
            for sp in sim.species
                push_particles_implicit_pc!(
                    sp, grid, E_push, lorentz_node_B(sim), dt;
                    n_pc_iter = 1, pbc = sim.part_bc, current_mf = sim.node_J_tot,
                    relativistic = cfg.relativistic, pusher = cfg.pusher,
                    defer_body_bc = defer_sheath, do_redistribute = !defer_sheath,
                    max_subcycles = cfg.max_mode1_subcycles, wc_dt_max = cfg.subcycle_wc_dt,
                )
            end
            if sim.has_inflow_injection
                _inject_sim_inflow_particles!(sim, dt, sim.time + 0.5 * dt)
            end
            if sim.has_open_injection
                _inject_sim_open_particles!(
                    sim, dt;
                    vacuum_density = max(1.0e-12, sim.solver_cfg.vacuum_density),
                )
            end
            if defer_sheath
                apply_body_logical_sheath!(
                    sim.sheath_state, sim.species, grid, dt;
                    current_mf = sim.node_J_tot, center_B = sim.center_B,
                    pbc = sim.part_bc, relativistic = cfg.relativistic,
                    sum_current_boundary = false, rng = sim.bc_rng,
                )
            end
        end
        for lev in 0:(n_levels(grid) - 1)
            geom = geometry(grid, lev)
            fold_wall_ghost_nodes!(grid, lev, sim.node_J_tot[lev + 1], sim.part_bc; is_vector = true)
            AMReX.sum_boundary!(sim.node_J_tot[lev + 1], geom)
            AMReX.fill_boundary!(sim.node_J_tot[lev + 1], geom)
            apply_fake2d_k_clamp!(sim.node_J_tot[lev + 1], grid.is_fake_2d)
        end

        # 4. Advance B^{n+1} and E^{n+1}
        @timeit sim.timer "update_fields_from_E_theta!" begin
            update_fields_from_E_theta!(sim, dt)
        end

        if boundary_pin_cb !== nothing
            t_end = sim.time + dt
            for lev in 0:(n_levels(grid) - 1)
                boundary_pin_cb(sim, sim.center_B[lev + 1], lev, t_end, :B)
                average_center_to_node!(sim.center_B[lev + 1], sim.node_B[lev + 1]; is_fake_2d = grid.is_fake_2d)
                _apply_sim_node_B_bc!(sim, lev, sim.node_B[lev + 1]; time = t_end, clamp_lev_boundary = (lev == 0))
                boundary_pin_cb(sim, sim.node_E[lev + 1], lev, t_end, :E)
            end
        end

        if n_levels(grid) > 1
            sync_amr_fields!(
                grid, sim.center_B, sim.node_B, sim.node_E, sim.field_bc;
                time = sim.time + dt, disc_bc = sim.disc_bc, wave_bc = sim.wave_bc, b0 = sim.b0,
                ionosphere = sim.ionosphere,
                sync_center_B = !(cfg.use_curl_upwind_B || cfg.composite_amr),
            )
        end

        if sim.body_reservoir !== nothing && (sim.step + 1) % max(1, sim.body_reservoir.cadence) == 0
            dt_res = max(1, sim.body_reservoir.cadence) * dt
            apply_body_reservoir!(
                sim.body_reservoir, sim.species, grid, dt_res;
                node_E = sim.node_E, node_B = lorentz_node_B(sim), rng = sim.bc_rng,
            )
        end

        # 5. Optional energy-conserving Gauss's law cleaning via particle-position adjustment (GL-ECSIM)
        if cfg.correct_divE
            @timeit sim.timer "divE_cleaning!" begin
                divE_cleaning!(sim, dt; active_only = active_only)
            end
        end

        # 6. Refresh moments and total kinetic energy at t^{n+1}
        @timeit sim.timer "sum_implicit_species_moments!" begin
            sum_implicit_species_moments!(sim)
        end

        sim.time += dt
        sim.step += 1
    end
    return nothing
end

"""
    reallocate_fields!(sim::ImplicitPICSimulation) -> ImplicitPICSimulation

Reallocate all per-level field, mass-matrix, Krylov scratch, `div(E)` cleaning, and
moment `MultiFab`s (plus optional `b0`) on `sim` to match the current `sim.grid` AMR
hierarchy, and invalidate cached Krylov/Newton workspaces.
"""
function LingXiaoBase.reallocate_fields!(sim::ImplicitPICSimulation)
    grid = sim.grid
    nlev = n_levels(grid)
    nspec = length(sim.species)
    n_mm_comp = grid.is_fake_2d ? 81 : 243
    cmf(n) = [allocate_cell_mf(grid, l, n) for l in 0:(nlev - 1)]
    nmf(n) = [allocate_node_mf(grid, l, n) for l in 0:(nlev - 1)]

    sim.center_B = cmf(3)
    sim.node_B = nmf(3)
    sim.node_E = nmf(3)
    sim.node_E_theta = nmf(3)
    sim.node_J_hat = nmf(3)
    sim.node_J_tot = nmf(3)
    sim.node_mm = nmf(n_mm_comp)

    sim.node_rhs = nmf(3)
    sim.node_matvec_in = nmf(3)
    sim.node_matvec_out = nmf(3)
    sim.center_curl_E = cmf(3)
    sim.node_curl_curl_E = nmf(3)
    sim.center_div_E = cmf(1)
    sim.node_curl_B = nmf(3)
    sim.node_smooth_E = nmf(3)
    sim.smooth_scratch3 = nmf(3)

    sim.center_phi = cmf(1)
    sim.center_divE_rhs = cmf(1)
    sim.center_divE_in = cmf(1)
    sim.center_divE_out = cmf(1)
    sim.node_grad_phi = nmf(3)
    sim.node_net_charge = nmf(1)
    sim.node_chi = nmf(1)

    sim.center_B_half = cmf(3)
    sim.node_B_half = nmf(3)

    sim.center_hyp_phi = cmf(1)
    sim.node_div_B = nmf(1)

    sim.node_plasma = [nmf(nMoments) for _ in 1:(nspec + 1)]
    if sim.b0 !== nothing
        sim.b0 = IntrinsicB0Fields(grid, sim.b0.field)
    end
    resize!(sim.has_particles_lev, nlev)
    fill!(sim.has_particles_lev, false)

    empty!(sim.owned_dofs)
    empty!(sim.owned_cells)
    sim.gmres_ws = nothing
    sim.bicgstab_ws = nothing
    sim.divE_gmres_ws = nothing
    sim.divE_minres_ws = nothing
    sim.divE_mlmg_cache = nothing
    sim.divE_cmm = nothing
    sim.cc_ws = nothing
    sim.u_bg = nothing
    sim.e_bg = nothing
    sim.node_chi_p = nothing
    sim.u_upwind_E = nothing
    sim.a_vac_upwind_B = nothing
    sim.node_emf = nothing
    sim.comp_state = nothing
    sim.relax_state = nothing
    sim.nodal_shell_cache = nothing
    return sim
end
