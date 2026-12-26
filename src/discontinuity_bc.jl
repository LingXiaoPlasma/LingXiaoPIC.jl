# Planar Solar-Wind Discontinuity Boundary Condition (TD / RD / General)
# Ports FLEKS DiscontinuityBC.h / DiscontinuityBC.cpp

@enum DiscontinuityType begin
    DISC_TD
    DISC_RD
    DISC_GENERAL
end

"""
    DiscontinuitySpeciesState(; density=1.0, u_bulk=(0,0,0), vth=0.01, mass=1.0, charge=1.0)

Per-species plasma state on one side of a planar discontinuity (code units; `density` is
number density `n` and `vth = sqrt(kT / m)` is the 1D thermal speed).
"""
Base.@kwdef struct DiscontinuitySpeciesState
    density::Float64 = 1.0
    u_bulk::NTuple{3, Float64} = (0.0, 0.0, 0.0)
    vth::Float64 = 0.01
    mass::Float64 = 1.0
    charge::Float64 = 1.0
end

"""
    DiscontinuityBC(; type=DISC_TD, normal=(1,0,0), width=0.0, t_start=0.0, vn_override=-1.0,
                      d_min=nothing, grid=nothing, b1=(0,0,1), b2=(0,0,-1), state1, state2,
                      rd_rotation_sign=1, walen_sign=nothing, is_hybrid_pic=false,
                      electron_temperature=0.0, electron_density0=1.0,
                      electron_gamma=5.0/3.0, validate=true)

Planar solar-wind discontinuity (`DISC_TD`, `DISC_RD`, `DISC_GENERAL`) propagating across
`BC_INFLOW` / `PBC_INFLOW` boundaries, matching C++ FLEKS `#DISCONTINUITY`:

- **`DISC_TD`** (tangential discontinuity): validates `B ⋅ n = 0`, `u_1 ⋅ n = u_2 ⋅ n`, and
  total thermal + fluid-electron + magnetic pressure balance `P_tot,1 = P_tot,2` within
  `1.5%`, with internal finite-width temperature compensation so `P_tot(α)` stays constant
  throughout the transition layer. Propagates at `vn = u_bulk1 ⋅ n`.
- **`DISC_RD`** (rotational discontinuity): validates `B_n ≠ 0`, `|B_1| = |B_2|`, constant
  per-species `n` and `T`, and the bulk/species Walén relation
  `u_2 - u_1 = σ (B_2 - B_1) / sqrt(4π ρ_{m,1})`. Rotates `B_t` at constant magnitude in the
  plane perpendicular to `n` and propagates at the Faraday-consistent Walén-frame speed
  `vn = u_bulk1 ⋅ n - σ B_n / sqrt(4π ρ_{m,1})`.
- **`DISC_GENERAL`**: validates `B_1 ⋅ n = B_2 ⋅ n` (`∇⋅B = 0`) and `vn > 0`.
"""
struct DiscontinuityBC
    type::DiscontinuityType
    normal::NTuple{3, Float64}
    width::Float64
    t_start::Float64
    vn::Float64
    d_min::Float64
    b1::NTuple{3, Float64}
    b2::NTuple{3, Float64}
    u_bulk1::NTuple{3, Float64}
    u_bulk2::NTuple{3, Float64}
    state1::Vector{DiscontinuitySpeciesState}
    state2::Vector{DiscontinuitySpeciesState}
    # Precomputed RD basis in plane perpendicular to normal
    bn::Float64
    e1::NTuple{3, Float64}
    e2::NTuple{3, Float64}
    bt1::Float64
    bt2::Float64
    theta1::Float64
    dtheta::Float64
    walen_sign::Float64
    inv_sqrt_4pi_rho1::Float64
    # Hybrid fluid electron closure parameters for TD pressure balance & layer compensation
    is_hybrid_pic::Bool
    use_hybrid_electron_p::Bool
    te0_code::Float64
    ne0_code::Float64
    gamma_e::Float64
    interior::Bool
    td_balance_density::Bool
end

const _INV_TANH_3 = 1.0 / tanh(3.0)
const _FOUR_PI = 4.0 * π

@inline _dot3(a::NTuple{3, Float64}, b::NTuple{3, Float64})::Float64 =
    a[1] * b[1] + a[2] * b[2] + a[3] * b[3]

@inline _norm3(a::NTuple{3, Float64})::Float64 = sqrt(_dot3(a, a))

@inline _cross3(a::NTuple{3, Float64}, b::NTuple{3, Float64})::NTuple{3, Float64} = (
    a[2] * b[3] - a[3] * b[2],
    a[3] * b[1] - a[1] * b[3],
    a[1] * b[2] - a[2] * b[1],
)

"""
    first_contact_d_min(normal, prob_lo, prob_hi; is_fake_2d=false, ndim=3) -> Float64
    first_contact_d_min(normal, grid::PICGrid) -> Float64

First-contact domain corner projection `d_min = min_{x ∈ Ω}(n̂ ⋅ x)` along unit normal `n̂`.
"""
@inline function first_contact_d_min(
        normal::NTuple{3, Real},
        plo::NTuple{3, Real},
        phi::NTuple{3, Real};
        is_fake_2d::Bool = false,
        ndim::Int = 3,
    )::Float64
    nx0, ny0, nz0 = Float64(normal[1]), Float64(normal[2]), Float64(normal[3])
    nmag = sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0)
    nmag > 0.0 || throw(ArgumentError("Discontinuity normal must be non-zero"))
    inv_n = 1.0 / nmag
    nx, ny, nz = nx0 * inv_n, ny0 * inv_n, nz0 * inv_n
    dmin = nx >= 0.0 ? nx * Float64(plo[1]) : nx * Float64(phi[1])
    if ndim >= 2
        dmin += ny >= 0.0 ? ny * Float64(plo[2]) : ny * Float64(phi[2])
    end
    if ndim >= 3 && !is_fake_2d
        dmin += nz >= 0.0 ? nz * Float64(plo[3]) : nz * Float64(phi[3])
    end
    return dmin
end

function first_contact_d_min(normal::NTuple{3, Real}, grid::PICGrid)::Float64
    return first_contact_d_min(
        normal, prob_lo(grid, 0), prob_hi(grid, 0);
        is_fake_2d = grid.is_fake_2d, ndim = grid.ndim,
    )
end

function _mass_weighted_bulk(
        states::Vector{DiscontinuitySpeciesState}, is_hybrid_pic::Bool = false,
    )
    rho_tot = 0.0
    mx = 0.0
    my = 0.0
    mz = 0.0
    for st in states
        if st.density <= 0.0 || st.mass <= 0.0 || (is_hybrid_pic && st.charge < 0.0)
            continue
        end
        rm = st.density * st.mass
        rho_tot += rm
        mx += rm * st.u_bulk[1]
        my += rm * st.u_bulk[2]
        mz += rm * st.u_bulk[3]
    end
    rho_tot <= 0.0 && return ((0.0, 0.0, 0.0), 0.0)
    inv_rho = 1.0 / rho_tot
    return ((mx * inv_rho, my * inv_rho, mz * inv_rho), rho_tot)
end

@inline function _hybrid_pe_from_ne(
        ne::Float64, use_hybrid_pe::Bool, te0_code::Float64, ne0_code::Float64,
        gamma_e::Float64,
    )::Float64
    (!use_hybrid_pe || te0_code <= 0.0 || ne0_code <= 0.0 || ne <= 0.0) && return 0.0
    if abs(gamma_e - 1.0) <= 1.0e-6
        return ne * te0_code
    end
    return (ne0_code * te0_code) * (ne / ne0_code)^gamma_e
end

function _compute_hybrid_pe(
        states::Vector{DiscontinuitySpeciesState}, use_hybrid_pe::Bool,
        te0_code::Float64, ne0_code::Float64, gamma_e::Float64,
    )::Float64
    (!use_hybrid_pe || te0_code <= 0.0 || ne0_code <= 0.0) && return 0.0
    ne = 0.0
    @inbounds for i in eachindex(states)
        st = states[i]
        if st.density > 0.0 && st.charge > 0.0
            ne += st.charge * st.density
        end
    end
    return _hybrid_pe_from_ne(ne, use_hybrid_pe, te0_code, ne0_code, gamma_e)
end

function _compute_total_pressure(
        states::Vector{DiscontinuitySpeciesState}, b::NTuple{3, Float64},
        is_hybrid_pic::Bool, use_hybrid_pe::Bool, te0_code::Float64, ne0_code::Float64,
        gamma_e::Float64,
    )::Float64
    p_th = 0.0
    @inbounds for i in eachindex(states)
        st = states[i]
        if st.density > 0.0 && st.mass > 0.0 && !(is_hybrid_pic && st.charge < 0.0)
            p_th += st.density * st.mass * st.vth * st.vth
        end
    end
    p_th += _compute_hybrid_pe(states, use_hybrid_pe, te0_code, ne0_code, gamma_e)
    p_mag = _dot3(b, b) / (2.0 * _FOUR_PI)
    return p_th + p_mag
end

function _build_rd_basis(
        n::NTuple{3, Float64}, b1::NTuple{3, Float64}, b2::NTuple{3, Float64},
        bn::Float64, b_scale::Float64, rd_rotation_sign::Int,
    )
    b1t_vec = (b1[1] - bn * n[1], b1[2] - bn * n[2], b1[3] - bn * n[3])
    b2t_vec = (b2[1] - bn * n[1], b2[2] - bn * n[2], b2[3] - bn * n[3])
    bt1 = _norm3(b1t_vec)
    bt2 = _norm3(b2t_vec)

    e1 = if bt1 > 1.0e-12 * b_scale
        inv_bt1 = 1.0 / bt1
        (b1t_vec[1] * inv_bt1, b1t_vec[2] * inv_bt1, b1t_vec[3] * inv_bt1)
    else
        ax = abs(n[1])
        ay = abs(n[2])
        az = abs(n[3])
        ref = (ax <= ay && ax <= az) ? (1.0, 0.0, 0.0) :
            (ay <= az ? (0.0, 1.0, 0.0) : (0.0, 0.0, 1.0))
        c = _cross3(n, ref)
        inv_c = 1.0 / _norm3(c)
        (c[1] * inv_c, c[2] * inv_c, c[3] * inv_c)
    end
    e2 = _cross3(n, e1)

    theta1 = 0.0
    theta2 = bt2 > 1.0e-12 * b_scale ? atan(_dot3(b2t_vec, e2), _dot3(b2t_vec, e1)) : 0.0
    dth = theta2 - theta1
    while dth <= -π
        dth += 2.0 * π
    end
    while dth > π
        dth -= 2.0 * π
    end
    dtheta = if abs(abs(dth) - π) < 1.0e-3
        (rd_rotation_sign < 0 ? -1.0 : 1.0) * π
    elseif rd_rotation_sign < 0 && dth > 0.0
        dth - 2.0 * π
    else
        dth
    end
    return e1, e2, bt1, bt2, theta1, dtheta
end

function DiscontinuityBC(;
        type::DiscontinuityType = DISC_TD,
        normal::NTuple{3, Real} = (1.0, 0.0, 0.0),
        width::Real = 0.0,
        t_start::Real = 0.0,
        vn_override::Real = -1.0,
        d_min::Union{Nothing, Real} = nothing,
        grid::Union{Nothing, PICGrid} = nothing,
        b1::NTuple{3, Real} = (0.0, 0.0, 1.0),
        b2::NTuple{3, Real} = (0.0, 0.0, -1.0),
        state1::Vector{DiscontinuitySpeciesState} = [DiscontinuitySpeciesState()],
        state2::Vector{DiscontinuitySpeciesState} = [DiscontinuitySpeciesState()],
        rd_rotation_sign::Int = 1,
        walen_sign::Union{Nothing, Real} = nothing,
        is_hybrid_pic::Bool = false,
        electron_temperature::Real = 0.0,
        electron_density0::Real = 1.0,
        electron_gamma::Real = 5.0 / 3.0,
        interior::Bool = false,
        td_balance::Symbol = :temperature,
        validate::Bool = true,
    )
    (td_balance === :temperature || td_balance === :density) || throw(
        ArgumentError(
            "Invalid DiscontinuityBC: td_balance must be :temperature or :density (got :$td_balance)",
        ),
    )
    td_balance_density = td_balance === :density
    if interior && d_min === nothing
        throw(
            ArgumentError(
                "Invalid DiscontinuityBC: interior=true requires explicit d_min (center plane n̂ ⋅ x₀)",
            ),
        )
    end
    w = Float64(width)
    w >= 0.0 || throw(ArgumentError("Invalid DiscontinuityBC: width must be >= 0 (got $w)"))
    ts = Float64(t_start)
    if validate && ts < 0.0
        throw(ArgumentError("Invalid DiscontinuityBC: t_start must be >= 0 (got $ts)"))
    end
    vn_in = Float64(vn_override)

    nx0, ny0, nz0 = Float64(normal[1]), Float64(normal[2]), Float64(normal[3])
    nmag = sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0)
    nmag > 0.0 || throw(ArgumentError("Invalid DiscontinuityBC: normal vector must be non-zero"))
    n = (nx0 / nmag, ny0 / nmag, nz0 / nmag)

    if grid !== nothing && (grid.ndim < 3 || grid.is_fake_2d) && abs(n[3]) > 1.0e-12
        throw(
            ArgumentError(
                "Invalid DiscontinuityBC: normal[3] must be 0 in 2D or fake-2D simulations (got $(n[3]))",
            ),
        )
    end

    isempty(state1) && throw(ArgumentError("Invalid DiscontinuityBC: state1 must not be empty"))
    isempty(state2) && throw(ArgumentError("Invalid DiscontinuityBC: state2 must not be empty"))
    ns = length(state1)
    nb = length(state2)
    nb <= ns || throw(
        ArgumentError(
            "Invalid DiscontinuityBC: state2 has more entries ($nb) than state1 ($ns)",
        ),
    )

    st1 = Vector{DiscontinuitySpeciesState}(undef, ns)
    st2 = Vector{DiscontinuitySpeciesState}(undef, ns)
    for s in 1:ns
        s1_in = state1[s]
        s2_in = state2[min(s, nb)]
        n2_s = s <= nb ? s2_in.density : s1_in.density
        u2_s = (s <= nb || s1_in.density > 0.0) ? s2_in.u_bulk : s1_in.u_bulk
        s1_in.density >= 0.0 || throw(ArgumentError("Invalid DiscontinuityBC: State 1 density must be >= 0"))
        n2_s >= 0.0 || throw(ArgumentError("Invalid DiscontinuityBC: State 2 density must be >= 0"))
        s1_in.vth >= 0.0 || throw(ArgumentError("Invalid DiscontinuityBC: State 1 vth must be >= 0"))
        s2_in.vth >= 0.0 || throw(ArgumentError("Invalid DiscontinuityBC: State 2 vth must be >= 0"))
        if validate && s1_in.density > 0.0 && !(is_hybrid_pic && s1_in.charge < 0.0) && n2_s <= 0.0
            throw(ArgumentError("Invalid DiscontinuityBC: State 2 density must be > 0 for active species $s"))
        end
        st1[s] = s1_in
        s2_mass = s <= nb ? s1_in.mass : state1[nb].mass
        vth2_s = if s <= nb
            s2_in.vth
        elseif s1_in.mass > 0.0 && s2_mass > 0.0
            s2_in.vth * sqrt(s2_mass / s1_in.mass)
        else
            s2_in.vth
        end
        st2[s] = DiscontinuitySpeciesState(
            n2_s, u2_s, vth2_s, s1_in.mass, s1_in.charge,
        )
    end

    b1_f = (Float64(b1[1]), Float64(b1[2]), Float64(b1[3]))
    b2_f = (Float64(b2[1]), Float64(b2[2]), Float64(b2[3]))

    te0 = Float64(electron_temperature)
    ne0 = Float64(electron_density0)
    ge = Float64(electron_gamma)
    use_pe = is_hybrid_pic && te0 > 0.0 && ne0 > 0.0

    u_bulk1, rho1 = _mass_weighted_bulk(st1, is_hybrid_pic)
    u_bulk2, rho2 = _mass_weighted_bulk(st2, is_hybrid_pic)
    if validate && (rho1 <= 0.0 || rho2 <= 0.0)
        throw(ArgumentError("Invalid DiscontinuityBC: State 1 and State 2 total mass densities must be > 0"))
    end
    inv_sqrt_4pi_rho1 = rho1 > 0.0 ? (1.0 / sqrt(_FOUR_PI * rho1)) : 0.0

    dmin_val = if d_min !== nothing
        Float64(d_min)
    elseif grid !== nothing
        first_contact_d_min(n, grid)
    else
        0.0
    end

    b1_mag = _norm3(b1_f)
    b2_mag = _norm3(b2_f)
    b_scale = max(b1_mag, b2_mag, 1.0e-30)
    bn1 = _dot3(b1_f, n)
    bn2 = _dot3(b2_f, n)

    if validate
        if abs(bn2 - bn1) > 1.0e-2 * b_scale
            throw(
                ArgumentError(
                    "Invalid DiscontinuityBC: div(B) = 0 requires B1⋅n == B2⋅n within 1% of |B| " *
                        "(got B1⋅n = $bn1, B2⋅n = $bn2, |ΔB_n|/|B| = $(abs(bn2 - bn1) / b_scale))",
                ),
            )
        end
        dbn = bn2 - bn1
        b2_f = (b2_f[1] - dbn * n[1], b2_f[2] - dbn * n[2], b2_f[3] - dbn * n[3])
    end
    bn = bn1

    un1 = _dot3(u_bulk1, n)
    un2 = _dot3(u_bulk2, n)
    u_scale = max(_norm3(u_bulk1), _norm3(u_bulk2), st1[1].vth, 1.0e-30)

    dB = (b2_f[1] - b1_f[1], b2_f[2] - b1_f[2], b2_f[3] - b1_f[3])
    du = (u_bulk2[1] - u_bulk1[1], u_bulk2[2] - u_bulk1[2], u_bulk2[3] - u_bulk1[3])
    dVa = (dB[1] * inv_sqrt_4pi_rho1, dB[2] * inv_sqrt_4pi_rho1, dB[3] * inv_sqrt_4pi_rho1)
    err_plus = _norm3((du[1] - dVa[1], du[2] - dVa[2], du[3] - dVa[3]))
    err_minus = _norm3((du[1] + dVa[1], du[2] + dVa[2], du[3] + dVa[3]))
    w_sign = if walen_sign === nothing || Float64(walen_sign) == 0.0
        err_plus <= err_minus ? 1.0 : -1.0
    else
        Float64(walen_sign) > 0.0 ? 1.0 : -1.0
    end

    if validate
        if type == DISC_TD
            if abs(bn1) > 1.0e-2 * b_scale
                throw(
                    ArgumentError(
                        "Invalid DiscontinuityBC (DISC_TD): tangential discontinuity requires B⋅n = 0 " *
                            "(got |B1⋅n|/|B| = $(abs(bn1) / b_scale))",
                    ),
                )
            end
            b1_f = (b1_f[1] - bn1 * n[1], b1_f[2] - bn1 * n[2], b1_f[3] - bn1 * n[3])
            b2_f = (b2_f[1] - bn1 * n[1], b2_f[2] - bn1 * n[2], b2_f[3] - bn1 * n[3])
            bn = 0.0

            if abs(un2 - un1) > 1.0e-2 * u_scale
                throw(
                    ArgumentError(
                        "Invalid DiscontinuityBC (DISC_TD): tangential discontinuity requires normal " *
                            "velocity continuity u1⋅n == u2⋅n (got u1⋅n = $un1, u2⋅n = $un2)",
                    ),
                )
            end
            dun = un2 - un1
            u_bulk2 = (u_bulk2[1] - dun * n[1], u_bulk2[2] - dun * n[2], u_bulk2[3] - dun * n[3])
            for s in 1:ns
                s1s = st1[s]
                s2s = st2[s]
                dus_n = _dot3(s2s.u_bulk, n) - _dot3(s1s.u_bulk, n)
                u2_proj = (
                    s2s.u_bulk[1] - dus_n * n[1],
                    s2s.u_bulk[2] - dus_n * n[2],
                    s2s.u_bulk[3] - dus_n * n[3],
                )
                st2[s] = DiscontinuitySpeciesState(
                    s2s.density, u2_proj, s2s.vth, s2s.mass, s2s.charge,
                )
            end

            p_tot1 = _compute_total_pressure(st1, b1_f, is_hybrid_pic, use_pe, te0, ne0, ge)
            p_tot2 = _compute_total_pressure(st2, b2_f, is_hybrid_pic, use_pe, te0, ne0, ge)
            p_scale = max(p_tot1, p_tot2, 1.0e-30)
            if abs(p_tot2 - p_tot1) > 1.5e-2 * p_scale
                p_mag2 = _dot3(b2_f, b2_f) / (2.0 * _FOUR_PI)
                p_pe2 = _compute_hybrid_pe(st2, use_pe, te0, ne0, ge)
                p_ion_target2 = p_tot1 - p_mag2 - p_pe2
                hint = if p_ion_target2 > 0.0 && st2[1].density > 0.0 && st2[1].mass > 0.0
                    t2_code = p_ion_target2 / st2[1].density
                    vth2_code = sqrt(t2_code / st2[1].mass)
                    " Hint: single-ion pressure balance requires code T2 ≈ $t2_code (vth2 ≈ $vth2_code)."
                else
                    ""
                end
                throw(
                    ArgumentError(
                        "Invalid DiscontinuityBC (DISC_TD): total pressure is not balanced across the " *
                            "tangential discontinuity (|P_tot,2 - P_tot,1| / P_tot = " *
                            "$(abs(p_tot2 - p_tot1) / p_scale) > 1.5%; P_tot,1 = $p_tot1, P_tot,2 = $p_tot2)." *
                            hint,
                    ),
                )
            end

            if vn_in >= 0.0 && abs(vn_in - un1) > 1.0e-2 * u_scale
                throw(
                    ArgumentError(
                        "Invalid DiscontinuityBC (DISC_TD): vn_override = $vn_in is inconsistent with " *
                            "tangential discontinuity normal flow speed u1⋅n = $un1",
                    ),
                )
            end
            vn = un1

        elseif type == DISC_RD
            if abs(bn) <= 1.0e-6 * b_scale
                throw(
                    ArgumentError(
                        "Invalid DiscontinuityBC (DISC_RD): rotational discontinuity requires a " *
                            "non-zero normal magnetic field (|B⋅n| > 1e-6 |B|)",
                    ),
                )
            end
            b2_mag_proj = _norm3(b2_f)
            if abs(b2_mag_proj - b1_mag) > 1.0e-2 * b_scale
                throw(
                    ArgumentError(
                        "Invalid DiscontinuityBC (DISC_RD): rotational discontinuity requires constant " *
                            "magnetic field magnitude |B1| == |B2| (got |B1| = $b1_mag, |B2| = $b2_mag_proj)",
                    ),
                )
            end

            for s in 1:ns
                (is_hybrid_pic && st1[s].charge < 0.0) && continue
                (st1[s].density == 0.0 && st2[s].density == 0.0) && continue
                n_sc = max(st1[s].density, 1.0e-30)
                if abs(st2[s].density - st1[s].density) > 1.0e-2 * n_sc
                    throw(
                        ArgumentError(
                            "Invalid DiscontinuityBC (DISC_RD): rotational discontinuity requires constant " *
                                "density n2 == n1 for species $s (got n1 = $(st1[s].density), n2 = $(st2[s].density))",
                        ),
                    )
                end
                vth_sc = max(st1[s].vth, 1.0e-30)
                if abs(st2[s].vth - st1[s].vth) > 1.0e-2 * vth_sc
                    throw(
                        ArgumentError(
                            "Invalid DiscontinuityBC (DISC_RD): rotational discontinuity requires constant " *
                                "temperature T2 == T1 for species $s",
                        ),
                    )
                end
            end

            dB = (b2_f[1] - b1_f[1], b2_f[2] - b1_f[2], b2_f[3] - b1_f[3])
            dVa = (dB[1] * inv_sqrt_4pi_rho1, dB[2] * inv_sqrt_4pi_rho1, dB[3] * inv_sqrt_4pi_rho1)
            walen_scale = max(_norm3(dVa), u_scale, 1.0e-30)
            walen_err = _norm3(
                (du[1] - w_sign * dVa[1], du[2] - w_sign * dVa[2], du[3] - w_sign * dVa[3]),
            )
            if walen_err > 1.5e-2 * walen_scale
                throw(
                    ArgumentError(
                        "Invalid DiscontinuityBC (DISC_RD): State 2 velocity violates the Walén relation " *
                            "u2 - u1 = ±(B2 - B1) / sqrt(4π ρ_m) (du = $du, expected ±$dVa)",
                    ),
                )
            end

            for s in 1:ns
                (is_hybrid_pic && st1[s].charge < 0.0) && continue
                (st1[s].density == 0.0 && st2[s].density == 0.0) && continue
                du_s = (
                    st2[s].u_bulk[1] - st1[s].u_bulk[1],
                    st2[s].u_bulk[2] - st1[s].u_bulk[2],
                    st2[s].u_bulk[3] - st1[s].u_bulk[3],
                )
                err_s = _norm3(
                    (du_s[1] - w_sign * dVa[1], du_s[2] - w_sign * dVa[2], du_s[3] - w_sign * dVa[3]),
                )
                if err_s > 1.5e-2 * walen_scale
                    throw(
                        ArgumentError(
                            "Invalid DiscontinuityBC (DISC_RD): species $s State 2 velocity violates " *
                                "the Walén relation (du_s = $du_s, expected $(w_sign > 0 ? "+" : "-")$dVa)",
                        ),
                    )
                end
            end

            vn_expected = un1 - w_sign * bn * inv_sqrt_4pi_rho1
            if vn_in > 0.0 && abs(vn_in - vn_expected) > 1.5e-2 * walen_scale
                throw(
                    ArgumentError(
                        "Invalid DiscontinuityBC (DISC_RD): vn_override = $vn_in is inconsistent with " *
                            "Walén-frame propagation speed u1⋅n - σ v_An = $vn_expected",
                    ),
                )
            end
            vn = vn_expected

        else
            vn = vn_in >= 0.0 ? vn_in : un1
        end

        if interior ? (vn < 0.0) : !(vn > 0.0)
            msg = interior ?
                "Invalid DiscontinuityBC: normal propagation speed V_n = $vn must be >= 0 for interior=true." :
                "Invalid DiscontinuityBC: normal propagation speed V_n = $vn must be > 0 so the discontinuity enters the domain. Check normal sign or specify vn_override > 0."
            throw(ArgumentError(msg))
        end
    else
        vn = if vn_in >= 0.0
            vn_in
        elseif type == DISC_RD
            un1 - w_sign * bn * inv_sqrt_4pi_rho1
        else
            un1
        end
    end

    e1, e2, bt1, bt2, theta1, dtheta = _build_rd_basis(n, b1_f, b2_f, bn, b_scale, rd_rotation_sign)

    return DiscontinuityBC(
        type, n, w, ts, vn, dmin_val, b1_f, b2_f, u_bulk1, u_bulk2,
        st1, st2, bn, e1, e2, bt1, bt2, theta1, dtheta, w_sign, inv_sqrt_4pi_rho1,
        is_hybrid_pic, use_pe, te0, ne0, ge, interior, td_balance_density,
    )
end

"""
    phase_distance(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64) -> Float64

Signed distance `s(x, t) = (n̂ ⋅ x - d_min) + pad - vn * max(0, t - t_start)` ahead of the
discontinuity center plane. When `interior == false` and `width > 0`, `pad = 3 * width` so the
initial domain (`t <= t_start`) lies entirely in State 1 (`s >= 3 * width`); when `interior == true`,
`pad = 0` so `d_min` directly specifies the center plane inside the domain.
"""
@inline function phase_distance(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64)::Float64
    proj = _dot3(d.normal, pos)
    pad = (!d.interior && d.width > 0.0) ? (3.0 * d.width) : 0.0
    dt_active = t > d.t_start ? (t - d.t_start) : 0.0
    return (proj - d.d_min) + pad - d.vn * dt_active
end

"""
    alpha_at(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64) -> Float64

Smooth transition weight `α ∈ [0, 1]` (`0` = State 1 upstream, `1` = State 2 behind front),
normalized by `tanh(3)` and clamped to `[0, 1]` outside `|s| >= 3 * width`.
"""
@inline function alpha_at(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64)::Float64
    (!d.interior && t <= d.t_start) && return 0.0
    s = phase_distance(d, pos, t)
    if d.width <= 0.0
        return s < 0.0 ? 1.0 : 0.0
    end
    three_w = 3.0 * d.width
    s >= three_w && return 0.0
    s <= -three_w && return 1.0
    return clamp(0.5 * (1.0 - tanh(s / d.width) * _INV_TANH_3), 0.0, 1.0)
end

@inline function _eval_disc_B_alpha(d::DiscontinuityBC, a::Float64)::NTuple{3, Float64}
    a <= 0.0 && return d.b1
    a >= 1.0 && return d.b2
    if d.type == DISC_RD
        th = d.theta1 + a * d.dtheta
        bt = (1.0 - a) * d.bt1 + a * d.bt2
        s, c = sincos(th)
        return (
            d.bn * d.normal[1] + bt * (c * d.e1[1] + s * d.e2[1]),
            d.bn * d.normal[2] + bt * (c * d.e1[2] + s * d.e2[2]),
            d.bn * d.normal[3] + bt * (c * d.e1[3] + s * d.e2[3]),
        )
    else
        om = 1.0 - a
        return (
            om * d.b1[1] + a * d.b2[1],
            om * d.b1[2] + a * d.b2[2],
            om * d.b1[3] + a * d.b2[3],
        )
    end
end

@inline function _eval_disc_u_bulk_alpha(
        d::DiscontinuityBC, a::Float64, b_cur::NTuple{3, Float64},
    )::NTuple{3, Float64}
    a <= 0.0 && return d.u_bulk1
    a >= 1.0 && return d.u_bulk2
    if d.type == DISC_RD
        fac = d.walen_sign * d.inv_sqrt_4pi_rho1
        dva1 = fac * (b_cur[1] - d.b1[1])
        dva2 = fac * (b_cur[2] - d.b1[2])
        dva3 = fac * (b_cur[3] - d.b1[3])
        res1 = (d.u_bulk2[1] - d.u_bulk1[1]) - fac * (d.b2[1] - d.b1[1])
        res2 = (d.u_bulk2[2] - d.u_bulk1[2]) - fac * (d.b2[2] - d.b1[2])
        res3 = (d.u_bulk2[3] - d.u_bulk1[3]) - fac * (d.b2[3] - d.b1[3])
        return (
            d.u_bulk1[1] + dva1 + a * res1,
            d.u_bulk1[2] + dva2 + a * res2,
            d.u_bulk1[3] + dva3 + a * res3,
        )
    else
        om = 1.0 - a
        return (
            om * d.u_bulk1[1] + a * d.u_bulk2[1],
            om * d.u_bulk1[2] + a * d.u_bulk2[2],
            om * d.u_bulk1[3] + a * d.u_bulk2[3],
        )
    end
end

@inline function eval_disc_B(
        d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64,
    )::NTuple{3, Float64}
    return _eval_disc_B_alpha(d, alpha_at(d, pos, t))
end

@inline function eval_disc_u_bulk(
        d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64,
    )::NTuple{3, Float64}
    a = alpha_at(d, pos, t)
    b = _eval_disc_B_alpha(d, a)
    return _eval_disc_u_bulk_alpha(d, a, b)
end

@inline function eval_disc_E(
        d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64,
    )::NTuple{3, Float64}
    a = alpha_at(d, pos, t)
    b = _eval_disc_B_alpha(d, a)
    u = _eval_disc_u_bulk_alpha(d, a, b)
    return _cross3(b, u)
end

function eval_disc_species(d::DiscontinuityBC, sp_idx::Int, pos::NTuple{3, Float64}, t::Float64)
    if sp_idx < 1 || sp_idx > length(d.state1)
        return (0.0, (0.0, 0.0, 0.0), 0.0)
    end
    @inbounds s1 = d.state1[sp_idx]
    @inbounds s2 = d.state2[sp_idx]
    a = alpha_at(d, pos, t)
    a <= 0.0 && return (s1.density, s1.u_bulk, s1.vth)
    a >= 1.0 && return (s2.density, s2.u_bulk, s2.vth)

    om = 1.0 - a
    n_out = om * s1.density + a * s2.density
    b_cur = _eval_disc_B_alpha(d, a)

    u_out = if d.type == DISC_RD
        fac = d.walen_sign * d.inv_sqrt_4pi_rho1
        dva1 = fac * (b_cur[1] - d.b1[1])
        dva2 = fac * (b_cur[2] - d.b1[2])
        dva3 = fac * (b_cur[3] - d.b1[3])
        res1 = (s2.u_bulk[1] - s1.u_bulk[1]) - fac * (d.b2[1] - d.b1[1])
        res2 = (s2.u_bulk[2] - s1.u_bulk[2]) - fac * (d.b2[2] - d.b1[2])
        res3 = (s2.u_bulk[3] - s1.u_bulk[3]) - fac * (d.b2[3] - d.b1[3])
        (
            s1.u_bulk[1] + dva1 + a * res1,
            s1.u_bulk[2] + dva2 + a * res2,
            s1.u_bulk[3] + dva3 + a * res3,
        )
    else
        (
            om * s1.u_bulk[1] + a * s2.u_bulk[1],
            om * s1.u_bulk[2] + a * s2.u_bulk[2],
            om * s1.u_bulk[3] + a * s2.u_bulk[3],
        )
    end

    p1s = s1.density * s1.mass * s1.vth * s1.vth
    p2s = s2.density * s2.mass * s2.vth * s2.vth
    p_cur_s = om * p1s + a * p2s

    if d.type == DISC_TD && d.td_balance_density
        vth_s_sq = om * s1.vth * s1.vth + a * s2.vth * s2.vth
        if n_out <= 0.0 || (d.is_hybrid_pic && s1.charge < 0.0)
            return (n_out, u_out, sqrt(max(0.0, vth_s_sq)))
        end
        p_tot1 = _compute_total_pressure(
            d.state1, d.b1, d.is_hybrid_pic, d.use_hybrid_electron_p,
            d.te0_code, d.ne0_code, d.gamma_e,
        )
        p_tot2 = _compute_total_pressure(
            d.state2, d.b2, d.is_hybrid_pic, d.use_hybrid_electron_p,
            d.te0_code, d.ne0_code, d.gamma_e,
        )
        b_cur_sq = _dot3(b_cur, b_cur)
        p_target = max(0.0, om * p_tot1 + a * p_tot2 - b_cur_sq / (2.0 * _FOUR_PI))
        p_ion_lin = 0.0
        ne_lin = 0.0
        @inbounds for k in eachindex(d.state1)
            sk1 = d.state1[k]
            sk2 = d.state2[k]
            nk = om * sk1.density + a * sk2.density
            nk > 0.0 || continue
            if sk1.charge > 0.0
                ne_lin += sk1.charge * nk
            end
            if !(d.is_hybrid_pic && sk1.charge < 0.0) && sk1.mass > 0.0
                vth_k_sq = om * sk1.vth * sk1.vth + a * sk2.vth * sk2.vth
                p_ion_lin += nk * sk1.mass * vth_k_sq
            end
        end
        scale = 1.0
        if d.use_hybrid_electron_p && d.te0_code > 0.0 && d.ne0_code > 0.0 && ne_lin > 0.0
            s = p_ion_lin > 0.0 ? max(1.0e-6, min(p_target / p_ion_lin, 10.0)) : 1.0
            for _ in 1:12
                pe_s = _hybrid_pe_from_ne(s * ne_lin, true, d.te0_code, d.ne0_code, d.gamma_e)
                f_s = s * p_ion_lin + pe_s - p_target
                df_ds = p_ion_lin + d.gamma_e * pe_s / s
                df_ds > 0.0 || break
                ds = f_s / df_ds
                s = max(1.0e-12, s - ds)
                abs(ds) <= 1.0e-13 * max(1.0, s) && break
            end
            scale = s
        elseif p_ion_lin > 0.0
            scale = max(0.0, p_target / p_ion_lin)
        end
        return (n_out * scale, u_out, sqrt(max(0.0, vth_s_sq)))
    end

    if d.type == DISC_TD
        b1_sq = _dot3(d.b1, d.b1)
        b2_sq = _dot3(d.b2, d.b2)
        b_cur_sq = _dot3(b_cur, b_cur)
        dp_b = max(0.0, (om * b1_sq + a * b2_sq - b_cur_sq) / (2.0 * _FOUR_PI))

        dp_pe = 0.0
        if d.use_hybrid_electron_p && d.te0_code > 0.0 && d.ne0_code > 0.0
            pe1 = _compute_hybrid_pe(d.state1, true, d.te0_code, d.ne0_code, d.gamma_e)
            pe2 = _compute_hybrid_pe(d.state2, true, d.te0_code, d.ne0_code, d.gamma_e)
            ne_cur = 0.0
            @inbounds for k in eachindex(d.state1)
                sk1 = d.state1[k]
                if sk1.charge > 0.0
                    nk = om * sk1.density + a * d.state2[k].density
                    ne_cur += sk1.charge * nk
                end
            end
            pe_cur = _hybrid_pe_from_ne(ne_cur, true, d.te0_code, d.ne0_code, d.gamma_e)
            dp_pe = om * pe1 + a * pe2 - pe_cur
        end

        dp_tot = max(0.0, dp_b + dp_pe)
        if dp_tot > 0.0 && n_out > 0.0 && !(d.is_hybrid_pic && s1.charge < 0.0)
            n_sum = 0.0
            @inbounds for k in eachindex(d.state1)
                sk1 = d.state1[k]
                (d.is_hybrid_pic && sk1.charge < 0.0) && continue
                nk = om * sk1.density + a * d.state2[k].density
                nk > 0.0 && (n_sum += nk)
            end
            if n_sum > 0.0
                p_cur_s += dp_tot * (n_out / n_sum)
            end
        end
    end

    vth_out = if n_out > 0.0 && s1.mass > 0.0 && p_cur_s > 0.0
        sqrt(p_cur_s / (n_out * s1.mass))
    else
        om * s1.vth + a * s2.vth
    end
    return (n_out, u_out, vth_out)
end

# ---------------------------------------------------------------------------
# Internal / Qualified HFA & MHD Jump-Condition Helpers
# (Use as LingXiaoPIC.td_balanced_vth, LingXiaoPIC.rd_walen_velocity,
#  LingXiaoPIC.discontinuity_convection_E_normal)
# ---------------------------------------------------------------------------

"""
    LingXiaoPIC.td_balanced_vth(state1, b1, b2, n2; mass2=state1[1].mass, charge2=state1[1].charge,
                                is_hybrid_pic=false, electron_temperature=0.0,
                                electron_density0=1.0, electron_gamma=5.0/3.0) -> Float64

Compute the exact code-unit State 2 thermal speed `vth2 = sqrt(T2 / mass2)` for a single
active species of number density `n2` that balances total thermal + hybrid-electron +
magnetic pressure across a tangential discontinuity.
"""
function td_balanced_vth(
        state1::Vector{DiscontinuitySpeciesState},
        b1::NTuple{3, Real},
        b2::NTuple{3, Real},
        n2::Real;
        mass2::Real = state1[1].mass,
        charge2::Real = state1[1].charge,
        is_hybrid_pic::Bool = false,
        electron_temperature::Real = 0.0,
        electron_density0::Real = 1.0,
        electron_gamma::Real = 5.0 / 3.0,
    )::Float64
    n2_f = Float64(n2)
    m2_f = Float64(mass2)
    (n2_f > 0.0 && m2_f > 0.0) || throw(ArgumentError("td_balanced_vth: n2 and mass2 must be > 0"))
    b1_f = (Float64(b1[1]), Float64(b1[2]), Float64(b1[3]))
    b2_f = (Float64(b2[1]), Float64(b2[2]), Float64(b2[3]))
    te0 = Float64(electron_temperature)
    ne0 = Float64(electron_density0)
    ge = Float64(electron_gamma)
    use_pe = is_hybrid_pic && te0 > 0.0 && ne0 > 0.0

    p_tot1 = _compute_total_pressure(state1, b1_f, is_hybrid_pic, use_pe, te0, ne0, ge)
    p_mag2 = _dot3(b2_f, b2_f) / (2.0 * _FOUR_PI)
    ne2 = Float64(charge2) > 0.0 ? Float64(charge2) * n2_f : 0.0
    p_pe2 = _hybrid_pe_from_ne(ne2, use_pe, te0, ne0, ge)
    p_ion2 = p_tot1 - p_mag2 - p_pe2
    p_ion2 >= 0.0 || throw(
        ArgumentError(
            "td_balanced_vth: State 2 magnetic + electron pressure ($(p_mag2 + p_pe2)) exceeds " *
                "State 1 total pressure ($p_tot1); cannot balance with positive ion temperature",
        ),
    )
    return sqrt(p_ion2 / (n2_f * m2_f))
end

"""
    LingXiaoPIC.rd_walen_velocity(u1, b1, b2, rho_m1; walen_sign=1.0) -> NTuple{3, Float64}

Compute the exact code-unit State 2 velocity `u2 = u1 + walen_sign * (b2 - b1) / sqrt(4π ρ_{m,1})`
satisfying the rotational-discontinuity Walén relation.
"""
function rd_walen_velocity(
        u1::NTuple{3, Real},
        b1::NTuple{3, Real},
        b2::NTuple{3, Real},
        rho_m1::Real;
        walen_sign::Real = 1.0,
    )::NTuple{3, Float64}
    rm = Float64(rho_m1)
    rm > 0.0 || throw(ArgumentError("rd_walen_velocity: rho_m1 must be > 0"))
    sgn = Float64(walen_sign) >= 0.0 ? 1.0 : -1.0
    fac = sgn / sqrt(_FOUR_PI * rm)
    return (
        Float64(u1[1]) + fac * (Float64(b2[1]) - Float64(b1[1])),
        Float64(u1[2]) + fac * (Float64(b2[2]) - Float64(b1[2])),
        Float64(u1[3]) + fac * (Float64(b2[3]) - Float64(b1[3])),
    )
end

"""
    LingXiaoPIC.discontinuity_convection_E_normal(d::DiscontinuityBC)

Evaluate the normal projections `(E1_dot_n, E2_dot_n)` of the upstream/downstream motional
electric fields `E_i = -u_bulk,i × B_i` onto `d.normal`, plus booleans `converging_side1`
(`E_1 ⋅ n̂ < 0`, pointing toward the plane from `s > 0`) and `converging_side2`
(`E_2 ⋅ n̂ > 0`, pointing toward the plane from `s < 0`) used in the Schwartz et al. (2000)
Hot Flow Anomaly (HFA) formation criterion.
"""
function discontinuity_convection_E_normal(d::DiscontinuityBC)
    e1 = _cross3(d.b1, d.u_bulk1)
    e2 = _cross3(d.b2, d.u_bulk2)
    e1n = _dot3(e1, d.normal)
    e2n = _dot3(e2, d.normal)
    return (
        E1_dot_n = e1n,
        E2_dot_n = e2n,
        converging_side1 = e1n < 0.0,
        converging_side2 = e2n > 0.0,
    )
end

# Isbits field-only view of DiscontinuityBC so GPU field-BC kernels evaluate B(x,t)
# and E(x,t) natively on device with zero host-device MultiFab staging.
struct _DiscFieldParams
    type::DiscontinuityType
    normal::NTuple{3, Float64}
    width::Float64
    t_start::Float64
    vn::Float64
    d_min::Float64
    b1::NTuple{3, Float64}
    b2::NTuple{3, Float64}
    u_bulk1::NTuple{3, Float64}
    u_bulk2::NTuple{3, Float64}
    bn::Float64
    e1::NTuple{3, Float64}
    e2::NTuple{3, Float64}
    bt1::Float64
    bt2::Float64
    theta1::Float64
    dtheta::Float64
    walen_sign::Float64
    inv_sqrt_4pi_rho1::Float64
    interior::Bool
end

@inline _disc_field_params(d::DiscontinuityBC)::_DiscFieldParams = _DiscFieldParams(
    d.type, d.normal, d.width, d.t_start, d.vn, d.d_min, d.b1, d.b2, d.u_bulk1, d.u_bulk2,
    d.bn, d.e1, d.e2, d.bt1, d.bt2, d.theta1, d.dtheta, d.walen_sign, d.inv_sqrt_4pi_rho1,
    d.interior,
)

@inline function _alpha_at_params(
        d::_DiscFieldParams, pos::NTuple{3, Float64}, t::Float64,
    )::Float64
    (!d.interior && t <= d.t_start) && return 0.0
    proj = _dot3(d.normal, pos)
    pad = (!d.interior && d.width > 0.0) ? (3.0 * d.width) : 0.0
    dt_active = t > d.t_start ? (t - d.t_start) : 0.0
    s = (proj - d.d_min) + pad - d.vn * dt_active
    if d.width <= 0.0
        return s < 0.0 ? 1.0 : 0.0
    end
    three_w = 3.0 * d.width
    s >= three_w && return 0.0
    s <= -three_w && return 1.0
    return clamp(0.5 * (1.0 - tanh(s / d.width) * _INV_TANH_3), 0.0, 1.0)
end

@inline function _eval_disc_B_params(
        d::_DiscFieldParams, pos::NTuple{3, Float64}, t::Float64,
    )::NTuple{3, Float64}
    a = _alpha_at_params(d, pos, t)
    a <= 0.0 && return d.b1
    a >= 1.0 && return d.b2
    if d.type == DISC_RD
        th = d.theta1 + a * d.dtheta
        bt = (1.0 - a) * d.bt1 + a * d.bt2
        s, c = sincos(th)
        return (
            d.bn * d.normal[1] + bt * (c * d.e1[1] + s * d.e2[1]),
            d.bn * d.normal[2] + bt * (c * d.e1[2] + s * d.e2[2]),
            d.bn * d.normal[3] + bt * (c * d.e1[3] + s * d.e2[3]),
        )
    else
        om = 1.0 - a
        return (
            om * d.b1[1] + a * d.b2[1],
            om * d.b1[2] + a * d.b2[2],
            om * d.b1[3] + a * d.b2[3],
        )
    end
end

@inline function _eval_disc_u_bulk_params(
        d::_DiscFieldParams, pos::NTuple{3, Float64}, t::Float64,
    )::NTuple{3, Float64}
    a = _alpha_at_params(d, pos, t)
    a <= 0.0 && return d.u_bulk1
    a >= 1.0 && return d.u_bulk2
    if d.type == DISC_RD
        b = _eval_disc_B_params(d, pos, t)
        fac = d.walen_sign * d.inv_sqrt_4pi_rho1
        dva1 = fac * (b[1] - d.b1[1])
        dva2 = fac * (b[2] - d.b1[2])
        dva3 = fac * (b[3] - d.b1[3])
        res1 = (d.u_bulk2[1] - d.u_bulk1[1]) - fac * (d.b2[1] - d.b1[1])
        res2 = (d.u_bulk2[2] - d.u_bulk1[2]) - fac * (d.b2[2] - d.b1[2])
        res3 = (d.u_bulk2[3] - d.u_bulk1[3]) - fac * (d.b2[3] - d.b1[3])
        return (
            d.u_bulk1[1] + dva1 + a * res1,
            d.u_bulk1[2] + dva2 + a * res2,
            d.u_bulk1[3] + dva3 + a * res3,
        )
    else
        om = 1.0 - a
        return (
            om * d.u_bulk1[1] + a * d.u_bulk2[1],
            om * d.u_bulk1[2] + a * d.u_bulk2[2],
            om * d.u_bulk1[3] + a * d.u_bulk2[3],
        )
    end
end

@inline function _eval_disc_E_params(
        d::_DiscFieldParams, pos::NTuple{3, Float64}, t::Float64,
    )::NTuple{3, Float64}
    a = _alpha_at_params(d, pos, t)
    b = if a <= 0.0
        d.b1
    elseif a >= 1.0
        d.b2
    elseif d.type == DISC_RD
        th = d.theta1 + a * d.dtheta
        bt = (1.0 - a) * d.bt1 + a * d.bt2
        s, c = sincos(th)
        (
            d.bn * d.normal[1] + bt * (c * d.e1[1] + s * d.e2[1]),
            d.bn * d.normal[2] + bt * (c * d.e1[2] + s * d.e2[2]),
            d.bn * d.normal[3] + bt * (c * d.e1[3] + s * d.e2[3]),
        )
    else
        om = 1.0 - a
        (
            om * d.b1[1] + a * d.b2[1],
            om * d.b1[2] + a * d.b2[2],
            om * d.b1[3] + a * d.b2[3],
        )
    end
    u = if a <= 0.0
        d.u_bulk1
    elseif a >= 1.0
        d.u_bulk2
    elseif d.type == DISC_RD
        fac = d.walen_sign * d.inv_sqrt_4pi_rho1
        dva1 = fac * (b[1] - d.b1[1])
        dva2 = fac * (b[2] - d.b1[2])
        dva3 = fac * (b[3] - d.b1[3])
        res1 = (d.u_bulk2[1] - d.u_bulk1[1]) - fac * (d.b2[1] - d.b1[1])
        res2 = (d.u_bulk2[2] - d.u_bulk1[2]) - fac * (d.b2[2] - d.b1[2])
        res3 = (d.u_bulk2[3] - d.u_bulk1[3]) - fac * (d.b2[3] - d.b1[3])
        (
            d.u_bulk1[1] + dva1 + a * res1,
            d.u_bulk1[2] + dva2 + a * res2,
            d.u_bulk1[3] + dva3 + a * res3,
        )
    else
        om = 1.0 - a
        (
            om * d.u_bulk1[1] + a * d.u_bulk2[1],
            om * d.u_bulk1[2] + a * d.u_bulk2[2],
            om * d.u_bulk1[3] + a * d.u_bulk2[3],
        )
    end
    return _cross3(b, u)
end

# Hook extended in physical_inputs.jl so simulation constructors accept either
# `DiscontinuityBC` or `Discontinuity` physical specs without forward-order issues.
_resolve_disc_bc(units, ::Nothing, grid, species_cfgs, solver_cfg, field_bc) = nothing
_resolve_disc_bc(units, d::DiscontinuityBC, grid, species_cfgs, solver_cfg, field_bc) = d
