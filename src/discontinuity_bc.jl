# Planar Solar-Wind Discontinuity Boundary Condition (TD / RD / General)
# Ports FLEKS DiscontinuityBC.h / DiscontinuityBC.cpp

@enum DiscontinuityType begin
    DISC_TD
    DISC_RD
    DISC_GENERAL
end

"""
    DiscontinuitySpeciesState(; density=1.0, u_bulk=(0,0,0), vth=0.01, mass=1.0, charge=1.0)

Per-species plasma state on one side of a planar discontinuity (code units).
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
                      d_min=0.0, b1=(0,0,1), b2=(0,0,-1), state1, state2, rd_rotation_sign=1, walen_sign=1.0)

Planar discontinuity (`DISC_TD`, `DISC_RD`, `DISC_GENERAL`) propagating across inflow boundaries.
- For `DISC_TD` (tangential discontinuity): normal speed `vn = u_bulk1 ⋅ n` (unless overridden),
  smooth `tanh` transition between State 1 and State 2.
- For `DISC_RD` (rotational discontinuity): tangential magnetic field rotates at constant `|B_t|`
  and constant `B_n`, with Walén velocity jump `u(α) = u_1 + walen_sign * (B(α) - B_1) / sqrt(4π ρ_1)`
  and propagation speed `vn = u_bulk1 ⋅ n + walen_sign * B_n / sqrt(4π ρ_1)`.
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
end

function _mass_weighted_bulk(states::Vector{DiscontinuitySpeciesState})
    rho_tot = 0.0
    mx = 0.0; my = 0.0; mz = 0.0
    for st in states
        rm = st.density * st.mass
        rho_tot += rm
        mx += rm * st.u_bulk[1]
        my += rm * st.u_bulk[2]
        mz += rm * st.u_bulk[3]
    end
    rho_tot <= 0.0 && return ((0.0, 0.0, 0.0), 0.0)
    return ((mx / rho_tot, my / rho_tot, mz / rho_tot), rho_tot)
end

function DiscontinuityBC(;
        type::DiscontinuityType = DISC_TD,
        normal::NTuple{3, Float64} = (1.0, 0.0, 0.0),
        width::Float64 = 0.0,
        t_start::Float64 = 0.0,
        vn_override::Float64 = -1.0,
        d_min::Float64 = 0.0,
        b1::NTuple{3, Float64} = (0.0, 0.0, 1.0),
        b2::NTuple{3, Float64} = (0.0, 0.0, -1.0),
        state1::Vector{DiscontinuitySpeciesState} = [DiscontinuitySpeciesState()],
        state2::Vector{DiscontinuitySpeciesState} = [DiscontinuitySpeciesState()],
        rd_rotation_sign::Int = 1,
        walen_sign::Float64 = 1.0
    )
    nmag = sqrt(normal[1]^2 + normal[2]^2 + normal[3]^2)
    nmag > 0.0 || throw(ArgumentError("DiscontinuityBC normal must be nonzero"))
    n = (normal[1] / nmag, normal[2] / nmag, normal[3] / nmag)

    u_bulk1, rho1 = _mass_weighted_bulk(state1)
    u_bulk2, _ = _mass_weighted_bulk(state2)
    inv_sqrt_4pi_rho1 = rho1 > 0.0 ? (1.0 / sqrt(4.0 * π * rho1)) : 0.0

    # Orthonormal basis (e1, e2) perpendicular to n
    bn = b1[1] * n[1] + b1[2] * n[2] + b1[3] * n[3]
    ref = abs(n[1]) < 0.9 ? (1.0, 0.0, 0.0) : (0.0, 1.0, 0.0)
    e1x = ref[1] - (ref[1] * n[1] + ref[2] * n[2] + ref[3] * n[3]) * n[1]
    e1y = ref[2] - (ref[1] * n[1] + ref[2] * n[2] + ref[3] * n[3]) * n[2]
    e1z = ref[3] - (ref[1] * n[1] + ref[2] * n[2] + ref[3] * n[3]) * n[3]
    e1m = sqrt(e1x^2 + e1y^2 + e1z^2)
    e1 = (e1x / e1m, e1y / e1m, e1z / e1m)
    e2 = (
        n[2] * e1[3] - n[3] * e1[2],
        n[3] * e1[1] - n[1] * e1[3],
        n[1] * e1[2] - n[2] * e1[1],
    )

    b1_e1 = b1[1] * e1[1] + b1[2] * e1[2] + b1[3] * e1[3]
    b1_e2 = b1[1] * e2[1] + b1[2] * e2[2] + b1[3] * e2[3]
    b2_e1 = b2[1] * e1[1] + b2[2] * e1[2] + b2[3] * e1[3]
    b2_e2 = b2[1] * e2[1] + b2[2] * e2[2] + b2[3] * e2[3]
    bt1 = sqrt(b1_e1^2 + b1_e2^2)
    bt2 = sqrt(b2_e1^2 + b2_e2^2)
    theta1 = atan(b1_e2, b1_e1)
    theta2 = atan(b2_e2, b2_e1)
    dtheta = theta2 - theta1
    while dtheta > π
        dtheta -= 2.0 * π
    end
    while dtheta <= -π
        dtheta += 2.0 * π
    end
    if rd_rotation_sign < 0 && dtheta != 0.0
        dtheta = dtheta > 0.0 ? (dtheta - 2.0 * π) : (dtheta + 2.0 * π)
    end

    un1 = u_bulk1[1] * n[1] + u_bulk1[2] * n[2] + u_bulk1[3] * n[3]
    vn = if vn_override > 0.0
        vn_override
    elseif type == DISC_RD
        un1 + walen_sign * bn * inv_sqrt_4pi_rho1
    else
        un1
    end

    return DiscontinuityBC(
        type, n, width, t_start, vn, d_min, b1, b2, u_bulk1, u_bulk2,
        state1, state2, bn, e1, e2, bt1, bt2, theta1, dtheta, walen_sign, inv_sqrt_4pi_rho1
    )
end

"""
    phase_distance(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64) -> Float64

Signed distance `s(x, t) = (n ⋅ x - d_min) - vn * (t - t_start)` ahead of the discontinuity plane.
`s > 0` is State 1 (upstream); `s < 0` is State 2 (behind the front).
"""
@inline function phase_distance(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64)::Float64
    proj = d.normal[1] * pos[1] + d.normal[2] * pos[2] + d.normal[3] * pos[3]
    return (proj - d.d_min) - d.vn * (t - d.t_start)
end

"""
    alpha_at(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64) -> Float64

Smooth transition weight `α ∈ [0, 1]` (`0` = State 1, `1` = State 2).
"""
@inline function alpha_at(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64)::Float64
    t < d.t_start && return 0.0
    s = phase_distance(d, pos, t)
    if d.width <= 0.0
        return s <= 0.0 ? 1.0 : 0.0
    end
    return 0.5 * (1.0 - tanh(s / d.width))
end

function eval_disc_B(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64)::NTuple{3, Float64}
    a = alpha_at(d, pos, t)
    if d.type == DISC_RD
        th = d.theta1 + a * d.dtheta
        bt = (1.0 - a) * d.bt1 + a * d.bt2
        c = cos(th); s = sin(th)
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

function eval_disc_u_bulk(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64)::NTuple{3, Float64}
    a = alpha_at(d, pos, t)
    if d.type == DISC_RD
        b = eval_disc_B(d, pos, t)
        fac = d.walen_sign * d.inv_sqrt_4pi_rho1
        return (
            d.u_bulk1[1] + fac * (b[1] - d.b1[1]),
            d.u_bulk1[2] + fac * (b[2] - d.b1[2]),
            d.u_bulk1[3] + fac * (b[3] - d.b1[3]),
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

function eval_disc_E(d::DiscontinuityBC, pos::NTuple{3, Float64}, t::Float64)::NTuple{3, Float64}
    u = eval_disc_u_bulk(d, pos, t)
    b = eval_disc_B(d, pos, t)
    return (
        -(u[2] * b[3] - u[3] * b[2]),
        -(u[3] * b[1] - u[1] * b[3]),
        -(u[1] * b[2] - u[2] * b[1]),
    )
end

function eval_disc_species(d::DiscontinuityBC, sp_idx::Int, pos::NTuple{3, Float64}, t::Float64)
    s1 = d.state1[sp_idx]
    s2 = d.state2[sp_idx]
    a = alpha_at(d, pos, t)
    om = 1.0 - a
    if d.type == DISC_RD
        b = eval_disc_B(d, pos, t)
        fac = d.walen_sign * d.inv_sqrt_4pi_rho1
        u = (
            s1.u_bulk[1] + fac * (b[1] - d.b1[1]),
            s1.u_bulk[2] + fac * (b[2] - d.b1[2]),
            s1.u_bulk[3] + fac * (b[3] - d.b1[3]),
        )
        return (s1.density, u, s1.vth)
    else
        n = om * s1.density + a * s2.density
        u = (
            om * s1.u_bulk[1] + a * s2.u_bulk[1],
            om * s1.u_bulk[2] + a * s2.u_bulk[2],
            om * s1.u_bulk[3] + a * s2.u_bulk[3],
        )
        vth = sqrt(max(0.0, om * s1.vth^2 + a * s2.vth^2))
        return (n, u, vth)
    end
end
