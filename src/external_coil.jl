# External Coil & Toroidal Magnetic Fields (Static & Time-Dependent Inductive E)
# Ports FLEKS ExternalCoilField.h / ExternalCoilField.cpp

@enum CoilWaveformType begin
    WAVEFORM_CONSTANT
    WAVEFORM_RAMP
    WAVEFORM_SINE
    WAVEFORM_PULSE
    WAVEFORM_CUSTOM
end

"""
    CoilWaveform(; type=WAVEFORM_CONSTANT, amplitude=1.0, t_start=0.0, t_ramp=1.0,
                   omega=0.0, phase=0.0, t_center=0.0, t_width=1.0, custom=nothing)

Time-dependent current waveform `f(t)` for a coil group.
[`eval_waveform`](@ref) returns `(scale_B, scale_E) = (f(t), -df/dt)` so that
`B_ext(x, t) = f(t) B_0(x)` and inductive `E_ext(x, t) = -f'(t) A_0(x)` satisfy
Faraday's law `∇ × E_ext = -∂B_ext/∂t` identically.
"""
Base.@kwdef struct CoilWaveform
    type::CoilWaveformType = WAVEFORM_CONSTANT
    amplitude::Float64 = 1.0
    t_start::Float64 = 0.0
    t_ramp::Float64 = 1.0
    omega::Float64 = 0.0
    phase::Float64 = 0.0
    t_center::Float64 = 0.0
    t_width::Float64 = 1.0
    custom::Union{Nothing, Function} = nothing
end

"""
    eval_waveform(wf::CoilWaveform, t::Float64) -> (scale_B::Float64, scale_E::Float64)
"""
function eval_waveform(wf::CoilWaveform, t::Float64)::Tuple{Float64, Float64}
    if wf.type == WAVEFORM_CONSTANT
        return (wf.amplitude, 0.0)
    elseif wf.type == WAVEFORM_RAMP
        if t <= wf.t_start
            return (0.0, 0.0)
        elseif wf.t_ramp <= 0.0 || t >= wf.t_start + wf.t_ramp
            return (wf.amplitude, 0.0)
        else
            s = (t - wf.t_start) / wf.t_ramp
            # Smooth cos² ramp: f(s) = A * sin²(π s / 2), f'(t) = A * (π / (2 t_ramp)) * sin(π s)
            val = wf.amplitude * sin(0.5 * π * s)^2
            dval = wf.amplitude * (0.5 * π / wf.t_ramp) * sin(π * s)
            return (val, -dval)
        end
    elseif wf.type == WAVEFORM_SINE
        if t < wf.t_start
            return (0.0, 0.0)
        end
        arg = wf.omega * (t - wf.t_start) + wf.phase
        return (wf.amplitude * sin(arg), -wf.amplitude * wf.omega * cos(arg))
    elseif wf.type == WAVEFORM_PULSE
        tw = max(wf.t_width, 1.0e-30)
        u = (t - wf.t_center) / tw
        g = wf.amplitude * exp(-0.5 * u * u)
        dg = -g * u / tw
        return (g, -dg)
    elseif wf.type == WAVEFORM_CUSTOM
        wf.custom === nothing && return (0.0, 0.0)
        fval, dfval = wf.custom(t)
        return (Float64(fval), -Float64(dfval))
    end
    return (wf.amplitude, 0.0)
end

# ---------------------------------------------------------------------------
# Complete Elliptic Integrals K(m) & E(m) via AGM (parameter m = k² ∈ [0, 1))
# ---------------------------------------------------------------------------

"""
    eval_elliptic_ke(m::Float64) -> (K::Float64, E::Float64)

Compute complete elliptic integrals of the first and second kind `K(m)` and `E(m)`
(`m = k² ∈ [0, 1)`) to machine precision via the arithmetic-geometric mean.
"""
@inline function eval_elliptic_ke(m::Float64)::Tuple{Float64, Float64}
    mc = clamp(m, 0.0, 1.0 - 1.0e-15)
    a = 1.0
    b = sqrt(1.0 - mc)
    s = mc
    pow2 = 1.0
    for _ in 1:16
        c = 0.5 * (a - b)
        a_next = 0.5 * (a + b)
        b = sqrt(a * b)
        a = a_next
        pow2 *= 2.0
        s += pow2 * c * c
        abs(c) <= 1.0e-15 * a && break
    end
    K = (0.5 * π) / a
    E = K * (1.0 - 0.5 * s)
    return (K, E)
end

# ---------------------------------------------------------------------------
# External Current Primitives
# ---------------------------------------------------------------------------

"""
    CoilLoop(; center=(0,0,0), axis=(0,0,1), radius=1.0, kI0=1.0, core_radius=0.0, group=1)

Circular current loop with Plummer axial softening `z_eff² = ζ² + core_radius²`,
preserving `∇ × A_0 = B_0` identically even when `core_radius > 0`.
`kI0` is `μ_0 N I / (4π)` in code units (`code_B * code_L`).
"""
struct CoilLoop
    center::NTuple{3, Float64}
    axis::NTuple{3, Float64}
    radius::Float64
    r2::Float64
    four_r::Float64
    core_eps2::Float64
    kI0::Float64
    group::Int
end

function CoilLoop(;
        center::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        axis::NTuple{3, Float64} = (0.0, 0.0, 1.0),
        radius::Float64 = 1.0,
        kI0::Float64 = 1.0,
        core_radius::Float64 = 0.0,
        group::Int = 1
    )
    an = sqrt(axis[1]^2 + axis[2]^2 + axis[3]^2)
    an > 0.0 || throw(ArgumentError("CoilLoop axis must be nonzero"))
    ax = (axis[1] / an, axis[2] / an, axis[3] / an)
    return CoilLoop(center, ax, radius, radius * radius, 4.0 * radius, core_radius * core_radius, kI0, group)
end

function eval_coil_loop_BE(
        c::CoilLoop, scale_B::Float64, scale_E::Float64,
        x::Float64, y::Float64, z::Float64
    )
    (scale_B == 0.0 && scale_E == 0.0) && return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    dx = x - c.center[1]
    dy = y - c.center[2]
    dz = z - c.center[3]
    zeta = dx * c.axis[1] + dy * c.axis[2] + dz * c.axis[3]
    rx = dx - zeta * c.axis[1]
    ry = dy - zeta * c.axis[2]
    rz = dz - zeta * c.axis[3]
    rho2 = rx * rx + ry * ry + rz * rz
    rho = sqrt(rho2)
    z_eff2 = zeta * zeta + c.core_eps2

    d_minus = c.radius - rho
    d_plus = c.radius + rho
    alpha2 = d_minus * d_minus + z_eff2
    beta2 = d_plus * d_plus + z_eff2
    beta = sqrt(beta2)
    m = min((c.four_r * rho) / max(beta2, 1.0e-30), 1.0 - 1.0e-15)
    K, E = eval_elliptic_ke(m)

    bx = 0.0; by = 0.0; bz = 0.0
    if scale_B != 0.0
        kB = c.kI0 * scale_B
        b_zeta = (2.0 * kB / beta) * (K + ((c.r2 - rho2 - z_eff2) / alpha2) * E)
        b_rho_over_rho = if m < 1.0e-3
            # Near-axis Taylor expansion avoiding 0/0 cancellation
            beta5 = beta2 * beta2 * beta
            (3.0 * π * kB * c.r2 * zeta) / max(beta5, 1.0e-30) * (1.0 + 0.625 * m)
        else
            (2.0 * kB * zeta / (rho2 * beta)) * (((c.r2 + rho2 + z_eff2) / alpha2) * E - K)
        end
        bx = b_zeta * c.axis[1] + b_rho_over_rho * rx
        by = b_zeta * c.axis[2] + b_rho_over_rho * ry
        bz = b_zeta * c.axis[3] + b_rho_over_rho * rz
    end

    ex = 0.0; ey = 0.0; ez = 0.0
    if scale_E != 0.0
        kE = c.kI0 * scale_E
        # Vector potential A_phi = (4 kI0 R / (beta * m)) * ((2 - m) K - 2 E) / 2
        # Using azimuthal vector e_phi × r_perp: a × r_perp = rho * e_phi
        a_over_rho = if m < 1.0e-3
            (π * kE * c.r2) / max(beta2 * beta, 1.0e-30) * (1.0 + 0.375 * m)
        else
            (2.0 * kE / (rho2 * beta)) * ((c.r2 + rho2 + z_eff2) * K - beta2 * E)
        end
        # phi_vec = axis × r_perp
        px = c.axis[2] * rz - c.axis[3] * ry
        py = c.axis[3] * rx - c.axis[1] * rz
        pz = c.axis[1] * ry - c.axis[2] * rx
        ex = a_over_rho * px
        ey = a_over_rho * py
        ez = a_over_rho * pz
    end

    return ((bx, by, bz), (ex, ey, ez))
end

"""
    WireSegment(; x1=(0,0,-1), x2=(0,0,1), kI0=1.0, core_radius=0.0, group=1)

Finite straight current-carrying wire segment from `x1` to `x2` with Plummer softening.
"""
struct WireSegment
    x1::NTuple{3, Float64}
    dir::NTuple{3, Float64}
    length::Float64
    core_eps2::Float64
    kI0::Float64
    group::Int
end

function WireSegment(;
        x1::NTuple{3, Float64} = (0.0, 0.0, -1.0),
        x2::NTuple{3, Float64} = (0.0, 0.0, 1.0),
        kI0::Float64 = 1.0,
        core_radius::Float64 = 0.0,
        group::Int = 1
    )
    dx = x2[1] - x1[1]; dy = x2[2] - x1[2]; dz = x2[3] - x1[3]
    L = sqrt(dx * dx + dy * dy + dz * dz)
    L > 0.0 || throw(ArgumentError("WireSegment length must be > 0"))
    return WireSegment(x1, (dx / L, dy / L, dz / L), L, core_radius * core_radius, kI0, group)
end

function eval_wire_segment_BE(
        w::WireSegment, scale_B::Float64, scale_E::Float64,
        x::Float64, y::Float64, z::Float64
    )
    (scale_B == 0.0 && scale_E == 0.0) && return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    rx = x - w.x1[1]; ry = y - w.x1[2]; rz = z - w.x1[3]
    s = rx * w.dir[1] + ry * w.dir[2] + rz * w.dir[3]
    px = rx - s * w.dir[1]; py = ry - s * w.dir[2]; pz = rz - s * w.dir[3]
    rho2_eff = px * px + py * py + pz * pz + w.core_eps2

    s1 = -s
    s2 = w.length - s
    r1 = sqrt(rho2_eff + s1 * s1)
    r2 = sqrt(rho2_eff + s2 * s2)

    bx = 0.0; by = 0.0; bz = 0.0
    if scale_B != 0.0
        fac = (w.kI0 * scale_B / max(rho2_eff, 1.0e-30)) * (s2 / r2 - s1 / r1)
        # dir × p
        bx = fac * (w.dir[2] * pz - w.dir[3] * py)
        by = fac * (w.dir[3] * px - w.dir[1] * pz)
        bz = fac * (w.dir[1] * py - w.dir[2] * px)
    end

    ex = 0.0; ey = 0.0; ez = 0.0
    if scale_E != 0.0
        # A = kI0 * ln((s2 + r2) / (s1 + r1)) * dir (numerically stable form)
        num = s2 >= 0.0 ? (s2 + r2) : (rho2_eff / max(r2 - s2, 1.0e-30))
        den = s1 >= 0.0 ? (s1 + r1) : (rho2_eff / max(r1 - s1, 1.0e-30))
        a_mag = w.kI0 * scale_E * log(max(num / max(den, 1.0e-30), 1.0e-30))
        ex = a_mag * w.dir[1]
        ey = a_mag * w.dir[2]
        ez = a_mag * w.dir[3]
    end
    return ((bx, by, bz), (ex, ey, ez))
end

"""
    Filament2D(; x0=0.0, y0=0.0, kI0=1.0, core_radius=0.0, r_ref=1.0, group=1)

Infinite out-of-plane (`z`-directed) line current at `(x0, y0)` with Plummer softening.
"""
struct Filament2D
    x0::Float64
    y0::Float64
    core_eps2::Float64
    inv_r_ref2::Float64
    kI0::Float64
    group::Int
end

Filament2D(; x0::Float64 = 0.0, y0::Float64 = 0.0, kI0::Float64 = 1.0, core_radius::Float64 = 0.0, r_ref::Float64 = 1.0, group::Int = 1) =
    Filament2D(x0, y0, core_radius * core_radius, 1.0 / max(r_ref * r_ref, 1.0e-30), kI0, group)

@inline function eval_filament2d_BE(
        f::Filament2D, scale_B::Float64, scale_E::Float64,
        x::Float64, y::Float64, z::Float64
    )
    dx = x - f.x0
    dy = y - f.y0
    r2_eff = dx * dx + dy * dy + f.core_eps2
    B = if scale_B != 0.0
        fac = 2.0 * f.kI0 * scale_B / max(r2_eff, 1.0e-30)
        (-fac * dy, fac * dx, 0.0)
    else
        (0.0, 0.0, 0.0)
    end
    E = if scale_E != 0.0
        az = -f.kI0 * scale_E * log(max(r2_eff * f.inv_r_ref2, 1.0e-30))
        (0.0, 0.0, az)
    else
        (0.0, 0.0, 0.0)
    end
    return (B, E)
end

"""
    ToroidalField(; center=(0,0,0), axis=(0,0,1), k_tor0=1.0, core_radius=0.0, r_ref=1.0, group=1)

Axisymmetric toroidal magnetic field `B_φ = k_tor0 * ρ / (ρ² + core_radius²)` around `axis`
passing through `center` (`k_tor0 = B_ref * R_ref`).
"""
struct ToroidalField
    center::NTuple{3, Float64}
    axis::NTuple{3, Float64}
    core_eps2::Float64
    inv_r_ref2::Float64
    k_tor0::Float64
    group::Int
end

function ToroidalField(;
        center::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        axis::NTuple{3, Float64} = (0.0, 0.0, 1.0),
        k_tor0::Float64 = 1.0,
        core_radius::Float64 = 0.0,
        r_ref::Float64 = 1.0,
        group::Int = 1
    )
    an = sqrt(axis[1]^2 + axis[2]^2 + axis[3]^2)
    an > 0.0 || throw(ArgumentError("ToroidalField axis must be nonzero"))
    ax = (axis[1] / an, axis[2] / an, axis[3] / an)
    return ToroidalField(center, ax, core_radius * core_radius, 1.0 / max(r_ref * r_ref, 1.0e-30), k_tor0, group)
end

@inline function eval_toroidal_BE(
        tf::ToroidalField, scale_B::Float64, scale_E::Float64,
        x::Float64, y::Float64, z::Float64
    )
    dx = x - tf.center[1]; dy = y - tf.center[2]; dz = z - tf.center[3]
    zeta = dx * tf.axis[1] + dy * tf.axis[2] + dz * tf.axis[3]
    rx = dx - zeta * tf.axis[1]; ry = dy - zeta * tf.axis[2]; rz = dz - zeta * tf.axis[3]
    r2_eff = rx * rx + ry * ry + rz * rz + tf.core_eps2
    B = if scale_B != 0.0
        fac = tf.k_tor0 * scale_B / max(r2_eff, 1.0e-30)
        (
            fac * (tf.axis[2] * rz - tf.axis[3] * ry),
            fac * (tf.axis[3] * rx - tf.axis[1] * rz),
            fac * (tf.axis[1] * ry - tf.axis[2] * rx),
        )
    else
        (0.0, 0.0, 0.0)
    end
    E = if scale_E != 0.0
        # A = -(1/2) * k_tor0 * ln(r2_eff / r_ref^2) * axis => curl(A) = B_tor identically
        a_ax = -0.5 * tf.k_tor0 * scale_E * log(max(r2_eff * tf.inv_r_ref2, 1.0e-30))
        (a_ax * tf.axis[1], a_ax * tf.axis[2], a_ax * tf.axis[3])
    else
        (0.0, 0.0, 0.0)
    end
    return (B, E)
end

# ---------------------------------------------------------------------------
# ExternalCoilField Container & MultiFab Population
# ---------------------------------------------------------------------------

"""
    ExternalCoilField(; loops=CoilLoop[], segments=WireSegment[], filaments=Filament2D[],
                        toroidals=ToroidalField[], waveforms=[CoilWaveform()])

Composite external magnetic + inductive electric field generated by current loops,
wire segments, 2D filaments, and toroidal windings, each assigned to a waveform group.
"""
Base.@kwdef struct ExternalCoilField
    loops::Vector{CoilLoop} = CoilLoop[]
    segments::Vector{WireSegment} = WireSegment[]
    filaments::Vector{Filament2D} = Filament2D[]
    toroidals::Vector{ToroidalField} = ToroidalField[]
    waveforms::Vector{CoilWaveform} = [CoilWaveform()]
end

@inline function _group_scales(field::ExternalCoilField, group::Int, t::Float64)
    if 1 <= group <= length(field.waveforms)
        return eval_waveform(field.waveforms[group], t)
    end
    return (1.0, 0.0)
end

"""
    eval_coil_BE(field::ExternalCoilField, x, y, z, t=0.0) -> (B::NTuple{3, Float64}, E::NTuple{3, Float64})

Evaluate total external `(B_ext, E_ext)` at `(x, y, z, t)`.
"""
function eval_coil_BE(field::ExternalCoilField, x::Float64, y::Float64, z::Float64, t::Float64 = 0.0)
    bx = 0.0; by = 0.0; bz = 0.0
    ex = 0.0; ey = 0.0; ez = 0.0

    for c in field.loops
        sb, se = _group_scales(field, c.group, t)
        b, e = eval_coil_loop_BE(c, sb, se, x, y, z)
        bx += b[1]; by += b[2]; bz += b[3]
        ex += e[1]; ey += e[2]; ez += e[3]
    end
    for w in field.segments
        sb, se = _group_scales(field, w.group, t)
        b, e = eval_wire_segment_BE(w, sb, se, x, y, z)
        bx += b[1]; by += b[2]; bz += b[3]
        ex += e[1]; ey += e[2]; ez += e[3]
    end
    for f in field.filaments
        sb, se = _group_scales(field, f.group, t)
        b, e = eval_filament2d_BE(f, sb, se, x, y, z)
        bx += b[1]; by += b[2]; bz += b[3]
        ex += e[1]; ey += e[2]; ez += e[3]
    end
    for tf in field.toroidals
        sb, se = _group_scales(field, tf.group, t)
        b, e = eval_toroidal_BE(tf, sb, se, x, y, z)
        bx += b[1]; by += b[2]; bz += b[3]
        ex += e[1]; ey += e[2]; ez += e[3]
    end
    return ((bx, by, bz), (ex, ey, ez))
end

function eval_coil_BE(
        field::ExternalCoilField, scales::AbstractVector{Tuple{Float64, Float64}},
        x::Float64, y::Float64, z::Float64
    )
    bx = 0.0; by = 0.0; bz = 0.0
    ex = 0.0; ey = 0.0; ez = 0.0
    nwf = length(scales)

    for c in field.loops
        sb, se = 1 <= c.group <= nwf ? scales[c.group] : (1.0, 0.0)
        b, e = eval_coil_loop_BE(c, sb, se, x, y, z)
        bx += b[1]; by += b[2]; bz += b[3]
        ex += e[1]; ey += e[2]; ez += e[3]
    end
    for w in field.segments
        sb, se = 1 <= w.group <= nwf ? scales[w.group] : (1.0, 0.0)
        b, e = eval_wire_segment_BE(w, sb, se, x, y, z)
        bx += b[1]; by += b[2]; bz += b[3]
        ex += e[1]; ey += e[2]; ez += e[3]
    end
    for f in field.filaments
        sb, se = 1 <= f.group <= nwf ? scales[f.group] : (1.0, 0.0)
        b, e = eval_filament2d_BE(f, sb, se, x, y, z)
        bx += b[1]; by += b[2]; bz += b[3]
        ex += e[1]; ey += e[2]; ez += e[3]
    end
    for tf in field.toroidals
        sb, se = 1 <= tf.group <= nwf ? scales[tf.group] : (1.0, 0.0)
        b, e = eval_toroidal_BE(tf, sb, se, x, y, z)
        bx += b[1]; by += b[2]; bz += b[3]
        ex += e[1]; ey += e[2]; ez += e[3]
    end
    return ((bx, by, bz), (ex, ey, ez))
end

@inline eval_coil_B(field::ExternalCoilField, x::Float64, y::Float64, z::Float64, t::Float64 = 0.0) =
    first(eval_coil_BE(field, x, y, z, t))

"""
    populate_coil_fields!(grid::PICGrid, field::ExternalCoilField,
                          center_B_ext, node_B_ext, node_E_ext, t::Float64=0.0)

Populate cell-centered `center_B_ext` and node-centered `node_B_ext`, `node_E_ext`
`MultiFab` vectors across all AMR levels at time `t`.
"""
function populate_coil_fields!(
        grid::PICGrid, field::ExternalCoilField,
        center_B_ext::AbstractVector{<:AMReX.JlMultiFab},
        node_B_ext::AbstractVector{<:AMReX.JlMultiFab},
        node_E_ext::AbstractVector{<:AMReX.JlMultiFab},
        t::Float64 = 0.0
    )
    grid.is_gpu && return _gpu_populate_coil_fields!(grid, field, center_B_ext, node_B_ext, node_E_ext, t)
    is_fake_2d = grid.is_fake_2d
    scales = Tuple{Float64, Float64}[eval_waveform(wf, t) for wf in field.waveforms]
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        AMReX.each_fab(center_B_ext[lev + 1]) do mfi, vbx, arr
            frx, fry, frz = axes(arr)[1:3]
            @inbounds for k in frz, j in fry, i in frx
                xc = plo[1] + (i + 0.5) * dx[1]
                yc = plo[2] + (j + 0.5) * dx[2]
                zc = is_fake_2d ? 0.0 : (plo[3] + (k + 0.5) * dx[3])
                b, _ = eval_coil_BE(field, scales, xc, yc, zc)
                arr[i, j, k, 1] = b[1]
                arr[i, j, k, 2] = b[2]
                arr[i, j, k, 3] = b[3]
            end
        end
        AMReX.each_fab(node_B_ext[lev + 1]) do mfi, vbx, arr_b
            arr_e = AMReX.array4(node_E_ext[lev + 1], mfi)
            frx, fry, frz = axes(arr_b)[1:3]
            @inbounds for k in frz, j in fry, i in frx
                xn = plo[1] + i * dx[1]
                yn = plo[2] + j * dx[2]
                zn = is_fake_2d ? 0.0 : (plo[3] + k * dx[3])
                b, e = eval_coil_BE(field, scales, xn, yn, zn)
                arr_b[i, j, k, 1] = b[1]
                arr_b[i, j, k, 2] = b[2]
                arr_b[i, j, k, 3] = b[3]
                arr_e[i, j, k, 1] = e[1]
                arr_e[i, j, k, 2] = e[2]
                arr_e[i, j, k, 3] = e[3]
            end
        end
    end
    return nothing
end
