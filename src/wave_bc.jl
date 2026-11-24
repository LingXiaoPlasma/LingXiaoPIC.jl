# Wave Boundary Conditions, Smooth Spatial Window & Broadband Alfvénic Turbulent Inflow
# Ports FLEKS WaveBC.h / WaveBC.cpp

@enum WaveProfileType begin
    WAVE_MONO
    WAVE_PACKET
    WAVE_SPECTRAL
    WAVE_CUSTOM
end

@enum WaveFieldType begin
    WAVE_FIELD_B
    WAVE_FIELD_E
    WAVE_FIELD_V
    WAVE_FIELD_N
end

"""
    WaveComponent(; kwargs...)

Single wave component injected at a boundary face (mirrors C++ `WaveComponent`).
Supports monochromatic (`WAVE_MONO`), Gaussian wave packet (`WAVE_PACKET`),
superposed spectral (`WAVE_SPECTRAL`), and user-callable (`WAVE_CUSTOM`) profiles,
with optional `cos²` ramp-in (`ramp_time`) and active window `[t_start, t_end]`.
"""
Base.@kwdef struct WaveComponent
    field::WaveFieldType = WAVE_FIELD_B
    species::Int = 0
    amplitude::Float64 = 0.0
    frequency::Float64 = 0.0
    wavelength::Float64 = 0.0
    phase::Float64 = 0.0
    dir::NTuple{3, Float64} = (1.0, 0.0, 0.0)
    pol::NTuple{3, Float64} = (0.0, 1.0, 0.0)
    t_start::Float64 = 0.0
    t_end::Float64 = -1.0
    ramp_time::Float64 = 0.0
    t_center::Float64 = 0.0
    t_width::Float64 = 1.0
    profile::WaveProfileType = WAVE_MONO
    comps::Vector{WaveComponent} = WaveComponent[]
    custom::Union{Nothing, Function} = nothing
end

@inline function _wave_k_vec(c::WaveComponent)::NTuple{3, Float64}
    c.wavelength <= 0.0 && return (0.0, 0.0, 0.0)
    dn = sqrt(c.dir[1]^2 + c.dir[2]^2 + c.dir[3]^2)
    dn <= 0.0 && return (0.0, 0.0, 0.0)
    kmag = 2.0 * π / c.wavelength
    inv_dn = kmag / dn
    return (c.dir[1] * inv_dn, c.dir[2] * inv_dn, c.dir[3] * inv_dn)
end

@inline function _wave_time_envelope(c::WaveComponent, t::Float64)::Float64
    t < c.t_start && return 0.0
    if c.t_end >= 0.0 && t > c.t_end
        return 0.0
    end
    if c.ramp_time > 0.0
        dt_r = t - c.t_start
        if dt_r < c.ramp_time
            s = sin(0.5 * π * dt_r / c.ramp_time)
            return s * s
        end
    end
    return 1.0
end

"""
    eval_wave_component(c::WaveComponent, pos::NTuple{3, Float64}, t::Float64) -> Float64

Evaluate scalar wave amplitude of component `c` at position `pos` and time `t`.
"""
function eval_wave_component(c::WaveComponent, pos::NTuple{3, Float64}, t::Float64)::Float64
    env = _wave_time_envelope(c, t)
    env == 0.0 && return 0.0

    if c.profile == WAVE_SPECTRAL
        val = 0.0
        for sub in c.comps
            val += eval_wave_component(sub, pos, t)
        end
        return env * val
    elseif c.profile == WAVE_CUSTOM
        c.custom === nothing && return 0.0
        return env * Float64(c.custom(pos, t))
    else
        kx, ky, kz = _wave_k_vec(c)
        ph = kx * pos[1] + ky * pos[2] + kz * pos[3] - c.frequency * t + c.phase
        base = c.amplitude * sin(ph)
        if c.profile == WAVE_PACKET
            tw = max(c.t_width, 1.0e-30)
            dt_c = (t - c.t_center) / tw
            base *= exp(-0.5 * dt_c * dt_c)
        end
        return env * base
    end
end

# ---------------------------------------------------------------------------
# C² Quintic Smoothstep Spatial Window (mirrors C++ WaveWindow)
# ---------------------------------------------------------------------------

"""
    WaveWindow(; active=true, direction=1, lo=0.0, hi=1.0, taper_lo=0.0, taper_hi=0.0)

Smooth spatial window equal to `1` inside `[lo, hi]` along axis `direction ∈ (1, 2, 3)`,
with independent `C²` quintic smoothstep tapers of width `taper_lo` and `taper_hi` at each end.
"""
Base.@kwdef struct WaveWindow
    active::Bool = true
    direction::Int = 1
    lo::Float64 = 0.0
    hi::Float64 = 1.0
    taper_lo::Float64 = 0.0
    taper_hi::Float64 = 0.0
end

@inline function _quintic_smoothstep(s::Float64)::Float64
    s <= 0.0 && return 0.0
    s >= 1.0 && return 1.0
    return s * s * s * (s * (6.0 * s - 15.0) + 10.0)
end

@inline function _quintic_smoothstep_deriv(s::Float64)::Float64
    (s <= 0.0 || s >= 1.0) && return 0.0
    return 30.0 * s * s * (s - 1.0) * (s - 1.0)
end

"""
    window_weight(win::WaveWindow, pos::NTuple{3, Float64}) -> Float64
"""
@inline function window_weight(win::WaveWindow, pos::NTuple{3, Float64})::Float64
    !win.active && return 1.0
    x = pos[win.direction]
    w_lo = win.taper_lo > 0.0 ? _quintic_smoothstep((x - (win.lo - win.taper_lo)) / win.taper_lo) : (x >= win.lo ? 1.0 : 0.0)
    w_hi = win.taper_hi > 0.0 ? _quintic_smoothstep(((win.hi + win.taper_hi) - x) / win.taper_hi) : (x <= win.hi ? 1.0 : 0.0)
    return w_lo * w_hi
end

"""
    window_weight_and_grad(win::WaveWindow, pos::NTuple{3, Float64}) -> (Float64, NTuple{3, Float64})
"""
@inline function window_weight_and_grad(win::WaveWindow, pos::NTuple{3, Float64})
    !win.active && return (1.0, (0.0, 0.0, 0.0))
    x = pos[win.direction]
    if win.taper_lo > 0.0
        s_lo = (x - (win.lo - win.taper_lo)) / win.taper_lo
        w_lo = _quintic_smoothstep(s_lo)
        dw_lo = _quintic_smoothstep_deriv(s_lo) / win.taper_lo
    else
        w_lo = x >= win.lo ? 1.0 : 0.0
        dw_lo = 0.0
    end
    if win.taper_hi > 0.0
        s_hi = ((win.hi + win.taper_hi) - x) / win.taper_hi
        w_hi = _quintic_smoothstep(s_hi)
        dw_hi = -_quintic_smoothstep_deriv(s_hi) / win.taper_hi
    else
        w_hi = x <= win.hi ? 1.0 : 0.0
        dw_hi = 0.0
    end
    w = w_lo * w_hi
    dw = dw_lo * w_hi + w_lo * dw_hi
    g = win.direction == 1 ? (dw, 0.0, 0.0) :
        win.direction == 2 ? (0.0, dw, 0.0) : (0.0, 0.0, dw)
    return (w, g)
end

# ---------------------------------------------------------------------------
# Broadband Alfvénic / Elsässer Turbulent Inflow (mirrors TurbulentInflowConfig)
# ---------------------------------------------------------------------------

"""
    TurbulentInflow(; n_mode=48, lambda_min=0.5, lambda_max=8.0, spectral_index=5/3,
                      dBrms_over_B0=0.3, seed=1, ramp_time=0.0, t_start=0.0,
                      sigma_c=1.0, polarization=:out_of_plane,
                      rho0=1.0, v0=(0,0,0), b0=(1,0,0), is_fake_2d=true)

Broadband divergence-free Alfvénic/Elsässer wave spectrum injected at inflow boundaries.
Precomputes Structure-of-Arrays mode vectors `(kx, ky, kz, Bx, By, Bz, Ax, Ay, Az, Vmx, Vmy, Vmz, omega, phase)`
satisfying `k_n ⋅ B_n == 0` identically for every mode.
"""
struct TurbulentInflow
    n_mode::Int
    spectral_index::Float64
    dBrms_over_B0::Float64
    ramp_time::Float64
    t_start::Float64
    sigma_c::Float64
    polarization::Symbol
    rho0::Float64
    v0::NTuple{3, Float64}
    b0::NTuple{3, Float64}
    kx::Vector{Float64}
    ky::Vector{Float64}
    kz::Vector{Float64}
    Bx::Vector{Float64}
    By::Vector{Float64}
    Bz::Vector{Float64}
    Ax::Vector{Float64}
    Ay::Vector{Float64}
    Az::Vector{Float64}
    Vmx::Vector{Float64}
    Vmy::Vector{Float64}
    Vmz::Vector{Float64}
    omega::Vector{Float64}
    phase::Vector{Float64}
    sign_prop::Vector{Float64}
end

function TurbulentInflow(;
        n_mode::Int = 48,
        lambda_min::Float64 = 0.5,
        lambda_max::Float64 = 8.0,
        spectral_index::Float64 = 5.0 / 3.0,
        dBrms_over_B0::Float64 = 0.3,
        seed::Int = 1,
        ramp_time::Float64 = 0.0,
        t_start::Float64 = 0.0,
        sigma_c::Float64 = 1.0,
        polarization::Symbol = :out_of_plane,
        rho0::Float64 = 1.0,
        v0::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        b0::NTuple{3, Float64} = (1.0, 0.0, 0.0),
        is_fake_2d::Bool = true
    )
    rng = MersenneTwister(seed)
    b0_mag = sqrt(b0[1]^2 + b0[2]^2 + b0[3]^2)
    b0_mag > 0.0 || throw(ArgumentError("TurbulentInflow requires nonzero b0"))
    inv_sqrt_4pi_rho = 1.0 / sqrt(max(4.0 * π * rho0, 1.0e-30))
    va0 = (b0[1] * inv_sqrt_4pi_rho, b0[2] * inv_sqrt_4pi_rho, b0[3] * inv_sqrt_4pi_rho)

    kmin = 2.0 * π / max(lambda_max, 1.0e-30)
    kmax = 2.0 * π / max(lambda_min, 1.0e-30)

    kx = Vector{Float64}(undef, n_mode)
    ky = Vector{Float64}(undef, n_mode)
    kz = Vector{Float64}(undef, n_mode)
    Bx = Vector{Float64}(undef, n_mode)
    By = Vector{Float64}(undef, n_mode)
    Bz = Vector{Float64}(undef, n_mode)
    Ax = Vector{Float64}(undef, n_mode)
    Ay = Vector{Float64}(undef, n_mode)
    Az = Vector{Float64}(undef, n_mode)
    Vmx = Vector{Float64}(undef, n_mode)
    Vmy = Vector{Float64}(undef, n_mode)
    Vmz = Vector{Float64}(undef, n_mode)
    omega = Vector{Float64}(undef, n_mode)
    phase = Vector{Float64}(undef, n_mode)
    sign_prop = Vector{Float64}(undef, n_mode)

    # Raw amplitudes with power-law spectrum E(k) ~ k^(-spectral_index)
    raw_amp = Vector{Float64}(undef, n_mode)
    sum_amp2 = 0.0
    p_plus = 0.5 * (1.0 + clamp(sigma_c, -1.0, 1.0))

    for m in 1:n_mode
        u = n_mode == 1 ? 0.5 : (m - 0.5) / n_mode
        kmag = kmin * (kmax / kmin)^u
        if is_fake_2d
            ang = 2.0 * π * rand(rng)
            kx[m] = kmag * cos(ang)
            ky[m] = kmag * sin(ang)
            kz[m] = 0.0
        else
            cth = 2.0 * rand(rng) - 1.0
            sth = sqrt(max(0.0, 1.0 - cth * cth))
            phi = 2.0 * π * rand(rng)
            kx[m] = kmag * sth * cos(phi)
            ky[m] = kmag * sth * sin(phi)
            kz[m] = kmag * cth
        end

        raw_amp[m] = kmag^(-0.5 * spectral_index)
        sum_amp2 += raw_amp[m]^2
        phase[m] = 2.0 * π * rand(rng)
        sign_prop[m] = rand(rng) < p_plus ? 1.0 : -1.0
    end

    # Normalize so that RMS(|dB|) = dBrms_over_B0 * |B0| (since <cos^2> = 1/2)
    target_rms = dBrms_over_B0 * b0_mag
    scale = sum_amp2 > 0.0 ? (target_rms * sqrt(2.0 / sum_amp2)) : 0.0

    for m in 1:n_mode
        amp = raw_amp[m] * scale
        kv = (kx[m], ky[m], kz[m])
        k2 = kv[1]^2 + kv[2]^2 + kv[3]^2

        # Choose unit polarization vector e_n strictly orthogonal to k_n
        if polarization == :out_of_plane && is_fake_2d
            e = (0.0, 0.0, 1.0)
        elseif polarization == :in_plane && is_fake_2d
            km = sqrt(k2)
            e = (-kv[2] / km, kv[1] / km, 0.0)
        else
            # Alfvénic polarization e ~ k × B0 (fallback to arbitrary orthogonal vector)
            cx = kv[2] * b0[3] - kv[3] * b0[2]
            cy = kv[3] * b0[1] - kv[1] * b0[3]
            cz = kv[1] * b0[2] - kv[2] * b0[1]
            cn = sqrt(cx * cx + cy * cy + cz * cz)
            if cn < 1.0e-12 * sqrt(k2) * b0_mag
                ref = abs(kv[1]) < 0.9 * sqrt(k2) ? (1.0, 0.0, 0.0) : (0.0, 1.0, 0.0)
                cx = kv[2] * ref[3] - kv[3] * ref[2]
                cy = kv[3] * ref[1] - kv[1] * ref[3]
                cz = kv[1] * ref[2] - kv[2] * ref[1]
                cn = sqrt(cx * cx + cy * cy + cz * cz)
            end
            e = (cx / cn, cy / cn, cz / cn)
        end

        Bx[m] = amp * e[1]
        By[m] = amp * e[2]
        Bz[m] = amp * e[3]

        # Vector potential A_n = (k_n × B_n) / |k_n|^2 so curl(A_n sin(phi)) = B_n cos(phi)
        Ax[m] = (kv[2] * Bz[m] - kv[3] * By[m]) / k2
        Ay[m] = (kv[3] * Bx[m] - kv[1] * Bz[m]) / k2
        Az[m] = (kv[1] * By[m] - kv[2] * Bx[m]) / k2

        # Alfvénic Walén velocity perturbation V_mhd,n = -s_n * B_n / sqrt(4π ρ0)
        s = sign_prop[m]
        Vmx[m] = -s * Bx[m] * inv_sqrt_4pi_rho
        Vmy[m] = -s * By[m] * inv_sqrt_4pi_rho
        Vmz[m] = -s * Bz[m] * inv_sqrt_4pi_rho

        # Doppler-shifted Alfvén dispersion ω_n = k_n ⋅ (v0 + s_n * v_A0)
        omega[m] = kv[1] * (v0[1] + s * va0[1]) +
            kv[2] * (v0[2] + s * va0[2]) +
            kv[3] * (v0[3] + s * va0[3])
    end

    return TurbulentInflow(
        n_mode, spectral_index, dBrms_over_B0, ramp_time, t_start, sigma_c,
        polarization, rho0, v0, b0,
        kx, ky, kz, Bx, By, Bz, Ax, Ay, Az, Vmx, Vmy, Vmz, omega, phase, sign_prop
    )
end

"""
    eval_turbulent_inflow(ti::TurbulentInflow, pos::NTuple{3, Float64}, t::Float64) -> (dB, dE, dV)

Evaluate divergence-free turbulent perturbations `(dB, dE, dV)` at `(pos, t)`.
"""
function eval_turbulent_inflow(ti::TurbulentInflow, pos::NTuple{3, Float64}, t::Float64)
    t < ti.t_start && return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    env = 1.0
    if ti.ramp_time > 0.0
        dt_r = t - ti.t_start
        if dt_r < ti.ramp_time
            s = sin(0.5 * π * dt_r / ti.ramp_time)
            env = s * s
        end
    end

    x, y, z = pos
    dbx = 0.0; dby = 0.0; dbz = 0.0
    dvx = 0.0; dvy = 0.0; dvz = 0.0
    @inbounds for m in 1:ti.n_mode
        c = cos(ti.kx[m] * x + ti.ky[m] * y + ti.kz[m] * z - ti.omega[m] * t + ti.phase[m])
        dbx += ti.Bx[m] * c
        dby += ti.By[m] * c
        dbz += ti.Bz[m] * c
        dvx += ti.Vmx[m] * c
        dvy += ti.Vmy[m] * c
        dvz += ti.Vmz[m] * c
    end
    dbx *= env; dby *= env; dbz *= env
    dvx *= env; dvy *= env; dvz *= env

    # Convective dE = -(v0 + dV) × (B0 + dB) + v0 × B0
    vx = ti.v0[1] + dvx; vy = ti.v0[2] + dvy; vz = ti.v0[3] + dvz
    bx = ti.b0[1] + dbx; by = ti.b0[2] + dby; bz = ti.b0[3] + dbz
    e0x = -(ti.v0[2] * ti.b0[3] - ti.v0[3] * ti.b0[2])
    e0y = -(ti.v0[3] * ti.b0[1] - ti.v0[1] * ti.b0[3])
    e0z = -(ti.v0[1] * ti.b0[2] - ti.v0[2] * ti.b0[1])
    dex = -(vy * bz - vz * by) - e0x
    dey = -(vz * bx - vx * bz) - e0y
    dez = -(vx * by - vy * bx) - e0z
    return ((dbx, dby, dbz), (dex, dey, dez), (dvx, dvy, dvz))
end

# ---------------------------------------------------------------------------
# WaveBoundaryManager
# ---------------------------------------------------------------------------

"""
    WaveBoundaryManager(; components=Dict(), window=nothing, turbulent_inflow=nothing)

Runtime manager for multi-component boundary wave emitters (`(dir, side) => Vector{WaveComponent}`,
where `dir ∈ 1:3` and `side ∈ (1, 2)` for `(lo, hi)`), optional `WaveWindow`, and optional
`TurbulentInflow`.
"""
Base.@kwdef struct WaveBoundaryManager
    components::Dict{Tuple{Int, Int}, Vector{WaveComponent}} = Dict{Tuple{Int, Int}, Vector{WaveComponent}}()
    window::Union{Nothing, WaveWindow} = nothing
    turbulent_inflow::Union{Nothing, TurbulentInflow} = nothing
end

function eval_wave_B(mgr::WaveBoundaryManager, dir::Int, side::Int, pos::NTuple{3, Float64}, t::Float64)::NTuple{3, Float64}
    w = mgr.window === nothing ? 1.0 : window_weight(mgr.window, pos)
    w == 0.0 && return (0.0, 0.0, 0.0)
    bx = 0.0; by = 0.0; bz = 0.0
    comps = get(mgr.components, (dir, side), nothing)
    if comps !== nothing
        for c in comps
            if c.field == WAVE_FIELD_B
                v = eval_wave_component(c, pos, t)
                bx += v * c.pol[1]
                by += v * c.pol[2]
                bz += v * c.pol[3]
            end
        end
    end
    if mgr.turbulent_inflow !== nothing
        dB, _, _ = eval_turbulent_inflow(mgr.turbulent_inflow, pos, t)
        bx += dB[1]; by += dB[2]; bz += dB[3]
    end
    return (w * bx, w * by, w * bz)
end

function eval_wave_E(mgr::WaveBoundaryManager, dir::Int, side::Int, pos::NTuple{3, Float64}, t::Float64)::NTuple{3, Float64}
    w = mgr.window === nothing ? 1.0 : window_weight(mgr.window, pos)
    w == 0.0 && return (0.0, 0.0, 0.0)
    ex = 0.0; ey = 0.0; ez = 0.0
    comps = get(mgr.components, (dir, side), nothing)
    if comps !== nothing
        for c in comps
            if c.field == WAVE_FIELD_E
                v = eval_wave_component(c, pos, t)
                ex += v * c.pol[1]
                ey += v * c.pol[2]
                ez += v * c.pol[3]
            end
        end
    end
    if mgr.turbulent_inflow !== nothing
        _, dE, _ = eval_turbulent_inflow(mgr.turbulent_inflow, pos, t)
        ex += dE[1]; ey += dE[2]; ez += dE[3]
    end
    return (w * ex, w * ey, w * ez)
end

function eval_wave_velocity_kick(mgr::WaveBoundaryManager, dir::Int, side::Int, species_idx::Int, pos::NTuple{3, Float64}, t::Float64)::NTuple{3, Float64}
    w = mgr.window === nothing ? 1.0 : window_weight(mgr.window, pos)
    w == 0.0 && return (0.0, 0.0, 0.0)
    vx = 0.0; vy = 0.0; vz = 0.0
    comps = get(mgr.components, (dir, side), nothing)
    if comps !== nothing
        for c in comps
            if c.field == WAVE_FIELD_V && (c.species <= 0 || c.species == species_idx)
                v = eval_wave_component(c, pos, t)
                vx += v * c.pol[1]
                vy += v * c.pol[2]
                vz += v * c.pol[3]
            end
        end
    end
    if mgr.turbulent_inflow !== nothing
        _, _, dV = eval_turbulent_inflow(mgr.turbulent_inflow, pos, t)
        vx += dV[1]; vy += dV[2]; vz += dV[3]
    end
    return (w * vx, w * vy, w * vz)
end
