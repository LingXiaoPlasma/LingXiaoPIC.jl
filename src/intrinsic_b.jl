# Static intrinsic magnetic field B0 (port of C++ FLEKS IntrinsicBField.h/.cpp)
#
# B_tot = B1 + B0, where B0 is curl-free and static: it never enters Faraday's law,
# the current J = curl(B1)/4π, or div(B) cleaning. It is added wherever the total
# field is needed (Lorentz force, Ohm's law cross products, mass matrix rotation,
# conducting-body projection).

"""
    DipoleB0(center, moment)

Analytic dipole in code units: ``\\mathbf B = [3(\\mathbf m\\cdot\\hat{\\mathbf r})\\hat{\\mathbf r} - \\mathbf m]/r^3``,
with `r` measured from `center`.
"""
struct DipoleB0 <: AbstractMagneticField
    center::SVector{3, Float64}
    moment::SVector{3, Float64}
end

"""
    LineDipoleB0(center, moment; r_min = 0.0)

Analytic 2D line dipole in the ``x``-``y`` plane in code units:
``\\mathbf B = [2(\\mathbf m_{2D}\\cdot\\hat{\\mathbf r})\\hat{\\mathbf r} - \\mathbf m_{2D}]/r^2``
(derived from ``A_z = (m_x r_y - m_y r_x)/r^2``), with ``B_z = 0`` and ``r`` measured in
``(x, y)`` from `center` and clamped below by `r_min`.
"""
struct LineDipoleB0 <: AbstractMagneticField
    center::SVector{2, Float64}
    moment::SVector{2, Float64}
    r_min::Float64
end
LineDipoleB0(center, moment; r_min::Real = 0.0) = LineDipoleB0(
    SVector{2, Float64}(Float64(center[1]), Float64(center[2])),
    SVector{2, Float64}(Float64(moment[1]), Float64(moment[2])),
    Float64(r_min),
)

"""
    CrustalB0

Crustal spherical-harmonic field (Schmidt semi-normalized, BATSRUS `ModUserMars`
convention) in code units. The planetary radius powers and the field-unit conversion are
folded into `coefC`/`coefD`, exactly like C++ `IntrinsicBField::rescale_coefficients`.
Evaluation uses internal scratch arrays, so a single instance is not thread-safe (it is
only evaluated once, when B0 is populated).
"""
struct CrustalB0 <: AbstractMagneticField
    center::SVector{3, Float64}
    r_planet::Float64
    nmax::Int
    coefC::Matrix{Float64}   # [n+1, m+1]
    coefD::Matrix{Float64}
    rnm::Matrix{Float64}     # scratch (nmax+1) x (nmax+1)
    aorn::Vector{Float64}
    xpcos::Vector{Float64}
    xpsin::Vector{Float64}
end

function CrustalB0(center, r_planet::Float64, C::AbstractMatrix, D::AbstractMatrix, unit_factor::Float64)
    n = size(C, 1)
    size(C) == (n, n) == size(D) || throw(ArgumentError("crustal coefficient matrices must be n_max × n_max"))
    r_planet > 0 || throw(ArgumentError("crustal field needs a positive planet radius"))
    Cs = Matrix{Float64}(C)
    Ds = Matrix{Float64}(D)
    power = r_planet^2
    for ideg in 0:(n - 1)
        s = power * unit_factor
        @views Cs[ideg + 1, :] .*= s
        @views Ds[ideg + 1, :] .*= s
        power *= r_planet
    end
    return CrustalB0(
        SVector{3, Float64}(center), r_planet, n, Cs, Ds,
        zeros(n + 1, n + 1), zeros(n + 2), zeros(n), zeros(n)
    )
end

"""
    IntrinsicBField(; dipole=nothing, crustal=nothing, extra=nothing)

Static intrinsic field: sum of an optional [`DipoleB0`](@ref) or [`LineDipoleB0`](@ref),
an optional [`CrustalB0`](@ref), and an optional extra `MagnetostaticsCore.AbstractMagneticField`.
Parametrized on the component types so every combination is type-stable.
"""
struct IntrinsicBField{
        D <: Union{Nothing, DipoleB0, LineDipoleB0},
        C <: Union{Nothing, CrustalB0},
        E <: Union{Nothing, AbstractMagneticField},
    } <: AbstractMagneticField
    dipole::D
    crustal::C
    extra::E
end
IntrinsicBField(dipole, crustal) = IntrinsicBField(dipole, crustal, nothing)
IntrinsicBField(; dipole = nothing, crustal = nothing, extra = nothing) =
    IntrinsicBField(dipole, crustal, extra)

"""
    eval_dipole_b(d::DipoleB0, x, y, z) -> SVector{3, Float64}

Allocation-free analytic dipole evaluation (returns zero at the center).
"""
@inline function eval_dipole_b(d::DipoleB0, x::Float64, y::Float64, z::Float64)
    rx = x - d.center[1]
    ry = y - d.center[2]
    rz = z - d.center[3]
    r2 = rx * rx + ry * ry + rz * rz
    r2 <= 0.0 && return zero(SVector{3, Float64})
    r = sqrt(r2)
    inv_r = 1.0 / r
    rh = SVector(rx * inv_r, ry * inv_r, rz * inv_r)
    m = d.moment
    mdotr = m[1] * rh[1] + m[2] * rh[2] + m[3] * rh[3]
    return (3.0 * mdotr * rh - m) * (inv_r * inv_r * inv_r)
end

"""
    eval_line_dipole_b(d::LineDipoleB0, x, y, z = 0.0) -> SVector{3, Float64}

Allocation-free 2D line-dipole evaluation in the ``x``-``y`` plane (returns zero at `center`
when `r_min <= 0`).
"""
@inline function eval_line_dipole_b(d::LineDipoleB0, x::Float64, y::Float64, z::Float64 = 0.0)
    rx = x - d.center[1]
    ry = y - d.center[2]
    r2 = rx * rx + ry * ry
    rmin2 = d.r_min * d.r_min
    r2_eff = max(r2, rmin2)
    r2_eff <= 0.0 && return zero(SVector{3, Float64})
    inv_r2 = 1.0 / r2_eff
    mdotr = d.moment[1] * rx + d.moment[2] * ry
    factor = 2.0 * mdotr * inv_r2
    return SVector(
        (factor * rx - d.moment[1]) * inv_r2,
        (factor * ry - d.moment[2]) * inv_r2,
        0.0,
    )
end
@inline eval_line_dipole_b(d::LineDipoleB0, x::Real, y::Real, z::Real = 0.0) =
    eval_line_dipole_b(d, Float64(x), Float64(y), Float64(z))

@inline _eval_dipole_component(d::DipoleB0, x::Float64, y::Float64, z::Float64) =
    eval_dipole_b(d, x, y, z)
@inline _eval_dipole_component(d::LineDipoleB0, x::Float64, y::Float64, z::Float64) =
    eval_line_dipole_b(d, x, y, z)

"""
    eval_crustal_b(c::CrustalB0, x, y, z) -> SVector{3, Float64}

Schmidt semi-normalized spherical-harmonic crustal field (direct port of C++
`IntrinsicBField::eval_crustal`). The amplitude uses ``r_\\text{eff}=\\max(r, R_p)``
while the direction uses the true position. Allocation-free (uses internal scratch).
"""
function eval_crustal_b(c::CrustalB0, x::Float64, y::Float64, z::Float64)
    n = c.nmax
    NN = n - 1
    NN < 0 && return zero(SVector{3, Float64})
    xc = x - c.center[1]
    yc = y - c.center[2]
    zc = z - c.center[3]
    r = sqrt(xc * xc + yc * yc + zc * zc)
    r <= 0.0 && return zero(SVector{3, Float64})
    reff = max(r, c.r_planet)
    ct = zc / r
    st = sqrt(max(0.0, 1.0 - ct * ct))
    phi = atan(yc, xc)
    sinmin = 1.0e-6

    xpcos = c.xpcos
    xpsin = c.xpsin
    aorn = c.aorn
    R = c.rnm
    @inbounds begin
        for im in 0:NN
            xpcos[im + 1] = cos(im * phi)
            xpsin[im + 1] = sin(im * phi)
        end
        invr = 1.0 / reff
        aorn[1] = 1.0
        for k in 1:(NN + 2)
            aorn[k + 1] = invr * aorn[k]
        end
        fill!(R, 0.0)
        # R[i+1, j+1] == RN(i, j); stride NN+2 == n+1
        R[1, 1] = 1.0
        if NN + 1 >= 1
            R[2, 1] = ct
        end
        for nn in 1:NN
            if nn == 1
                R[nn + 1, nn + 1] = st * R[nn, nn]
            else
                R[nn + 1, nn + 1] = sqrt((nn - 0.5) / nn) * st * R[nn, nn]
            end
            if nn + 1 <= NN + 1
                R[nn + 2, nn + 1] = ct * sqrt(2.0 * nn + 1.0) * R[nn + 1, nn + 1]
            end
        end
        for m in 0:NN, l in (m + 2):NN
            R[l + 1, m + 1] = (
                ct * (2.0 * l - 1.0) * R[l, m + 1] -
                    R[l - 1, m + 1] * sqrt((l + m - 1.0) * (l - m - 1.0))
            ) /
                sqrt(1.0 * l * l - 1.0 * m * m)
        end

        br = 0.0
        bth = 0.0
        bph = 0.0
        for m in 0:NN, nn in m:NN
            rnm = R[nn + 1, m + 1]
            rnm1 = m + 1 <= NN + 1 ? R[nn + 1, m + 2] : 0.0
            dR = if m == 0
                -sqrt((nn + 1.0) * nn / 2.0) * rnm1
            elseif st <= sinmin
                -sqrt((nn + m + 1.0) * (nn - m)) * rnm1
            else
                m * ct * rnm / st - sqrt((nn + m + 1.0) * (nn - m)) * rnm1
            end
            cc = c.coefC[nn + 1, m + 1]
            dd = c.coefD[nn + 1, m + 1]
            cd = cc * xpcos[m + 1] + dd * xpsin[m + 1]
            a = aorn[nn + 3]
            br += (nn + 1) * a * rnm * cd
            bth -= a * dR * cd
            if st > sinmin
                bph -= a * rnm * m / st * (-cc * xpsin[m + 1] + dd * xpcos[m + 1])
            end
        end
        cp = n >= 2 ? xpcos[2] : cos(phi)
        sp = n >= 2 ? xpsin[2] : sin(phi)
        return SVector(
            br * (st * cp) + bth * (ct * cp) - bph * sp,
            br * (st * sp) + bth * (ct * sp) + bph * cp,
            br * ct - bth * st
        )
    end
end

"""
    eval_b0(field::AbstractMagneticField, x, y, z) -> SVector{3, Float64}

Total intrinsic field at a point (code units).
"""
@inline function eval_b0(f::IntrinsicBField, x::Float64, y::Float64, z::Float64)
    b = zero(SVector{3, Float64})
    f.dipole !== nothing && (b += _eval_dipole_component(f.dipole, x, y, z))
    f.crustal !== nothing && (b += eval_crustal_b(f.crustal, x, y, z))
    f.extra !== nothing && (b += SVector{3, Float64}(f.extra(x, y, z)))
    return b
end
@inline eval_b0(f::AbstractMagneticField, x::Float64, y::Float64, z::Float64) =
    SVector{3, Float64}(f(x, y, z))

@inline (f::DipoleB0)(x::Real, y::Real, z::Real) =
    eval_dipole_b(f, Float64(x), Float64(y), Float64(z))
@inline (f::LineDipoleB0)(x::Real, y::Real, z::Real) =
    eval_line_dipole_b(f, Float64(x), Float64(y), Float64(z))
@inline (f::CrustalB0)(x::Real, y::Real, z::Real) =
    eval_crustal_b(f, Float64(x), Float64(y), Float64(z))
@inline (f::IntrinsicBField)(x::Real, y::Real, z::Real) =
    eval_b0(f, Float64(x), Float64(y), Float64(z))

_b0_center_z(::AbstractMagneticField) = 0.0
_b0_center_z(f::IntrinsicBField) =
    f.dipole isa DipoleB0 ? f.dipole.center[3] : (f.crustal !== nothing ? f.crustal.center[3] : 0.0)

# read_crustal_coefficients is imported from LingXiaoIO

# ---------------------------------------------------------------------------
# User-facing physical specs
# ---------------------------------------------------------------------------

"""
    DipoleField(; B_eq, r_ref, theta_deg=0, phi_deg=0, center=(0,0,0))

Physical dipole spec: equatorial surface field strength `B_eq` at reference radius
`r_ref`, axis tilt (`theta_deg`, `phi_deg`) with the C++ FLEKS axis convention
``\\hat{\\mathbf m} = (-\\sin\\theta\\cos\\phi, -\\sin\\theta\\sin\\phi, \\cos\\theta)``.
Alternatively give the code-unit `moment` directly (NormalizedUnits only).
"""
Base.@kwdef struct DipoleField{B, R, C, M}
    B_eq::B = nothing
    r_ref::R = nothing
    theta_deg::Float64 = 0.0
    phi_deg::Float64 = 0.0
    center::C = (0.0, 0.0, 0.0)
    moment::M = nothing
end

"""
    dipole_axis(theta_deg, phi_deg) -> SVector{3, Float64}

Unit dipole axis with the C++ FLEKS convention
``(-\\sin\\theta\\cos\\phi, -\\sin\\theta\\sin\\phi, \\cos\\theta)`` (angles in degrees).
"""
function dipole_axis(theta_deg::Real, phi_deg::Real)
    th = deg2rad(theta_deg)
    ph = deg2rad(phi_deg)
    return SVector(-sin(th) * cos(ph), -sin(th) * sin(ph), cos(th))
end

function to_config(us::AbstractUnitSystem, d::DipoleField)::DipoleB0
    c = SVector{3, Float64}(to_code(us, :length, _vec3(d.center)))
    if d.moment !== nothing
        us isa NormalizedUnits || throw(ArgumentError("DipoleField: `moment` is code-unit only; give B_eq and r_ref"))
        return DipoleB0(c, SVector{3, Float64}(_vec3(d.moment)))
    end
    (d.B_eq === nothing || d.r_ref === nothing) &&
        throw(ArgumentError("DipoleField: give B_eq and r_ref (or `moment` under NormalizedUnits)"))
    beq = to_code(us, :magnetic_field, d.B_eq)
    rref = to_code(us, :length, d.r_ref)
    return DipoleB0(c, beq * rref^3 * dipole_axis(d.theta_deg, d.phi_deg))
end

"""
    LineDipoleField(; B_eq, r_ref, angle_deg = 90.0, center = (0, 0), moment = nothing, r_min = nothing)

Physical 2D line-dipole spec: equatorial field strength `B_eq` at reference radius `r_ref`
in the ``x``-``y`` plane, with 2D dipole orientation `(cosd(angle_deg), sind(angle_deg))` and
optional core regularization `r_min`. Alternatively give the code-unit 2D `moment` directly
(`NormalizedUnits` only).
"""
Base.@kwdef struct LineDipoleField{B, R, RM, C, M}
    B_eq::B = nothing
    r_ref::R = nothing
    angle_deg::Float64 = 90.0
    center::C = (0.0, 0.0)
    moment::M = nothing
    r_min::RM = nothing
end

function to_config(us::AbstractUnitSystem, d::LineDipoleField)::LineDipoleB0
    cx = Float64(to_code(us, :length, d.center[1]))
    cy = Float64(to_code(us, :length, d.center[2]))
    c = SVector(cx, cy)
    rmin = d.r_min === nothing ? 0.0 : Float64(to_code(us, :length, d.r_min))
    if d.moment !== nothing
        us isa NormalizedUnits || throw(ArgumentError("LineDipoleField: `moment` is code-unit only; give B_eq and r_ref"))
        m2 = SVector{2, Float64}(Float64(d.moment[1]), Float64(d.moment[2]))
        return LineDipoleB0(c, m2, rmin)
    end
    (d.B_eq === nothing || d.r_ref === nothing) &&
        throw(ArgumentError("LineDipoleField: give B_eq and r_ref (or `moment` under NormalizedUnits)"))
    beq = Float64(to_code(us, :magnetic_field, d.B_eq))
    rref = Float64(to_code(us, :length, d.r_ref))
    m_dir = SVector(cosd(d.angle_deg), sind(d.angle_deg))
    return LineDipoleB0(c, beq * rref^2 * m_dir, rmin)
end

struct _DefaultNanoTesla end
const _DEFAULT_NT = _DefaultNanoTesla()

"""
    CrustalField(; r_planet, C, D, unit=..., center=(0,0,0))
    CrustalField(path, n_max; r_planet, unit=..., center=(0,0,0))

Physical crustal-field spec: Schmidt semi-normalized `g`/`h` coefficient matrices
(`n_max × n_max`, `[n+1, m+1]`, reference radius = `r_planet`) in units of `unit`
(defaults to `u"nT"` under `PhysicalUnits` when `Unitful` is loaded, or `1.0e-9` T without;
use `unit = nothing` under `NormalizedUnits`).
"""
Base.@kwdef struct CrustalField{R, U, P}
    r_planet::R
    C::Matrix{Float64}
    D::Matrix{Float64}
    unit::U = _DEFAULT_NT
    center::P = (0.0, 0.0, 0.0)
end

function CrustalField(path::AbstractString, n_max::Int; r_planet, unit = _DEFAULT_NT, center = (0.0, 0.0, 0.0))
    C, D = read_crustal_coefficients(path, n_max)
    return CrustalField(; r_planet = r_planet, C = C, D = D, unit = unit, center = center)
end

function to_config(us::AbstractUnitSystem, c::CrustalField)::CrustalB0
    rp = to_code(us, :length, c.r_planet)
    uf = if c.unit === _DEFAULT_NT
        us isa PhysicalUnits ? 1.0e-9 * si2no_factors(us).Si2NoB : to_code(us, :magnetic_field, 1.0)
    elseif c.unit === nothing
        to_code(us, :magnetic_field, 1.0)
    else
        to_code(us, :magnetic_field, 1.0 * c.unit)
    end
    ctr = SVector{3, Float64}(to_code(us, :length, _vec3(c.center)))
    return CrustalB0(ctr, rp, c.C, c.D, uf)
end

"""
    intrinsic_field(us; dipole=nothing, crustal=nothing) -> IntrinsicBField

Build a code-unit [`IntrinsicBField`](@ref) from physical [`DipoleField`](@ref) /
[`CrustalField`](@ref) specs.
"""
intrinsic_field(us::AbstractUnitSystem; dipole = nothing, crustal = nothing) =
    IntrinsicBField(
    dipole === nothing ? nothing : to_config(us, dipole),
    crustal === nothing ? nothing : to_config(us, crustal)
)

# ---------------------------------------------------------------------------
# Grid storage of B0
# ---------------------------------------------------------------------------

"""
    IntrinsicB0Fields

Per-level nodal and cell-centered B0 MultiFabs plus a scratch nodal total field
`node_B_tot = node_B + node_B0` used by the particle pushers and the Lorentz-force terms.
"""
struct IntrinsicB0Fields{F <: AbstractMagneticField}
    field::F
    node_B0::Vector{AMReX.JlMultiFabAllocated}
    center_B0::Vector{AMReX.JlMultiFabAllocated}
    node_B_tot::Vector{AMReX.JlMultiFabAllocated}
end

"""
    IntrinsicB0Fields(grid, field) -> IntrinsicB0Fields

Allocate and populate nodal/cell-centered B0 on every level (including ghost cells,
evaluated analytically so no boundary exchange is needed).
"""
function IntrinsicB0Fields(grid::PICGrid, field::AbstractMagneticField)
    nlev = n_levels(grid)
    node_B0 = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    center_B0 = [allocate_cell_mf(grid, l, 3) for l in 0:(nlev - 1)]
    node_B_tot = [allocate_node_mf(grid, l, 3) for l in 0:(nlev - 1)]
    b0 = IntrinsicB0Fields(field, node_B0, center_B0, node_B_tot)
    populate_b0!(b0, grid)
    return b0
end

"""
    populate_b0!(b0::IntrinsicB0Fields, grid)

Evaluate the intrinsic field at every node and cell center (valid + ghost) of every level.
"""
function populate_b0!(b0::IntrinsicB0Fields, grid::PICGrid)
    grid.is_gpu && return _gpu_populate_b0!(b0, grid)
    f = b0.field
    zfix = _b0_center_z(f)
    for lev in 0:(n_levels(grid) - 1)
        plo = prob_lo(grid, lev)
        dx = cell_size(grid, lev)
        for (mf, off) in ((b0.node_B0[lev + 1], 0.0), (b0.center_B0[lev + 1], 0.5))
            AMReX.each_fab(mf) do mfi, vbx, arr
                rx, ry, rz = axes(arr)[1], axes(arr)[2], axes(arr)[3]
                @inbounds for k in rz, j in ry, i in rx
                    x = plo[1] + (i + off) * dx[1]
                    y = plo[2] + (j + off) * dx[2]
                    z = grid.is_fake_2d ? zfix : plo[3] + (k + off) * dx[3]
                    b = eval_b0(f, x, y, z)
                    arr[i, j, k, 1] = b[1]
                    arr[i, j, k, 2] = b[2]
                    arr[i, j, k, 3] = b[3]
                end
            end
        end
    end
    return nothing
end

"""
    total_node_B!(b0::IntrinsicB0Fields, node_B) -> Vector{MultiFab}

Fill and return `b0.node_B_tot = node_B + node_B0` on every level (valid + ghost).
"""
function total_node_B!(b0::IntrinsicB0Fields, node_B::AbstractVector{<:AMReX.JlMultiFab})
    if AMReX.is_device_accessible(b0.node_B_tot[1])
        _gpu_total_node_B!(b0, node_B)
        return b0.node_B_tot
    end
    for lev in eachindex(node_B)
        dst = b0.node_B_tot[lev]
        AMReX.each_fab(dst) do mfi, vbx, out
            a = AMReX.array4(node_B[lev], mfi)
            b = AMReX.array4(b0.node_B0[lev], mfi)
            @inbounds for c in 1:3, k in axes(out, 3), j in axes(out, 2), i in axes(out, 1)
                out[i, j, k, c] = a[i, j, k, c] + b[i, j, k, c]
            end
        end
    end
    return b0.node_B_tot
end

total_node_B!(::Nothing, node_B) = node_B

"""
    lorentz_node_B(sim) -> Vector{MultiFab}

Nodal magnetic field to use in Lorentz-force terms: `sim.node_B` when there is no
intrinsic field, otherwise the refreshed total `node_B + node_B0`.
"""
lorentz_node_B(sim) = total_node_B!(sim.b0, sim.node_B)

"""
    calc_B0_energy(grid, b0::IntrinsicB0Fields) -> Float64

Magnetic energy of the static intrinsic field, ``\\int B_0^2/8\\pi\\, dV`` (cell centers,
valid region of level 0).
"""
calc_B0_energy(grid::PICGrid, b0::IntrinsicB0Fields) = calc_B_energy(grid, b0.center_B0)
