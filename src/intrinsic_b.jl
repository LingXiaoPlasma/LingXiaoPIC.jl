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
struct DipoleB0
    center::SVector{3, Float64}
    moment::SVector{3, Float64}
end

"""
    CrustalB0

Crustal spherical-harmonic field (Schmidt semi-normalized, BATSRUS `ModUserMars`
convention) in code units. The planetary radius powers and the field-unit conversion are
folded into `coefC`/`coefD`, exactly like C++ `IntrinsicBField::rescale_coefficients`.
Evaluation uses task-local `Bumper.jl` scratch buffers, so it is both thread-safe and
GC-allocation-free.
"""
struct CrustalB0
    center::SVector{3, Float64}
    r_planet::Float64
    nmax::Int
    coefC::Matrix{Float64}   # [n+1, m+1]
    coefD::Matrix{Float64}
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
    return CrustalB0(SVector{3, Float64}(center), r_planet, n, Cs, Ds)
end

"""
    IntrinsicBField(dipole=nothing, crustal=nothing)

Static intrinsic field: sum of an optional [`DipoleB0`](@ref) and an optional
[`CrustalB0`](@ref). Parametrized on the component types so every combination is
type-stable.
"""
struct IntrinsicBField{D <: Union{Nothing, DipoleB0}, C <: Union{Nothing, CrustalB0}}
    dipole::D
    crustal::C
end
IntrinsicBField(; dipole = nothing, crustal = nothing) = IntrinsicBField(dipole, crustal)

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

    xpcos_val = @no_escape begin
        xpcos = @alloc(Float64, n)
        xpsin = @alloc(Float64, n)
        aorn = @alloc(Float64, n + 2)
        R = @alloc(Float64, n + 1, n + 1)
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
            SVector(
                br * (st * cp) + bth * (ct * cp) - bph * sp,
                br * (st * sp) + bth * (ct * sp) + bph * cp,
                br * ct - bth * st
            )
        end
    end
    return xpcos_val
end

"""
    eval_b0(field::IntrinsicBField, x, y, z) -> SVector{3, Float64}

Total intrinsic field at a point (code units).
"""
@inline eval_b0(f::IntrinsicBField{Nothing, Nothing}, x::Float64, y::Float64, z::Float64) =
    zero(SVector{3, Float64})
@inline eval_b0(f::IntrinsicBField{DipoleB0, Nothing}, x::Float64, y::Float64, z::Float64) =
    eval_dipole_b(f.dipole, x, y, z)
@inline eval_b0(f::IntrinsicBField{Nothing, CrustalB0}, x::Float64, y::Float64, z::Float64) =
    eval_crustal_b(f.crustal, x, y, z)
@inline eval_b0(f::IntrinsicBField{DipoleB0, CrustalB0}, x::Float64, y::Float64, z::Float64) =
    eval_dipole_b(f.dipole, x, y, z) + eval_crustal_b(f.crustal, x, y, z)

_b0_center_z(f::IntrinsicBField) =
    f.dipole !== nothing ? f.dipole.center[3] : (f.crustal !== nothing ? f.crustal.center[3] : 0.0)

# ---------------------------------------------------------------------------
# Crustal coefficient file reader (BATSRUS ModUserMars layout)
# ---------------------------------------------------------------------------

"""
    read_crustal_coefficients(path, n_max) -> (C, D)

Read crustal spherical-harmonic coefficients in the BATSRUS layout used by C++ FLEKS:
three header lines, then for each degree `i = 1..n_max` one `n m value` triple for
`g(i,0)` followed by a `g`/`h` pair for every `m = 1..i`. The `h` rows may carry signed
(negative) orders, as in the Morschhauser file. Only degrees `1..n_max-1` are kept
(the evaluation loops `n = 0..n_max-1`). Returns `n_max × n_max` matrices indexed
`[n+1, m+1]` in the file's units (typically nT).
"""
function read_crustal_coefficients(path::AbstractString, n_max::Int)
    n_max > 0 || throw(ArgumentError("n_max must be positive"))
    C = zeros(n_max, n_max)
    D = zeros(n_max, n_max)
    lines = readlines(path)
    length(lines) > 3 || throw(ArgumentError("crustal file '$path' has no data after the 3 header lines"))
    toks = split(join(lines[4:end], ' '))
    pos = Ref(1)
    function next_triple()
        pos[] + 2 > length(toks) && return nothing
        nn = parse(Int, toks[pos[]])
        mm = parse(Int, toks[pos[] + 1])
        v = parse(Float64, toks[pos[] + 2])
        pos[] += 3
        return (nn, mm, v)
    end
    nread = 0
    for irow in 1:n_max
        t = next_triple()
        t === nothing && break
        nn, mm, v = t
        if 1 <= nn < n_max && mm == 0
            C[nn + 1, 1] = v
        end
        done = false
        for _ in 1:irow
            t = next_triple()
            t === nothing && (done = true; break)
            nn, mm, v = t
            am = abs(mm)
            (1 <= nn < n_max && am < n_max) && (C[nn + 1, am + 1] = v)
            t = next_triple()
            t === nothing && (done = true; break)
            nn, mm, v = t
            am = abs(mm)
            (1 <= nn < n_max && am < n_max) && (D[nn + 1, am + 1] = v)
        end
        nread += 1
        done && break
    end
    nread == 0 && throw(ArgumentError("no coefficient read from '$path'; check n_max against the file layout"))
    return C, D
end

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
    CrustalField(; r_planet, C, D, unit, center=(0,0,0))
    CrustalField(path, n_max; r_planet, unit=u"nT", center=(0,0,0))

Physical crustal-field spec: Schmidt semi-normalized `g`/`h` coefficient matrices
(`n_max × n_max`, `[n+1, m+1]`, reference radius = `r_planet`) in units of `unit`
(a magnetic-field unit such as `u"nT"`; use `nothing` under `NormalizedUnits`).
"""
Base.@kwdef struct CrustalField{R, U, P}
    r_planet::R
    C::Matrix{Float64}
    D::Matrix{Float64}
    unit::U = Unitful.u"nT"
    center::P = (0.0, 0.0, 0.0)
end

function CrustalField(path::AbstractString, n_max::Int; r_planet, unit = Unitful.u"nT", center = (0.0, 0.0, 0.0))
    C, D = read_crustal_coefficients(path, n_max)
    return CrustalField(; r_planet = r_planet, C = C, D = D, unit = unit, center = center)
end

function to_config(us::AbstractUnitSystem, c::CrustalField)::CrustalB0
    rp = to_code(us, :length, c.r_planet)
    uf = c.unit === nothing ? to_code(us, :magnetic_field, 1.0) : to_code(us, :magnetic_field, 1.0 * c.unit)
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
struct IntrinsicB0Fields{F <: IntrinsicBField}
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
function IntrinsicB0Fields(grid::FLEKSGrid, field::IntrinsicBField)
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
function populate_b0!(b0::IntrinsicB0Fields, grid::FLEKSGrid)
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
calc_B0_energy(grid::FLEKSGrid, b0::IntrinsicB0Fields) = calc_B_energy(grid, b0.center_B0)
