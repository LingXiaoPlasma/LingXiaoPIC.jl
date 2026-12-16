# Magnetosphere-Ionosphere (MI) coupling type and stubs
# (implemented in `ext/LingXiaoPICIonosphereExt.jl` when `IonosphereElectrodynamics` is loaded).

function _iono_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoPIC.$fn` requires `IonosphereElectrodynamics` (`using IonosphereElectrodynamics`) to load `LingXiaoPICIonosphereExt`.",
        ),
    )
end

"""
    PICIonosphereCoupler(solver::IonosphereSolver; r_fac, field_model = DipoleFieldModel(solver.frame),
                         cadence_steps = 1, cadence_dt = 0.0, fac_scale = 1.0,
                         e_scale = 1.0, active = true)

Coupler connecting a `HybridSimulation` or `ImplicitPICSimulation` to an
`IonosphereElectrodynamics.IonosphereSolver`.

Constructing or stepping a `PICIonosphereCoupler` requires `using IonosphereElectrodynamics`
to load `LingXiaoPICIonosphereExt`.
"""
mutable struct PICIonosphereCoupler{FT <: AbstractFloat, S, FM}
    solver::S
    field_model::FM
    r_fac::Float64
    cadence_steps::Int
    cadence_dt::Float64
    last_solve_step::Int
    last_solve_time::Float64
    fac_scale::Float64
    e_scale::Float64
    active::Bool
    jr_buf::Matrix{FT}
    flat_buf::Vector{Float64}
    found_mask::BitVector
    sample_pts::Vector{NTuple{3, Float64}}
    br_over_b::Vector{Float64}
    b_iono_mag::Vector{Float64}
    pt_valid::BitVector
end

PICIonosphereCoupler(args...; kwargs...) = _iono_ext_missing("PICIonosphereCoupler")

"""
    extract_fac!(coupler::PICIonosphereCoupler, sim; center_B = sim.center_B, b0 = sim.b0) -> Matrix

Extract field-aligned currents `Jr` onto `coupler.jr_buf` from a `HybridSimulation` or
`ImplicitPICSimulation` using batched `AMReX.parallel_reduce_sum_real_vec!` reductions.

Requires `using IonosphereElectrodynamics` to load `LingXiaoPICIonosphereExt`.
"""
function extract_fac! end
extract_fac!(args...; kwargs...) = _iono_ext_missing("extract_fac!")

"""
    update_ionosphere!(coupler::PICIonosphereCoupler, sim; force = false) -> Bool

Extract FACs when due and solve the ionospheric potential on `coupler.solver`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoPICIonosphereExt`.
"""
function update_ionosphere! end
update_ionosphere!(args...; kwargs...) = _iono_ext_missing("update_ionosphere!")

"""
    apply_ionosphere_E_bc!(node_E::AMReX.JlMultiFab, grid::PICGrid, lev::Int,
                           coupler::PICIonosphereCoupler; b0 = nothing)

Set electric field on nodal body points (`Bit.is_body`) to the mapped ionospheric
`E = -∇Φ + E_corot` from `coupler.solver` (with `E ⋅ B0 == 0`).

Requires `using IonosphereElectrodynamics` to load `LingXiaoPICIonosphereExt`.
"""
function apply_ionosphere_E_bc! end
apply_ionosphere_E_bc!(args...; kwargs...) = _iono_ext_missing("apply_ionosphere_E_bc!")
