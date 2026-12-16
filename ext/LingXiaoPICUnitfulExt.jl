module LingXiaoPICUnitfulExt

using LingXiaoBase: AbstractUnitSystem, PhysicalUnits, to_code, to_physical
using LingXiaoPIC: LingXiaoPIC
using Unitful: Unitful

function LingXiaoPIC._charge_number(us::AbstractUnitSystem, q::Unitful.Quantity)::Float64
    return us isa PhysicalUnits ?
        Float64(to_code(us, :charge, q)) :
        Float64(Unitful.ustrip(Unitful.u"C", q)) / LingXiaoPIC._E_SI
end

function LingXiaoPIC._mesh_scale_to_code(units::AbstractUnitSystem, scale::Unitful.Quantity)::Float64
    return Float64(to_code(units, :length, scale))
end

function _format_td_temp_hint(us::PhysicalUnits, t2_code::Float64)::String
    t2_K = to_physical(us, :temperature, t2_code, Unitful.u"K")
    t2_eV = to_physical(us, :temperature, t2_code, Unitful.u"eV")
    return "$t2_K ($t2_eV)"
end

function _default_td_temp(us::PhysicalUnits, t2_code::Float64)
    return to_physical(us, :temperature, t2_code, Unitful.u"K")
end

function _default_rd_vel(us::PhysicalUnits, u2_code::NTuple{3, Float64})
    return ntuple(d -> to_physical(us, :velocity, u2_code[d], Unitful.u"km/s"), 3)
end

end # module LingXiaoPICUnitfulExt
