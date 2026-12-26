module LingXiaoPICKAExt

using KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const, @localmem, @synchronize
const KA = KernelAbstractions
using Adapt
using Atomix
using Random

using AMReX
using LinearAlgebra
using LingXiaoBase
using LingXiaoBase: Bit
using LingXiaoPIC
const LP = LingXiaoPIC
using StaticArrays

struct _DeviceTriangleMesh{
        FT <: AbstractFloat,
        M <: TriangleMeshShape{FT},
    } <: LingXiaoBase.AbstractGeoShape
    mesh::M
end

@inline function Adapt.adapt_structure(to, d::_DeviceTriangleMesh{FT}) where {FT}
    m = d.mesh
    adapted = TriangleMeshShape(
        Adapt.adapt(to, m.vertices),
        Adapt.adapt(to, m.triangles),
        Adapt.adapt(to, m.face_normals),
        Adapt.adapt(to, m.vertex_normals),
        Adapt.adapt(to, m.edge_normals),
        Adapt.adapt(to, m.bvh_nodes),
        Adapt.adapt(to, m.bvh_tri_indices),
        m.bb_lo,
        m.bb_hi,
        m.center,
        m.bounding_radius_3d,
        m.char_len,
        Adapt.adapt(to, m.slice_segs),
        m.slice_lo,
        m.slice_hi,
        m.slice_z,
        m.slice_center,
        m.slice_bounding_radius,
    )
    return _DeviceTriangleMesh{FT, typeof(adapted)}(adapted)
end

@inline function LingXiaoBase.signed_distance(
        d::_DeviceTriangleMesh, x::Real, y::Real, z::Real, ndim::Integer = 3,
    )
    return LingXiaoBase.signed_distance(d.mesh, x, y, z, ndim)
end

@inline function LingXiaoBase.shape_query(
        d::_DeviceTriangleMesh, x::Real, y::Real, z::Real, dim::Integer = 3,
    )
    return LingXiaoBase.shape_query(d.mesh, x, y, z, dim)
end

const _DEVICE_MESH_CACHE = WeakKeyDict{Any, Any}()

@inline function _can_adapt_body_shape(bshape)::Bool
    return bshape === nothing || bshape isa TriangleMeshShape || isbitstype(typeof(bshape))
end

@inline _to_backend_vec(backend, v::AbstractVector) =
    isempty(v) ? KA.allocate(backend, eltype(v), 0) : copyto!(KA.allocate(backend, eltype(v), length(v)), v)

_adapt_body_shape(::Any, ::Nothing) = nothing

function _adapt_body_shape(backend, m::TriangleMeshShape{FT}) where {FT}
    backend isa KA.CPU && return m
    cached = get(_DEVICE_MESH_CACHE, m.vertices, nothing)
    if cached !== nothing
        cached_backend, dev_mesh = cached
        if cached_backend == backend
            return dev_mesh
        end
    end
    m_gpu = TriangleMeshShape(
        _to_backend_vec(backend, m.vertices),
        _to_backend_vec(backend, m.triangles),
        _to_backend_vec(backend, m.face_normals),
        _to_backend_vec(backend, m.vertex_normals),
        _to_backend_vec(backend, m.edge_normals),
        _to_backend_vec(backend, m.bvh_nodes),
        _to_backend_vec(backend, m.bvh_tri_indices),
        m.bb_lo,
        m.bb_hi,
        m.center,
        m.bounding_radius_3d,
        m.char_len,
        _to_backend_vec(backend, m.slice_segs),
        m.slice_lo,
        m.slice_hi,
        m.slice_z,
        m.slice_center,
        m.slice_bounding_radius,
    )
    dev_mesh = _DeviceTriangleMesh{FT, typeof(m_gpu)}(m_gpu)
    _DEVICE_MESH_CACHE[m.vertices] = (backend, dev_mesh)
    return dev_mesh
end

function _adapt_body_shape(::Any, bshape)
    if isbitstype(typeof(bshape))
        return bshape
    end
    throw(
        ArgumentError(
            "GPU kernels require an `isbits` body shape or `TriangleMeshShape`; got $(typeof(bshape)).",
        ),
    )
end

include("ka/cache.jl")
include("ka/grid_bc_kernels.jl")
include("ka/particle_kernels.jl")
include("ka/explicit_hybrid_kernels.jl")
include("ka/amr_composite_kernels.jl")
include("ka/implicit_kernels.jl")
include("ka/implicit_amr_kernels.jl")
include("ka/collision_kernels.jl")
include("ka/aux_kernels.jl")
include("ka/reaction_split_kernels.jl")

end # module LingXiaoPICKAExt
