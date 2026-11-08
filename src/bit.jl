# Bitmasks for cell_status and node_status matching FLEKS include/Bit.h

"""
    Bit

Status bitmask flags and bitwise helper functions for cell (`cell_status`) and node
(`node_status`) `iMultiFab` masks on a `FLEKSGrid`.
"""
module Bit

export iLevBny_, iDomainBny_, iLevEdge_, iDomainEdge_, iNew_,
       iOwner_, iRefined_, iRefinedNeighbour_, iBody_, iBodyInterior_,
       set_bit, remove_bit, is_lev_boundary, is_domain_boundary,
       is_lev_edge, is_domain_edge, is_new, is_owner,
       is_refined, is_refined_neighbour, is_body, is_body_interior,
       set_lev_boundary, set_domain_boundary, set_lev_edge, set_domain_edge,
       set_new, remove_new, set_owner, remove_owner,
       set_refined, set_refined_neighbour, set_body, set_body_interior

const iLevBny_           = Int32(0)
const iDomainBny_        = Int32(1)
const iLevEdge_          = Int32(2)
const iDomainEdge_       = Int32(3)
const iNew_              = Int32(4)
const iOwner_            = Int32(5)
const iRefined_          = Int32(6)
const iRefinedNeighbour_ = Int32(7)
const iBody_             = Int32(8)
const iBodyInterior_     = Int32(9)

@inline set_bit(status::Int32, bit::Int32)::Int32 = status | (Int32(1) << bit)
@inline remove_bit(status::Int32, bit::Int32)::Int32 = status & ~(Int32(1) << bit)
@inline check_bit(status::Int32, bit::Int32)::Bool = (status & (Int32(1) << bit)) != Int32(0)

@inline is_lev_boundary(s::Int32)::Bool      = check_bit(s, iLevBny_)
@inline is_domain_boundary(s::Int32)::Bool   = check_bit(s, iDomainBny_)
@inline is_lev_edge(s::Int32)::Bool          = check_bit(s, iLevEdge_)
@inline is_domain_edge(s::Int32)::Bool       = check_bit(s, iDomainEdge_)
@inline is_new(s::Int32)::Bool               = check_bit(s, iNew_)
@inline is_owner(s::Int32)::Bool             = check_bit(s, iOwner_)
@inline is_refined(s::Int32)::Bool           = check_bit(s, iRefined_)
@inline is_refined_neighbour(s::Int32)::Bool = check_bit(s, iRefinedNeighbour_)
@inline is_body(s::Int32)::Bool              = check_bit(s, iBody_)
@inline is_body_interior(s::Int32)::Bool     = check_bit(s, iBodyInterior_)

@inline set_lev_boundary(s::Int32)::Int32      = set_bit(s, iLevBny_)
@inline set_domain_boundary(s::Int32)::Int32   = set_bit(s, iDomainBny_)
@inline set_lev_edge(s::Int32)::Int32          = set_bit(s, iLevEdge_)
@inline set_domain_edge(s::Int32)::Int32       = set_bit(s, iDomainEdge_)
@inline set_new(s::Int32)::Int32               = set_bit(s, iNew_)
@inline remove_new(s::Int32)::Int32            = remove_bit(s, iNew_)
@inline set_owner(s::Int32)::Int32             = set_bit(s, iOwner_)
@inline remove_owner(s::Int32)::Int32          = remove_bit(s, iOwner_)
@inline set_refined(s::Int32)::Int32           = set_bit(s, iRefined_)
@inline set_refined_neighbour(s::Int32)::Int32 = set_bit(s, iRefinedNeighbour_)
@inline set_body(s::Int32)::Int32              = set_bit(s, iBody_)
@inline set_body_interior(s::Int32)::Int32     = set_bit(s, iBodyInterior_)

end # module Bit

