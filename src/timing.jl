# Hierarchical Performance Profiling via TimerOutputs.jl (mirroring C++ FLEKS timing_func)

import TimerOutputs: get_timer, reset_timer!, print_timer

const FLEKSTimedObject = Union{HybridSimulation, ImplicitPICSimulation, TestParticleTracker}

"""
    get_timer(sim) -> TimerOutput

Return the `TimerOutput` instance associated with a simulation or tracker (`HybridSimulation`,
`ImplicitPICSimulation`, or `TestParticleTracker`).
"""
@inline TimerOutputs.get_timer(sim::HybridSimulation)::TimerOutput = sim.timer
@inline TimerOutputs.get_timer(sim::ImplicitPICSimulation)::TimerOutput = sim.timer
@inline TimerOutputs.get_timer(tracker::TestParticleTracker)::TimerOutput = tracker.timer

"""
    reset_timer!(sim::FLEKSTimedObject)

Reset all accumulated timing and allocation statistics in `get_timer(sim)`.
"""
function TimerOutputs.reset_timer!(sim::FLEKSTimedObject)
    TimerOutputs.reset_timer!(get_timer(sim))
    return nothing
end

"""
    print_timer([io::IO], sim::FLEKSTimedObject; allocations::Bool=true, sortby::Symbol=:time)

Print the hierarchical `TimerOutput` table for `sim`.
"""
function TimerOutputs.print_timer(io::IO, sim::FLEKSTimedObject; allocations::Bool = true, sortby::Symbol = :time)
    TimerOutputs.print_timer(io, get_timer(sim); allocations = allocations, sortby = sortby)
    println(io)
    return nothing
end

TimerOutputs.print_timer(sim::FLEKSTimedObject; kwargs...) = TimerOutputs.print_timer(stdout, sim; kwargs...)
