module LingXiaoPICKrylovExt

using Krylov: Krylov
using LingXiaoPIC: LingXiaoPIC

@noinline function _do_bicgstab!(
        ws::Krylov.BicgstabWorkspace, A_op, b_dist, x0_dist, P_op,
        tol::Float64, max_iter::Int, sol_out,
    )::Tuple{Int, Float64}
    if x0_dist === nothing
        Krylov.bicgstab!(ws, A_op, b_dist; M = P_op, ldiv = false, atol = 0.0, rtol = tol, itmax = max_iter)
    else
        Krylov.bicgstab!(ws, A_op, b_dist, x0_dist; M = P_op, ldiv = false, atol = 0.0, rtol = tol, itmax = max_iter)
    end
    sol_out !== nothing && copyto!(sol_out, ws.x.data)
    stats = ws.stats
    return (Int(stats.niter), isempty(stats.residuals) ? 0.0 : Float64(last(stats.residuals)))
end

@noinline function _do_gmres!(
        ws::Krylov.GmresWorkspace, A_op, b_dist, x0_dist, P_op,
        tol::Float64, max_iter::Int, sol_out, restart::Bool = false,
    )::Tuple{Int, Float64}
    if x0_dist === nothing
        if restart
            Krylov.gmres!(ws, A_op, b_dist; M = P_op, ldiv = false, restart = true, atol = 0.0, rtol = tol, itmax = max_iter)
        else
            Krylov.gmres!(ws, A_op, b_dist; M = P_op, ldiv = false, atol = 0.0, rtol = tol, itmax = max_iter)
        end
    else
        if restart
            Krylov.gmres!(ws, A_op, b_dist, x0_dist; M = P_op, ldiv = false, restart = true, atol = 0.0, rtol = tol, itmax = max_iter)
        else
            Krylov.gmres!(ws, A_op, b_dist, x0_dist; M = P_op, ldiv = false, atol = 0.0, rtol = tol, itmax = max_iter)
        end
    end
    sol_out !== nothing && copyto!(sol_out, ws.x.data)
    stats = ws.stats
    return (Int(stats.niter), isempty(stats.residuals) ? 0.0 : Float64(last(stats.residuals)))
end

@noinline function _do_minres!(
        ws::Krylov.MinresWorkspace, A_div, b_dist, P_div,
        tol::Float64, max_iter::Int,
    )
    Krylov.minres!(ws, A_div, b_dist; M = P_div, ldiv = false, atol = 0.0, rtol = tol, itmax = max_iter)
    return ws.x
end

@noinline function _do_divE_gmres!(
        ws::Krylov.GmresWorkspace, A_div, b_dist, P_div,
        tol::Float64, max_iter::Int, restart::Bool,
    )
    if restart
        Krylov.gmres!(ws, A_div, b_dist; M = P_div, ldiv = false, restart = true, atol = 0.0, rtol = tol, itmax = max_iter)
    else
        Krylov.gmres!(ws, A_div, b_dist; M = P_div, ldiv = false, atol = 0.0, rtol = tol, itmax = max_iter)
    end
    return ws.x
end

@noinline function _do_fgmres!(
        ws::Krylov.FgmresWorkspace, J_op, rhs, N_op,
        atol::Float64, rtol::Float64, itmax::Int, sol_out,
    )
    Krylov.fgmres!(ws, J_op, rhs; N = N_op, ldiv = false, atol = atol, rtol = rtol, itmax = itmax)
    copyto!(sol_out, ws.x isa AbstractVector && hasproperty(ws.x, :data) ? ws.x.data : ws.x)
    return nothing
end

function LingXiaoPIC._krylov_maxwell_solve!(
        holder, A_op, b_dist, x0_dist, P_op,
        use_bicgstab::Bool, tol::Float64, max_iter::Int, sol_out,
        restart_mem::Int = 0,
    )::Tuple{Int, Float64}
    ndof = length(b_dist)
    MDV = typeof(b_dist)
    if use_bicgstab
        ws = holder.bicgstab_ws
        if ws isa Krylov.BicgstabWorkspace{Float64, Float64, MDV} && length(ws.x) == ndof
            return _do_bicgstab!(ws, A_op, b_dist, x0_dist, P_op, tol, max_iter, sol_out)
        end
        ws_new = Krylov.BicgstabWorkspace(ndof, ndof, MDV)
        holder.bicgstab_ws = ws_new
        return _do_bicgstab!(ws_new, A_op, b_dist, x0_dist, P_op, tol, max_iter, sol_out)
    else
        ws = holder.gmres_ws
        if restart_mem > 0
            mem = min(restart_mem, max_iter)
            if ws isa Krylov.GmresWorkspace{Float64, Float64, MDV} && length(ws.x) == ndof && length(ws.V) == mem
                return _do_gmres!(ws, A_op, b_dist, x0_dist, P_op, tol, max_iter, sol_out, true)
            end
            ws_new = Krylov.GmresWorkspace(ndof, ndof, MDV; memory = mem)
            holder.gmres_ws = ws_new
            return _do_gmres!(ws_new, A_op, b_dist, x0_dist, P_op, tol, max_iter, sol_out, true)
        end
        if ws isa Krylov.GmresWorkspace{Float64, Float64, MDV} && length(ws.x) == ndof
            return _do_gmres!(ws, A_op, b_dist, x0_dist, P_op, tol, max_iter, sol_out, false)
        end
        ws_new = Krylov.GmresWorkspace(ndof, ndof, MDV)
        holder.gmres_ws = ws_new
        return _do_gmres!(ws_new, A_op, b_dist, x0_dist, P_op, tol, max_iter, sol_out, false)
    end
end

function LingXiaoPIC._krylov_divE_solve!(
        holder, A_div, b_dist, P_div,
        is_sym::Bool, tol::Float64, max_iter::Int, mem::Int, restart::Bool,
    )
    ncells = length(b_dist)
    MDV = typeof(b_dist)
    if is_sym
        ws = holder.divE_minres_ws
        if ws isa Krylov.MinresWorkspace{Float64, Float64, MDV} && length(ws.x) == ncells
            return _do_minres!(ws, A_div, b_dist, P_div, tol, max_iter)
        end
        ws_new = Krylov.MinresWorkspace(ncells, ncells, MDV)
        holder.divE_minres_ws = ws_new
        return _do_minres!(ws_new, A_div, b_dist, P_div, tol, max_iter)
    else
        ws = holder.divE_gmres_ws
        if mem > 0
            if ws isa Krylov.GmresWorkspace{Float64, Float64, MDV} && length(ws.x) == ncells && length(ws.V) == mem
                return _do_divE_gmres!(ws, A_div, b_dist, P_div, tol, max_iter, restart)
            end
            ws_new = Krylov.GmresWorkspace(ncells, ncells, MDV; memory = mem)
            holder.divE_gmres_ws = ws_new
            return _do_divE_gmres!(ws_new, A_div, b_dist, P_div, tol, max_iter, restart)
        end
        if ws isa Krylov.GmresWorkspace{Float64, Float64, MDV} && length(ws.x) == ncells
            return _do_divE_gmres!(ws, A_div, b_dist, P_div, tol, max_iter, restart)
        end
        ws_new = Krylov.GmresWorkspace(ncells, ncells, MDV)
        holder.divE_gmres_ws = ws_new
        return _do_divE_gmres!(ws_new, A_div, b_dist, P_div, tol, max_iter, restart)
    end
end

function LingXiaoPIC._krylov_fgmres_solve!(
        ws_holder, J_op, rhs, N_op,
        atol::Float64, rtol::Float64, itmax::Int, sol_out,
    )
    ndof = length(rhs)
    VT = typeof(rhs)
    ws = ws_holder.jfnk_ws
    if ws isa Krylov.FgmresWorkspace{Float64, Float64, VT}
        return _do_fgmres!(ws, J_op, rhs, N_op, atol, rtol, itmax, sol_out)
    end
    ws_new = Krylov.FgmresWorkspace(ndof, ndof, VT)
    ws_holder.jfnk_ws = ws_new
    return _do_fgmres!(ws_new, J_op, rhs, N_op, atol, rtol, itmax, sol_out)
end

end # module LingXiaoPICKrylovExt
