# Staggered discrete operators on AMReX MultiFabs matching FLEKS GridUtility.cpp & PicUpwind.h

"""
    curl_center_to_node!(center_mf, node_mf, inv_dx::NTuple{3, Float64}; is_fake_2d::Bool=false)

Compute node-centered `curl(B)` from cell-centered `B` on the valid box of `node_mf`.
"""
function curl_center_to_node!(
        center_mf::AMReX.JlMultiFab, node_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}; is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(node_mf) && return _gpu_curl_center_to_node!(center_mf, node_mf, inv_dx, is_fake_2d)
    AMReX.set_val!(node_mf, 0.0)
    idx, idy, idz = inv_dx

    AMReX.each_fab(node_mf) do mfi, vbx, n_arr
        c_arr = AMReX.array4(center_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            cx = 0.5 * idx
            cy = 0.5 * idy
            @inbounds for k in rz, j in ry, i in rx
                dBx_dy = cy * (
                    c_arr[i, j, 0, 1] + c_arr[i - 1, j, 0, 1] -
                        c_arr[i, j - 1, 0, 1] - c_arr[i - 1, j - 1, 0, 1]
                )
                dBy_dx = cx * (
                    c_arr[i, j, 0, 2] + c_arr[i, j - 1, 0, 2] -
                        c_arr[i - 1, j, 0, 2] - c_arr[i - 1, j - 1, 0, 2]
                )
                dBz_dx = cx * (
                    c_arr[i, j, 0, 3] + c_arr[i, j - 1, 0, 3] -
                        c_arr[i - 1, j, 0, 3] - c_arr[i - 1, j - 1, 0, 3]
                )
                dBz_dy = cy * (
                    c_arr[i, j, 0, 3] + c_arr[i - 1, j, 0, 3] -
                        c_arr[i, j - 1, 0, 3] - c_arr[i - 1, j - 1, 0, 3]
                )
                n_arr[i, j, k, 1] = dBz_dy
                n_arr[i, j, k, 2] = -dBz_dx
                n_arr[i, j, k, 3] = dBy_dx - dBx_dy
            end
        else
            cx = 0.25 * idx
            cy = 0.25 * idy
            cz = 0.25 * idz
            @inbounds for k in rz, j in ry, i in rx
                dBx_dy = cy * (
                    (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1]) -
                        (c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
                dBx_dz = cz * (
                    (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1]) -
                        (c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )

                dBy_dx = cx * (
                    (c_arr[i, j, k, 2] + c_arr[i, j - 1, k, 2] + c_arr[i, j, k - 1, 2] + c_arr[i, j - 1, k - 1, 2]) -
                        (c_arr[i - 1, j, k, 2] + c_arr[i - 1, j - 1, k, 2] + c_arr[i - 1, j, k - 1, 2] + c_arr[i - 1, j - 1, k - 1, 2])
                )
                dBy_dz = cz * (
                    (c_arr[i, j, k, 2] + c_arr[i - 1, j, k, 2] + c_arr[i, j - 1, k, 2] + c_arr[i - 1, j - 1, k, 2]) -
                        (c_arr[i, j, k - 1, 2] + c_arr[i - 1, j, k - 1, 2] + c_arr[i, j - 1, k - 1, 2] + c_arr[i - 1, j - 1, k - 1, 2])
                )

                dBz_dx = cx * (
                    (c_arr[i, j, k, 3] + c_arr[i, j - 1, k, 3] + c_arr[i, j, k - 1, 3] + c_arr[i, j - 1, k - 1, 3]) -
                        (c_arr[i - 1, j, k, 3] + c_arr[i - 1, j - 1, k, 3] + c_arr[i - 1, j, k - 1, 3] + c_arr[i - 1, j - 1, k - 1, 3])
                )
                dBz_dy = cy * (
                    (c_arr[i, j, k, 3] + c_arr[i - 1, j, k, 3] + c_arr[i, j, k - 1, 3] + c_arr[i - 1, j, k - 1, 3]) -
                        (c_arr[i, j - 1, k, 3] + c_arr[i - 1, j - 1, k, 3] + c_arr[i, j - 1, k - 1, 3] + c_arr[i - 1, j - 1, k - 1, 3])
                )

                n_arr[i, j, k, 1] = dBz_dy - dBy_dz
                n_arr[i, j, k, 2] = dBx_dz - dBz_dx
                n_arr[i, j, k, 3] = dBy_dx - dBx_dy
            end
        end
    end
    return nothing
end

"""
    curl_node_to_center!(node_mf, center_mf, inv_dx::NTuple{3, Float64}; is_fake_2d::Bool=false)

Compute cell-centered `curl(E)` from node-centered `E` (including first ghost cell layer if available).
"""
function curl_node_to_center!(
        node_mf::AMReX.JlMultiFab, center_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}; is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(center_mf) && return _gpu_curl_node_to_center!(node_mf, center_mf, inv_dx, is_fake_2d)
    AMReX.set_val!(center_mf, 0.0)
    idx, idy, idz = inv_dx
    ng_n = Int(AMReX.n_grow(node_mf))
    ng_c = Int(AMReX.n_grow(center_mf))
    n_grow = (ng_n >= 1 && ng_c >= 1) ? 1 : 0

    AMReX.each_fab(center_mf) do mfi, vbx, c_arr
        n_arr = AMReX.array4(node_mf, mfi)
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        rx = (first(rx0) - n_grow):(last(rx0) + n_grow)
        ry = (first(ry0) - n_grow):(last(ry0) + n_grow)
        rz = is_fake_2d ? rz0 : ((first(rz0) - n_grow):(last(rz0) + n_grow))

        if is_fake_2d
            cx = 0.5 * idx
            cy = 0.5 * idy
            @inbounds for k in rz, j in ry, i in rx
                dEx_dy = cy * (
                    n_arr[i, j + 1, 0, 1] + n_arr[i + 1, j + 1, 0, 1] -
                        n_arr[i, j, 0, 1] - n_arr[i + 1, j, 0, 1]
                )
                dEy_dx = cx * (
                    n_arr[i + 1, j, 0, 2] + n_arr[i + 1, j + 1, 0, 2] -
                        n_arr[i, j, 0, 2] - n_arr[i, j + 1, 0, 2]
                )
                dEz_dx = cx * (
                    n_arr[i + 1, j, 0, 3] + n_arr[i + 1, j + 1, 0, 3] -
                        n_arr[i, j, 0, 3] - n_arr[i, j + 1, 0, 3]
                )
                dEz_dy = cy * (
                    n_arr[i, j + 1, 0, 3] + n_arr[i + 1, j + 1, 0, 3] -
                        n_arr[i, j, 0, 3] - n_arr[i + 1, j, 0, 3]
                )
                c_arr[i, j, k, 1] = dEz_dy
                c_arr[i, j, k, 2] = -dEz_dx
                c_arr[i, j, k, 3] = dEy_dx - dEx_dy
            end
        else
            cx = 0.25 * idx
            cy = 0.25 * idy
            cz = 0.25 * idz
            @inbounds for k in rz, j in ry, i in rx
                dEx_dy = cy * (
                    (n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1])
                )
                dEx_dz = cz * (
                    (n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1])
                )

                dEy_dx = cx * (
                    (n_arr[i + 1, j, k, 2] + n_arr[i + 1, j + 1, k, 2] + n_arr[i + 1, j, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                        (n_arr[i, j, k, 2] + n_arr[i, j + 1, k, 2] + n_arr[i, j, k + 1, 2] + n_arr[i, j + 1, k + 1, 2])
                )
                dEy_dz = cz * (
                    (n_arr[i, j, k + 1, 2] + n_arr[i + 1, j, k + 1, 2] + n_arr[i, j + 1, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                        (n_arr[i, j, k, 2] + n_arr[i + 1, j, k, 2] + n_arr[i, j + 1, k, 2] + n_arr[i + 1, j + 1, k, 2])
                )

                dEz_dx = cx * (
                    (n_arr[i + 1, j, k, 3] + n_arr[i + 1, j + 1, k, 3] + n_arr[i + 1, j, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                        (n_arr[i, j, k, 3] + n_arr[i, j + 1, k, 3] + n_arr[i, j, k + 1, 3] + n_arr[i, j + 1, k + 1, 3])
                )
                dEz_dy = cy * (
                    (n_arr[i, j + 1, k, 3] + n_arr[i + 1, j + 1, k, 3] + n_arr[i, j + 1, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                        (n_arr[i, j, k, 3] + n_arr[i + 1, j, k, 3] + n_arr[i, j, k + 1, 3] + n_arr[i + 1, j, k + 1, 3])
                )

                c_arr[i, j, k, 1] = dEz_dy - dEy_dz
                c_arr[i, j, k, 2] = dEx_dz - dEz_dx
                c_arr[i, j, k, 3] = dEy_dx - dEx_dy
            end
        end
    end
    return nothing
end

"""
    grad_center_to_node!(center_mf, node_mf, inv_dx::NTuple{3, Float64}; is_fake_2d::Bool=false)

Compute node-centered `grad(phi)` from cell-centered scalar `phi`.
"""
function grad_center_to_node!(
        center_mf::AMReX.JlMultiFab, node_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}; is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(node_mf) && return _gpu_grad_center_to_node!(center_mf, node_mf, inv_dx, is_fake_2d)
    AMReX.set_val!(node_mf, 0.0)
    idx, idy, idz = inv_dx

    AMReX.each_fab(node_mf) do mfi, vbx, n_arr
        c_arr = AMReX.array4(center_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            cx = 0.5 * idx
            cy = 0.5 * idy
            @inbounds for k in rz, j in ry, i in rx
                n_arr[i, j, k, 1] = cx * (
                    c_arr[i, j, 0, 1] + c_arr[i, j - 1, 0, 1] -
                        c_arr[i - 1, j, 0, 1] - c_arr[i - 1, j - 1, 0, 1]
                )
                n_arr[i, j, k, 2] = cy * (
                    c_arr[i, j, 0, 1] + c_arr[i - 1, j, 0, 1] -
                        c_arr[i, j - 1, 0, 1] - c_arr[i - 1, j - 1, 0, 1]
                )
                n_arr[i, j, k, 3] = 0.0
            end
        else
            cx = 0.25 * idx
            cy = 0.25 * idy
            cz = 0.25 * idz
            @inbounds for k in rz, j in ry, i in rx
                n_arr[i, j, k, 1] = cx * (
                    (c_arr[i, j, k, 1] + c_arr[i, j - 1, k, 1] + c_arr[i, j, k - 1, 1] + c_arr[i, j - 1, k - 1, 1]) -
                        (c_arr[i - 1, j, k, 1] + c_arr[i - 1, j - 1, k, 1] + c_arr[i - 1, j, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
                n_arr[i, j, k, 2] = cy * (
                    (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1]) -
                        (c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
                n_arr[i, j, k, 3] = cz * (
                    (c_arr[i, j, k, 1] + c_arr[i - 1, j, k, 1] + c_arr[i, j - 1, k, 1] + c_arr[i - 1, j - 1, k, 1]) -
                        (c_arr[i, j, k - 1, 1] + c_arr[i - 1, j, k - 1, 1] + c_arr[i, j - 1, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
            end
        end
    end
    return nothing
end

"""
    grad_node_to_center!(node_mf, center_mf, inv_dx::NTuple{3, Float64}; is_fake_2d::Bool=false)

Compute cell-centered `grad(phi)` from node-centered scalar `phi`.
"""
function grad_node_to_center!(
        node_mf::AMReX.JlMultiFab, center_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}; is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(center_mf) && return _gpu_grad_node_to_center!(node_mf, center_mf, inv_dx, is_fake_2d)
    AMReX.set_val!(center_mf, 0.0)
    idx, idy, idz = inv_dx

    AMReX.each_fab(center_mf) do mfi, vbx, c_arr
        n_arr = AMReX.array4(node_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            cx = 0.5 * idx
            cy = 0.5 * idy
            @inbounds for k in rz, j in ry, i in rx
                c_arr[i, j, k, 1] = cx * (
                    n_arr[i + 1, j, 0, 1] + n_arr[i + 1, j + 1, 0, 1] -
                        n_arr[i, j, 0, 1] - n_arr[i, j + 1, 0, 1]
                )
                c_arr[i, j, k, 2] = cy * (
                    n_arr[i, j + 1, 0, 1] + n_arr[i + 1, j + 1, 0, 1] -
                        n_arr[i, j, 0, 1] - n_arr[i + 1, j, 0, 1]
                )
                c_arr[i, j, k, 3] = 0.0
            end
        else
            cx = 0.25 * idx
            cy = 0.25 * idy
            cz = 0.25 * idz
            @inbounds for k in rz, j in ry, i in rx
                c_arr[i, j, k, 1] = cx * (
                    (n_arr[i + 1, j, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1])
                )
                c_arr[i, j, k, 2] = cy * (
                    (n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1])
                )
                c_arr[i, j, k, 3] = cz * (
                    (n_arr[i, j, k + 1, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i + 1, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i + 1, j + 1, k, 1])
                )
            end
        end
    end
    return nothing
end

"""
    div_node_to_center!(node_mf, center_mf, inv_dx::NTuple{3, Float64}; is_fake_2d::Bool=false)

Compute cell-centered `div(F)` from node-centered vector `F`.
"""
function div_node_to_center!(
        node_mf::AMReX.JlMultiFab, center_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}; is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(center_mf) && return _gpu_div_node_to_center!(node_mf, center_mf, inv_dx, is_fake_2d)
    AMReX.set_val!(center_mf, 0.0)
    idx, idy, idz = inv_dx

    AMReX.each_fab(center_mf) do mfi, vbx, c_arr
        n_arr = AMReX.array4(node_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            cx = 0.5 * idx
            cy = 0.5 * idy
            @inbounds for k in rz, j in ry, i in rx
                dFx_dx = cx * (
                    n_arr[i + 1, j, 0, 1] + n_arr[i + 1, j + 1, 0, 1] -
                        n_arr[i, j, 0, 1] - n_arr[i, j + 1, 0, 1]
                )
                dFy_dy = cy * (
                    n_arr[i, j + 1, 0, 2] + n_arr[i + 1, j + 1, 0, 2] -
                        n_arr[i, j, 0, 2] - n_arr[i + 1, j, 0, 2]
                )
                c_arr[i, j, k, 1] = dFx_dx + dFy_dy
            end
        else
            cx = 0.25 * idx
            cy = 0.25 * idy
            cz = 0.25 * idz
            @inbounds for k in rz, j in ry, i in rx
                dFx_dx = cx * (
                    (n_arr[i + 1, j, k, 1] + n_arr[i + 1, j + 1, k, 1] + n_arr[i + 1, j, k + 1, 1] + n_arr[i + 1, j + 1, k + 1, 1]) -
                        (n_arr[i, j, k, 1] + n_arr[i, j + 1, k, 1] + n_arr[i, j, k + 1, 1] + n_arr[i, j + 1, k + 1, 1])
                )
                dFy_dy = cy * (
                    (n_arr[i, j + 1, k, 2] + n_arr[i + 1, j + 1, k, 2] + n_arr[i, j + 1, k + 1, 2] + n_arr[i + 1, j + 1, k + 1, 2]) -
                        (n_arr[i, j, k, 2] + n_arr[i + 1, j, k, 2] + n_arr[i, j, k + 1, 2] + n_arr[i + 1, j, k + 1, 2])
                )
                dFz_dz = cz * (
                    (n_arr[i, j, k + 1, 3] + n_arr[i + 1, j, k + 1, 3] + n_arr[i, j + 1, k + 1, 3] + n_arr[i + 1, j + 1, k + 1, 3]) -
                        (n_arr[i, j, k, 3] + n_arr[i + 1, j, k, 3] + n_arr[i, j + 1, k, 3] + n_arr[i + 1, j + 1, k, 3])
                )
                c_arr[i, j, k, 1] = dFx_dx + dFy_dy + dFz_dz
            end
        end
    end
    return nothing
end

"""
    div_center_to_node!(center_mf, node_mf, inv_dx::NTuple{3, Float64}; is_fake_2d::Bool=false)

Compute node-centered `div(F)` from cell-centered vector `F`.
"""
function div_center_to_node!(
        center_mf::AMReX.JlMultiFab, node_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}; is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(node_mf) && return _gpu_div_center_to_node!(center_mf, node_mf, inv_dx, is_fake_2d)
    AMReX.set_val!(node_mf, 0.0)
    idx, idy, idz = inv_dx

    AMReX.each_fab(node_mf) do mfi, vbx, n_arr
        c_arr = AMReX.array4(center_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            cx = 0.5 * idx
            cy = 0.5 * idy
            @inbounds for k in rz, j in ry, i in rx
                dFx_dx = cx * (
                    c_arr[i, j, 0, 1] + c_arr[i, j - 1, 0, 1] -
                        c_arr[i - 1, j, 0, 1] - c_arr[i - 1, j - 1, 0, 1]
                )
                dFy_dy = cy * (
                    c_arr[i, j, 0, 2] + c_arr[i - 1, j, 0, 2] -
                        c_arr[i, j - 1, 0, 2] - c_arr[i - 1, j - 1, 0, 2]
                )
                n_arr[i, j, k, 1] = dFx_dx + dFy_dy
            end
        else
            cx = 0.25 * idx
            cy = 0.25 * idy
            cz = 0.25 * idz
            @inbounds for k in rz, j in ry, i in rx
                dFx_dx = cx * (
                    (c_arr[i, j, k, 1] + c_arr[i, j - 1, k, 1] + c_arr[i, j, k - 1, 1] + c_arr[i, j - 1, k - 1, 1]) -
                        (c_arr[i - 1, j, k, 1] + c_arr[i - 1, j - 1, k, 1] + c_arr[i - 1, j, k - 1, 1] + c_arr[i - 1, j - 1, k - 1, 1])
                )
                dFy_dy = cy * (
                    (c_arr[i, j, k, 2] + c_arr[i - 1, j, k, 2] + c_arr[i, j, k - 1, 2] + c_arr[i - 1, j, k - 1, 2]) -
                        (c_arr[i, j - 1, k, 2] + c_arr[i - 1, j - 1, k, 2] + c_arr[i, j - 1, k - 1, 2] + c_arr[i - 1, j - 1, k - 1, 2])
                )
                dFz_dz = cz * (
                    (c_arr[i, j, k, 3] + c_arr[i - 1, j, k, 3] + c_arr[i, j - 1, k, 3] + c_arr[i - 1, j - 1, k, 3]) -
                        (c_arr[i, j, k - 1, 3] + c_arr[i - 1, j, k - 1, 3] + c_arr[i, j - 1, k - 1, 3] + c_arr[i - 1, j - 1, k - 1, 3])
                )
                n_arr[i, j, k, 1] = dFx_dx + dFy_dy + dFz_dz
            end
        end
    end
    return nothing
end

"""
    div_center_to_center!(in_mf, out_mf, inv_dx::NTuple{3, Float64}; is_fake_2d::Bool=false)

Compute cell-centered `div(F)` from cell-centered vector `F` via central differences.
"""
function div_center_to_center!(
        in_mf::AMReX.JlMultiFab, out_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}; is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(out_mf) && return _gpu_div_center_to_center!(in_mf, out_mf, inv_dx, is_fake_2d)
    AMReX.set_val!(out_mf, 0.0)
    cx = 0.5 * inv_dx[1]
    cy = 0.5 * inv_dx[2]
    cz = is_fake_2d ? 0.0 : (0.5 * inv_dx[3])

    AMReX.each_fab(out_mf) do mfi, vbx, out_arr
        in_arr = AMReX.array4(in_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            @inbounds for k in rz, j in ry, i in rx
                out_arr[i, j, k, 1] = cx * (in_arr[i + 1, j, k, 1] - in_arr[i - 1, j, k, 1]) +
                    cy * (in_arr[i, j + 1, k, 2] - in_arr[i, j - 1, k, 2])
            end
        else
            @inbounds for k in rz, j in ry, i in rx
                out_arr[i, j, k, 1] = cx * (in_arr[i + 1, j, k, 1] - in_arr[i - 1, j, k, 1]) +
                    cy * (in_arr[i, j + 1, k, 2] - in_arr[i, j - 1, k, 2]) +
                    cz * (in_arr[i, j, k + 1, 3] - in_arr[i, j, k - 1, 3])
            end
        end
    end
    return nothing
end

"""
    lap_center_to_center!(in_mf, out_mf, inv_dx::NTuple{3, Float64}; is_fake_2d::Bool=false)

Compute cell-centered vector Laplacian `∇²F` from cell-centered `F`.
"""
function lap_center_to_center!(
        in_mf::AMReX.JlMultiFab, out_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}; is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(out_mf) && return _gpu_lap_center_to_center!(in_mf, out_mf, inv_dx, is_fake_2d)
    AMReX.set_val!(out_mf, 0.0)
    idx2 = inv_dx[1]^2
    idy2 = inv_dx[2]^2
    idz2 = is_fake_2d ? 0.0 : inv_dx[3]^2
    nc = Int(AMReX.n_comp(out_mf))

    AMReX.each_fab(out_mf) do mfi, vbx, out_arr
        in_arr = AMReX.array4(in_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            @inbounds for n in 1:nc, k in rz, j in ry, i in rx
                c0 = in_arr[i, j, k, n]
                out_arr[i, j, k, n] = idx2 * (in_arr[i + 1, j, k, n] + in_arr[i - 1, j, k, n] - 2.0 * c0) +
                    idy2 * (in_arr[i, j + 1, k, n] + in_arr[i, j - 1, k, n] - 2.0 * c0)
            end
        else
            @inbounds for n in 1:nc, k in rz, j in ry, i in rx
                c0 = in_arr[i, j, k, n]
                out_arr[i, j, k, n] = idx2 * (in_arr[i + 1, j, k, n] + in_arr[i - 1, j, k, n] - 2.0 * c0) +
                    idy2 * (in_arr[i, j + 1, k, n] + in_arr[i, j - 1, k, n] - 2.0 * c0) +
                    idz2 * (in_arr[i, j, k + 1, n] + in_arr[i, j, k - 1, n] - 2.0 * c0)
            end
        end
    end
    return nothing
end

"""
    lap_node_to_node!(center_lap_mf, node_mf, node_lap_mf, inv_dx::NTuple{3, Float64}; is_fake_2d::Bool=false)

Compute staggered nodal Laplacian `∇²E` matching FLEKS `GridUtility.cpp` (via cell-centered curl-curl / average stencil).
Specifically, FLEKS `lap_node_to_node` averages `node_mf` differences through `center_lap_mf` or computes the 27-point (9-point in 2D) staggered Laplacian.
Let's check the exact formula from `GridUtility.cpp`:
In `GridUtility.cpp`, `lap_node_to_node` first computes cell-centered `lap` of the 8-node average or directly computes the staggered Laplacian!
"""
function lap_node_to_node!(
        center_tmp_mf::AMReX.JlMultiFab, node_in_mf::AMReX.JlMultiFab, node_out_mf::AMReX.JlMultiFab,
        inv_dx::NTuple{3, Float64}, geom::AMReX.JlGeometry; is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(node_out_mf) && return _gpu_lap_node_to_node!(node_in_mf, node_out_mf, inv_dx, is_fake_2d)
    # In FLEKS GridUtility.cpp:
    # lap_node_to_node computes div(grad(E)) = -curl(curl(E)) + grad(div(E))
    # Specifically, it computes the 7-point (5-point in 2D) nodal second difference along each axis
    # averaged over the transverse nodes, or equivalently:
    AMReX.set_val!(node_out_mf, 0.0)
    idx2 = inv_dx[1]^2
    idy2 = inv_dx[2]^2
    idz2 = is_fake_2d ? 0.0 : inv_dx[3]^2
    nc = Int(AMReX.n_comp(node_out_mf))

    AMReX.each_fab(node_out_mf) do mfi, vbx, out_arr
        in_arr = AMReX.array4(node_in_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            # 2D staggered Laplacian: average of 1D second differences with transverse [1/4, 1/2, 1/4] weights
            # which equals div_center_to_node(grad_node_to_center(E))!
            @inbounds for n in 1:nc, k in rz, j in ry, i in rx
                d2x = idx2 * (
                    0.25 * (in_arr[i + 1, j - 1, 0, n] - 2.0 * in_arr[i, j - 1, 0, n] + in_arr[i - 1, j - 1, 0, n]) +
                        0.5 * (in_arr[i + 1, j, 0, n] - 2.0 * in_arr[i, j, 0, n] + in_arr[i - 1, j, 0, n]) +
                        0.25 * (in_arr[i + 1, j + 1, 0, n] - 2.0 * in_arr[i, j + 1, 0, n] + in_arr[i - 1, j + 1, 0, n])
                )
                d2y = idy2 * (
                    0.25 * (in_arr[i - 1, j + 1, 0, n] - 2.0 * in_arr[i - 1, j, 0, n] + in_arr[i - 1, j - 1, 0, n]) +
                        0.5 * (in_arr[i, j + 1, 0, n] - 2.0 * in_arr[i, j, 0, n] + in_arr[i, j - 1, 0, n]) +
                        0.25 * (in_arr[i + 1, j + 1, 0, n] - 2.0 * in_arr[i + 1, j, 0, n] + in_arr[i + 1, j - 1, 0, n])
                )
                out_arr[i, j, k, n] = d2x + d2y
            end
        else
            @inbounds for n in 1:nc, k in rz, j in ry, i in rx
                d2x = 0.0
                d2y = 0.0
                d2z = 0.0
                for dk in -1:1, dj in -1:1
                    wt = (dk == 0 ? 0.5 : 0.25) * (dj == 0 ? 0.5 : 0.25)
                    d2x += wt * (in_arr[i + 1, j + dj, k + dk, n] - 2.0 * in_arr[i, j + dj, k + dk, n] + in_arr[i - 1, j + dj, k + dk, n])
                end
                for dk in -1:1, di in -1:1
                    wt = (dk == 0 ? 0.5 : 0.25) * (di == 0 ? 0.5 : 0.25)
                    d2y += wt * (in_arr[i + di, j + 1, k + dk, n] - 2.0 * in_arr[i + di, j, k + dk, n] + in_arr[i + di, j - 1, k + dk, n])
                end
                for dj in -1:1, di in -1:1
                    wt = (dj == 0 ? 0.5 : 0.25) * (di == 0 ? 0.5 : 0.25)
                    d2z += wt * (in_arr[i + di, j + dj, k + 1, n] - 2.0 * in_arr[i + di, j + dj, k, n] + in_arr[i + di, j + dj, k - 1, n])
                end
                out_arr[i, j, k, n] = idx2 * d2x + idy2 * d2y + idz2 * d2z
            end
        end
    end
    return nothing
end

"""
    average_center_to_node!(center_mf, node_mf; is_fake_2d::Bool=false)

Average a cell-centered `MultiFab` to a node-centered `MultiFab`.
"""
function average_center_to_node!(
        center_mf::AMReX.JlMultiFab, node_mf::AMReX.JlMultiFab;
        is_fake_2d::Bool = false
    )
    AMReX.is_device_accessible(node_mf) && return _gpu_average_center_to_node!(center_mf, node_mf, is_fake_2d)
    AMReX.set_val!(node_mf, 0.0)
    nc = min(Int(AMReX.n_comp(center_mf)), Int(AMReX.n_comp(node_mf)))

    AMReX.each_fab(node_mf) do mfi, vbx, n_arr
        c_arr = AMReX.array4(center_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)

        if is_fake_2d
            @inbounds for n in 1:nc, k in rz, j in ry, i in rx
                n_arr[i, j, k, n] = 0.25 * (
                    c_arr[i, j, 0, n] + c_arr[i - 1, j, 0, n] +
                        c_arr[i, j - 1, 0, n] + c_arr[i - 1, j - 1, 0, n]
                )
            end
        else
            @inbounds for n in 1:nc, k in rz, j in ry, i in rx
                n_arr[i, j, k, n] = 0.125 * (
                    c_arr[i, j, k, n] + c_arr[i - 1, j, k, n] +
                        c_arr[i, j - 1, k, n] + c_arr[i - 1, j - 1, k, n] +
                        c_arr[i, j, k - 1, n] + c_arr[i - 1, j, k - 1, n] +
                        c_arr[i, j - 1, k - 1, n] + c_arr[i - 1, j - 1, k - 1, n]
                )
            end
        end
    end
    return nothing
end

"""
    average_node_to_center!(node_mf, center_mf; is_fake_2d::Bool=false, nghost::Int=0)

Average a node-centered `MultiFab` to a cell-centered `MultiFab`.
"""
function average_node_to_center!(
        node_mf::AMReX.JlMultiFab, center_mf::AMReX.JlMultiFab;
        is_fake_2d::Bool = false, nghost::Int = 0
    )
    AMReX.is_device_accessible(center_mf) && return _gpu_average_node_to_center!(node_mf, center_mf, is_fake_2d, nghost)
    AMReX.set_val!(center_mf, 0.0)
    nc = min(Int(AMReX.n_comp(node_mf)), Int(AMReX.n_comp(center_mf)))

    AMReX.each_fab(center_mf) do mfi, vbx, c_arr
        n_arr = AMReX.array4(node_mf, mfi)
        rx0, ry0, rz0 = AMReX.bounds(vbx)
        rx = (first(rx0) - nghost):(last(rx0) + nghost)
        ry = (first(ry0) - nghost):(last(ry0) + nghost)
        rz = is_fake_2d ? rz0 : ((first(rz0) - nghost):(last(rz0) + nghost))

        if is_fake_2d
            @inbounds for n in 1:nc, k in rz, j in ry, i in rx
                c_arr[i, j, k, n] = 0.25 * (
                    n_arr[i, j, 0, n] + n_arr[i + 1, j, 0, n] +
                        n_arr[i, j + 1, 0, n] + n_arr[i + 1, j + 1, 0, n]
                )
            end
        else
            @inbounds for n in 1:nc, k in rz, j in ry, i in rx
                c_arr[i, j, k, n] = 0.125 * (
                    n_arr[i, j, k, n] + n_arr[i + 1, j, k, n] +
                        n_arr[i, j + 1, k, n] + n_arr[i + 1, j + 1, k, n] +
                        n_arr[i, j, k + 1, n] + n_arr[i + 1, j, k + 1, n] +
                        n_arr[i, j + 1, k + 1, n] + n_arr[i + 1, j + 1, k + 1, n]
                )
            end
        end
    end
    return nothing
end

"""
    smooth_multifab!(mf::AMReX.JlMultiFab, scratch_mf::AMReX.JlMultiFab, geom::AMReX.JlGeometry;
                     di::Int=1, coef::Float64=0.5, is_fake_2d::Bool=false, ndim::Int=3)

Directional binomial smoothing matching `Pic::smooth_multifab`.
"""
function smooth_multifab!(
        mf::AMReX.JlMultiFab, scratch_mf::AMReX.JlMultiFab, geom::AMReX.JlGeometry;
        di::Int = 1, coef::Float64 = 0.5, is_fake_2d::Bool = false, ndim::Int = 3
    )
    AMReX.is_device_accessible(mf) && return _gpu_smooth_multifab!(mf, scratch_mf, geom, di, coef, is_fake_2d, ndim)
    nc = Int(AMReX.n_comp(mf))
    ng = Int(AMReX.n_grow(mf))
    w_self = 1.0 - coef
    w_nei = 0.5 * coef
    max_d = is_fake_2d ? min(ndim, 2) : ndim

    for dir in 1:max_d
        AMReX.copy!(scratch_mf, mf, 0, 0, nc, ng)
        ox = dir == 1 ? di : 0
        oy = dir == 2 ? di : 0
        oz = dir == 3 ? di : 0

        AMReX.each_fab(mf) do mfi, vbx, arr
            tmp = AMReX.array4(scratch_mf, mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for n in 1:nc, k in rz, j in ry, i in rx
                arr[i, j, k, n] = w_self * tmp[i, j, k, n] +
                    w_nei * (
                    tmp[i - ox, j - oy, k - oz, n] +
                        tmp[i + ox, j + oy, k + oz, n]
                )
            end
        end
        AMReX.fill_boundary!(mf, geom)
    end
    return nothing
end

@inline function _in_smooth_dom(
        i::Int, j::Int, k::Int,
        dlo::NTuple{3, Int}, dhi::NTuple{3, Int}, check_dom::NTuple{3, Bool},
    )::Bool
    return (!check_dom[1] || (dlo[1] <= i <= dhi[1])) &&
        (!check_dom[2] || (dlo[2] <= j <= dhi[2])) &&
        (!check_dom[3] || (dlo[3] <= k <= dhi[3]))
end

"""
    smooth_node_masked!(mf, scratch_mf, ns_mf, geom; kwargs...)

Single-pass isotropic zero-flux graph-Laplacian smoother for nodal MultiFabs over unmasked
nodes. Nodes inside `Bit.is_body` (when `use_body=true`) or outside non-periodic level-0
physical bounds `[dlo, dhi]` stay unchanged and carry zero edge flux (`S = Sᵀ`, `S * 1 = 1`).
"""
function smooth_node_masked!(
        mf::AMReX.JlMultiFab, scratch_mf::AMReX.JlMultiFab, ns_mf::AMReX.JliMultiFab,
        geom::AMReX.JlGeometry;
        coef::Float64 = 0.5, is_fake_2d::Bool = false, ndim::Int = 3,
        dlo::NTuple{3, Int} = (1, 1, 1), dhi::NTuple{3, Int} = (0, 0, 0),
        check_dom::NTuple{3, Bool} = (false, false, false), use_body::Bool = false,
    )
    AMReX.is_device_accessible(mf) && return _gpu_smooth_node_masked!(
        mf, scratch_mf, ns_mf, geom, coef, is_fake_2d, ndim, dlo, dhi, check_dom, use_body,
    )
    nc = Int(AMReX.n_comp(mf))
    ng = Int(AMReX.n_grow(mf))
    max_d = max(1, is_fake_2d ? min(ndim, 2) : ndim)
    use_y = max_d >= 2
    use_z = max_d >= 3
    w_nei = 0.5 * coef / max_d

    AMReX.copy!(scratch_mf, mf, 0, 0, nc, ng)
    AMReX.each_fab(mf) do mfi, vbx, arr
        tmp = AMReX.array4(scratch_mf, mfi)
        ns_arr = AMReX.iarray4(ns_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            valid_c = (!use_body || !Bit.is_body(ns_arr[i, j, k, 1])) &&
                _in_smooth_dom(i, j, k, dlo, dhi, check_dom)
            if !valid_c
                for n in 1:nc
                    arr[i, j, k, n] = tmp[i, j, k, n]
                end
                continue
            end
            vx_m = (!use_body || !Bit.is_body(ns_arr[i - 1, j, k, 1])) &&
                _in_smooth_dom(i - 1, j, k, dlo, dhi, check_dom)
            vx_p = (!use_body || !Bit.is_body(ns_arr[i + 1, j, k, 1])) &&
                _in_smooth_dom(i + 1, j, k, dlo, dhi, check_dom)
            vy_m = use_y && (!use_body || !Bit.is_body(ns_arr[i, j - 1, k, 1])) &&
                _in_smooth_dom(i, j - 1, k, dlo, dhi, check_dom)
            vy_p = use_y && (!use_body || !Bit.is_body(ns_arr[i, j + 1, k, 1])) &&
                _in_smooth_dom(i, j + 1, k, dlo, dhi, check_dom)
            vz_m = use_z && (!use_body || !Bit.is_body(ns_arr[i, j, k - 1, 1])) &&
                _in_smooth_dom(i, j, k - 1, dlo, dhi, check_dom)
            vz_p = use_z && (!use_body || !Bit.is_body(ns_arr[i, j, k + 1, 1])) &&
                _in_smooth_dom(i, j, k + 1, dlo, dhi, check_dom)
            n_valid = Int(vx_m) + Int(vx_p) + Int(vy_m) + Int(vy_p) + Int(vz_m) + Int(vz_p)
            w_self = 1.0 - n_valid * w_nei
            for n in 1:nc
                s_nei = (vx_m ? tmp[i - 1, j, k, n] : 0.0) +
                    (vx_p ? tmp[i + 1, j, k, n] : 0.0)
                if use_y
                    s_nei += (vy_m ? tmp[i, j - 1, k, n] : 0.0) +
                        (vy_p ? tmp[i, j + 1, k, n] : 0.0)
                end
                if use_z
                    s_nei += (vz_m ? tmp[i, j, k - 1, n] : 0.0) +
                        (vz_p ? tmp[i, j, k + 1, n] : 0.0)
                end
                arr[i, j, k, n] = w_self * tmp[i, j, k, n] + w_nei * s_nei
            end
        end
    end
    AMReX.fill_boundary!(mf, geom)
    return nothing
end

# ---------------------------------------------------------------------------
# MUSCL Slope Limiters for Upwind Dissipation & Pe Advection (PicUpwind.h)
# ---------------------------------------------------------------------------
"""
    muscl_slope(lim_type::Int, dL::Float64, dR::Float64) -> Float64

Evaluate limited 2nd-order MUSCL slope from left difference `dL` and right difference `dR`
(`lim_type == 1`: minmod, `2`: van Leer, `3`: monotonized central).
"""
@inline function muscl_slope(lim_type::Int, dL::T, dR::T)::T where {T <: AbstractFloat}
    z0 = zero(T)
    if lim_type == 0 || dL * dR <= z0
        return z0
    elseif lim_type == 1 # minmod
        return dL > z0 ? min(dL, dR) : max(dL, dR)
    elseif lim_type == 2 # van Leer
        return T(2) * dL * dR / (dL + dR)
    elseif lim_type == 3 # monotonized central (MC)
        c = T(0.5) * (dL + dR)
        s = dL > z0 ? one(T) : -one(T)
        return s * min(T(2) * abs(dL), min(T(2) * abs(dR), abs(c)))
    end
    return z0
end
