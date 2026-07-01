# braid_loc
"""
    braid_loc(dbdz::Matrix, X::Array, zb::Array) -> (zm:: Array, z_f::Array)

"""
function braid_loc(dbdz::Matrix, X, zb::Vector)
    NX = length(X)
    z_m = zeros(NX)
    for i in 1:NX
        max_idx = argmax(dbdz[i,:])

        # error handling
        if max_idx ==1
            max_idx=2
        elseif max_idx==length(zb)
            max_idx=length(zb)-1
        end

        x = [zb[max_idx-1], zb[max_idx], zb[max_idx+1]]
        y = [dbdz[i,max_idx-1], dbdz[i,max_idx], dbdz[i,max_idx+1]]

        p = fit(x, y, 2)
        a, b, c_coeff = coeffs(p) 
        z_m[i] = -b / (2c_coeff)
        z_m[i] = zb[max_idx]
    end

    # fit z_m to a cubic
    p = fit(X, z_m, 3)
    z_f = p.(X)
    return z_m, z_f
end