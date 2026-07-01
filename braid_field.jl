"""
    braid_field(X::Array, z_f::Array, Nx2::Int, Nzprime::Int, zprime::Array) -> (b_perp_mean::Array, u_perp_mean::Array, w_perp_mean::Array)
"""
function braid_field(X, x2, z_f, Nx2, Nzprime, zprime, b_xz, u_xz, w_xz, downsamp_idx)
    D2 = ddz(X)
    ϕ = mean(atan.(D2*z_f))

    b_perp = zeros(Nx2,Nzprime)
    u_perp = zeros(Nx2,Nzprime)
    w_perp = zeros(Nx2,Nzprime)
    @inbounds @simd for i in 1:Nx2
        # find perpenidcular line at equal spaced points
        x_perp = x2[i].-zprime.*sin(ϕ)
        z_perp = z_f[downsamp_idx[i]].+zprime.*cos(ϕ)

        itp_b = interpolate((xb, zb),b_xz, Gridded(Linear()))
        itp_u = interpolate((xb, zb),u_xz, Gridded(Linear()))
        itp_w = interpolate((xw, zw),w_xz, Gridded(Linear()))  
        @inbounds @simd for j in 1:Ns
            b_perp[i,j] = itp_b(x_perp[j], z_perp[j])
            u = itp_u(x_perp[j], z_perp[j])
            w = itp_w(x_perp[j], z_perp[j])
            u_perp[i,j] = u*cos(ϕ)+w*sin(ϕ)
            w_perp[i,j] = -u*sin(ϕ)+w*cos(ϕ)
        end
    end
    b_perp_mean = mean(b_perp,dims=1)
    u_perp_mean = mean(u_perp,dims=1)
    w_perp_mean = mean(w_perp,dims=1)
    return b_perp_mean, u_perp_mean, w_perp_mean, u_perp, w_perp, b_perp, ϕ
end