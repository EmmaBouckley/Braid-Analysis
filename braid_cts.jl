# this script calculate fine time braid analytics for strain, angle, lengthscales, buoyancy and velocity gradients, and Ri

using Oceananigans, JLD2, Polynomials, Interpolations, Optim, SpecialFunctions, Statistics, LaTeXStrings, Base.Threads, QuadGK, LsqFit,Trapz
include("/work/hdd/bexr/ebouckley/code/ddz.jl")
include("/work/hdd/bexr/ebouckley/code/ddz_nonuni.jl")
include("/work/hdd/bexr/ebouckley/code/parse_filename_params.jl")
include("/work/hdd/bexr/ebouckley/code/braid_location.jl")
include("/work/hdd/bexr/ebouckley/code/braid_field.jl")

base_path =  "/example/base/path/"
filename ="KH_20260228_Re=1.0e+06_Ri=0.15_Pr=1_Lz=20_Nx=8000_Nz=8000_efgm=1.0e-04_enoise=1.0e-20_T=70"

params = parse_filename_params(filename);
#assign to variables in current scope
@eval begin
    $(Expr(:block, [:(global $(k) = $(v)) for (k, v) in params]...))
end
@show Re, Ri, Nx, Nz, Lz,T

file_xz = jldopen(base_path*filename * ".jld2")
iterations = parse.(Int, keys(file_xz["timeseries/t"]));
times_group = file_xz["timeseries/t"]
iterations = parse.(Int, keys(times_group))

# Set target t range
tfinal = 107
idx = 1:2:21
Nt = length(idx);

# Load the grid
grid = file_xz["grid"]
Hx = grid["Hx"] # to remove halo points
Hz = grid["Hz"]
xb = grid["xᶜᵃᵃ"][(Hz+1):(end-Hz)]
xw = grid["xᶠᵃᵃ"][(Hz+1):(end-Hz)] 
zb = grid["z"]["cᵃᵃᶜ"][(Hz+1):(end-Hz)] 
zw = grid["z"]["cᵃᵃᶠ"][(Hz+1):(end-Hz)] 

uxz_list = [file_xz["timeseries/u/$(iterations[ii])"][:, 1, :] for ii in idx];
wxz_list = [file_xz["timeseries/w/$(iterations[ii])"][:, 1, :] for ii in idx];
bxz_list = [file_xz["timeseries/b/$(iterations[ii])"][:, 1, :] for ii in idx];
t_list   = [file_xz["timeseries/t/$(iterations[ii])"] for ii in idx];
close(file_xz)

Lx = xb[end]-xb[1];
Nx = length(xb);

# x subdomain for locating the braid
lb = Int(floor(1*Nx/4));
ub = Int(floor(3*Nx/4));
X = xb[lb:ub];
NX = length(X);

# x subdomain for braid analytics, downsample for speed
lb2 = Int(floor(NX/4));
ub2 = Int(floor(3*NX/4));
downsamp_idx = floor.(Int,range(lb2,ub2,40));
x2 = X[downsamp_idx];
Nx2 = length(x2);

# set up cross-braid coordinate
dz = diff(zb)
midpoint = searchsortedlast(zb,0);
Nzprime = floor(Int,Lz/(4*dz[midpoint]));
zprime = LinRange(-Lz/8, Lz/8, Ns);
midpoint = searchsortedlast(zprime,0)

ϕ = zeros(Nt);
gamma = zeros(Nt);
E = zeros(Nt);
Ri_g = zeros(Nt); 
maxdbds = zeros(Nt);
maxduds = zeros(Nt);
pert_E = zeros(Nt);
bp_mean = zeros(Ns,Nt);
up_mean = zeros(Ns,Nt);

# Calculate initial background KE
integrand(z) = (1 + Ri^2) / 2 * tanh(z)^2*Lx
background_E, err = quadgk(integrand, -Lz/2, Lz/2)
dx = diff(xb);
dz = diff(zb);
Δx = [dx; dx[end]]; 
Δz = [dz; dz[end]];
area_matrix = Δx * Δz';

Threads.@threads for k in 1:Nt
    ii = idx[k]
    iter = iterations[ii]
    @info "Calculating frame $k from iteration $iter..."

    u_xz = uxz_list[k];
    w_xz = wxz_list[k];
    b_xz = bxz_list[k];
    
    w_centre = 0.5 * (w_xz[:, 1:end-1] + w_xz[:, 2:end]);
    t = t_list[k];
    
    # perturbation energy
    energy_density = 1/2*(u_xz.^2+w_centre.^2+b_xz.^2);
    E[k] = sum(energy_density .* area_matrix)-background_E;

    # Locate braid
    D1 = ddz_nonuni(zb);
    dbdz = (D1*b_xz')';
    dbdz = dbdz[lb:ub,:];
    z_m, z_f = braid_loc(dbdz, X, zb);
    
    # Construct braid field
    b_perp_mean, u_perp_mean, w_perp_mean, u_perp, w_perp, b_perp,phi = braid_field(X,x2, z_f, Nx2, Ns, zprime, b_xz, u_xz, w_xz,downsamp_idx);
    
    ϕ[k] = phi
    bp_mean[:,k] = b_perp_mean
    up_mean[:,k] = u_perp_mean
    
    # find strain
    p = fit(vec(zprime), vec(w_perp_mean), 3)
    w_fit = p.(zprime)
    gamma[k] = coeffs(p)[2]
    
    D3 = ddz(vec(s))
    dbp_ds = D3*vec(b_perp_mean)*cos(ϕ[k])
    dup_ds = D3*vec(u_perp_mean)
    
    db_ds = (D3*b_perp')'*cos(ϕ[k])
    du_ds = (D3*u_perp')'
    maxdbds[k] = maximum(abs.(dbp_ds))
    maxduds[k] = maximum(abs.(du_ds))
 
    Ri_g[k] = dbp_ds[midpoint]./(dup_ds[midpoint])^2
end

@save base_path*filename*"_braid_cts" Nx ϕ gamma E t_list zprime Ri_g x2 maxdbds maxduds bp_mean up_mean
