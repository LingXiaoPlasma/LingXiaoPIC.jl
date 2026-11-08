# # Planetary Magnetosphere, Intrinsic Field & Exosphere Interaction
#
# This showcase demonstrates **FLEKS.jl**'s space-physics modeling stack in physical
# planetary coordinates ([`PlanetaryUnits`](@ref)):
#
# 1. **Unitful Planetary Configuration**: Expressing all domain bounds, plasma parameters,
#    magnetic fields, and neutral exosphere profiles in physical units (`km`, `nT`, `cm^-3`,
#    `km/s`, `eV`, `K`).
# 2. **Static Curl-Free Intrinsic Field ($\mathbf{B}_0$)**: Superposing an analytic planetary
#    dipole ([`DipoleField`](@ref)) with crustal spherical harmonics ([`CrustalField`](@ref))
#    that enter the Lorentz push and generalized Ohm's law without suffering numerical diffusion.
# 3. **Internal Spherical Obstacle**: Configuring `use_body = true` with `BODY_CONDUCTING` and
#    particle absorption (`absorb_at_body = true`) to form a compressed dayside magnetosheath,
#    deflected flank flows, and a depleted downstream planetary wake cavity.
# 4. **Neutral Corona & Ionospheric Reactions**: Coupling an exponential neutral oxygen corona
#    with Chapman optical-depth EUV attenuation ([`exosphere`](@ref)), photo-ionization,
#    charge exchange, and source-particle injection ([`ReactionSet`](@ref)).
#
# Run standalone via:
# ```bash
# julia --project=docs examples/04_planetary_interaction.jl
# ```

using AMReX
using FLEKS
using Unitful
using UniformStreamlines
using CairoMakie
using Printf
using Random

!AMReX.amrex_initialized() && AMReX.amrex_init(false)

# ## 1. Planetary Unit System & Domain with Internal Body
#
# We adopt a Mercury/Mars-scale planetary radius $R_p = 2500\text{ km}$ as the unit length
# via [`PlanetaryUnits`](@ref) (with kinetic ion inertial scale factor `scaling = 4.0`),
# domain $[-2.5 R_p, 3.5 R_p] \times [-3.0 R_p, 3.0 R_p]$, and an absorbing spherical body
# of radius $R_{\text{body}} = 1.0 R_p$ at the origin:

R_p = 2500.0u"km"
us  = PlanetaryUnits(R_p; c=3000.0u"km/s", scaling=4.0)

dom = Domain(
    lo          = (-2.5R_p, -3.0R_p, -0.5R_p),
    hi          = ( 3.5R_p,  3.0R_p,  0.5R_p),
    n_cells     = (48, 48, 1),
    periodic    = (true, true, true),
    body_radius = 1.0R_p,
)
grid = FLEKSGrid(us, dom)

# ## 2. Intrinsic Dipole + Crustal Anomaly Field
#
# We orient the planetary dipole axis in the $(x, y)$ simulation plane (`theta_deg = 90.0, phi_deg = 90.0`,
# representing a noon-midnight meridional cross-section with equatorial strength $B_{\text{eq}} = 35\text{ nT}$)
# superposed with a degree-2 crustal anomaly loaded from the test coefficient table:

crustal_file = joinpath(pkgdir(FLEKS), "test", "data", "crustal_nm2.txt")
b0_field = intrinsic_field(us;
    dipole  = DipoleField(B_eq=35.0u"nT", r_ref=R_p, theta_deg=90.0, phi_deg=90.0),
    crustal = CrustalField(crustal_file, 2; r_planet=R_p),
)

# ## 3. Solar Wind H⁺ & Planetary Pickup O⁺ with Exosphere Reactions
#
# We define two kinetic ion species: streaming solar wind protons ($\text{H}^+$ at $360\text{ km/s}$
# in the $+x$ direction) and planetary heavy pickup ions ($\text{O}^+$) produced by
# photo-ionization and charge exchange in the dayside neutral corona:

sw_H = Species(
    name        = "H+",
    charge      = 1.0,
    mass        = 1.0u"u",
    n           = 12.0u"cm^-3",
    velocity    = (360.0u"km/s", 0.0u"km/s", 0.0u"km/s"),
    temperature = 10.0u"eV",
    ppc         = (3, 3, 1),
)

planet_O = Species(
    name        = "O+",
    charge      = 1.0,
    mass        = 16.0u"u",
    n           = 0.1u"cm^-3",
    velocity    = (0.0u"km/s", 0.0u"km/s", 0.0u"km/s"),
    temperature = 2.0u"eV",
    ppc         = (1, 1, 1),
)

h_opts = HybridOptions(
    Te               = 10.0u"eV",
    use_hall         = true,
    use_rk4          = true,
    n_subcycle       = 4,
    use_upwind       = true,
    smooth_moments   = true,
    n_smooth_moments = 2,
    smooth_E         = true,
    n_smooth_E       = 1,
    eta_resistivity  = 0.02,
)

b_imf = to_code(us, :magnetic_field, 12.0u"nT")
fbc = FieldBCConfig(
    body_mode = BODY_CONDUCTING,
    B_body    = (0.0, b_imf, 0.0),
)

sim = HybridSimulation(
    grid, [sw_H, planet_O];
    units           = us,
    options         = h_opts,
    intrinsic_field = b0_field,
    field_bc        = fbc,
    part_bc         = ParticleBCConfig(absorb_at_body=true),
)

init_particles_maxwellian!(sim.species[1], grid; rng=MersenneTwister(401))
init_particles_maxwellian!(sim.species[2], grid; rng=MersenneTwister(402))
init_hybrid_fields!(sim; B_fn=(x, y, z) -> (0.0, b_imf, 0.0))
project_conducting_body_B!(grid, 0, sim.center_B[1], sim.b0.center_B0[1])

# Next, build the neutral oxygen exosphere with optical-depth EUV attenuation (sunlight arriving
# from $-x$) and assemble the [`ReactionSet`](@ref):

exo = exosphere(us;
    planet_radius = R_p,
    components = [
        NeutralComponent(
            profile = :exponential,
            n0      = 2e12u"m^-3",
            H       = 400.0u"km",
            T       = 500.0u"K",
            name    = "O"
        )
    ],
    optical_depth = OpticalDepth(
        us;
        cross_sections = [1e-16u"m^2"],
        solar_dir      = (-1.0, 0.0, 0.0),
        chapman        = true,
    )
)

rs = ReactionSet(us, sim;
    exosphere         = exo,
    component_species = [2], # Photo-ions populate species 2 (O+)
    photo_rates       = [5e-4u"s^-1"],
    cx_cross_sections = fill(1e-19u"m^2", 1, 2),
    source_particles  = SourceParticles(ppc=(1, 1, 1), min_weight_ratio=0.1),
);

# ## 4. Time Integration over Solar-Wind Advection Across the Magnetosphere
#
# We advance the coupled Hybrid-PIC + Exosphere/Reaction system via [`step_with_reactions!`](@ref)
# for $65$ steps ($\Delta t = 0.08 R_p/c_0$, total $t = 5.2 R_p/c_0 \approx 4.33\text{ s}$)
# so that the streaming solar wind compresses the dayside magnetosphere ($x < 0$), piles up
# in a bow-shock/magnetosheath arc ahead of the magnetopause, and carves an asymmetric
# plasma wake cavity and stretched magnetotail downstream ($x > 0$):

dt_code = 0.08
nsteps = 65
for step in 1:nsteps
    step_with_reactions!(sim, rs, dt_code)
end
sum_all_species_moments!(sim)

t_phys_s = to_physical(us, :time, sim.time, u"s")
n_H = AMReX.total_number_of_particles(sim.species[1].pc)
n_O = AMReX.total_number_of_particles(sim.species[2].pc)
@printf("Planetary run at t = %.2f (%s): N(H+) = %d, N(O+) = %d\n",
        sim.time, string(round(typeof(1.0u"s"), t_phys_s; digits=2)), n_H, n_O)

# ## 5. Visualization with `UniformStreamlines.jl` in Planetary Radii ($x / R_p, y / R_p$)
#
# We convert the proton number density and total magnetic field $|\mathbf{B}_0 + \mathbf{B}_1|$
# back to physical units ($\text{cm}^{-3}$ and $\text{nT}$) outside the planetary obstacle
# ($r \ge 1 R_p$) and trace evenly-spaced magnetic field lines with `UniformStreamlines`:

(xr_n, yr_n), n_att_2d = extract_level_grid_data(grid, rs.neu[1]; comp=2)
(_, _),       rho_H_2d = extract_level_grid_data(grid, sim.node_plasma[1][1]; comp=iRho_)

b_tot_mf = lorentz_node_B(sim)
(_, _), bx_tot = extract_level_grid_data(grid, b_tot_mf[1]; comp=1)
(_, _), by_tot = extract_level_grid_data(grid, b_tot_mf[1]; comp=2)
(_, _), bz_tot = extract_level_grid_data(grid, b_tot_mf[1]; comp=3)
bmag_tot = sqrt.(bx_tot .^ 2 .+ by_tot .^ 2 .+ bz_tot .^ 2)

# Convert code-unit density and magnetic field to physical units (cm^-3 and nT)
n_H_cm3 = ustrip.(u"cm^-3", to_physical.(Ref(us), :number_density, rho_H_2d, Ref(u"cm^-3")))
bmag_nT = ustrip.(u"nT",    to_physical.(Ref(us), :magnetic_field, bmag_tot, Ref(u"nT")))

# Mask the interior of the planetary obstacle (r < 0.95 R_p) so the 1/r³ dipole singularity
# at the origin does not dominate the exterior magnetospheric color scale
bmag_ext_nT = copy(bmag_nT)
for (j, y) in enumerate(yr_n), (i, x) in enumerate(xr_n)
    if hypot(x, y) < 0.95
        bmag_ext_nT[i, j] = NaN
    end
end

str_B = evenstream(collect(xr_n), collect(yr_n), bx_tot, by_tot; min_density=1.2, max_density=2.2)

theta_circ = range(0, 2π; length=120)
body_x = cos.(theta_circ)
body_y = sin.(theta_circ)

fig = Figure(size=(1360, 440), fontsize=16)

t_pl_str = @sprintf("%.1f", ustrip(u"s", t_phys_s))

ax1 = Axis(fig[1, 1],
    title     = L"(a) Attenuated Corona $\langle n_{\mathrm{O}} \cdot e^{-\tau} \rangle$",
    titlesize = 17,
    xlabel    = L"x / R_p",
    ylabel    = L"y / R_p",
    aspect    = DataAspect()
)
hm1 = heatmap!(ax1, collect(xr_n), collect(yr_n), log10.(max.(n_att_2d, 1e-8)); colormap=:viridis)
poly!(ax1, Point2f.(body_x, body_y); color=(:black, 0.75), strokecolor=:white, strokewidth=2.0)
Colorbar(fig[1, 2], hm1; label=L"\log_{10}(n_{\mathrm{O}} \cdot e^{-\tau})\;\mathrm{[code]}",
         height=@lift(Fixed(widths($(ax1.scene.viewport))[2])))

ax2 = Axis(fig[1, 3],
    title     = L"(b) $\mathrm{H}^+$ Density & Wake ($t = %$(t_pl_str)\;\mathrm{s}$)",
    titlesize = 17,
    xlabel    = L"x / R_p",
    ylabel    = L"y / R_p",
    aspect    = DataAspect()
)
hm2 = heatmap!(ax2, collect(xr_n), collect(yr_n), n_H_cm3; colormap=:plasma)
poly!(ax2, Point2f.(body_x, body_y); color=(:black, 0.85), strokecolor=:white, strokewidth=2.0)
Colorbar(fig[1, 4], hm2; label=L"n(\mathrm{H}^+)\;[\mathrm{cm}^{-3}]",
         height=@lift(Fixed(widths($(ax2.scene.viewport))[2])))

ax3 = Axis(fig[1, 5],
    title     = L"(c) Compressed $|\mathbf{B}_{\mathrm{tot}}|$ & Draping",
    titlesize = 17,
    xlabel    = L"x / R_p",
    ylabel    = L"y / R_p",
    aspect    = DataAspect()
)
hm3 = heatmap!(ax3, collect(xr_n), collect(yr_n), log10.(max.(bmag_ext_nT, 1.0));
               colormap=:magma, nan_color=:black)
streamlines!(ax3, str_B; color=(:white, 0.85), linewidth=1.6, with_arrows=true, markersize=10)
poly!(ax3, Point2f.(body_x, body_y); color=(:gray15, 0.95), strokecolor=:cyan, strokewidth=2.0)
Colorbar(fig[1, 6], hm3; label=L"\log_{10}(|\mathbf{B}_{\mathrm{tot}}|\;[\mathrm{nT}])",
         height=@lift(Fixed(widths($(ax3.scene.viewport))[2])))

for col in (1, 3, 5)
    colsize!(fig.layout, col, Aspect(1, 1.0))
end
resize_to_layout!(fig)

if abspath(PROGRAM_FILE) == @__FILE__
    GC.gc()
    AMReX.amrex_finalize()
end

fig
