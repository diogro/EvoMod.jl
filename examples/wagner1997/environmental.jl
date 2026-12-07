# Environmental canalization: parts A1 to A4 of the reproduction of Wagner,
# Booth & Bagheri-Chaichian (1997, Evolution 51:329-347), with part A2 from
# Gavrilets & Hastings (1994, Evolution 48:1478-1486).
#
# The papers derive these results analytically and never simulate them. Each
# part below measures the selection on a canalizing allele (or the change in
# the variance components) in EvoMod.Sim and compares it with the analytical
# prediction.
#
#   A1  a pure modifier of Ve: s and hs against k (wagner1997 p. 333, eqs. 7-9)
#   A2  the polygenic sensitivity model z = g + gamma tau (gavrilets1994
#       eqs. 3-6, 13, 16-17, Fig. 1A), and the long-run decline of Ve
#   A3  canalization limit from a direct effect delta (wagner1997 p. 333, eq. 10)
#   A4  canalization limit from deleterious pleiotropy (wagner1997 p. 334, eqs. 13-14)
#
# Run from the EvoMod.jl folder:
#   julia -t 4 --project=examples/wagner1997 examples/wagner1997/environmental.jl [--full]
#
# Measuring selection. Parts A1, A3 and A4 run ONE generation of selection and
# Wright-Fisher reproduction from a population built with a known frequency of
# the canalizing allele b, many times, and record the change in frequency of b.
# With genotype mean fitnesses w_BB, w_Bb, w_bb and random mating,
#     Delta p = p q [p (w_bb - w_Bb) + q (w_Bb - w_BB)] / wbar.
# Two starting designs isolate the two coefficients of the paper's eq. 9:
#   :hwe  p = 1/2 in Hardy-Weinberg proportions. Then
#         Delta p = (p q / 2) (w_bb - w_BB) / wbar, so 2 Delta p / (p q)
#         estimates s_b = (w_bb - w_BB) / wbar.
#   :het  a fraction H of the population is Bb and the rest BB (no bb), so
#         p = H / 2 and Delta p = p (1 - H) (w_Bb - w_BB) / wbar, and
#         Delta p / (p (1 - H)) estimates hs_b = (w_Bb - w_BB) / wbar, the
#         heterozygote coefficient on which the invasion conditions of A3 and
#         A4 are written ("a necessary requirement for b to invade", p. 333).
# The trait has no genetic variance in A3 and A4 (and in one of the two A1
# series), so the genotype fitnesses do not depend on the frequency of b and
# the BB genotype sits exactly at the optimum, as the paper assumes.

include("common.jl")
using DataFrames, DelimitedFiles, CairoMakie, LinearAlgebra, Printf

mkpath(OUTPUT)
const T_START = time()

const N = 20_000                    # individuals in the one-generation runs of A2 to A4
const NEVER = 10^9                  # record_every: record only the starting population

# ---- Shared helpers -------------------------------------------------------------------

"Write a DataFrame as CSV in OUTPUT."
function write_csv(name, df)
    open(joinpath(OUTPUT, name), "w") do io
        writedlm(io, permutedims(names(df)), ',')
        writedlm(io, Matrix(df), ',')
    end
end

"""
Exact mean fitness, under w(z) = exp(-k z^2), of a genotype class whose
phenotypes are normal with mean mu and variance V:
    E[exp(-k z^2)] = (1 + 2 k V)^(-1/2) exp(-k mu^2 / (1 + 2 k V)).
(Integrate the Gaussian fitness against the normal density; the paper's
quadratic version is 1 - k (V + mu^2), wagner1997 p. 333.)
"""
gauss_w(k, V, mu = 0.0) = exp(-k * mu^2 / (1 + 2k * V)) / sqrt(1 + 2k * V)

"""
Put the canalizing allele (value `bval`, the other allele 0) at the locus in
genome columns `col` and `col + 1`.
`design = :hwe`: exactly round(2 n x) b alleles in random positions (p = x,
Hardy-Weinberg proportions up to sampling). `design = :het`: exactly
round(n x) heterozygotes, all others BB (p = x / 2).
"""
function place_b!(g, col, bval, design, x)
    n = size(g, 3)
    if design == :hwe
        nb = round(Int, 2n * x)
        alleles = shuffle!([fill(bval, nb); zeros(2n - nb)])
        g[1, col, :] = alleles[1:2:end]
        g[1, col + 1, :] = alleles[2:2:end]
    else
        g[1, col, :] .= 0.0
        g[1, col + 1, :] .= 0.0
        g[1, col, randperm(n)[1:round(Int, n * x)]] .= bval
    end
    g
end

"Frequency of the allele with value `bval` at the locus in columns `col`, `col + 1`."
freq_b(g, col, bval) = count(==(bval), view(g, 1, col:(col + 1), :)) / (2 * size(g, 3))

"""
Selection estimate from one generation, for the two designs (see the top of
the file): s_b for :hwe, hs_b for :het.
"""
function estimate(design, p0, p1, x)
    design == :hwe ? 2 * (p1 - p0) / (p0 * (1 - p0)) : (p1 - p0) / (p0 * (1 - x))
end

"Mean, standard error and number of replicates of a vector."
summ(v) = (m = mean_se(v); (mean = m[1], se = m[2], reps = length(v)))

"Weighted least-squares line y = b0 + b1 x; returns the root -b0/b1 and its delta-method SE."
function root_of_line(x, y, se)
    X = [ones(length(x)) x]
    W = Diagonal(1 ./ se .^ 2)
    V = inv(X' * W * X)
    b = V * X' * W * y
    r = -b[1] / b[2]
    grad = [-1 / b[2], b[1] / b[2]^2]
    r, sqrt(grad' * V * grad)
end

# ==== A1. A pure modifier of the environmental variance ======================================
#
# wagner1997 p. 333, eq. 7: Ve(BB) = Ve, Ve(Bb) = d_Bb Ve, Ve(bb) = d_bb Ve.
# Model: additive trait (2 loci, no mutation) plus one variance_control locus
# with exponential scale, dominance 0.5, no mutation. The control value m is
# the sum of the two allele values, the environmental variance is
# env_sd^2 exp(m): allele B = 0, allele b = a < 0 give d_Bb = exp(a),
# d_bb = exp(2a).
#
# Predictions for the two estimated coefficients:
#  (i) the paper's quadratic approximation (text after eq. 9, p. 333):
#      s_b = k Ve (1 - d_bb), hs_b = k Ve (1 - d_Bb), the same for any Vg.
#  (ii) exact for Gaussian fitness exp(-k z^2): a B-locus genotype x has
#      phenotypes N(0, V_x) with V_x = Vg + Ve d_x (d_BB = 1), hence mean
#      fitness w_x = (1 + 2 k V_x)^(-1/2) (gauss_w above). Under random mating
#      Delta p = p q [p (w_bb - w_Bb) + q (w_Bb - w_BB)] / wbar, so
#      s_b = (w_bb - w_BB) / wbar with wbar = (w_BB + 2 w_Bb + w_bb) / 4 at p = 1/2,
#      hs_b = (w_Bb - w_BB) / wbar with wbar = H w_Bb + (1 - H) w_BB (:het design).
#      This depends on Vg, unlike (i). For small k, w_x ~ 1 - k V_x and
#      (ii) reduces to (i): s_b proportional to k.
# Two series: Vg = 0 (the trait loci carry no variance) and Vg = 1 (normal
# allele values at linkage equilibrium, so g is exactly normal). Each run
# is one generation, so Vg is the constructed value when selection acts.

const A1_VE = 1.0
const A1_A = log(0.5) / 2          # d_Bb = exp(a) = 0.707, d_bb = exp(2a) = 0.5
const A1_K = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
const A1_VG = [0.0, 1.0]
const A1_H = 0.5                   # heterozygote fraction of the :het design
const A1_REPS = FULL ? 4800 : 1200
const A1_LT = 2                    # trait loci
# Smaller populations than the other parts: with variance_control loci,
# EvoMod.Sim's record of the starting population costs O(n^2) (see the
# report), so many runs of 2500 are cheaper than fewer runs of 20000 for the
# same standard error (which depends on runs x n).
const A1_N = 2500

function a1_predict(k, Vg, design)
    dBb, dbb = exp(A1_A), exp(2A1_A)
    wBB, wBb, wbb = gauss_w(k, Vg + A1_VE), gauss_w(k, Vg + A1_VE * dBb), gauss_w(k, Vg + A1_VE * dbb)
    if design == :hwe
        quad = k * A1_VE * (1 - dbb)
        exact = (wbb - wBB) / ((wBB + 2wBb + wbb) / 4)
    else
        quad = k * A1_VE * (1 - dBb)
        exact = (wBb - wBB) / (A1_H * wBb + (1 - A1_H) * wBB)
    end
    quad, exact
end

const A1_MODEL = evomod_model(additive(A1_LT, 1), mutation(0.0, 0.1); env_sd = sqrt(A1_VE),
                              environment = variance_control(1; scale = :exponential, rate = 0.0, sd = 0.0))

function a1_run(k, Vg, design, seed)
    Random.seed!(seed)
    g = zeros(1, 2A1_LT + 2, A1_N)
    g[1, 1:2A1_LT, :] = sqrt(Vg / (2A1_LT)) .* randn(2A1_LT, A1_N)   # Vg = sum of 2 L allele variances
    col = 2A1_LT + 1
    x = design == :hwe ? 0.5 : A1_H
    place_b!(g, col, A1_A, design, x)
    p0 = freq_b(g, col, A1_A)
    pop = evolve(A1_MODEL, selection(1, k); n = A1_N, initial = g, record_every = NEVER)
    estimate(design, p0, freq_b(pop.genomes, col, A1_A), x)
end

println("A1: pure modifier of Ve, $(A1_REPS) one-generation runs of $(A1_N) per point"); flush(stdout)
a1 = DataFrame()
let point = 0
    for design in (:hwe, :het), Vg in A1_VG, k in A1_K
        point += 1
        est = Float64.(replicates(s -> a1_run(k, Vg, design, s), 100_000 + 10_000 * point .+ (1:A1_REPS)))
        quad, exact = a1_predict(k, Vg, design)
        r = summ(est)
        push!(a1, (coefficient = design == :hwe ? "s_b" : "hs_b", Vg = Vg, k = k, sim = r.mean,
                   se = r.se, reps = r.reps, quadratic = quad, exact = exact,
                   z_exact = (r.mean - exact) / r.se, z_quadratic = (r.mean - quad) / r.se))
    end
end
write_csv("environmental_A1.csv", a1)
@printf("  A1 overall: sum of z(exact)^2 = %.1f over %d points; sum of z(paper)^2 = %.0f\n",
        sum(abs2, a1.z_exact), nrow(a1), sum(abs2, a1.z_quadratic))
for r in eachrow(a1)
    @printf("  %-4s Vg=%.0f k=%-5g sim %.5f +- %.5f  quadratic %.5f  exact %.5f  z(exact) %+.2f\n",
            r.coefficient, r.Vg, r.k, r.sim, r.se, r.quadratic, r.exact, r.z_exact)
end

let fig = Figure(size = (1000, 430))
    kk = 10 .^ range(log10(0.008), log10(6), length = 200)
    colors = Dict(0.0 => :steelblue, 1.0 => :darkorange)
    for (j, (coef, design, dname)) in enumerate((("s_b", :hwe, "bb"), ("hs_b", :het, "Bb")))
        dval = design == :hwe ? exp(2A1_A) : exp(A1_A)
        ax = Axis(fig[1, j]; xscale = log10,
                  xlabel = "strength of stabilizing selection k (fitness exp(-k z²))",
                  ylabel = "$(coef == "s_b" ? "s" : "hs") / (k Ve)",
                  title = "$(coef == "s_b" ? "Homozygote" : "Heterozygote") coefficient, d_$dname = $(round(dval, digits = 3))")
        lines!(ax, kk, [a1_predict(k, 0.0, design)[1] / (k * A1_VE) for k in kk]; color = :black,
               linewidth = 2, label = "paper, quadratic: Ve (1 - d)")
        for Vg in A1_VG
            lines!(ax, kk, [a1_predict(k, Vg, design)[2] / (k * A1_VE) for k in kk]; color = colors[Vg],
                   linestyle = :dash, label = "exact Gaussian, Vg = $(Int(Vg))")
            d = a1[(a1.coefficient .== coef) .& (a1.Vg .== Vg), :]
            errorbars!(ax, d.k, d.sim ./ d.k, 2 .* d.se ./ d.k; color = colors[Vg], whiskerwidth = 6)
            scatter!(ax, d.k, d.sim ./ d.k; color = colors[Vg], label = "simulated, Vg = $(Int(Vg))")
        end
        j == 1 && axislegend(ax; position = :lb, framevisible = false, labelsize = 11)
    end
    Label(fig[0, :], "A1. Selection on a pure modifier of Ve (Ve = 1), one generation, N = $(A1_N), ±2 SE";
          fontsize = 15)
    save(joinpath(OUTPUT, "environmental_A1.png"), fig)
end
@printf("A1 done at %.0f s\n\n", time() - T_START); flush(stdout)

# ==== A2. The microenvironmental sensitivity model (Gavrilets & Hastings 1994) ==============
#
# gavrilets1994 eq. 3: z = g + gamma tau, tau a microenvironmental deviation
# with mean 0 and variance sigma_tau^2 = 1 (set to 1 before eq. 16), g and
# gamma additive polygenic values; eq. 6: E = (mean(gamma)^2 + Var(gamma)) sigma_tau^2.
# Quadratic stabilizing selection w(z) = 1 - s z^2 (eq. 8), s = 0.25; in the
# simulation the fitness is max(0, 1 - s z^2) (clipped at 0, see below).
#
# Which variance_control scale has this form: `:quadratic`, z = x + env_sd
# max(0, 1 + m) e, is z = g + gamma tau with gamma = env_sd (1 + m), tau = e
# (variance 1), as long as 1 + m > 0. `:linear` (sqrt(1 + m)) and
# `:exponential` (exp(m / 2)) make gamma a nonlinear function of the additive
# value m, so their gamma is not additive.
#
# The worked example of their p. 1482 (G = 0.25, E = 0.75, C = 0 -> G = 0.23,
# E = 0.56, h2 = 0.29) uses eqs. 17, which assume mean(gamma) = 0 (and mean
# g = 0). With :quadratic that would need 1 + m centred at 0, but the scale is
# max(0, 1 + m): half the population would have gamma = 0 instead of a
# negative gamma, which is a different model (E and its response both change).
# So A2 has two one-generation tests:
#   A2a  variance_control(:quadratic), mean(gamma) = sqrt(0.70), Var(gamma) =
#        0.05 (so E = 0.75 and 1 + m is 3.7 SD above 0: clipping of gamma is
#        negligible), compared with the general form of eqs. 14-17 with
#        mean(gamma) != 0, derived below.
#   A2b  their exact case, mean(gamma) = 0, Var(gamma) = 0.75, written with
#        the `developmental` architecture (z = sum of trait loci + (sum of
#        sensitivity loci) * tau), which allows negative gamma. Since tau is
#        symmetric only gamma^2 matters for the phenotype, as in their model.
#
# General one-generation prediction (from eqs. 14a-b, bivariate normal (g, gamma)
# with means mu and covariance S, sigma_tau = 1, z0 = 0). The genotype's mean
# fitness is w(g, gamma) = 1 - s (g^2 + gamma^2) (eq. 9). For a normal vector,
# Cov(x_i^2, x) = 2 mu_i S[i, :] and Cov(x_i^2, y y') = 2 S[:, i] S[i, :]
# (y = x - mu), so
#     wbar = 1 - s (|mu|^2 + tr S)
#     Delta_s mu = -(2 s / wbar) S mu                          (eq. 16a-b)
#     Delta_s S  = -(2 s / wbar) S^2 - Delta_s mu Delta_s mu'  (eq. 14b; eq. 17 when mu = 0)
# Next generation (Bulmer's recursion, eq. 13, free recombination, start at
# linkage equilibrium so G_LE = S): mu' = mu + Delta_s mu, S' = S + Delta_s S / 2.
# Then G' = S'[1,1], E' = mu'[2]^2 + S'[2,2], h2' = G' / (G' + E').
# Their numbers G = 0.23, E = 0.56 include this halving (without it,
# G = 0.208, E = 0.375).
#
# The simulation clips fitness at 0 (a negative fitness cannot be a
# sampling weight). With P = 1 and s = 0.25, 1 - s z^2 < 0 for |z| > 2: 4.6%
# of a normal population, and more when gamma varies, because individuals
# with large gamma^2 have heavy-tailed phenotypes. Their eqs. 16-17 treat
# those negative fitnesses as real, so they overstate the selection against
# large gamma^2. A second prediction therefore uses the clipped fitness
# exactly: the mean fitness of a genotype, E_tau[max(0, 1 - s (g + gamma
# tau)^2)], has a closed form, and the moments over the normal (g, gamma)
# are computed by Gauss-Hermite quadrature; then the same eq. 13. The runs
# are repeated with s = 0.05, where clipping is rare, to test eqs. 13-17
# themselves.

const A2_SS = [0.25, 0.05]          # their s, and a weaker one with little clipping
const A2_L = 50                     # trait loci and sensitivity loci
const A2_REPS = FULL ? 60 : 16

# Standard normal CDF and density. erfc from Numerical Recipes (erfcc),
# fractional error below 1.2e-7, enough for these predictions.
function erfc_nr(x)
    z = abs(x)
    t = 1 / (1 + z / 2)
    r = t * exp(-z^2 - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
        t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
        t * (-0.82215223 + t * 0.17087277)))))))))
    x >= 0 ? r : 2 - r
end
Phi(x) = erfc_nr(-x / sqrt(2)) / 2
phi(x) = exp(-x^2 / 2) / sqrt(2pi)

"E over tau ~ N(0, 1) of max(0, 1 - s (g + gamma tau)^2)."
function clipped_w(g, gamma, s)
    c, sig = 1 / sqrt(s), abs(gamma)
    sig < 1e-12 && return max(0.0, 1 - s * g^2)
    a, b = (-c - g) / sig, (c - g) / sig
    P = Phi(b) - Phi(a)
    Et = phi(a) - phi(b)                          # E[t; a < t < b]
    Et2 = P + a * phi(a) - b * phi(b)             # E[t^2; a < t < b]
    (1 - s * g^2) * P - 2s * g * sig * Et - s * sig^2 * Et2
end

"Nodes and weights of Gauss-Hermite quadrature for the standard normal (Golub-Welsch)."
function hermite(m)
    J = SymTridiagonal(zeros(m), sqrt.(1.0:(m - 1)))
    F = eigen(J)
    F.values, F.vectors[1, :] .^ 2
end
const GH_NODES = hermite(60)

"Within-generation selection on (g, gamma) ~ N(mu, S) under clipped quadratic fitness."
function clipped_selection(mu, S, s)
    t, wt = GH_NODES
    L = cholesky(Symmetric(S)).L
    W, M1, M2 = 0.0, zeros(2), zeros(2, 2)
    for i in eachindex(t), j in eachindex(t)
        x = mu .+ L * [t[i], t[j]]
        w = wt[i] * wt[j] * clipped_w(x[1], x[2], s)
        W += w
        M1 .+= w .* x
        M2 .+= w .* (x * x')
    end
    msel = M1 ./ W
    W, msel .- mu, (M2 ./ W .- msel * msel') .- S
end

"The general form of eqs. 16-17 (unclipped quadratic fitness, sigma_tau = 1)."
function gh_selection(mu, S, s)
    wbar = 1 - s * (sum(abs2, mu) + tr(S))
    dmu = -(2s / wbar) .* (S * mu)
    wbar, dmu, -(2s / wbar) .* (S * S) .- dmu * dmu'
end

"G, E and h2 in the next generation (eq. 13, start at linkage equilibrium)."
function next_generation(mu, S, sel, s)
    _, dmu, dS = sel(mu, S, s)
    m2, S2 = mu .+ dmu, S .+ dS ./ 2
    G, E = S2[1, 1], m2[2]^2 + S2[2, 2]
    (G = G, E = E, h2 = G / (G + E))
end

const A2A_GBAR = sqrt(0.70)         # mean gamma in A2a
const A2A_GVAR = 0.05               # Var(gamma) in A2a

# One run: build the population at linkage equilibrium, measure the starting
# means and covariance of (g, gamma), run one generation, measure G, E, h2.
function a2_run(kind, s, seed)
    Random.seed!(seed)
    L = A2_L
    fit = z -> max(0.0, 1 - s * z[1]^2)
    if kind == :variance_control
        model = evomod_model(additive(L, 1), mutation(0.0, 0.1); env_sd = 1.0,
                             environment = variance_control(L; scale = :quadratic, rate = 0.0, sd = 0.0))
        g = zeros(1, 4L, N)
        g[1, 1:2L, :] = sqrt(0.25 / (2L)) .* randn(2L, N)
        # gamma = 1 + m, m = sum of 2L allele values: mean (gamma_bar - 1), variance Var(gamma)
        g[1, (2L + 1):4L, :] = (A2A_GBAR - 1) / (2L) .+ sqrt(A2A_GVAR / (2L)) .* randn(2L, N)
        gam = pop -> canalizer_values(pop).scale[1, :]
    else
        dev = (u, e) -> sum(view(u, 1:L)) + sum(view(u, (L + 1):(2L))) * e
        model = evomod_model(developmental(dev, zeros(2L); environment = () -> randn(), reference = 0.0),
                             mutation(0.0, 0.0))
        g = zeros(1, 4L, N)
        g[1, 1:2L, :] = sqrt(0.25 / (2L)) .* randn(2L, N)
        g[1, (2L + 1):4L, :] = sqrt(0.75 / (2L)) .* randn(2L, N)
        gam = pop -> vec(sum(pop.genomes[1, (2L + 1):4L, :]; dims = 1))
    end
    pop = evolve(model, drift(0); n = N, initial = g, record_every = NEVER)
    x0, c0 = pop.x[1, :], gam(pop)
    mu0, S0 = [mean(x0), mean(c0)], cov([x0 c0])
    evolve(pop, landscape(1, fit))
    x1, c1 = pop.x[1, :], gam(pop)
    G1, E1 = var(x1), mean(abs2, c1)
    (G0 = S0[1, 1], E0 = mu0[2]^2 + S0[2, 2], mu0 = mu0, S0 = S0,
     G = G1, E = E1, h2 = G1 / (G1 + E1), gbar = mean(c1), gvar = var(c1))
end

println("A2: Gavrilets & Hastings, one generation of max(0, 1 - s z^2) from G = 0.25, E = 0.75, N = $N, $(A2_REPS) runs")
a2 = DataFrame()
for (i, s) in enumerate(A2_SS), (j, kind) in enumerate((:variance_control, :developmental))
    runs = replicates(sd -> a2_run(kind, s, sd), 200_000 + 10_000i + 1000j .+ (1:A2_REPS))
    # predictions from each run's own starting moments, averaged over runs
    pred_gh = [next_generation(r.mu0, r.S0, gh_selection, s) for r in runs]
    pred_cl = [next_generation(r.mu0, r.S0, clipped_selection, s) for r in runs]
    for q in (:G0, :E0, :G, :E, :h2)
        r = summ([getfield(x, q) for x in runs])
        gh = q in (:G0, :E0) ? NaN : mean(getfield(x, q) for x in pred_gh)
        cl = q in (:G0, :E0) ? NaN : mean(getfield(x, q) for x in pred_cl)
        push!(a2, (s = s, model = String(kind), quantity = String(q), sim = r.mean, se = r.se, reps = r.reps,
                   pred_eq13_17 = gh, pred_clipped = cl,
                   z_eq13_17 = (r.mean - gh) / r.se, z_clipped = (r.mean - cl) / r.se))
    end
end
# the paper's own numbers for its worked example (mean gamma = 0), from the
# nominal starting values and eq. 17 with eq. 13
let p = next_generation([0.0, 0.0], [0.25 0.0; 0.0 0.75], gh_selection, 0.25),
    q = next_generation([0.0, sqrt(0.70)], [0.25 0.0; 0.0 0.05], gh_selection, 0.25)
    @printf("  nominal predictions, s = 0.25: mean gamma = 0: G %.4f E %.4f h2 %.4f (paper: 0.23, 0.56, 0.29)\n",
            p.G, p.E, p.h2)
    @printf("                                 mean gamma = sqrt(0.7): G %.4f E %.4f h2 %.4f\n", q.G, q.E, q.h2)
end
for r in eachrow(a2)
    @printf("  s=%.2f %-16s %-3s sim %.4f +- %.4f  eqs.13-17 %.4f (z %+.1f)  clipped %.4f (z %+.1f)\n",
            r.s, r.model, r.quantity, r.sim, r.se, r.pred_eq13_17, r.z_eq13_17, r.pred_clipped, r.z_clipped)
end
write_csv("environmental_A2.csv", a2)

# Long run: mean environmental variance under Gaussian stabilizing selection
# and under drift. variance_control(:quadratic) with mutation at both the
# trait and the control loci; Ve = env_sd^2 mean((1 + m)^2), recorded by
# environmental_variances(pop). The papers give no long-run prediction
# (gavrilets1994 p. 1482: the normal approximation "cannot be applied for
# analyzing long-term stabilizing selection"), so the drift runs are the
# reference.
const A2L_K = [0.0, 0.1, 0.5]
const A2L_GEN = 300
const A2L_N = 1000
const A2L_REPS = FULL ? 50 : 20

function a2_long(k, seed)
    model = evomod_model(additive(20, 1), mutation(0.005, 0.05); env_sd = 1.0, init_sd = 0.05,
                         environment = variance_control(10; scale = :quadratic, rate = 0.005, sd = 0.05,
                                                        init_sd = 0.0316))
    pop = evolve(model, selection(A2L_GEN, k); n = A2L_N, record_every = 10, seed = seed)
    ev = environmental_variances(pop)
    ev.generation, ev.Ve, ev.m_var
end

println("A2 long run: $(A2L_REPS) runs of $(A2L_N) for $(A2L_GEN) generations")
a2l = DataFrame()
for (j, k) in enumerate(A2L_K)
    runs = replicates(s -> a2_long(k, s), 300_000 + 1000j .+ (1:A2L_REPS))
    gens = runs[1][1]
    for (t, gen) in enumerate(gens)
        ve, mv = summ([r[2][t] for r in runs]), summ([r[3][t] for r in runs])
        push!(a2l, (k = k, generation = gen, Ve = ve.mean, Ve_se = ve.se, var_m = mv.mean,
                    var_m_se = mv.se, reps = ve.reps))
    end
end
write_csv("environmental_A2_longrun.csv", a2l)
for k in A2L_K
    d = a2l[a2l.k .== k, :]
    h = (length(d.Ve) + 1) ÷ 2
    @printf("  k = %.1f: Ve at generation 0 %.3f, %d %.3f +- %.3f, %d %.3f +- %.3f; Var(m) at the end %.4f\n", k,
            d.Ve[1], d.generation[h], d.Ve[h], d.Ve_se[h], d.generation[end], d.Ve[end], d.Ve_se[end], d.var_m[end])
end

let fig = Figure(size = (1500, 470))
    for (i, s) in enumerate(A2_SS)
        ax = Axis(fig[1, i]; xticks = (1:6, ["G", "E", "h²", "G", "E", "h²"]),
                  ylabel = "value after one generation",
                  title = "w = max(0, 1 - $s z²), from G = 0.25, E = 0.75")
        for (j, kind) in enumerate(("variance_control", "developmental"))
            d = a2[(a2.s .== s) .& (a2.model .== kind) .& in.(a2.quantity, Ref(["G", "E", "h2"])), :]
            xs = (3j - 2):(3j)
            for (k, r) in enumerate(eachrow(d))
                linesegments!(ax, [xs[k] - 0.35, xs[k] + 0.35], [r.pred_eq13_17, r.pred_eq13_17];
                              color = :black, linewidth = 2, label = "eqs. 13-17 (fitness not clipped)")
                linesegments!(ax, [xs[k] - 0.35, xs[k] + 0.35], [r.pred_clipped, r.pred_clipped];
                              color = :firebrick, linestyle = :dash, linewidth = 2,
                              label = "eq. 13, fitness clipped at 0")
            end
            errorbars!(ax, collect(xs), d.sim, 2 .* d.se; color = :steelblue, whiskerwidth = 8)
            scatter!(ax, collect(xs), d.sim; color = :steelblue, label = "simulated")
        end
        s == 0.25 && scatter!(ax, [4, 5, 6], [0.23, 0.56, 0.29]; marker = :xcross, color = :gray40,
                              markersize = 12, label = "paper's worked example")
        text!(ax, 2, 0.88; text = "variance_control(:quadratic)\nmean γ = 0.84, Var γ = 0.05",
              align = (:center, :top), fontsize = 11)
        text!(ax, 5, 0.88; text = "developmental\nmean γ = 0, Var γ = 0.75", align = (:center, :top),
              fontsize = 11)
        ylims!(ax, 0, 0.9)
        i == 1 && axislegend(ax; position = (0.02, 0.55), framevisible = false, labelsize = 10, unique = true)
    end
    ax2 = Axis(fig[1, 3]; xlabel = "generation", ylabel = "mean environmental variance Ve",
               title = "Long run, variance_control(:quadratic) with mutation, N = $(A2L_N)")
    for (k, c) in zip(A2L_K, (:gray40, :darkorange, :firebrick))
        d = a2l[a2l.k .== k, :]
        band!(ax2, d.generation, d.Ve .- 2 .* d.Ve_se, d.Ve .+ 2 .* d.Ve_se; color = (c, 0.25))
        lines!(ax2, d.generation, d.Ve; color = c, label = k == 0 ? "drift" : "selection, k = $k")
    end
    axislegend(ax2; position = :lb, framevisible = false)
    Label(fig[0, :], "A2. Gavrilets & Hastings (1994): one generation (±2 SE) and the long-run decline of Ve (±2 SE band)";
          fontsize = 15)
    save(joinpath(OUTPUT, "environmental_A2.png"), fig)
end
@printf("A2 done at %.0f s\n\n", time() - T_START); flush(stdout)

# ==== A3. Canalization limit from a direct effect on the same character =====================
#
# wagner1997 p. 333: the allele b also shifts the character by delta per copy.
# Heterozygote coefficient hs_de = -k delta^2 + k Ve (1 - d_Bb); b invades
# iff Ve (1 - d_Bb) - delta^2 > 0, which does not contain k (eq. 10).
# Model: `developmental` with a per-individual environment e ~ N(0, Ve):
#     z = u1 + delta c + exp(a c / 2) e,
# where u1 is a trait locus with no variance (Vg = 0) and c = 0, 1, 2 the
# copies of b at the canalizer locus (alleles 0 and 1). So Ve(Bb) = exp(a) Ve.
# Start: :het design, a fraction H = 0.1 of heterozygotes (p = 0.05), all
# others BB at the optimum; one generation of exp(-k z^2) selection. With
# Vg = 0 the BB genotype is exactly at the optimum and the genotype
# fitnesses do not depend on p, which is the paper's assumption; the
# measurement window is one generation, so nothing drifts away.
# Plotted: hs_b / (k Ve (1 - d_Bb)) against x = delta^2 / (Ve (1 - d_Bb)).
# Paper: 1 - x for every k (zero at x = 1). Exact Gaussian:
#     hs_b = (w_Bb - w_BB) / wbar, w_Bb = gauss_w(k, Ve d_Bb, delta),
#     w_BB = gauss_w(k, Ve), zero where
#     delta^2 = (1 + 2 k Ve d) / (2 k) log((1 + 2 k Ve) / (1 + 2 k Ve d)),
# which tends to Ve (1 - d) as k -> 0.

const A3_VE = 1.0
const A3_A = log(0.5)              # d_Bb = 0.5, d_bb = 0.25
const A3_K = [0.05, 0.2, 0.5, 1.0]
const A3_X = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
const A3_H = 0.1
const A3_REPS = FULL ? 1200 : 300

a3_dBb() = exp(A3_A)
function a3_exact(k, x)
    d = a3_dBb()
    delta = sqrt(x * A3_VE * (1 - d))
    wBB, wBb = gauss_w(k, A3_VE), gauss_w(k, A3_VE * d, delta)
    (wBb - wBB) / (A3_H * wBb + (1 - A3_H) * wBB) / (k * A3_VE * (1 - d))
end
a3_root(k) = (d = a3_dBb(); (1 + 2k * A3_VE * d) / (2k) * log((1 + 2k * A3_VE) / (1 + 2k * A3_VE * d)) /
                            (A3_VE * (1 - d)))

function a3_run(k, x, seed)
    Random.seed!(seed)
    delta = sqrt(x * A3_VE * (1 - a3_dBb()))
    a, sdv = A3_A, sqrt(A3_VE)
    dev = (u, e) -> u[1] + delta * u[2] + exp(a * u[2] / 2) * e
    model = evomod_model(developmental(dev, [0.0, 0.0]; environment = () -> sdv * randn(), reference = 0.0),
                         mutation(0.0, [0.0, 0.0]))
    g = zeros(1, 4, N)
    place_b!(g, 3, 1.0, :het, A3_H)
    p0 = freq_b(g, 3, 1.0)
    pop = evolve(model, selection(1, k); n = N, initial = g, record_every = NEVER)
    estimate(:het, p0, freq_b(pop.genomes, 3, 1.0), A3_H)
end

println("A3: direct effect, $(A3_REPS) one-generation runs of $N per point")
a3 = DataFrame()
let point = 0
    for k in A3_K, x in A3_X
        point += 1
        est = Float64.(replicates(s -> a3_run(k, x, s), 400_000 + 10_000 * point .+ (1:A3_REPS)))
        r = summ(est)
        norm = k * A3_VE * (1 - a3_dBb())
        ex = a3_exact(k, x)
        push!(a3, (k = k, x = x, delta = sqrt(x * A3_VE * (1 - a3_dBb())), hs_sim = r.mean, hs_se = r.se,
                   reps = r.reps, y_sim = r.mean / norm, y_se = r.se / norm, y_quadratic = 1 - x,
                   y_exact = ex, z_exact = (r.mean / norm - ex) / (r.se / norm),
                   z_quadratic = (r.mean / norm - (1 - x)) / (r.se / norm)))
    end
end
write_csv("environmental_A3.csv", a3)
for r in eachrow(a3)
    @printf("  k=%-4g x=%-4g hs/(kVe(1-d)) sim %+.3f +- %.3f  paper %+.3f  exact %+.3f  z(exact) %+.2f\n",
            r.k, r.x, r.y_sim, r.y_se, r.y_quadratic, r.y_exact, r.z_exact)
end
# zero crossing per k: weighted straight line through the points with
# 0.5 <= x <= 1.5. The same line through the exact values at the same x
# (root_exact_fit) is what this estimator should give if the simulation
# follows the exact prediction (the exact curve is slightly bent).
a3_roots = DataFrame()
for k in A3_K
    d = a3[(a3.k .== k) .& (0.5 .<= a3.x .<= 1.5), :]
    r, se = root_of_line(d.x, d.y_sim, d.y_se)
    rf, _ = root_of_line(d.x, d.y_exact, d.y_se)
    push!(a3_roots, (k = k, root_sim = r, root_se = se, root_paper = 1.0, root_exact = a3_root(k),
                     root_exact_fit = rf))
    @printf("  k=%-4g zero crossing: sim %.3f +- %.3f  paper 1  exact %.3f (same line fit to exact values %.3f)\n",
            k, r, se, a3_root(k), rf)
end
@printf("  A3 overall: sum of z(exact)^2 = %.1f over %d points; sum of z(paper)^2 = %.0f\n",
        sum(abs2, a3.z_exact), nrow(a3), sum(abs2, a3.z_quadratic))
write_csv("environmental_A3_roots.csv", a3_roots)

let fig = Figure(size = (800, 520))
    ax = Axis(fig[1, 1]; xlabel = "squared direct effect / variance removed, δ² / (Ve (1 - d_Bb))",
              ylabel = "heterozygote coefficient hs / (k Ve (1 - d_Bb))",
              title = "A3. Direct effect: selection on rare b (heterozygotes), d_Bb = 0.5, Ve = 1, ±2 SE")
    hlines!(ax, [0.0]; color = :gray70)
    xx = range(0, 2.1, length = 200)
    lines!(ax, xx, 1 .- xx; color = :black, linewidth = 2.5, label = "paper (quadratic), every k")
    colors = (:steelblue, :seagreen, :darkorange, :firebrick)
    for (k, c) in zip(A3_K, colors)
        lines!(ax, xx, a3_exact.(k, xx); color = c, linestyle = :dash, label = "exact Gaussian, k = $k")
        d = a3[a3.k .== k, :]
        off = 0.012 * (findfirst(==(k), A3_K) - 2.5)
        errorbars!(ax, d.x .+ off, d.y_sim, 2 .* d.y_se; color = c, whiskerwidth = 5)
        scatter!(ax, d.x .+ off, d.y_sim; color = c, label = "simulated, k = $k")
    end
    vlines!(ax, [1.0]; color = :gray50, linestyle = :dot)
    axislegend(ax; position = :rt, framevisible = false, labelsize = 10, nbanks = 2)
    save(joinpath(OUTPUT, "environmental_A3.png"), fig)
end
@printf("A3 done at %.0f s\n\n", time() - T_START); flush(stdout)

# ==== A4. Canalization limit from deleterious pleiotropy ====================================
#
# wagner1997 p. 334, eqs. 13-14: with a heterozygote fitness cost hs_p
# unrelated to the character, b is not selected if (1 - d_Bb) <= hs_p / (k Ve),
# i.e. it is favoured only for k > k* = hs_p / (Ve (1 - d_Bb)).
# Model: `developmental` with two traits,
#     z1 = u1 + exp(a c / 2) e   (the character, e ~ N(0, Ve)),
#     z2 = c                     (copies of b, no noise),
# and a landscape fitness exp(-k z1^2) (1 - hs_p)^z2: heterozygotes lose a
# fraction hs_p, homozygotes bb a fraction 1 - (1 - hs_p)^2 (multiplicative,
# about 2 hs_p). No bb parents exist in the measured generation (:het design),
# so the homozygote cost does not enter the estimate.
# Predictions for hs_b (:het design, H = 0.1):
#   paper (quadratic): k Ve (1 - d_Bb) - hs_p, zero at k* = hs_p / (Ve (1 - d_Bb));
#   exact Gaussian: (w_Bb - w_BB) / wbar with w_Bb = (1 - hs_p) gauss_w(k, Ve d_Bb),
#   w_BB = gauss_w(k, Ve), zero where (1 + 2 k Ve) / (1 + 2 k Ve d) = 1 / (1 - hs_p)^2.

const A4_VE = 1.0
const A4_A = log(0.5)              # d_Bb = 0.5
const A4_COST = [0.02, 0.1]
const A4_KREL = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]   # k in units of the paper's k*
const A4_H = 0.1
const A4_REPS = FULL ? 1200 : 300

a4_kstar(c) = c / (A4_VE * (1 - exp(A4_A)))
function a4_kexact(c)
    d, Q = exp(A4_A), 1 / (1 - c)^2
    (Q - 1) / (2A4_VE * (1 - d * Q))
end
function a4_exact(k, c)
    d = exp(A4_A)
    wBB, wBb = gauss_w(k, A4_VE), (1 - c) * gauss_w(k, A4_VE * d)
    (wBb - wBB) / (A4_H * wBb + (1 - A4_H) * wBB)
end

function a4_run(k, c, seed)
    Random.seed!(seed)
    a, sdv = A4_A, sqrt(A4_VE)
    dev = (u, e) -> [u[1] + exp(a * u[2] / 2) * e, u[2]]
    model = evomod_model(developmental(dev, [0.0, 0.0]; environment = () -> sdv * randn(), reference = 0.0),
                         mutation(0.0, [0.0, 0.0]))
    g = zeros(1, 4, N)
    place_b!(g, 3, 1.0, :het, A4_H)
    p0 = freq_b(g, 3, 1.0)
    pop = evolve(model, landscape(1, z -> exp(-k * z[1]^2) * (1 - c)^z[2]); n = N, initial = g,
                 record_every = NEVER)
    estimate(:het, p0, freq_b(pop.genomes, 3, 1.0), A4_H)
end

println("A4: pleiotropic cost, $(A4_REPS) one-generation runs of $N per point")
a4 = DataFrame()
let point = 0
    for c in A4_COST, kr in A4_KREL
        point += 1
        k = kr * a4_kstar(c)
        est = Float64.(replicates(s -> a4_run(k, c, s), 600_000 + 10_000 * point .+ (1:A4_REPS)))
        r = summ(est)
        quad, ex = k * A4_VE * (1 - exp(A4_A)) - c, a4_exact(k, c)
        push!(a4, (cost = c, k = k, k_over_kstar = kr, sim = r.mean, se = r.se, reps = r.reps,
                   quadratic = quad, exact = ex, z_exact = (r.mean - ex) / r.se,
                   z_quadratic = (r.mean - quad) / r.se))
    end
end
write_csv("environmental_A4.csv", a4)
for r in eachrow(a4)
    @printf("  hs_p=%.2f k=%-6.4f sim %+.5f +- %.5f  paper %+.5f  exact %+.5f  z(exact) %+.2f\n",
            r.cost, r.k, r.sim, r.se, r.quadratic, r.exact, r.z_exact)
end
a4_roots = DataFrame()
for c in A4_COST
    d = a4[(a4.cost .== c) .& (0.5 .<= a4.k_over_kstar .<= 2.0), :]
    r, se = root_of_line(d.k, d.sim, d.se)
    push!(a4_roots, (cost = c, kstar_sim = r, kstar_se = se, kstar_paper = a4_kstar(c), kstar_exact = a4_kexact(c)))
    @printf("  hs_p=%.2f threshold k: sim %.4f +- %.4f  paper %.4f  exact %.4f\n", c, r, se, a4_kstar(c),
            a4_kexact(c))
end
write_csv("environmental_A4_thresholds.csv", a4_roots)
@printf("  A4 overall: sum of z(exact)^2 = %.1f over %d points; sum of z(paper)^2 = %.0f\n",
        sum(abs2, a4.z_exact), nrow(a4), sum(abs2, a4.z_quadratic))

let fig = Figure(size = (1000, 430))
    for (j, c) in enumerate(A4_COST)
        ks = a4_kstar(c)
        ax = Axis(fig[1, j]; xlabel = "strength of stabilizing selection k",
                  ylabel = "heterozygote coefficient hs of b", title = "heterozygote cost hs_p = $c")
        hlines!(ax, [0.0]; color = :gray70)
        kk = range(0, 3.1ks, length = 200)
        lines!(ax, kk, kk .* A4_VE .* (1 - exp(A4_A)) .- c; color = :black, linewidth = 2.5,
               label = "paper (quadratic)")
        lines!(ax, kk, a4_exact.(kk, c); color = :firebrick, linestyle = :dash, label = "exact Gaussian")
        vlines!(ax, [ks]; color = :black, linestyle = :dot, label = "k* = hs_p / (Ve (1 - d_Bb))")
        vlines!(ax, [a4_kexact(c)]; color = :firebrick, linestyle = :dot, label = "exact threshold")
        d = a4[a4.cost .== c, :]
        errorbars!(ax, d.k, d.sim, 2 .* d.se; color = :steelblue, whiskerwidth = 6)
        scatter!(ax, d.k, d.sim; color = :steelblue, label = "simulated")
        j == 1 && axislegend(ax; position = :lt, framevisible = false, labelsize = 10)
    end
    Label(fig[0, :], "A4. Pleiotropic cost: selection on rare b, d_Bb = 0.5, Ve = 1, N = $N, ±2 SE"; fontsize = 15)
    save(joinpath(OUTPUT, "environmental_A4.png"), fig)
end
@printf("A4 done at %.0f s\n", time() - T_START)
