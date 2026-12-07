# The modifier model of genetic canalization of Wagner, Booth &
# Bagheri-Chaichian (1997, Evolution 51:329-347), pp. 334-337 (PDF pp. 6-9),
# Figs. 1-3 and eqs. 15-29, simulated with EvoMod.Sim.
#
# Run from the EvoMod.jl folder:
#
#     julia -t 4 --project=examples/wagner1997 examples/wagner1997/modifier.jl
#
# Options:
#     --parts=V,B1,B2,B3,B4,B5,B6,VS   run only these parts (default: all)
#     --full                           500 replicates for B1, B3 and B6, as in the paper
#     --plot-only                      redraw the figures and tables from the CSV files in output/
#     --quick                          4 replicates of everything (a smoke test; overwrites output/)
#
# Parts:
#     V   validation of the three estimators of a selection coefficient on a plain
#         single-locus Wright-Fisher model with a known coefficient
#     B1  Fig. 1: effective selection coefficient of the modifier against k
#     B2  Fig. 2: relaxation of the variance of the primary loci (from the B1 runs)
#     B3  Fig. 3: effective selection coefficient against population size
#     B4  mean fitness before the modifier and after it has fixed (Discussion, p. 344)
#     B5  modifier with a direct effect on the character (eq. 28)
#     B6  linkage between the modifier and the primary loci (eqs. 21-23; not simulated in the paper)
#     VS  a few B1 points repeated under viability selection, the paper's life cycle
#
# Model (p. 334, "Modifier Genes for Genetic Canalization"). 50 primary loci and
# one modifier locus. EvoMod's `developmental` architecture holds one number per
# locus, the sum of its two alleles. The modifier alleles are 0 (B) or 1 (b), so
# the modifier locus value is the number of copies of b. The genotypic value is
#     x = c(modifier genotype) * (sum of the 50 primary locus values) [+ delta * copies of b in B5],
# with c(BB) = 1, c(Bb) = c_Bb, c(bb) = c_bb. Phenotype z = x + e, e ~ Normal(0, Ve),
# Ve = 1 (not stated in the paper; a decision recorded in the plan). Fitness exp(-k z^2),
# the paper's eq. 2 with k = 1 / (2 omega^2).
#
# Units. A primary locus value u_l is the locus's contribution to the character
# in the BB background (the paper's b_i y_i). The paper's "average initial
# mutation effect" alpha (0.2236 or 0.7071) is taken as the standard deviation of
# the effect of one allele's mutation on the character in the BB background, so
# each allele mutates at `rate` by adding Normal(0, alpha) and the mutational
# variance is Vm = 2 * 50 * rate * alpha^2 = 0.005 in all three scenarios, as the
# caption of Fig. 1 states. The paper's per-locus rate is read as per allele
# (per gene copy): "each gene underwent mutation according to a predetermined
# per-locus probability" (p. 332); B1 checks this against the equilibrium variance.

include("common.jl")
using DataFrames, DelimitedFiles, CairoMakie, LinearAlgebra, Printf

mkpath(OUTPUT)

const ALL_PARTS = ["V", "B1", "B2", "B3", "B4", "B5", "B6", "VS"]
const PARTS = let a = findfirst(startswith("--parts="), ARGS)
    a === nothing ? ALL_PARTS : String.(split(ARGS[a][length("--parts=") + 1:end], ","))
end
const PLOT_ONLY = "--plot-only" in ARGS

# ---- Scenarios and the values read from the paper's figures -----------------------------
#
# Caption of Fig. 1 (PDF p. 7) and p. 332: three scenarios with Vm = 0.005.
# The modifier scales mutational effects to 45% (Bb) and 10% (bb) under strong
# canalization and to 75% and 50% under weak canalization.

const SCENARIOS = [
    (name = "HMSC", rate = 1e-3, effect = 0.2236, cBb = 0.45, cbb = 0.10),
    (name = "LMSC", rate = 1e-4, effect = 0.7071, cBb = 0.45, cbb = 0.10),
    (name = "LMWC", rate = 1e-4, effect = 0.7071, cBb = 0.75, cbb = 0.50),
]
scenario(name) = SCENARIOS[findfirst(s -> s.name == name, SCENARIOS)]

const NPRIMARY = 50
const MOD = NPRIMARY + 1            # the modifier locus (B1-B5); B6 puts it in the middle
const VE = 1.0

# Eye readings of the paper's figures (claims/outside-methods-and-numbers.md, item 6).
# Two significant digits at best.
const PAPER_K = [0.02, 0.05, 0.25, 0.5, 0.83]
const PAPER_FIG1 = Dict("HMSC" => [0.024, 0.036, 0.060, 0.070, 0.074],
                        "LMSC" => [0.014, 0.018, 0.026, 0.029, 0.030],
                        "LMWC" => [0.011, 0.015, 0.015, 0.015, 0.017])
const PAPER_FIG2 = Dict("LMSC" => [2.2, 3.0, 6.0, 7.0, 7.5],
                        "LMWC" => [1.5, 1.8, 2.2, 2.4, 2.5])
const PAPER_N = [100, 200, 500]
const PAPER_FIG3 = Dict("HMSC" => [0.030, 0.036, 0.046],
                        "LMSC" => [0.020, 0.018, 0.019],
                        "LMWC" => [0.018, 0.015, 0.013])
# Fig. 3 does not give k. Its N = 200 points equal the Fig. 1 points at k = 0.05,
# so we use k = 0.05 (an inference recorded in claims item 6, not a statement of the paper).
const K_FIG3 = 0.05

paper_value(d, name, xs, x) = (i = findfirst(==(x), xs); i === nothing || !haskey(d, name) ? NaN : d[name][i])

# ---- Run sizes ----------------------------------------------------------------------------

const B1_K = [0.02, 0.05, 0.1, 0.25, 0.5, 0.83]     # the paper's five k plus 0.1
# `--quick`: a few replicates of everything, only to check that the script runs
const QUICK = "--quick" in ARGS
const REPS_B1 = QUICK ? 4 : FULL ? 500 : 50
const REPS_B3 = QUICK ? 4 : FULL ? 500 : 50
const REPS_B6 = QUICK ? 4 : FULL ? 500 : 40
const REPS_B4 = QUICK ? 4 : FULL ? 64 : 16
const BURNS_B5, INTROS_B5 = QUICK ? (4, 5) : FULL ? (32, 400) : (16, 200)
const REPS_VS = QUICK ? 4 : FULL ? 200 : 30
const REPS_V = QUICK ? 100 : FULL ? 10_000 : 2000
const T0 = 10                        # generations used for the initial coefficient
burn_length(N) = N <= 200 ? 3000 : 4000   # checked in B1 (modifier_burnin.png)

# seed of replicate `rep` of point `point` of a part: distinct for every run
seed_of(part, point, rep) = part * 100_000_000 + point * 100_000 + rep

# ---- Theory -------------------------------------------------------------------------------

# Selection on the genotypic value x. Averaging exp(-k (x + e)^2) over e ~ N(0, Ve)
# gives exp(-keff x^2) / sqrt(1 + 2 k Ve), with keff = k / (1 + 2 k Ve). The paper's
# quadratic approximation m(z) = 1 - k z^2 (p. 331) has keff = k; the simulations use
# the Gaussian, so keff is what the primary loci feel.
keff(k) = k / (1 + 2k * VE)

# u = sum over the 50 primary loci of the per-allele mutation rate (eq. 17).
u_total(sc) = NPRIMARY * sc.rate

# Dominance of b implied by eq. 16: hs_b / s_b = (1 - c_Bb^2) / (1 - c_bb^2).
h_model(sc) = (1 - sc.cBb^2) / (1 - sc.cbb^2)

# Eq. 17 (house of cards, initial value) and eq. 18 (its maximum, at fixation of b).
s_hc(sc) = 2 * (1 - sc.cbb^2) * u_total(sc)
s_hc_max(sc) = s_hc(sc) / sc.cbb^2

# Equilibrium variance of one primary locus value, in units of the BB background,
# when the locus's effect on the character is scaled by c.
# House of cards (p. 335 and Appendix, V = 2 mu / (k b^2)), with mu per allele and keff:
v_hc(sc, k; c = 1.0) = 2 * sc.rate / (keff(k) * c^2)
# Stochastic house of cards (eq. 24). As printed, eq. 24 has no mutational variance;
# it is the form for unit mutational variance of y. In our units (alpha^2 per allele)
# it reads V = 4 N mu alpha^2 / (2 N keff c^2 alpha^2 + 1).
v_shc(sc, k, N; c = 1.0) = 4N * sc.rate * sc.effect^2 / (2N * keff(k) * c^2 * sc.effect^2 + 1)
# Initial selection coefficient of bb (eqs. 16 and 25) with the stochastic house-of-cards variance.
s_shc(sc, k, N) = keff(k) * (1 - sc.cbb^2) * NPRIMARY * v_shc(sc, k, N)

# ---- Diffusion theory for one locus (Kimura 1962; Kimura & Ohta 1969) ----------------------
#
# Genotypes BB, Bb, bb with fitnesses 1, 1 + h s, 1 + s; s is the advantage of the
# homozygote, the paper's s_b (eq. 16). Genic selection (no dominance) is h = 1/2,
# fitnesses 1, 1 + s/2, 1 + s. With N diploids and Wright-Fisher sampling the
# diffusion has drift M(x) = s x (1 - x) (h + (1 - 2h) x) and variance
# V(x) = x (1 - x) / (2 Ne). Then
#     psi(x) = exp(-Phi(x)),  Phi(x) = int_0^x 2 M / V = 4 Ne s (h x + (1 - 2h) x^2 / 2),
#     u(p) = int_0^p psi / int_0^1 psi                         (fixation probability),
# and the mean time to fixation of the alleles that fix (Kimura & Ohta 1969) is
#     t1(p) = int_p^1 psi1(y) u(y) (1 - u(y)) dy + (1 - u(p)) / u(p) int_0^p psi1(y) u(y)^2 dy,
#     psi1(y) = 2 int_0^1 psi / (V(y) psi(y)).
# For s = 0 this is -4 Ne (1 - p) log(1 - p) / p = 4 Ne log 2 at p = 1/2. For
# h = 1/2 and p = 1/2, t1 is the same for s and -s, so only |s| can be recovered.
# The integrands are rearranged so that only differences of Phi are exponentiated:
#     psi1 u (1 - u) = 4 Ne / (y (1 - y)) * A(y) / A1 * exp(Phi(y)) At(y)
#     (1 - u(p)) / u(p) psi1 u^2 = 4 Ne / (y (1 - y)) * A(y)^2 / (A1 A(p)) * exp(Phi(y)) At(p)
# with A(y) = int_0^y psi, At(y) = int_y^1 psi, A1 = A(1). The trapezoidal rule on
# a grid of M intervals is used for all integrals; both integrands tend to 4 Ne
# (first) and 0 (second, at y = 0) at the ends.

const DIFF_M = 20_000

function diffusion_grid(s, Ne, h; M = DIFF_M)
    x = collect(range(0.0, 1.0; length = M + 1))
    dx = 1 / M
    Phi = @. 4Ne * s * (h * x + (1 - 2h) * x^2 / 2)
    e = exp.(-Phi)
    A = zeros(M + 1)
    for j in 2:(M + 1)
        A[j] = A[j - 1] + (e[j - 1] + e[j]) * dx / 2
    end
    At = zeros(M + 1)
    for j in M:-1:1
        At[j] = At[j + 1] + (e[j] + e[j + 1]) * dx / 2
    end
    x, Phi, A, At, dx
end

"Probability that an allele at frequency `p` fixes (diffusion; genotype fitnesses 1, 1 + h s, 1 + s)."
function fixation_probability(p, s, Ne; h = 0.5, M = DIFF_M)
    x, Phi, A, At, dx = diffusion_grid(s, Ne, h; M)
    A[round(Int, p * M) + 1] / A[end]
end

"Mean time to fixation, among alleles that fix, of an allele at frequency `p` (Kimura & Ohta 1969)."
function conditional_fixation_time(p, s, Ne; h = 0.5, M = DIFF_M)
    x, Phi, A, At, dx = diffusion_grid(s, Ne, h; M)
    jp = round(Int, p * M) + 1
    A1 = A[end]
    f1(j) = (j == 1 || j == M + 1) ? 4Ne :
        4Ne / (x[j] * (1 - x[j])) * (A[j] / A1) * exp(Phi[j] + log(At[j]))
    f2(j) = j == 1 ? 0.0 :
        4Ne / (x[j] * (1 - x[j])) * (A[j]^2 / (A1 * A[jp])) * exp(Phi[j] + log(At[jp]))
    trap(f, js) = dx * (sum(f, js) - (f(first(js)) + f(last(js))) / 2)
    trap(f1, jp:(M + 1)) + trap(f2, 1:jp)
end

"""
The `s >= 0` for which the conditional mean fixation time from `p` equals `t`
(bisection; `t1` decreases with `s`). Returns 0 when `t` is at least the neutral
time, and `smax` when `t` is below the time at `smax`.
"""
function invert_fixation_time(t, Ne; h = 0.5, p = 0.5, smax = 0.5)
    isfinite(t) || return NaN
    t >= conditional_fixation_time(p, 0.0, Ne; h) && return 0.0
    conditional_fixation_time(p, smax, Ne; h) >= t && return smax
    lo, hi = 0.0, smax
    for _ in 1:50
        mid = (lo + hi) / 2
        conditional_fixation_time(p, mid, Ne; h) > t ? (lo = mid) : (hi = mid)
    end
    (lo + hi) / 2
end

# Fixation probability from p = 1/2 under genic selection: u = 1 / (1 + exp(-Ne s)),
# so s = log(u / (1 - u)) / Ne.
s_from_fixation_probability(u, Ne) = log(u / (1 - u)) / Ne

# Initial coefficient from the change in frequency. Under genic selection
# (fitnesses 1, 1 + s/2, 1 + s) one generation of selection gives
#     E[dp | p] = s p q / (2 (1 + s p)),
# and drift adds a change of mean zero. Summing over the first T0 generations and
# over replicates, D = sum dp / sum p q estimates s / (2 + s) near p = 1/2, so
# s = 2 D / (1 - D). At p = 1/2 exactly, E[dp] = s p q / (2 w) for any dominance h,
# so the estimate is the homozygote advantage s_b whatever h is.
s_from_D(D) = 2D / (1 - D)

# ---- Small helpers ---------------------------------------------------------------------------

function write_csv(path, df::DataFrame)
    open(path, "w") do io
        println(io, join(names(df), ","))
        for r in eachrow(df)
            println(io, join([string(v) for v in r], ","))
        end
    end
    println("  wrote ", relpath(path, @__DIR__))
end

function read_csv(path)
    d, h = readdlm(path, ',', header = true)
    df = DataFrame(d, vec(String.(h)))
    for c in names(df)
        col = df[!, c]
        if all(v -> v isa Real, col)
            df[!, c] = Float64.(col)
        else
            df[!, c] = string.(col)
        end
    end
    df
end

csv(name) = joinpath(OUTPUT, name)
se(x) = length(x) > 1 ? std(x) / sqrt(length(x)) : NaN
rows(f, results) = DataFrame([f(r) for r in results])

# ---- The model --------------------------------------------------------------------------------

"""
The modifier model of scenario `sc` (p. 334). `mi` is the index of the modifier
locus among the 51 loci; `delta` is the direct effect of each copy of b (B5).
"""
function modifier_model(sc; delta = 0.0, mi = MOD, recombination = free_recombination(),
                        life_cycle = wright_fisher(selfing = false))
    L = NPRIMARY + 1
    cBb, cbb = sc.cBb, sc.cbb
    function develop(u)
        s = 0.0
        @inbounds for l in 1:L
            l == mi || (s += u[l])
        end
        m = u[mi]                                    # copies of b: 0, 1 or 2
        c = m < 0.5 ? 1.0 : m < 1.5 ? cBb : cbb
        c * s + delta * m
    end
    # standard deviation of a mutation's effect on one allele; the modifier does not mutate
    sd = fill(sc.effect, L)
    sd[mi] = 0.0
    evomod_model(developmental(develop, zeros(L)), mutation(sc.rate, sd);
                 env_sd = sqrt(VE), recombination, life_cycle)
end

# Genomes are 1 x 102 x n (rows x alleles x individuals); locus l has alleles 2l - 1
# and 2l (see init_genomes for Developmental in src/sim/components.jl).
bfreq(pop, mi) = (g = genomes(pop); sum(view(g, 1, (2mi - 1):(2mi), :)) / (2 * pop.n))

"Variance over individuals of each primary locus value, averaged over the 50 primary loci (Fig. 2)."
function primary_var(pop, mi)
    U = locus_values(pop)
    mean(var(view(U, l, :)) for l in axes(U, 1) if l != mi)
end

"Sum of the primary locus values of each individual (its genotypic value as BB)."
function background_sums(pop, mi)
    U = locus_values(pop)
    vec(sum(U, dims = 1)) .- U[mi, :]
end

"""
Replace the modifier alleles of genomes `g` (all B) by `nb` copies of b. With
`distinct = false` the copies go to `nb` alleles drawn at random among the 2N;
with `distinct = true` to one allele of `nb` different individuals (all carriers
heterozygous).
"""
function introduce_b!(g, mi, nb; distinct = false)
    N = size(g, 3)
    g[1, 2mi - 1, :] .= 0.0
    g[1, 2mi, :] .= 0.0
    if distinct
        for i in randperm(N)[1:nb]
            g[1, 2mi - 2 + rand(1:2), i] = 1.0
        end
    else
        for a in randperm(2N)[1:nb]
            g[1, 2mi - 2 + (a - 1) % 2 + 1, (a - 1) ÷ 2 + 1] = 1.0
        end
    end
    g
end

"""
Expected selection coefficients of b in the current population if b were placed
at random on the backgrounds `S` (sums of primary values), at linkage
equilibrium: mean expected fitness of Bb and bb over that of BB, minus 1. This
is eq. 15-16 evaluated on the simulated backgrounds, with the Gaussian fitness
averaged over the environment, and with the variance including linkage
disequilibrium among the primary loci.
"""
function swap_coefficients(S, sc, k; delta = 0.0)
    W(x) = exp(-keff(k) * x^2)
    wBB = mean(W, S)
    (het = mean(x -> W(sc.cBb * x + delta), S) / wBB - 1,
     hom = mean(x -> W(sc.cbb * x + 2delta), S) / wBB - 1)
end

"""
Expected frequency of b among the offspring under Wright-Fisher reproduction,
given the parents: each gamete comes from a parent drawn in proportion to its
fitness, here replaced by its expectation over the environmental effect,
exp(-keff x^2). This removes the drift and the environmental noise from the
frequency change (a Rao-Blackwellised version of the realised change).
"""
function expected_next_freq(pop, mi, k)
    g = genomes(pop)
    ke = keff(k)
    num, den = 0.0, 0.0
    for i in 1:pop.n
        w = exp(-ke * pop.x[1, i]^2)
        num += w * (g[1, 2mi - 1, i] + g[1, 2mi, i]) / 2
        den += w
    end
    num / den
end

"Relative variance of fitness among individuals, Var(w) / mean(w)^2."
rel_fitness_var(pop, k) = (w = [exp(-k * z^2) for z in view(pop.z, 1, :)]; var(w) / mean(w)^2)

"""
Run a population started from genomes `g0` (with b already introduced) until b
is lost or fixed. Records the realised and expected frequency changes over the
first `T0` generations, the generation of absorption and the variance of the
primary loci at the start and at the end.
"""
function run_to_absorption(model, k, g0, mi; tmax = 200_000, rb = true)
    N = size(g0, 3)
    pop = evolve(model, selection(0, k); n = N, initial = g0, record_every = 10^9)
    p = bfreq(pop, mi)
    V0 = primary_var(pop, mi)
    dp = edp = pq = vw = 0.0
    t = 0
    while 0 < p < 1 && t < tmax
        vw += rel_fitness_var(pop, k)
        if t < T0
            rb && (edp += expected_next_freq(pop, mi, k) - p)
            pq += p * (1 - p)
        end
        evolve(pop, selection(1, k))
        t += 1
        pn = bfreq(pop, mi)
        t <= T0 && (dp += pn - p)
        p = pn
    end
    (fixed = p == 1, lost = p == 0, t = t, dp = dp, edp = rb ? edp : NaN, pq = pq, V0 = V0,
     Vend = primary_var(pop, mi), varw = vw / max(t, 1))
end

"""
One replicate of the protocol of p. 332 (PDF p. 4): burn in the primary loci with
no b alleles, record the variance trajectory, replace half of the 2N modifier
alleles by b at random and run until b is lost or fixed.
"""
function modifier_replicate(sc, k, N, seed; mi = MOD, recombination = free_recombination(),
                            life_cycle = wright_fisher(selfing = false), burn = burn_length(N),
                            label = "wf")
    Random.seed!(seed)
    model = modifier_model(sc; mi, recombination, life_cycle)
    pop = evolve(model, selection(burn, k); n = N, record_every = 100)
    prim = setdiff(1:(NPRIMARY + 1), mi)
    traj = [mean(diag(c)[prim]) for c in pop.records.cov_u]
    gens = copy(pop.records.generation)
    S = background_sums(pop, mi)
    sw = swap_coefficients(S, sc, k)
    g0 = introduce_b!(copy(genomes(pop)), mi, N)
    r = run_to_absorption(model, k, g0, mi; rb = life_cycle isa typeof(wright_fisher()))
    row = (scenario = sc.name, label = label, k = k, N = N, seed = seed, fixed = Int(r.fixed),
           lost = Int(r.lost), t = r.t, dp = r.dp, edp = r.edp, pq = r.pq, V0 = r.V0,
           Vend = r.Vend, VG = var(S), mean_x = mean(S), swap_hom = sw.hom, swap_het = sw.het,
           varw = r.varw)
    row, gens, traj
end

# ---- Summaries ----------------------------------------------------------------------------------

"Summary of the replicates `d` of one point: all estimators of the selection coefficient."
function summarise_point(d::AbstractDataFrame, sc, k, N)
    fixed = d.fixed .== 1
    nfix, nlost = count(fixed), count(d.lost .== 1)
    tf = d.t[fixed]
    tbar, tse = mean(tf), se(tf)
    # (1) the paper's estimator: invert the conditional mean fixation time (genic, Ne = N)
    sfix = invert_fixation_time(tbar, N)
    sfix_lo, sfix_hi = invert_fixation_time(tbar + tse, N), invert_fixation_time(tbar - tse, N)
    # the same with the model's dominance h = (1 - c_Bb^2) / (1 - c_bb^2) (eq. 16)
    sfix_h = invert_fixation_time(tbar, N; h = h_model(sc))
    # the same with the effective size reduced by the variance of fitness among
    # parents (Wright-Fisher: Ne ~ N / (1 + Var(w) / mean(w)^2))
    ne = N / (1 + mean(d.varw))
    sfix_ne = invert_fixation_time(tbar, ne)
    # (2) initial coefficient from the realised frequency change (first T0 generations)
    D = d.dp ./ d.pq
    sdp, sdp_se = s_from_D(mean(D)), 2se(D) / (1 - mean(D))^2
    # (2b) the same from the expected (drift-free) change
    E = d.edp ./ d.pq
    sedp, sedp_se = s_from_D(mean(E)), 2se(E) / (1 - mean(E))^2
    # (3) fixation probability from p = 1/2 (genic, Ne = N)
    pf = nfix / (nfix + nlost)
    pf_se = sqrt(pf * (1 - pf) / (nfix + nlost))
    spf = 0 < pf < 1 ? s_from_fixation_probability(pf, N) : NaN
    spf_se = 0 < pf < 1 ? pf_se / (N * pf * (1 - pf)) : NaN
    # with all replicates fixed: one-sided 95% lower bound on u (1 - 0.05^(1/n)) and on s
    spf_lower = pf == 1 ? s_from_fixation_probability(0.05^(1 / nfix), N) : NaN
    # variance relaxation (Fig. 2): variance at fixation over variance at introduction
    ratio = d.Vend[fixed] ./ d.V0[fixed]
    # ratio of the mean variances, with its standard error by the delta method
    ve, v0 = d.Vend[fixed], d.V0[fixed]
    R = mean(ve) / mean(v0)
    R_se = R * sqrt(var(ve) / mean(ve)^2 + var(v0) / mean(v0)^2 - 2cov(ve, v0) / (mean(ve) * mean(v0))) /
           sqrt(length(ve))
    (scenario = sc.name, k = k, N = N, reps = nrow(d), nfix = nfix, nlost = nlost,
     tfix = tbar, tfix_se = tse, s_fix = sfix, s_fix_se = (sfix_hi - sfix_lo) / 2,
     s_fix_h = sfix_h, Ne_wf = ne, s_fix_ne = sfix_ne, s_dp = sdp, s_dp_se = sdp_se,
     s_edp = sedp, s_edp_se = sedp_se, s_swap = mean(d.swap_hom), s_swap_se = se(d.swap_hom),
     pfix = pf, s_pfix = spf, s_pfix_se = spf_se, s_pfix_lower = spf_lower,
     vratio = median(ratio), vratio_of_means = R, vratio_of_means_se = R_se,
     V0 = mean(d.V0), V0_se = se(d.V0), V0_shc = v_shc(sc, k, N), V0_hc = v_hc(sc, k),
     VG = mean(d.VG), genic = NPRIMARY * mean(d.V0),
     s_hc = s_hc(sc), s_hc_max = s_hc_max(sc), s_shc = s_shc(sc, k, N))
end

function print_point_table(S::DataFrame, xname::Symbol, paper)
    for name in unique(S.scenario)
        sc = scenario(name)
        @printf("\n  %s: s_b(HC) = %.4f, max = %.4f, h = %.3f\n", name, s_hc(sc), s_hc_max(sc), h_model(sc))
        @printf("  %5s %4s %5s %7s | %15s %7s %7s | %15s %15s %15s | %15s | %6s %7s\n",
                string(xname), "fix", "lost", "t_fix", "s fix-time", "s(h)", "s(Ne)",
                "s initial dp", "s expected dp", "s swap", "s fix-prob", "paper", "SHC")
        for r in eachrow(S[S.scenario .== name, :])
            x = r[xname]
            pf = isnan(r.s_pfix) ? @sprintf(">%.4f", r.s_pfix_lower) :
                 @sprintf("%.4f±%.4f", r.s_pfix, r.s_pfix_se)
            @printf("  %5s %4d %5d %7.1f | %.4f±%.4f %7.4f %7.4f | %.4f±%.4f %.4f±%.4f %.4f±%.4f | %15s | %6.3f %7.4f\n",
                    string(x), r.nfix, r.nlost, r.tfix, r.s_fix, r.s_fix_se, r.s_fix_h, r.s_fix_ne,
                    r.s_dp, r.s_dp_se, r.s_edp, r.s_edp_se, r.s_swap, r.s_swap_se, pf,
                    paper(name, x), r.s_shc)
        end
    end
end

# ---- Part V: validation of the estimators -----------------------------------------------------

"""
Single-locus Wright-Fisher model, written here without EvoMod: N diploids,
genotype fitnesses 1, 1 + h s, 1 + s, selection then binomial sampling of 2N
genes. Starts at p0; returns whether the allele fixed, the generation of
absorption and the sums of dp and p q over the first T0 generations.
"""
function wf_single_locus(s, h, N, p0)
    p, t, dp, pq = p0, 0, 0.0, 0.0
    while 0 < p < 1
        q = 1 - p
        wbar = p^2 * (1 + s) + 2p * q * (1 + h * s) + q^2
        ps = (p^2 * (1 + s) + p * q * (1 + h * s)) / wbar
        c = 0
        for _ in 1:(2N)
            rand() < ps && (c += 1)
        end
        pn = c / (2N)
        if t < T0
            dp += pn - p
            pq += p * q
        end
        p, t = pn, t + 1
    end
    (fixed = p == 1, t = t, dp = dp, pq = pq)
end

const V_CASES = [(s, 0.5) for s in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1)] ∪
                [(s, 0.806) for s in (0.02, 0.05)]

function run_V()
    println("\n== V: validation of the estimators on a single-locus Wright-Fisher model (N = 200, p0 = 0.5)")
    N = 200
    out = DataFrame[]
    for (i, (s, h)) in enumerate(V_CASES)
        res = replicates(rep -> (Random.seed!(rep); wf_single_locus(s, h, N, 0.5)),
                         [seed_of(1, i, r) for r in 1:REPS_V])
        push!(out, DataFrame(s_true = s, h = h, seed = [seed_of(1, i, r) for r in 1:REPS_V],
                             fixed = [Int(r.fixed) for r in res], t = [r.t for r in res],
                             dp = [r.dp for r in res], pq = [r.pq for r in res]))
    end
    write_csv(csv("modifier_V_reps.csv"), reduce(vcat, out))
end

function summarise_V()
    d = read_csv(csv("modifier_V_reps.csv"))
    N = 200
    S = DataFrame()
    for g in groupby(d, [:s_true, :h], sort = false)
        fx = g.fixed .== 1
        tf = g.t[fx]
        tbar, tse = mean(tf), se(tf)
        D = g.dp ./ g.pq
        pf = mean(fx)
        push!(S, (s_true = g.s_true[1], h = g.h[1], reps = nrow(g), pfix = pf, tfix = tbar, tfix_se = tse,
                  t_theory = conditional_fixation_time(0.5, g.s_true[1], N; h = g.h[1]),
                  pfix_theory = fixation_probability(0.5, g.s_true[1], N; h = g.h[1]),
                  s_fix = invert_fixation_time(tbar, N),
                  s_fix_se = (invert_fixation_time(tbar - tse, N) - invert_fixation_time(tbar + tse, N)) / 2,
                  s_fix_h = invert_fixation_time(tbar, N; h = g.h[1]),
                  s_dp = s_from_D(mean(D)), s_dp_se = 2se(D) / (1 - mean(D))^2,
                  s_pfix = 0 < pf < 1 ? s_from_fixation_probability(pf, N) : NaN,
                  s_pfix_se = 0 < pf < 1 ? sqrt(pf * (1 - pf) / nrow(g)) / (N * pf * (1 - pf)) : NaN))
    end
    write_csv(csv("modifier_V_summary.csv"), S)
    println("\n  true s    h   P(fix) sim/theory   t_fix sim (theory)    s fix-time    s(h)     s initial dp     s fix-prob")
    for r in eachrow(S)
        @printf("  %6.3f %5.3f  %.3f / %.3f   %6.1f±%4.1f (%6.1f)  %.4f±%.4f %.4f  %.4f±%.4f  %.4f±%.4f\n",
                r.s_true, r.h, r.pfix, r.pfix_theory, r.tfix, r.tfix_se, r.t_theory, r.s_fix, r.s_fix_se,
                r.s_fix_h, r.s_dp, r.s_dp_se, r.s_pfix, r.s_pfix_se)
    end
    S
end

function plot_V(S)
    fig = Figure(size = (650, 480))
    ax = Axis(fig[1, 1], xlabel = "true s (homozygote advantage)", ylabel = "recovered s",
              title = "Single-locus Wright-Fisher, N = 200, p0 = 0.5, genic selection")
    G = S[S.h .== 0.5, :]
    lines!(ax, [0, 0.11], [0, 0.11], color = :gray, linestyle = :dash, label = "1:1")
    cols = Makie.wong_colors()
    off = 0.0007
    for (j, (col, secol, lab)) in enumerate(((:s_fix, :s_fix_se, "conditional fixation time"),
                                             (:s_dp, :s_dp_se, "frequency change, first $T0 generations"),
                                             (:s_pfix, :s_pfix_se, "fixation probability")))
        ok = .!isnan.(G[!, col])
        x = G.s_true[ok] .+ (j - 2) * off
        errorbars!(ax, x, G[ok, col], 2 .* G[ok, secol], color = cols[j])
        scatter!(ax, x, G[ok, col], color = cols[j], label = lab)
    end
    axislegend(ax, position = :lt)
    save(joinpath(OUTPUT, "modifier_validation.png"), fig)
    println("  wrote output/modifier_validation.png")
end

# ---- Part B1 (and B2): Fig. 1 -----------------------------------------------------------------

"Run the replicates of one point and return (rows, burn-in trajectories)."
function run_point(sc, k, N, part, point, reps; kwargs...)
    res = replicates(s -> modifier_replicate(sc, k, N, s; kwargs...), [seed_of(part, point, r) for r in 1:reps])
    d = DataFrame([r[1] for r in res])
    gens = res[1][2]
    T = reduce(hcat, [r[3] for r in res])
    traj = DataFrame(scenario = sc.name, k = k, N = N, generation = gens,
                     V = vec(mean(T, dims = 2)), V_se = vec(std(T, dims = 2)) ./ sqrt(reps))
    d, traj
end

function run_B1()
    println("\n== B1: effective selection coefficient against k (Fig. 1), N = 200, $REPS_B1 replicates per point")
    D, TR = DataFrame[], DataFrame[]
    for (si, sc) in enumerate(SCENARIOS), (ki, k) in enumerate(B1_K)
        t = @elapsed d, tr = run_point(sc, k, 200, 2, 10si + ki, REPS_B1)
        @printf("  %s k = %.2f: %d fixed, %d lost, mean t_fix %.1f  (%.0f s)\n", sc.name, k,
                sum(d.fixed), sum(d.lost), mean(d.t[d.fixed .== 1]), t)
        push!(D, d); push!(TR, tr)
    end
    write_csv(csv("modifier_B1_reps.csv"), reduce(vcat, D))
    write_csv(csv("modifier_B1_burnin.csv"), reduce(vcat, TR))
end

function summarise_set(d)
    S = DataFrame()
    for g in groupby(d, [:scenario, :k, :N], sort = false)
        push!(S, summarise_point(g, scenario(g.scenario[1]), g.k[1], Int(g.N[1])))
    end
    S
end

function summarise_B1()
    d = read_csv(csv("modifier_B1_reps.csv"))
    S = summarise_set(d)
    write_csv(csv("modifier_B1_summary.csv"), S)
    println("\n  Estimates of the selection coefficient of b (homozygote advantage s_b), ±1 SE.")
    println("  s fix-time: the paper's method (inverted conditional fixation time, genic, Ne = N);")
    println("  s(h): same with the model's dominance; s(Ne): same with Ne = N / (1 + Var(w)/w^2);")
    println("  s initial dp: realised frequency change, first $T0 generations; s expected dp: its")
    println("  drift-free expectation; s swap: eqs. 15-16 on the simulated backgrounds;")
    println("  paper: read from Fig. 1; SHC: eq. 25 with keff, initial value.")
    print_point_table(S, :k, (name, k) -> paper_value(PAPER_FIG1, name, PAPER_K, k))
    # the equilibrium variance before b: which house-of-cards form it matches
    tr = read_csv(csv("modifier_B1_burnin.csv"))
    println("\n  Equilibrium variance of a primary locus value at the end of the burn-in (mean over loci and replicates)")
    println("  and its plateau check: mean over the last quarter of the burn-in / mean over the third quarter.")
    @printf("  %5s %5s | %10s | %10s %10s %10s %10s | %8s\n", "scen", "k", "simulated", "SHC eq.24",
            "HC mu/all", "HC mu/loc", "HC k", "plateau")
    for r in eachrow(S)
        sc = scenario(r.scenario)
        t = tr[(tr.scenario .== r.scenario) .& (tr.k .== r.k), :]
        G = maximum(t.generation)
        q3 = mean(t.V[(t.generation .> G / 2) .& (t.generation .<= 3G / 4)])
        q4 = mean(t.V[t.generation .> 3G / 4])
        @printf("  %5s %5.2f | %.6f±%.6f | %10.6f %10.6f %10.6f %10.6f | %8.3f\n", r.scenario, r.k, r.V0, r.V0_se,
                r.V0_shc, r.V0_hc, 2 * r.V0_hc, 2sc.rate / r.k, q4 / q3)
    end
    println("  (HC mu/all: 2 mu / keff with mu per allele; HC mu/loc: the same with mu per diploid locus,")
    println("   i.e. 2 x the per-allele rate; HC k: 2 mu / k, the quadratic approximation without the environment)")
    S
end

function plot_B1(S)
    tr = read_csv(csv("modifier_B1_burnin.csv"))
    # burn-in trajectories
    fig = Figure(size = (1200, 380))
    for (j, sc) in enumerate(SCENARIOS)
        ax = Axis(fig[1, j], xlabel = "generation of burn-in", ylabel = j == 1 ? "mean variance of a primary locus value" : "",
                  title = sc.name, yscale = log10)
        for (i, k) in enumerate(B1_K)
            t = tr[(tr.scenario .== sc.name) .& (tr.k .== k) .& (tr.generation .> 0), :]
            lines!(ax, t.generation, t.V, color = Makie.wong_colors()[i], label = "k = $k")
            hlines!(ax, [v_shc(sc, k, 200)], color = Makie.wong_colors()[i], linestyle = :dot)
        end
        j == 3 && axislegend(ax, position = :rb, labelsize = 10)
    end
    Label(fig[0, :], "Burn-in, N = 200: mean over $(REPS_B1) replicates (dotted: stochastic house of cards, eq. 24)")
    save(joinpath(OUTPUT, "modifier_burnin.png"), fig)
    println("  wrote output/modifier_burnin.png")

    fig = Figure(size = (1250, 500))
    cols = Makie.wong_colors()
    kk = range(0.01, 0.85, length = 100)
    for (j, sc) in enumerate(SCENARIOS)
        s = S[S.scenario .== sc.name, :]
        ax = Axis(fig[1, j], xlabel = "k (strength of stabilizing selection)",
                  ylabel = j == 1 ? "selection coefficient of b" : "", title = sc.name)
        hlines!(ax, [s_hc(sc)], color = :black, linestyle = :dash, label = "house of cards, eq. 17")
        s_hc_max(sc) < 0.12 && hlines!(ax, [s_hc_max(sc)], color = :black, linestyle = :dashdot,
                                       label = "HC maximum, eq. 18")
        lines!(ax, kk, [s_shc(sc, k, 200) for k in kk], color = :gray, linestyle = :dot,
               label = "initial, stochastic HC (eq. 25, keff)")
        off = 0.006
        errorbars!(ax, s.k, s.s_fix, 2 .* s.s_fix_se, color = cols[1])
        scatter!(ax, s.k, s.s_fix, color = cols[1], label = "effective (fixation time, ±2 SE)")
        errorbars!(ax, s.k .+ off, s.s_dp, 2 .* s.s_dp_se, color = cols[2])
        scatter!(ax, s.k .+ off, s.s_dp, color = cols[2], marker = :utriangle, label = "initial (dp, first $T0 gen., ±2 SE)")
        scatter!(ax, s.k .- off, s.s_swap, color = cols[3], marker = :diamond, label = "expected initial (eqs. 15-16 on simulated backgrounds)")
        scatter!(ax, PAPER_K, PAPER_FIG1[sc.name], marker = :rect, color = :transparent, strokecolor = :black,
                 strokewidth = 1.5, markersize = 11, label = "read from the paper's Fig. 1")
        j == 1 && Legend(fig[2, 1:3], ax, orientation = :horizontal, nbanks = 2, labelsize = 11, framevisible = false)
    end
    Label(fig[0, :], "Fig. 1 of Wagner et al. (1997): selection coefficient of the canalizing modifier, N = 200, $(REPS_B1) replicates per point")
    save(joinpath(OUTPUT, "modifier_fig1.png"), fig)
    println("  wrote output/modifier_fig1.png")
end

# ---- Part B2: Fig. 2 --------------------------------------------------------------------------

function summarise_B2(S)
    println("\n  Variance of the primary locus values at fixation of b / at introduction, over the replicates")
    println("  where b fixed: median of the per-replicate ratios, and ratio of the mean variances (±1 SE).")
    println("  Variance = variance over individuals of each primary locus value, averaged over the 50 loci.")
    @printf("  %5s %5s | %12s %13s | %6s | %8s %8s\n", "scen", "k", "median ratio", "ratio of means", "paper",
            "HC max", "SHC max")
    for r in eachrow(S)
        sc = scenario(r.scenario)
        @printf("  %5s %5.2f | %12.2f %6.2f±%5.2f | %6.1f | %8.1f %8.2f\n", r.scenario, r.k, r.vratio,
                r.vratio_of_means, r.vratio_of_means_se, paper_value(PAPER_FIG2, r.scenario, PAPER_K, r.k), 1 / sc.cbb^2,
                v_shc(sc, r.k, 200; c = sc.cbb) / v_shc(sc, r.k, 200))
    end
    println("  (HC max = 1 / c_bb^2, the ratio of the house-of-cards variances in bb and BB backgrounds;")
    println("   SHC max = the same ratio for eq. 24. Both are the ratios after full relaxation, not at fixation.)")
end

function plot_B2(S)
    fig = Figure(size = (1000, 520))
    ax = Axis(fig[1, 1], xlabel = "k", ylabel = "Var(y at fixation) / Var(y at introduction)",
              title = "Fig. 2: relaxation of the variance of the primary loci, N = 200")
    cols = Makie.wong_colors()
    for (j, name) in enumerate(["LMSC", "LMWC", "HMSC"])
        s = S[S.scenario .== name, :]
        c = name == "HMSC" ? :gray : cols[j]
        errorbars!(ax, s.k, s.vratio_of_means, 2 .* s.vratio_of_means_se, color = c)
        scatterlines!(ax, s.k, s.vratio_of_means, color = c,
                      label = "$name ratio of mean variances (±2 SE)" * (name == "HMSC" ? ", not in the paper" : ""))
        scatter!(ax, s.k .+ 0.008, s.vratio, color = c, marker = :utriangle, markersize = 8,
                 label = "$name median of per-replicate ratios")
        haskey(PAPER_FIG2, name) &&
            scatter!(ax, PAPER_K, PAPER_FIG2[name], marker = :rect, color = :transparent, strokecolor = c,
                     strokewidth = 1.5, markersize = 11, label = "$name read from the paper's Fig. 2")
    end
    hlines!(ax, [4.0], color = cols[2], linestyle = :dash, label = "LMWC house-of-cards limit 1/c_bb² = 4")
    Legend(fig[1, 2], ax, labelsize = 10, framevisible = false)
    save(joinpath(OUTPUT, "modifier_fig2.png"), fig)
    println("  wrote output/modifier_fig2.png")
end

# ---- Part B3: Fig. 3 --------------------------------------------------------------------------

function run_B3()
    println("\n== B3: effective selection coefficient against N at k = $K_FIG3 (Fig. 3), $REPS_B3 replicates per point")
    D = DataFrame[]
    b1 = isfile(csv("modifier_B1_reps.csv")) ? read_csv(csv("modifier_B1_reps.csv")) : nothing
    for (si, sc) in enumerate(SCENARIOS), (ni, N) in enumerate(PAPER_N)
        if N == 200 && b1 !== nothing && REPS_B3 == REPS_B1 && K_FIG3 in B1_K &&
           count((b1.scenario .== sc.name) .& (b1.k .== K_FIG3)) == REPS_B1
            println("  $(sc.name) N = 200: reusing the B1 runs at k = $K_FIG3")
            push!(D, b1[(b1.scenario .== sc.name) .& (b1.k .== K_FIG3), :])
            continue
        end
        t = @elapsed d, _ = run_point(sc, K_FIG3, N, 3, 10si + ni, REPS_B3)
        @printf("  %s N = %d: %d fixed, %d lost  (%.0f s)\n", sc.name, N, sum(d.fixed), sum(d.lost), t)
        push!(D, d)
    end
    # the B1 rows were read back from CSV (numbers as Float64): use the same types for all
    D = [mapcols(c -> eltype(c) <: Real ? Float64.(c) : string.(c), d) for d in D]
    write_csv(csv("modifier_B3_reps.csv"), reduce(vcat, D))
end

function summarise_B3()
    d = read_csv(csv("modifier_B3_reps.csv"))
    S = summarise_set(d)
    write_csv(csv("modifier_B3_summary.csv"), S)
    print_point_table(S, :N, (name, N) -> paper_value(PAPER_FIG3, name, PAPER_N, N))
    S
end

function plot_B3(S)
    fig = Figure(size = (1250, 500))
    cols = Makie.wong_colors()
    NN = range(80, 520, length = 100)
    for (j, sc) in enumerate(SCENARIOS)
        s = S[S.scenario .== sc.name, :]
        ax = Axis(fig[1, j], xlabel = "N (parental population size)", ylabel = j == 1 ? "selection coefficient of b" : "",
                  title = sc.name)
        hlines!(ax, [s_hc(sc)], color = :black, linestyle = :dash, label = "house of cards, eq. 17")
        lines!(ax, NN, [s_shc(sc, K_FIG3, N) for N in NN], color = :gray, linestyle = :dot,
               label = "initial, stochastic HC (eq. 25, keff)")
        errorbars!(ax, s.N, s.s_fix, 2 .* s.s_fix_se, color = cols[1])
        scatter!(ax, s.N, s.s_fix, color = cols[1], label = "effective (fixation time, ±2 SE)")
        errorbars!(ax, s.N .+ 8, s.s_dp, 2 .* s.s_dp_se, color = cols[2])
        scatter!(ax, s.N .+ 8, s.s_dp, color = cols[2], marker = :utriangle, label = "initial (dp, ±2 SE)")
        scatter!(ax, s.N .- 8, s.s_swap, color = cols[3], marker = :diamond, label = "expected initial (eqs. 15-16)")
        scatter!(ax, PAPER_N, PAPER_FIG3[sc.name], marker = :rect, color = :transparent, strokecolor = :black,
                 strokewidth = 1.5, markersize = 11, label = "read from the paper's Fig. 3")
        j == 1 && Legend(fig[2, 1:3], ax, orientation = :horizontal, nbanks = 2, labelsize = 11, framevisible = false)
    end
    Label(fig[0, :], "Fig. 3 of Wagner et al. (1997): selection coefficient against N, k = $K_FIG3 (inferred), $(REPS_B3) replicates per point")
    save(joinpath(OUTPUT, "modifier_fig3.png"), fig)
    println("  wrote output/modifier_fig3.png")
end

# ---- Part B4: no fitness benefit --------------------------------------------------------------
#
# Discussion, p. 344 (PDF p. 16): "In the case of mutation-selection equilibrium
# there is no fitness benefit expected from genetic canalization." We compare the
# mean fitness (mean of exp(-k z^2) over individuals) at balance before b with
# the mean fitness at a new balance in a population fixed for bb. To avoid
# conditioning on fixation, all modifier alleles are set to b at the end of the
# "before" window; the population then relaxes for B4_RELAX generations and is
# measured for B4_MEASURE more.

const B4_POINTS = [(n, k) for n in ("HMSC", "LMSC", "LMWC") for k in (0.05, 0.5)]
const B4_BURN, B4_MEASURE, B4_RELAX = 3000, 2000, 4000

function b4_replicate(sc, k, N, seed)
    Random.seed!(seed)
    model = modifier_model(sc)
    pop = evolve(model, selection(B4_BURN + B4_MEASURE, k); n = N, record_every = 10)
    r = pop.records
    before = r.generation .> B4_BURN
    prim = 1:NPRIMARY
    g = copy(genomes(pop))
    g[1, 2MOD - 1, :] .= 1.0
    g[1, 2MOD, :] .= 1.0
    pop2 = evolve(model, selection(B4_RELAX + B4_MEASURE, k); n = N, initial = g, record_every = 10)
    q = pop2.records
    after = q.generation .> B4_RELAX
    (scenario = sc.name, k = k, N = N, seed = seed,
     w_before = mean(r.mean_fitness[before]), w_after = mean(q.mean_fitness[after]),
     VG_before = mean(G[1, 1] for G in r.G[before]), VG_after = mean(G[1, 1] for G in q.G[after]),
     Vy_before = mean(mean(diag(C)[prim]) for C in r.cov_u[before]),
     Vy_after = mean(mean(diag(C)[prim]) for C in q.cov_u[after]),
     mean_before = mean(abs(m[1]) for m in r.mean_x[before]), mean_after = mean(abs(m[1]) for m in q.mean_x[after])),
    (q.generation, q.mean_fitness, [mean(diag(C)[prim]) for C in q.cov_u])
end

function run_B4()
    println("\n== B4: mean fitness before b and after b has fixed, N = 200, $REPS_B4 replicates per point")
    D, TR = DataFrame[], DataFrame[]
    for (i, (name, k)) in enumerate(B4_POINTS)
        sc = scenario(name)
        t = @elapsed res = replicates(s -> b4_replicate(sc, k, 200, s), [seed_of(4, i, r) for r in 1:REPS_B4])
        @printf("  %s k = %.2f  (%.0f s)\n", name, k, t)
        push!(D, DataFrame([r[1] for r in res]))
        gens = res[1][2][1]
        push!(TR, DataFrame(scenario = name, k = k, generation = gens,
                            w = vec(mean(reduce(hcat, [r[2][2] for r in res]), dims = 2)),
                            Vy = vec(mean(reduce(hcat, [r[2][3] for r in res]), dims = 2))))
    end
    write_csv(csv("modifier_B4_reps.csv"), reduce(vcat, D))
    write_csv(csv("modifier_B4_trajectory.csv"), reduce(vcat, TR))
end

# Expected mean fitness E exp(-k z^2) for z ~ N(0, Ve + VG): 1 / sqrt(1 + 2 k (Ve + VG)).
mean_fitness_theory(k, VG) = 1 / sqrt(1 + 2k * (VE + VG))

function summarise_B4()
    d = read_csv(csv("modifier_B4_reps.csv"))
    S = DataFrame()
    for g in groupby(d, [:scenario, :k], sort = false)
        sc, k = scenario(g.scenario[1]), g.k[1]
        diff = g.w_after .- g.w_before
        VGb, VGa = NPRIMARY * v_shc(sc, k, 200), NPRIMARY * sc.cbb^2 * v_shc(sc, k, 200; c = sc.cbb)
        push!(S, (scenario = sc.name, k = k, w_before = mean(g.w_before), w_before_se = se(g.w_before),
                  w_after = mean(g.w_after), w_after_se = se(g.w_after), diff = mean(diff), diff_se = se(diff),
                  VG_before = mean(g.VG_before), VG_after = mean(g.VG_after),
                  Vy_before = mean(g.Vy_before), Vy_after = mean(g.Vy_after),
                  w_before_shc = mean_fitness_theory(k, VGb), w_after_shc = mean_fitness_theory(k, VGa),
                  w_hc = mean_fitness_theory(k, NPRIMARY * 2sc.rate / keff(k))))
    end
    write_csv(csv("modifier_B4_summary.csv"), S)
    println("\n  Mean fitness (mean of exp(-k z^2) over individuals, averaged over $B4_MEASURE generations), ±1 SE over replicates.")
    println("  Predictions: 1/sqrt(1 + 2k(Ve + VG)) with VG from the stochastic house of cards (eq. 24) in")
    println("  BB (before) and bb (after) backgrounds; the infinite-population house of cards gives the same")
    println("  VG = 2u/keff, and so the same fitness, before and after.")
    @printf("  %5s %5s | %15s %15s %16s | %8s %8s | %8s %8s | %7s\n", "scen", "k", "w before", "w after",
            "after - before", "VG bef", "VG aft", "SHC bef", "SHC aft", "HC")
    for r in eachrow(S)
        @printf("  %5s %5.2f | %.5f±%.5f %.5f±%.5f %+.5f±%.5f | %8.4f %8.4f | %8.5f %8.5f | %7.5f\n", r.scenario, r.k,
                r.w_before, r.w_before_se, r.w_after, r.w_after_se, r.diff, r.diff_se, r.VG_before, r.VG_after,
                r.w_before_shc, r.w_after_shc, r.w_hc)
    end
    S
end

function plot_B4(S)
    tr = read_csv(csv("modifier_B4_trajectory.csv"))
    fig = Figure(size = (1150, 450))
    ax = Axis(fig[1, 1], ylabel = "mean fitness after - before", xticks = (1:nrow(S), ["$(r.scenario)\nk=$(r.k)" for r in eachrow(S)]),
              title = "Mean fitness at balance: bb population minus BB population")
    hlines!(ax, [0.0], color = :black)
    errorbars!(ax, 1:nrow(S), S.diff, 2 .* S.diff_se, color = :black)
    scatter!(ax, 1:nrow(S), S.diff, color = :black, label = "simulated (±2 SE)")
    scatter!(ax, (1:nrow(S)) .+ 0.15, S.w_after_shc .- S.w_before_shc, marker = :rect, color = :transparent,
             strokecolor = :red, strokewidth = 1.5, label = "stochastic house of cards (eq. 24)")
    lo = min(0.0, minimum(S.diff .- 2 .* S.diff_se), minimum(S.w_after_shc .- S.w_before_shc))
    hi = max(maximum(S.diff .+ 2 .* S.diff_se), maximum(S.w_after_shc .- S.w_before_shc))
    ylims!(ax, lo - 0.1 * (hi - lo), hi + 0.25 * (hi - lo))
    xlims!(ax, 0.5, nrow(S) + 0.5)
    axislegend(ax, position = :rt, labelsize = 10)
    ax2 = Axis(fig[1, 2], xlabel = "generations since b was fixed", ylabel = "mean fitness / mean fitness before",
               title = "Approach to the new balance (mean over replicates, 100-generation bins)")
    cols = Makie.wong_colors()
    for (i, r) in enumerate(eachrow(S))
        t = tr[(tr.scenario .== r.scenario) .& (tr.k .== r.k), :]
        b = [mean(t.w[(t.generation .> g) .& (t.generation .<= g + 100)]) for g in 0:100:(maximum(t.generation) - 100)]
        lines!(ax2, collect(50:100:(100 * length(b))), b ./ r.w_before, color = cols[i], label = "$(r.scenario) k=$(r.k)")
    end
    hlines!(ax2, [1.0], color = :black, linestyle = :dash)
    axislegend(ax2, position = :rb, labelsize = 9)
    save(joinpath(OUTPUT, "modifier_B4.png"), fig)
    println("  wrote output/modifier_B4.png")
end

# ---- Part B5: modifier with a direct effect -----------------------------------------------------
#
# p. 337 (PDF p. 9): if b also adds delta to the character, a rare b is selected
# iff 2 (1 - c_Bb^2) u - k delta^2 > 0, so only for k below 2 (1 - c_Bb^2) u / delta^2
# (eq. 28). Scenario LMSC (house of cards applies). b starts rare (p0 = 0.1, all
# carriers heterozygous) in a population at balance, and we measure the initial
# change in its frequency over B5_T generations in many introductions from each
# burned-in population.

const B5_SC = "LMSC"
const B5_DELTA = sqrt(0.08)          # paper's limit 2(1 - 0.45^2)(0.005)/0.08 = 0.1
const B5_K = [0.02, 0.05, 0.1, 0.15, 0.25, 0.5, 0.83]
const B5_NB, B5_T = 40, 5            # copies of b introduced (of 2N = 400), generations measured

# Selection coefficient of a rare heterozygote: the paper's eq. 28 form (quadratic
# fitness, house of cards), the same with keff, and with the stochastic house of cards.
s_het_paper(sc, k, delta) = 2 * (1 - sc.cBb^2) * u_total(sc) - k * delta^2
s_het_hc(sc, k, delta) = 2 * (1 - sc.cBb^2) * u_total(sc) - keff(k) * delta^2
s_het_shc(sc, k, delta, N) = keff(k) * ((1 - sc.cBb^2) * NPRIMARY * v_shc(sc, k, N) - delta^2)

function b5_burnin(sc, k, N, seed)
    Random.seed!(seed)
    model = modifier_model(sc; delta = B5_DELTA)
    pop = evolve(model, selection(burn_length(N), k); n = N, record_every = 10^9)
    S = background_sums(pop, MOD)
    sw = swap_coefficients(S, sc, k; delta = B5_DELTA)
    g = copy(genomes(pop))
    out = []
    for j in 1:INTROS_B5
        Random.seed!(seed * 1000 + j)
        gj = introduce_b!(copy(g), MOD, B5_NB; distinct = true)
        p0 = evolve(model, selection(0, k); n = N, initial = gj, record_every = 10^9)
        p = bfreq(p0, MOD)
        dp = edp = pq = 0.0
        for _ in 1:B5_T
            (0 < p < 1) || break
            edp += expected_next_freq(p0, MOD, k) - p
            pq += p * (1 - p)
            evolve(p0, selection(1, k))
            pn = bfreq(p0, MOD)
            dp += pn - p
            p = pn
        end
        push!(out, (scenario = sc.name, k = k, N = N, seed = seed, intro = j, dp = dp, edp = edp, pq = pq,
                    swap_het = sw.het, mean_x = mean(S), VG = var(S), Vy = primary_var(pop, MOD)))
    end
    DataFrame(out)
end

function run_B5()
    println("\n== B5: modifier with a direct effect delta = $(round(B5_DELTA, digits = 4)), $B5_SC, N = 200,",
            " $BURNS_B5 burn-ins x $INTROS_B5 introductions per k")
    sc = scenario(B5_SC)
    D = DataFrame[]
    for (i, k) in enumerate(B5_K)
        t = @elapsed res = replicates(s -> b5_burnin(sc, k, 200, s), [seed_of(5, i, r) for r in 1:BURNS_B5])
        @printf("  k = %.2f  (%.0f s)\n", k, t)
        append!(D, res)
    end
    write_csv(csv("modifier_B5_reps.csv"), reduce(vcat, D))
end

function summarise_B5()
    d = read_csv(csv("modifier_B5_reps.csv"))
    sc = scenario(B5_SC)
    S = DataFrame()
    for g in groupby(d, :k, sort = true)
        # one estimate per burn-in (sum over its introductions), then mean and SE over burn-ins
        per = combine(groupby(g, :seed), :dp => sum => :dp, :edp => sum => :edp, :pq => sum => :pq,
                      :swap_het => first => :swap_het)
        sdp, sedp = per.dp ./ per.pq, per.edp ./ per.pq
        k = g.k[1]
        push!(S, (k = k, s_dp = mean(sdp), s_dp_se = se(sdp), s_edp = mean(sedp), s_edp_se = se(sedp),
                  s_swap = mean(per.swap_het), s_swap_se = se(per.swap_het),
                  paper = s_het_paper(sc, k, B5_DELTA), hc = s_het_hc(sc, k, B5_DELTA),
                  shc = s_het_shc(sc, k, B5_DELTA, 200), mean_x = mean(g.mean_x), Vy = mean(g.Vy)))
    end
    write_csv(csv("modifier_B5_summary.csv"), S)
    klim_paper = 2 * (1 - sc.cBb^2) * u_total(sc) / B5_DELTA^2
    ke_lim = klim_paper
    klim_hc = ke_lim / (1 - 2VE * ke_lim)           # keff(k) = klim_paper
    # the k where the stochastic house-of-cards coefficient changes sign (bisection)
    lo, hi = 0.001, 2.0
    for _ in 1:60
        m = (lo + hi) / 2
        s_het_shc(sc, m, B5_DELTA, 200) > 0 ? (lo = m) : (hi = m)
    end
    klim_shc = (lo + hi) / 2
    @printf("\n  Predicted limit k: paper eq. 28 %.3f; with keff %.3f; stochastic HC with keff %.3f\n",
            klim_paper, klim_hc, klim_shc)
    println("  Selection coefficient of the heterozygote Bb (rare b), ±1 SE over burn-ins:")
    @printf("  %5s | %17s %17s %17s | %8s %8s %8s\n", "k", "realised dp/pq", "expected dp/pq", "swap (eq.15)",
            "eq. 28", "HC keff", "SHC")
    for r in eachrow(S)
        @printf("  %5.2f | %+.5f±%.5f %+.5f±%.5f %+.5f±%.5f | %+.5f %+.5f %+.5f\n", r.k, r.s_dp, r.s_dp_se,
                r.s_edp, r.s_edp_se, r.s_swap, r.s_swap_se, r.paper, r.hc, r.shc)
    end
    S, (klim_paper, klim_hc, klim_shc)
end

function plot_B5(S, lims)
    sc = scenario(B5_SC)
    fig = Figure(size = (700, 480))
    ax = Axis(fig[1, 1], xlabel = "k", ylabel = "selection coefficient of Bb (rare b)",
              title = "B5: canalizing modifier with direct effect δ = $(round(B5_DELTA, digits = 3)), $B5_SC, N = 200")
    kk = range(0.01, 0.85, length = 200)
    hlines!(ax, [0.0], color = :black)
    lines!(ax, kk, [s_het_paper(sc, k, B5_DELTA) for k in kk], color = :black, linestyle = :dash,
           label = "2(1 - c_Bb²)u - kδ² (eq. 28)")
    lines!(ax, kk, [s_het_hc(sc, k, B5_DELTA) for k in kk], color = :gray, linestyle = :dashdot,
           label = "same with keff")
    lines!(ax, kk, [s_het_shc(sc, k, B5_DELTA, 200) for k in kk], color = :gray, linestyle = :dot,
           label = "stochastic house of cards, keff")
    cols = Makie.wong_colors()
    off = 0.006
    errorbars!(ax, S.k, S.s_dp, 2 .* S.s_dp_se, color = cols[1])
    scatter!(ax, S.k, S.s_dp, color = cols[1], label = "realised dp / pq, first $B5_T gen. (±2 SE)")
    errorbars!(ax, S.k .+ off, S.s_edp, 2 .* S.s_edp_se, color = cols[2])
    scatter!(ax, S.k .+ off, S.s_edp, color = cols[2], marker = :utriangle, label = "expected (drift-free) dp / pq (±2 SE)")
    errorbars!(ax, S.k .- off, S.s_swap, 2 .* S.s_swap_se, color = cols[3])
    scatter!(ax, S.k .- off, S.s_swap, color = cols[3], marker = :diamond, label = "eq. 15 on simulated backgrounds (±2 SE)")
    vlines!(ax, [lims[1]], color = :black, linestyle = :dash)
    axislegend(ax, position = :lb, labelsize = 9)
    save(joinpath(OUTPUT, "modifier_B5.png"), fig)
    println("  wrote output/modifier_B5.png")
end

# ---- Part B6: linkage (extension) -------------------------------------------------------------
#
# Eqs. 21-23 (PDF p. 8): with complete linkage each modifier background reaches
# its own mutation-selection balance and the coefficient of b approaches zero.
# The modifier is put in the middle of the 50 primary loci (locus 26 of 51), with
# recombination fraction r between every pair of adjacent loci (so the primary
# loci are linked to each other too). r = 0.5 is free recombination.

const B6_SC, B6_K = "LMSC", 0.25
const B6_R = [0.5, 0.1, 0.02, 0.005, 0.0]
const B6_MI = 26

function run_B6()
    println("\n== B6: linkage between the modifier and the primary loci, $B6_SC, k = $B6_K, N = 200, $REPS_B6 replicates")
    sc = scenario(B6_SC)
    D, TR = DataFrame[], DataFrame[]
    for (i, r) in enumerate(B6_R)
        t = @elapsed d, tr = run_point(sc, B6_K, 200, 6, i, REPS_B6; mi = B6_MI,
                                      recombination = linkage(fill(r, NPRIMARY)), label = "r=$r")
        d.r = fill(r, nrow(d))
        tr.r = fill(r, nrow(tr))
        @printf("  r = %.3f: %d fixed, %d lost  (%.0f s)\n", r, sum(d.fixed), sum(d.lost), t)
        push!(D, d); push!(TR, tr)
    end
    write_csv(csv("modifier_B6_reps.csv"), reduce(vcat, D))
    write_csv(csv("modifier_B6_burnin.csv"), reduce(vcat, TR))
end

function summarise_B6()
    d = read_csv(csv("modifier_B6_reps.csv"))
    sc = scenario(B6_SC)
    S = DataFrame()
    for g in groupby(d, :r, sort = false)
        push!(S, merge((r = g.r[1],), summarise_point(g, sc, B6_K, 200)))
    end
    write_csv(csv("modifier_B6_summary.csv"), S)
    tr = isfile(csv("modifier_B6_burnin.csv")) ? read_csv(csv("modifier_B6_burnin.csv")) : nothing
    plateau(r) = tr === nothing ? NaN : begin
        t = tr[tr.r .== r, :]
        G = maximum(t.generation)
        mean(t.V[t.generation .> 3G / 4]) / mean(t.V[(t.generation .> G / 2) .& (t.generation .<= 3G / 4)])
    end
    @printf("\n  %6s | %5s %4s %7s | %15s | %15s %15s %15s | %10s %7s | %6s\n", "r", "fix", "lost", "t_fix",
            "s fix-time", "s initial dp", "s expected dp", "s swap", "V0", "plateau", "ratio")
    for r in eachrow(S)
        @printf("  %6.3f | %5d %4d %7.1f | %.4f±%.4f | %.4f±%.4f %.4f±%.4f %.4f±%.4f | %.6f %7.3f | %6.2f\n", r.r, r.nfix,
                r.nlost, r.tfix, r.s_fix, r.s_fix_se, r.s_dp, r.s_dp_se, r.s_edp, r.s_edp_se, r.s_swap, r.s_swap_se,
                r.V0, plateau(r.r), r.vratio_of_means)
    end
    @printf("  house of cards (eq. 17): %.4f; Fig. 1 read-off at k = 0.25: %.3f\n", s_hc(sc),
            paper_value(PAPER_FIG1, B6_SC, PAPER_K, 0.25))
    S
end

function plot_B6(S)
    sc = scenario(B6_SC)
    xr = [r == 0 ? 1e-4 : r for r in S.r]
    fig = Figure(size = (650, 450))
    ax = Axis(fig[1, 1], xlabel = "recombination fraction between adjacent loci (0 plotted at 1e-4)",
              ylabel = "selection coefficient of b", xscale = log10,
              title = "B6 (extension): linkage, $(B6_SC), k = $(B6_K), N = 200")
    cols = Makie.wong_colors()
    hlines!(ax, [s_hc(sc)], color = :black, linestyle = :dash, label = "house of cards, eq. 17")
    hlines!(ax, [0.0], color = :black)
    errorbars!(ax, xr, S.s_fix, 2 .* S.s_fix_se, color = cols[1])
    scatter!(ax, xr, S.s_fix, color = cols[1], label = "effective (fixation time, ±2 SE)")
    errorbars!(ax, xr .* 1.15, S.s_dp, 2 .* S.s_dp_se, color = cols[2])
    scatter!(ax, xr .* 1.15, S.s_dp, color = cols[2], marker = :utriangle, label = "initial (dp, ±2 SE)")
    scatter!(ax, xr ./ 1.15, S.s_swap, color = cols[3], marker = :diamond, label = "expected initial (eqs. 15-16)")
    axislegend(ax, position = :rb, labelsize = 9)
    save(joinpath(OUTPUT, "modifier_B6.png"), fig)
    println("  wrote output/modifier_B6.png")
end

# ---- Part VS: viability selection, the paper's life cycle ----------------------------------------
#
# The paper (p. 332) forms each offspring from a random female and a random male
# and keeps it with probability equal to its fitness until N survive. EvoMod's
# viability_selection(mates = 10, offspring_per_mate = 1) gives each of the N/2
# females 10 zygotes by 10 random males, culls them by viability and keeps N
# survivors at random: close to the paper's scheme (the number of offspring per
# parent is nearly Poisson and does not depend on the parent's phenotype).

const VS_POINTS = [("LMSC", 0.05), ("LMSC", 0.83), ("HMSC", 0.83)]

function run_VS()
    println("\n== VS: B1 points under viability selection (separate sexes, culling of zygotes), $REPS_VS replicates")
    D = DataFrame[]
    for (i, (name, k)) in enumerate(VS_POINTS)
        sc = scenario(name)
        t = @elapsed d, _ = run_point(sc, k, 200, 7, i, REPS_VS;
                                      life_cycle = viability_selection(mates = 10, offspring_per_mate = 1),
                                      label = "viability")
        @printf("  %s k = %.2f: %d fixed, %d lost  (%.0f s)\n", name, k, sum(d.fixed), sum(d.lost), t)
        push!(D, d)
    end
    write_csv(csv("modifier_VS_reps.csv"), reduce(vcat, D))
end

function summarise_VS()
    d = read_csv(csv("modifier_VS_reps.csv"))
    S = summarise_set(d)
    write_csv(csv("modifier_VS_summary.csv"), S)
    b1 = isfile(csv("modifier_B1_summary.csv")) ? read_csv(csv("modifier_B1_summary.csv")) : nothing
    println("\n  Viability selection vs Wright-Fisher (B1). The drift-free expected change is not computed")
    println("  under viability selection (its formula is for Wright-Fisher).")
    @printf("  %5s %5s | %21s | %15s %15s | %10s %10s | %6s\n", "scen", "k", "s fix-time VS / WF", "s dp VS",
            "s dp WF", "V0 VS", "V0 WF", "paper")
    for r in eachrow(S)
        w = b1 === nothing ? nothing : b1[(b1.scenario .== r.scenario) .& (b1.k .== r.k), :]
        wf = (w === nothing || nrow(w) == 0) ? (s_fix = NaN, s_fix_se = NaN, s_dp = NaN, s_dp_se = NaN, V0 = NaN) : w[1, :]
        @printf("  %5s %5.2f | %.4f±%.4f / %.4f | %.4f±%.4f %.4f±%.4f | %.6f %.6f | %6.3f\n", r.scenario, r.k,
                r.s_fix, r.s_fix_se, wf.s_fix, r.s_dp, r.s_dp_se, wf.s_dp, wf.s_dp_se, r.V0, wf.V0,
                paper_value(PAPER_FIG1, r.scenario, PAPER_K, r.k))
    end
    S
end

# ---- Main ---------------------------------------------------------------------------------

function main()
    println("modifier.jl: Wagner et al. (1997), modifier model. Threads: ", Threads.nthreads(),
            FULL ? ", full run" : ", default run", PLOT_ONLY ? ", plots only" : "", ". Parts: ", join(PARTS, ","))
    timings = Dict{String, Float64}()
    if "V" in PARTS
        timings["V"] = @elapsed begin
            PLOT_ONLY || run_V()
            plot_V(summarise_V())
        end
    end
    need_B1 = "B1" in PARTS || ("B2" in PARTS && !isfile(csv("modifier_B1_reps.csv")))
    if need_B1
        timings["B1"] = @elapsed begin
            PLOT_ONLY || run_B1()
            S1 = summarise_B1()
            plot_B1(S1)
        end
    end
    if "B2" in PARTS
        S1 = summarise_set(read_csv(csv("modifier_B1_reps.csv")))
        summarise_B2(S1)
        plot_B2(S1)
    end
    if "B3" in PARTS
        timings["B3"] = @elapsed begin
            PLOT_ONLY || run_B3()
            plot_B3(summarise_B3())
        end
    end
    if "B4" in PARTS
        timings["B4"] = @elapsed begin
            PLOT_ONLY || run_B4()
            plot_B4(summarise_B4())
        end
    end
    if "B5" in PARTS
        timings["B5"] = @elapsed begin
            PLOT_ONLY || run_B5()
            plot_B5(summarise_B5()...)
        end
    end
    if "B6" in PARTS
        timings["B6"] = @elapsed begin
            PLOT_ONLY || run_B6()
            plot_B6(summarise_B6())
        end
    end
    if "VS" in PARTS
        timings["VS"] = @elapsed begin
            PLOT_ONLY || run_VS()
            summarise_VS()
        end
    end
    println("\nRun times (s): ", join(["$p $(round(Int, t))" for (p, t) in sort(collect(timings))], ", "))
end

main()
