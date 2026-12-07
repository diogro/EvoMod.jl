# Part C of the reproduction of Wagner, Booth & Bagheri-Chaichian (1997,
# Evolution 51:329-347): the universal mapping function (UMF) model and the
# "rate of canalization" of its Figs. 4 to 8 (PDF pp 11-13).
#
#   julia -t 4 --project=examples/wagner1997 examples/wagner1997/umf.jl [--parts=C0,C1,...] [--full]
#
# Parts: C0 sanity checks; C1 Fig. 7 (the evolution window); C1J Fig. 7 with
# joint y-p mutation (diagnostic); C1S Fig. 7 with the other reading of the
# starting state (sensitivity); C2 Figs. 4 and 5; C3 Figs. 6 and 8. Default:
# all parts with a reduced design (4 to 8 runs per point, fewer points);
# `--full` runs the paper's design (20 runs per point, the paper's points).
# `--runs=R` sets the runs per point. `--joint` uses joint y-p mutation and
# `--unlinked` free recombination between y_i and p_i in every part (output
# names get a suffix).
#
# Outputs (in OUTPUT): umf_<figure>_runs.csv (one row per run: seeds, burn-in
# V_G, Vm at start and end, rate), umf_<figure>_series.csv (Vm, Vm_epi, mean and
# variance of b, V_G, mean x, mean fitness every REC generations of every run),
# umf_C0_burnin.csv, and the figures umf_C0_burnin.png, umf_fig4.png to
# umf_fig8.png, umf_fig7_joint.png.
#
# ---------------------------------------------------------------------------
# THE MODEL (eqs. 3-6, PDF pp 3-4; eqs. 30-31, PDF p 10)
#
# n genes. Gene i has a direct value y_i and a scaling value p_i. A Boolean
# matrix R says which genes scale which: b_i = sum_j r_ij p_j (eq. 4) and the
# genotypic value is x = sum_i y_i b_i (eq. 5). The genes are split into groups
# of m genes, and all members of one group set the scaling factor of another
# group, in a cycle: group g is scaled by group g+1 and the last group by the
# first (eq. 6 is this structure with three groups of two genes). With a single
# group (m = n, only in Fig. 6) the group scales itself. Phenotype z = x + e,
# e ~ N(0, Ve), Ve = 1 (not stated in the paper; decision recorded in the plan).
# Fitness exp(-k z^2) (eq. 2 with k = 1/(2 omega^2)).
#
# EvoMod.Sim: `developmental` with 2n loci in the order y_1, p_1, y_2, p_2, ...
# (interleaved, so that y_i and p_i are neighbours on the map and can be linked,
# see below). EvoMod gives `develop` the SUM of the two alleles of each locus;
# the paper takes the arithmetic MEAN ("the genotypic value at a locus ... was
# calculated from the arithmetic mean of the values from the paternal and
# maternal alleles", PDF p 4). We divide by 2 inside `develop`, so allele values
# and mutation effects are on the paper's scale: a mutation adds N(0, 1) to a y
# allele and N(0, sigma_chi^2) to a p allele, as in the paper.
#
# Mutation: `mutation(mu, sd)` with sd = 1 at the y loci and sigma_chi at the p
# loci; every allele mutates with probability mu per generation. In the paper
# one mutation event changes both values of a gene ("the numerical value(s) of
# the gene was reset by adding a normally distributed random variable", p 4;
# "Each mutation in this model is bound to have direct and epistatic effects",
# p 10). Here y and p are separate loci that mutate independently, each at the
# full rate mu, so the mutational input to each value is the paper's, but a
# p-mutation does not come with a simultaneous y-mutation (a stated difference).
#
# Linkage: within a gene the paper's two values are always inherited together.
# We keep this with `linkage`: recombination fraction 0 between y_i and p_i,
# 0.5 between genes (free recombination among genes). LINKED = false gives free
# recombination between all 2n loci.
#
# Life cycle: `wright_fisher(selfing = false)` (parents drawn in proportion to
# fitness) instead of the paper's culling of offspring with separate sexes.
#
# ---------------------------------------------------------------------------
# THE STARTING STATE (derivation)
#
# Definition of Vm used here (eq. 39 and p 11): the variance in genotypic value
# produced per generation by new mutations in a genotype, averaged over the
# individuals of the population. Eq. 39 counts only the direct (y) mutations:
# its right-hand side is built from Var(p_k) and the mean p_k, i.e. from the
# squared scaling factors E[b_j^2], times a unit y-mutation variance; Fig. 5
# calls it the "initial additive mutational variance". So
#
#   Vm(genotype) = sum over the 2n y alleles of mu * Var(change of x)
#                = sum over genes i of 2 alleles * mu * (b_i / 2)^2 * 1
#                = (mu / 2) * sum_i b_i^2                                  (*)
#
# because a y-allele mutation delta ~ N(0, 1) changes the gene's mean y by
# delta / 2 and x by b_i delta / 2. The epistatic part (p mutations; a p-allele
# mutation chi changes x by (chi / 2) * sum_i r_ik ybar_i) is computed too, as
# Vm_epi, but is not part of Vm (eq. 39 does not contain it).
#
# Eq. 39 as printed is not exact: it omits the factor 2 of the cross terms of
# (sum_k r_jk p_k)^2, the r_ji in them and the covariances between p's, and it
# carries no factor 1/2 for the arithmetic mean of the alleles. We use the exact
# variance (*) with the population mean of b_i^2 = mean(b_i)^2 + Var(b_i),
# Var(b_i) from the full covariance matrix of the p locus values.
#
# Starting values. Before epistatic mutation is turned on the p's do not
# mutate, so they stay at their starting values. We start every p allele at the
# same value p0 (the paper does not give it), so every gene has b0 = m * p0
# (m = genes per group). "The initial additive mutational effects were adjusted
# such that the initial mutational variance was Vm = 5e-3" (Fig. 5 caption).
# Two readings of that sentence give two starting values:
#
#   (i)  eq. 39 as printed, Vm = mu sum_j b_j^2 (no factor 1/2 for the mean of
#        the two alleles):  b0 = sqrt(Vm / (n mu)),  p0 = b0 / m.
#   (ii) the exact variance (*), Vm = (mu / 2) n b0^2:  b0 = sqrt(2 Vm / (n mu)).
#
# The default is (i). It was chosen because it reproduces the height and the
# position of the maximum of Fig. 7 (6.4e-4 at 0.02, paper 6.3e-4 at 0.02),
# while (ii) gives a maximum twice as high at 0.03. The paper does not say
# which it used. Under (i), for n = 50, mu = 1e-3, Vm = 5e-3: b0 = sqrt(0.1) =
# 0.3162, p0 = 0.03162 for m = 10, and the exact starting mutational variance
# (*) is half the nominal one, 2.5e-3. Vm and the rates are always reported
# in the exact units of (*). Part C1S runs Fig. 7 under reading (ii).
#
# The scaling rule of Fig. 6 is used as printed, with the nominal Vm:
# sigma_m(chi) = 1/(2 m) sqrt(Vm / (2 n mu)) = 0.0112 for m = 10, close to the
# 0.012 of Fig. 4. sigma_m(chi) is taken as
# the standard deviation of the normal deviate added to a p allele ("the
# standard deviation of the mutational distribution of the epistatic effects",
# p 12), the analogue of the unit standard deviation of y mutations.
# All y alleles start at 0 (x = 0, the optimum; no variation).
#
# ---------------------------------------------------------------------------
# PROTOCOL (p 4, p 11 and the caption of Fig. 4)
#
# Burn-in without epistatic mutation (sd = 0 at the p loci) for BURNIN
# generations, to mutation-selection-drift balance of the y loci (checked in
# C0). Then a new model with sd = sigma_chi at the p loci continues from the
# burned-in genomes (`evolve(model, regime; n, initial = genomes(pop), seed)`)
# for 4000 generations. Vm is computed every REC generations from the
# recorded means and covariances of the locus values (identical to averaging
# (*) over individuals, which C0 checks). The rate of canalization of a run is
# minus the slope of the least-squares regression of Vm on time over the 4000
# generations; the paper averages it over 20 runs and plots its absolute value
# ("These values are negative, but we will plot the absolute magnitude", p 11).
# We keep the sign: rate > 0 is a decrease of Vm (canalization), rate < 0 an
# increase.
#
# Units of the paper's rate axis. Text and figures cannot both be per
# generation of Vm itself: Fig. 7 peaks at 6.3e-4 with Vm(0) = 5e-3, which would
# empty Vm in 8 generations, yet the regression runs over 4000 generations and
# the text reports "a slow but steady decrease". Two readings are consistent:
# (a) the slope of Vm per 1000 generations; (b) the slope per generation of
# Vm / mu, the left side of eq. 39. Both equal (-dVm/dt) * 1000 when mu = 1e-3
# (Figs. 4A, 6, 7, 8); they differ for Fig. 4B and Fig. 5. Figures show (a);
# tables give both.
# ---------------------------------------------------------------------------

include("common.jl")
using DataFrames, DelimitedFiles, CairoMakie, LinearAlgebra, Printf
import EvoMod   # internal EvoMod.Sim functions for the C0 Monte Carlo check

const PARTS = let a = findfirst(s -> startswith(s, "--parts="), ARGS)
    a === nothing ? ["C0", "C1", "C1J", "C1S", "C2", "C3"] : split(ARGS[a][9:end], ",")
end
const RUNS_ARG = let a = findfirst(s -> startswith(s, "--runs="), ARGS)
    a === nothing ? nothing : parse(Int, ARGS[a][8:end])
end
const LINKED = !("--unlinked" in ARGS)
const JOINT = "--joint" in ARGS     # joint y-p mutation for every part
const SUFFIX = (JOINT ? "_joint" : "") * (LINKED ? "" : "_unlinked")   # output names of the variants
figpath(name) = joinpath(OUTPUT, "umf_$(name)$(SUFFIX).png")

const NGENES = 50          # "a genome consisting of 50 genes" (Fig. 4 caption)
const GENS = 4000          # "linear regression of Vm over 4000 generations" (Fig. 4 caption)
const BURNIN = 2000        # not stated for the UMF model (500-1000 for the modifier model, p 4); C0 checks it
const REC = 50             # Vm is recorded every REC generations
const VE = 1.0             # environmental variance, not stated in the paper

mkpath(OUTPUT)

# ---- Parameters of one simulated point ------------------------------------------------------

Base.@kwdef struct UMF
    n::Int = NGENES        # genes
    m::Int = 10            # genes per group ("groups of 10 genes received epistatic input from 10 other genes")
    N::Int = 500           # population size
    mu::Float64 = 1e-3     # per-allele mutation rate, for y and for p
    k::Float64 = 0.1       # strength of stabilizing selection
    Vm0::Float64 = 5e-3    # nominal initial mutational variance (eq. 39 as printed)
    sigma_chi::Float64 = 0.012   # sd of a p-allele mutation, sigma_m(chi)
    joint::Bool = JOINT    # joint y-p mutation (diagnostic variant)
    bscale::Float64 = 1.0  # b0 multiplier: sqrt(2) gives reading (ii) of the starting state (C1S)
end

"Starting scaling factor b0 = sqrt(Vm / (n mu)) and p0 = b0 / m (reading (i) above)."
b_start(P::UMF) = P.bscale * sqrt(P.Vm0 / (P.n * P.mu))
"Exact mutational variance (*) of the starting genotype: (mu / 2) n b0^2."
vm_start(P::UMF) = P.mu / 2 * P.n * b_start(P)^2
p_start(P::UMF) = b_start(P) / P.m

"Scaling rule of the Fig. 6 caption: sigma_m(chi) = 1/(2 m) sqrt(Vm / (2 n mu))."
sigma_fig6(n, m, mu, Vm) = sqrt(Vm / (2n * mu)) / (2m)

# Group structure (eq. 6): group g = genes (g-1)m+1 .. gm is scaled by group
# source(g) = g + 1 (cyclic).
ngroups(P::UMF) = P.n ÷ P.m
group(P::UMF, g) = ((g - 1) * P.m + 1):(g * P.m)
source(P::UMF, g) = mod1(g + 1, ngroups(P))

# Locus order: y_i is locus 2i - 1, p_i is locus 2i.
yloc(i) = 2i - 1
ploc(i) = 2i

"""
The UMF map (eq. 5) on EvoMod locus values u (sums of the two alleles):
x = sum_i ybar_i b_i, ybar_i = u[y_i] / 2, b_i = sum_{j in source group} u[p_j] / 2.
"""
function umf_develop(P::UMF)
    n, m, G = P.n, P.m, ngroups(P)
    function develop(u)
        x = 0.0
        @inbounds for g in 1:G
            s = mod1(g + 1, G)
            B = 0.0
            for j in ((s - 1) * m + 1):(s * m)
                B += u[2j]
            end
            Y = 0.0
            for i in ((g - 1) * m + 1):(g * m)
                Y += u[2i - 1]
            end
            x += (Y / 2) * (B / 2)
        end
        x
    end
end

"Starting locus values: y = 0; every p allele p0, so the p locus value (sum of alleles) is 2 p0."
function umf_start(P::UMF)
    u = zeros(2P.n)
    u[ploc.(1:P.n)] .= 2 * p_start(P)
    u
end

"""
EvoMod model of the UMF architecture. `sigma_chi = 0` gives the burn-in model
(no epistatic mutation).

`joint = true` uses `mutation(mu, sd; joint = ...)`: one event per gene copy
changes y and p together, as in the paper (part C1J, or `--joint` for every
part). The default mutates y and p independently, each at rate mu.
"""
function umf_model(P::UMF; sigma_chi = P.sigma_chi, linked = LINKED, joint = P.joint)
    arch = developmental(umf_develop(P), umf_start(P))
    sd = zeros(2P.n)
    sd[yloc.(1:P.n)] .= 1.0          # "For the y-values, the variance of this distribution was one"
    sd[ploc.(1:P.n)] .= sigma_chi    # "for the p-values the variance had to be adjusted"
    rec = (linked || joint) ? linkage([isodd(l) ? 0.0 : 0.5 for l in 1:(2P.n - 1)]) : free_recombination()
    mut = mutation(P.mu, sd; joint = joint ? [[yloc(i), ploc(i)] for i in 1:P.n] : nothing)
    evomod_model(arch, mut; env_sd = sqrt(VE), recombination = rec,
                 life_cycle = wright_fisher(selfing = false))
end

# ---- Mutational variance ---------------------------------------------------------------------

# Population mean of a quadratic form: for a linear function w'u of the locus
# values, mean over individuals of (w'u)^2 = (w'mean)^2 + w'C w (N-1)/N, with C
# the sample covariance (n-1 scaling) that EvoMod records.
meansq(w, mu_u, C, N) = dot(w, mu_u)^2 + dot(w, C * w) * (N - 1) / N

"""
Vm (eq. 39, made exact: (mu/2) sum_i E[b_i^2]) and Vm_epi ((mu sigma_chi^2 / 2)
sum_k E[(sum_i r_ik ybar_i)^2]) from the mean vector and covariance matrix of
the locus values, plus the mean and variance of the scaling factors.
"""
function vm_from_moments(P::UMF, sigma_chi, mu_u, C, N)
    G = ngroups(P)
    vm, vme, bm, bv = 0.0, 0.0, 0.0, 0.0
    for g in 1:G
        wb = zeros(2P.n)                 # b of the genes of group g = (1/2) sum of source p locus values
        wb[ploc.(group(P, source(P, g)))] .= 0.5
        eb2 = meansq(wb, mu_u, C, N)
        vm += P.m * eb2                  # m genes share this b
        bm += P.m * dot(wb, mu_u)
        bv += P.m * dot(wb, C * wb)
        wy = zeros(2P.n)                 # sum of ybar over group g: the effect of each p in the source group
        wy[yloc.(group(P, g))] .= 0.5
        vme += P.m * meansq(wy, mu_u, C, N)   # m p genes (the source group) scale group g
    end
    (Vm = P.mu / 2 * vm, Vm_epi = P.mu * sigma_chi^2 / 2 * vme, mean_b = bm / P.n, var_b = bv / P.n)
end

"The same, averaged over individuals directly from their locus values (a check of `vm_from_moments`)."
function vm_individuals(P::UMF, sigma_chi, U::AbstractMatrix)
    N = size(U, 2)
    vm = vme = 0.0
    for c in 1:N
        u = view(U, :, c)
        for g in 1:ngroups(P)
            b = sum(u[ploc(j)] for j in group(P, source(P, g))) / 2
            Y = sum(u[yloc(i)] for i in group(P, g)) / 2
            vm += P.m * b^2
            vme += P.m * Y^2
        end
    end
    (Vm = P.mu / 2 * vm / N, Vm_epi = P.mu * sigma_chi^2 / 2 * vme / N)
end

"Vm time series of a population (one row per record)."
function vm_series(P::UMF, sigma_chi, pop; t0 = 0)
    r = pop.records
    rows = [vm_from_moments(P, sigma_chi, r.mean_u[i], r.cov_u[i], pop.n) for i in eachindex(r.generation)]
    DataFrame(generation = r.generation .- t0, Vm = getfield.(rows, :Vm), Vm_epi = getfield.(rows, :Vm_epi),
              mean_b = getfield.(rows, :mean_b), var_b = getfield.(rows, :var_b),
              G = [g[1, 1] for g in r.G], mean_x = [x[1] for x in r.mean_x],
              mean_fitness = r.mean_fitness)
end

"Least-squares slope of y on t."
slope(t, y) = (tc = t .- mean(t); sum(tc .* (y .- mean(y))) / sum(abs2, tc))

# ---- One run ----------------------------------------------------------------------------------

burnin(P::UMF, seed; generations = BURNIN, record_every = 100) =
    evolve(umf_model(P; sigma_chi = 0.0), selection(generations, P.k); n = P.N,
           record_every = record_every, seed = seed)

"""
Epistatic phase of one run: start from burned-in `genomes`, turn on p mutation
with sd `P.sigma_chi`, run `GENS` generations. Returns the Vm series and the
rate (minus the slope of Vm on time, per generation).
"""
function epistatic_run(P::UMF, genomes, seed; generations = GENS)
    pop = evolve(umf_model(P), selection(generations, P.k); n = P.N, initial = genomes,
                 record_every = REC, seed = seed)
    s = vm_series(P, P.sigma_chi, pop)
    (series = s, rate = -slope(s.generation, s.Vm))
end

# ---- Running a design ---------------------------------------------------------------------------

"Burn-in key: everything except sigma_chi (the burn-in does not depend on it)."
burnkey(P::UMF) = (P.n, P.m, P.N, P.mu, P.k, P.Vm0, P.joint, P.bscale)

"""
Run every point of `points` `runs` times. Burn-ins are shared by the points
with the same burn-in parameters: run r of every such point starts from the
same burned-in population (common random numbers along the x axis). Seeds:
burn-in `base + 1000 * key + r`, epistatic phase `base + 500_000 + 1000 * point + r`.
"""
function run_design(name, points::Vector{UMF}, runs; base = 0)
    keys = unique(burnkey.(points))
    kidx = Dict(k => i for (i, k) in enumerate(keys))
    rep_of(k) = points[findfirst(p -> burnkey(p) == k, points)]
    bseeds = [base + 1000 * i + r for i in eachindex(keys) for r in 1:runs]
    t = time()
    burned = replicates(bseeds) do s
        i, r = divrem(s - base, 1000)
        pop = burnin(rep_of(keys[i]), s)
        (key = i, r = r, genomes = copy(genomes(pop)),
         G = pop.records.G[end][1, 1], Gs = [g[1, 1] for g in pop.records.G])
    end
    bdict = Dict((b.key, b.r) => b for b in burned)
    @printf("  %s: %d burn-ins in %.0f s\n", name, length(bseeds), time() - t)
    eseeds = [base + 500_000 + 1000 * j + r for j in eachindex(points) for r in 1:runs]
    t = time()
    res = replicates(eseeds) do s
        j, r = divrem(s - base - 500_000, 1000)
        P = points[j]
        b = bdict[(kidx[burnkey(P)], r)]
        out = epistatic_run(P, b.genomes, s)
        (point = j, r = r, seed = s, burn_seed = base + 1000 * kidx[burnkey(P)] + r,
         G_burnin = b.G, series = out.series, rate = out.rate)
    end
    @printf("  %s: %d epistatic runs of %d generations in %.0f s\n", name, length(eseeds), GENS, time() - t)
    # per-run results and series to CSV
    runs_df = DataFrame(figure = name, point = [x.point for x in res], run = [x.r for x in res],
                        seed = [x.seed for x in res], burn_seed = [x.burn_seed for x in res],
                        N = [points[x.point].N for x in res], mu = [points[x.point].mu for x in res],
                        k = [points[x.point].k for x in res], m = [points[x.point].m for x in res],
                        Vm0 = [points[x.point].Vm0 for x in res],
                        sigma_chi = [points[x.point].sigma_chi for x in res],
                        G_burnin = [x.G_burnin for x in res],
                        Vm_start = [x.series.Vm[1] for x in res], Vm_end = [x.series.Vm[end] for x in res],
                        Vm_epi_end = [x.series.Vm_epi[end] for x in res],
                        rate_per_gen = [x.rate for x in res])
    series_df = reduce(vcat, [insertcols!(copy(x.series), 1, :figure => name, :point => x.point, :run => x.r)
                              for x in res])
    write_csv(joinpath(OUTPUT, "umf_$(name)$(SUFFIX)_runs.csv"), runs_df)
    write_csv(joinpath(OUTPUT, "umf_$(name)$(SUFFIX)_series.csv"), series_df)
    runs_df, series_df
end

function write_csv(path, df::DataFrame)
    open(path, "w") do io
        println(io, join(names(df), ","))
        writedlm(io, Matrix(df), ',')
    end
end

"Mean rate +- SE per point, in both unit readings (a) per 1000 generations, (b) Vm/mu per generation."
function summarise(runs_df, points, xs)
    rows = map(eachindex(points)) do j
        r = runs_df.rate_per_gen[runs_df.point .== j]
        mr, se = mean_se(r)
        P = points[j]
        (x = xs[j], rate_1000 = 1000mr, se_1000 = 1000se, rate_mu = mr / P.mu, se_mu = se / P.mu,
         frac_decline = mean(1 .- runs_df.Vm_end[runs_df.point .== j] ./ runs_df.Vm_start[runs_df.point .== j]),
         Vm_end = mean(runs_df.Vm_end[runs_df.point .== j]), runs = length(r),
         positive = count(>(0), r))
    end
    DataFrame(rows)
end

function print_table(title, S, paper)
    println("\n", title)
    @printf("  %-10s %22s %22s %10s %8s %s\n", "x", "rate (a) per 1000 gen", "rate (b) Vm/mu per gen",
            "Vm_end", "decline", "paper (eye)")
    for (i, r) in enumerate(eachrow(S))
        pe = paper === nothing ? "" : something(paper(r.x), "")
        @printf("  %-10.4g %12.3e +- %.1e %12.3e +- %.1e %10.3e %7.1f%% %s  [%d/%d runs > 0]\n", r.x,
                r.rate_1000, r.se_1000, r.rate_mu, r.se_mu, r.Vm_end, 100r.frac_decline,
                pe isa Number ? @sprintf("%.2e", pe) : pe, r.positive, r.runs)
    end
end

# Nearest eye-read value from a (x, rate) table, if within tol of x.
function eye_lookup(table; tol)
    x -> begin
        d, i = findmin(abs.(first.(table) .- x))
        d <= tol ? last(table[i]) : nothing
    end
end

"Rate panel: simulated means +- 2 SE (filled) and the paper's eye-read values (open)."
function rate_panel!(ax, S, paper; label = "simulated (mean +- 2 SE)", color = :black, yunit = :rate_1000,
                     seunit = :se_1000)
    errorbars!(ax, S.x, S[!, yunit], 2 .* S[!, seunit]; color = color, whiskerwidth = 6)
    scatterlines!(ax, S.x, S[!, yunit]; color = color, label = label)
    if paper !== nothing
        scatter!(ax, first.(paper), last.(paper); marker = :circle, color = :transparent,
                 strokecolor = color, strokewidth = 1.5, markersize = 12,
                 label = "read from the paper's figure (eye)")
    end
    hlines!(ax, [0]; color = :gray, linestyle = :dot)
end

"Mean Vm trajectory per point (relative to Vm0)."
function trajectory_panel!(ax, series_df, points, xs; xlabel = "x")
    cols = cgrad(:viridis, max(length(points), 2); categorical = true)
    for j in eachindex(points)
        s = series_df[series_df.point .== j, :]
        g = combine(groupby(s, :generation), :Vm => mean => :Vm)
        lines!(ax, g.generation, g.Vm ./ vm_start(points[j]); color = cols[j], label = @sprintf("%s = %.3g", xlabel, xs[j]))
    end
end

# ---- The paper's values, read by eye from the PDF figures (PDF pp 11-13) --------------------------
#
# Read from 250-300 dpi renderings of the PDF pages with pixel positions of the
# markers and axis ticks; two significant digits at best. Units as printed on
# the paper's y axis ("Absolute 'Rate of Canalization'").
#
# Fig. 4 (k = 0.25, sigma_m(chi) = 0.012, Vm = 5e-3), rate against N:
#   A (mu = 1e-3):   N  50: ~0 (hidden under B's marker)  100: 0.27e-4  200: 1.59e-4
#                    300: 2.76e-4  400: 3.37e-4  500: 4.78e-4
#   B (mu = 5e-4):   N  50: 0.0 (filled marker on the axis)  100: not visible (line meets the axis
#                    near N = 125, so <= 0)  200: 0.58e-4  300: 1.89e-4  400: 3.23e-4  500: 3.84e-4
# Fig. 5 (k = 0.1, N = 500, Vm = 5e-3), rate against mu:
#   mu 1e-4: 0.22e-4   2.5e-4: 1.43e-4   7.5e-4: 3.85e-4   1e-3: 4.76e-4
# Fig. 6 (k = 0.1, sigma_m(chi) scaled with group size), rate against genes per group:
#   2: 1.68e-4   5: 3.26e-4   10: 4.73e-4   25: 4.75e-4   50: 4.39e-4
# Fig. 7 (k = 0.1, mu = 1e-3, Vm = 5e-3), rate against sigma_m(chi):
#   0.000: 0.0   0.005: 1.41e-4   0.011: 4.71e-4   0.020: 6.26e-4   0.030: 5.29e-4
#   0.040: 3.78e-4   0.050: 3.19e-4   0.055: 2.42e-4   0.112: -0.23e-4
# Fig. 8A (Vm = 0.5), rate against sigma_m(chi):
#   0.003: ~0   0.018: 0.0014   0.037: 0.004   0.058: 0.0094   0.077: 0.0177   0.097: 0.032
#   0.193: 0.070   0.40: 0.0465   0.60: 0.0352   0.80: 0.0336
# Fig. 8B (Vm = 0.036), rate against sigma_m(chi):
#   0.0: 0.00057   0.01: 0.0025   0.028: 0.0051   0.047: 0.0042   0.073: 0.0030   0.09: 0.0025
#   0.19: 0.0011   0.40: 0.00054   0.60: 0.00049   0.80: 0.00091
# The paper's text: max rate ~ 0.14 Vm(t = 0) for k = 0.1 (p 12).

const PAPER_FIG4A = [(50, 0.0), (100, 0.27e-4), (200, 1.59e-4), (300, 2.76e-4), (400, 3.37e-4), (500, 4.78e-4)]
const PAPER_FIG4B = [(50, 0.0), (200, 0.58e-4), (300, 1.89e-4), (400, 3.23e-4), (500, 3.84e-4)]
const PAPER_FIG5 = [(1e-4, 0.22e-4), (2.5e-4, 1.43e-4), (7.5e-4, 3.85e-4), (1e-3, 4.76e-4)]
const PAPER_FIG6 = [(2, 1.68e-4), (5, 3.26e-4), (10, 4.73e-4), (25, 4.75e-4), (50, 4.39e-4)]
const PAPER_FIG7 = [(0.0, 0.0), (0.005, 1.41e-4), (0.011, 4.71e-4), (0.020, 6.26e-4), (0.030, 5.29e-4),
                    (0.040, 3.78e-4), (0.050, 3.19e-4), (0.055, 2.42e-4), (0.112, -0.23e-4)]
const PAPER_FIG8A = [(0.003, 0.0), (0.018, 0.0014), (0.037, 0.004), (0.058, 0.0094), (0.077, 0.0177),
                     (0.097, 0.032), (0.193, 0.070), (0.40, 0.0465), (0.60, 0.0352), (0.80, 0.0336)]
const PAPER_FIG8B = [(0.0, 0.00057), (0.01, 0.0025), (0.028, 0.0051), (0.047, 0.0042), (0.073, 0.0030),
                     (0.09, 0.0025), (0.19, 0.0011), (0.40, 0.00054), (0.60, 0.00049), (0.80, 0.00091)]

nruns(default_runs) = RUNS_ARG !== nothing ? RUNS_ARG : FULL ? 20 : default_runs

# =====================================================================================================
# C0: sanity checks
# =====================================================================================================

"""
Expected equilibrium genetic variance of the additive model of the burn-in
(fixed scaling factors b0; a y-allele mutation changes x by N(0, a^2),
a^2 = b0^2 / 4). Vs = 1/(2k) + Ve (fitness on z = x + e). With 2n allele
positions mutating at rate mu (Turelli 1984; Buerger et al. 1989, cited in the
paper, p 7 and p 9; forms as quoted in the bundle's claims item 3, not checked
against the primary sources):
  house of cards       V_G = 4 n mu Vs
  stochastic HoC       V_G = 4 n mu Vs / (1 + Vs / (N a^2))
  Gaussian (Kimura)    V_G = 2 n sqrt(mu a^2 Vs)    (per allele position c = sqrt(mu a^2 Vs))
  neutral              V_G = 2 N Vm
"""
function expected_G(P::UMF)
    Vs = 1 / (2P.k) + VE
    a2 = b_start(P)^2 / 4
    (hoc = 4P.n * P.mu * Vs, shc = 4P.n * P.mu * Vs / (1 + Vs / (P.N * a2)),
     gauss = 2P.n * sqrt(P.mu * a2 * Vs), neutral = 2P.N * vm_start(P), a2 = a2, Vs = Vs)
end

"Empirical Vm of each individual: apply EvoMod's own mutation operator `reps` times and take the variance of x."
function vm_monte_carlo(model, pop, individuals, reps)
    arch = model.architecture
    tot = 0.0
    for i in individuals
        g0 = genomes(pop)[:, :, i]
        x0 = EvoMod.Sim.genotypic_value(arch, g0)[1]
        d = Vector{Float64}(undef, reps)
        g = similar(g0)
        for r in 1:reps
            g .= g0
            EvoMod.Sim.mutate!(model.mutation, g)
            d[r] = EvoMod.Sim.genotypic_value(arch, g)[1] - x0
        end
        tot += var(d; mean = 0.0)
    end
    tot / length(individuals)
end

function part_C0()
    println("\n=== C0: sanity checks ===")
    runs = FULL ? 8 : 4
    # (1) starting values and Vm at the start
    P = UMF(N = 500, k = 0.1)
    @printf("b0 = %.4f, p0 = %.5f, a = b0/2 = %.4f, sigma_m(chi) by the Fig. 6 rule = %.4f\n",
            b_start(P), p_start(P), b_start(P) / 2, sigma_fig6(P.n, P.m, P.mu, P.Vm0))
    u0 = umf_start(P)
    v0 = vm_individuals(P, 0.0, reshape(u0, :, 1))
    @printf("Vm of the starting genotype = %.6f (expected %.6f; nominal, eq. 39 as printed, %.6f)\n", v0.Vm, vm_start(P), P.Vm0)

    # (2) burn-in: equilibrium genetic variance against HoC / SHC / Gaussian, for
    # the two k used in the figures; burn-in run longer than BURNIN to see the plateau
    long = FULL ? 6000 : 4000
    rows = []
    for (k, N) in ((0.1, 500), (0.25, 500), (0.25, 200))
        Q = UMF(N = N, k = k)
        t = time()
        pops = replicates(s -> burnin(Q, s; generations = long, record_every = 100), 9000 .+ (1:runs))
        el = time() - t
        gens = pops[1].records.generation
        Gm = mean(reduce(hcat, [[g[1, 1] for g in p.records.G] for p in pops]), dims = 2)[:]
        E = expected_G(Q)
        late = gens .>= long ÷ 2
        Gl = [mean([g[1, 1] for g in p.records.G][late]) for p in pops]
        m, se = mean_se(Gl)
        @printf("k = %.2f, N = %d: V_G over generations %d-%d = %.3f +- %.3f (SE, %d runs); HoC %.3f, SHC %.3f, Gaussian %.3f, neutral %.2f  [%.0f s]\n",
                k, N, long ÷ 2, long, m, se, runs, E.hoc, E.shc, E.gauss, E.neutral, el)
        for (tg, gv) in zip(gens, Gm)
            push!(rows, (k = k, N = N, generation = tg, G = gv, hoc = E.hoc, shc = E.shc, gauss = E.gauss))
        end
        # Vm stays at Vm0 while p does not mutate
        P2 = Q
        s = vm_series(P2, 0.0, pops[1])
        @printf("    Vm during the burn-in: min %.6f max %.6f (should be %.6f exactly)\n",
                minimum(s.Vm), maximum(s.Vm), vm_start(P2))
    end
    df = DataFrame(rows)
    write_csv(joinpath(OUTPUT, "umf_C0_burnin$(SUFFIX).csv"), df)

    # (3) the Vm functions: moments vs individuals vs Monte Carlo with EvoMod's mutation
    # operator, in a population that has evolved with epistatic mutation (sigma_chi = 0.03)
    Q = UMF(N = 200, k = 0.1, sigma_chi = 0.03)
    b = burnin(Q, 9101; generations = 1000)
    pop = evolve(umf_model(Q), selection(1000, Q.k); n = Q.N, initial = genomes(b), record_every = 1000, seed = 9102)
    r = pop.records
    vmom = vm_from_moments(Q, Q.sigma_chi, r.mean_u[end], r.cov_u[end], pop.n)
    vind = vm_individuals(Q, Q.sigma_chi, locus_values(pop))
    Random.seed!(9103)
    reps = FULL ? 1_000_000 : 300_000
    idx = 1:10
    vmc_all = vm_monte_carlo(umf_model(Q), pop, idx, reps)
    vmc_y = vm_monte_carlo(umf_model(Q; sigma_chi = 0.0), pop, idx, reps)
    vmc_joint = vm_monte_carlo(umf_model(Q; joint = true), pop, idx, reps)
    vsub = vm_individuals(Q, Q.sigma_chi, locus_values(pop)[:, idx])
    @printf("Vm from moments %.6e, averaged over individuals %.6e (Vm_epi %.3e vs %.3e)\n",
            vmom.Vm, vind.Vm, vmom.Vm_epi, vind.Vm_epi)
    @printf("Monte Carlo with EvoMod's mutation (10 individuals, %d mutated copies each):\n", reps)
    @printf("  y mutations only: %.4e vs formula %.4e;  y and p mutations: %.4e vs formula %.4e\n",
            vmc_y, vsub.Vm, vmc_all, vsub.Vm + vsub.Vm_epi)
    @printf("  joint y-p mutation: %.4e vs formula %.4e\n", vmc_joint, vsub.Vm + vsub.Vm_epi)
    @printf("  (Monte Carlo relative SE ~ %.1f%%: few mutations per copy)\n",
            100 * sqrt(2 / (reps * 2 * 2Q.n * Q.mu)))

    # figure: burn-in G against expectations
    fig = Figure(size = (1100, 380))
    for (c, (k, N)) in enumerate(((0.1, 500), (0.25, 500), (0.25, 200)))
        d = df[(df.k .== k) .& (df.N .== N), :]
        ax = Axis(fig[1, c]; xlabel = "generation (burn-in, no epistatic mutation)", ylabel = "V_G",
                  title = "k = $k, N = $N, mean of $runs runs")
        lines!(ax, d.generation, d.G; color = :black, label = "simulated")
        hlines!(ax, [d.hoc[1]]; color = :tomato, linestyle = :dash, label = "house of cards")
        hlines!(ax, [d.shc[1]]; color = :dodgerblue, linestyle = :dash, label = "stochastic HoC")
        hlines!(ax, [d.gauss[1]]; color = :seagreen, linestyle = :dot, label = "Gaussian")
        vlines!(ax, [BURNIN]; color = :gray, linestyle = :dot)
        c == 1 && axislegend(ax; position = :rb, framevisible = false)
    end
    save(figpath("C0_burnin"), fig)
end

# =====================================================================================================
# C1: Fig. 7, the evolution window (k = 0.1, mu = 1e-3, Vm = 5e-3, N = 500)
# =====================================================================================================

# C1J (diagnostic, not the paper's protocol as specified): the same with joint
# y-p mutation, the paper's mutation scheme.
function part_C1(; joint = JOINT)
    lab = joint && !JOINT ? "fig7_joint" : "fig7"
    println("\n=== C1$(joint ? "J" : ""): Fig. 7, rate of canalization against sigma_m(chi)",
            joint ? ", joint y-p mutation" : "", " ===")
    # the paper's points (0 to 0.112), 0.08 and 0.15, and 0.2 and 0.3 to find where our rate reaches zero
    xs = [0.0, 0.005, 0.0112, 0.02, 0.03, 0.04, 0.05, 0.055, 0.08, 0.112, 0.15, 0.2, 0.3]
    points = [UMF(N = 500, k = 0.1, mu = 1e-3, Vm0 = 5e-3, sigma_chi = s, joint = joint) for s in xs]
    runs = nruns(8)
    runs_df, series_df = run_design(lab, points, runs; base = joint ? 15_000_000 : 10_000_000)
    S = summarise(runs_df, points, xs)
    print_table("Fig. 7 (k = 0.1, N = 500, mu = 1e-3, Vm0 = 5e-3; $runs runs per point" *
                (joint ? "; joint y-p mutation)" : ")"), S, eye_lookup(PAPER_FIG7; tol = 0.0015))
    fig = Figure(size = (1250, 420))
    ax = Axis(fig[1, 1]; xlabel = "epistatic mutation effect sigma_m(chi)",
              ylabel = "rate of canalization, -dVm/dt per 1000 generations",
              title = "Fig. 7: N = 500, k = 0.1, mu = 1e-3, Vm0 = 5e-3" * (joint ? ", joint y-p mutation" : ""))
    rate_panel!(ax, S, PAPER_FIG7)
    axislegend(ax; position = :rt, framevisible = false)
    ax2 = Axis(fig[1, 2]; xlabel = "generations after epistatic mutation is turned on",
               ylabel = "mean Vm / Vm0", title = "Vm trajectories (mean of runs)")
    trajectory_panel!(ax2, series_df, points, xs; xlabel = "sigma")
    Legend(fig[1, 3], ax2; framevisible = false, labelsize = 10)
    save(figpath(lab), fig)
    S
end

# C1S (sensitivity): Fig. 7 under reading (ii) of the starting state,
# b0^2 = 2 Vm / (n mu), for which the exact starting Vm equals the nominal 5e-3.
function part_C1S()
    println("\n=== C1S: Fig. 7 with b0^2 = 2 Vm/(n mu) (reading (ii) of the starting state; sensitivity) ===")
    xs = [0.0112, 0.02, 0.03, 0.05, 0.112]
    points = [UMF(N = 500, k = 0.1, mu = 1e-3, Vm0 = 5e-3, sigma_chi = s, bscale = sqrt(2)) for s in xs]
    runs = nruns(4)
    runs_df, series_df = run_design("fig7_b0alt", points, runs; base = 17_000_000)
    S = summarise(runs_df, points, xs)
    print_table("Fig. 7 with b0 = sqrt(2 Vm/(n mu)) = $(round(b_start(points[1]); digits = 4)) " *
                "(exact Vm0 = $(round(runs_df.Vm_start[1]; sigdigits = 3)); $runs runs per point)",
                S, eye_lookup(PAPER_FIG7; tol = 0.0015))
    S
end

# =====================================================================================================
# C2: Fig. 4 (rate against N, two mutation rates, k = 0.25) and Fig. 5 (rate against mu, k = 0.1, N = 500)
# =====================================================================================================

function part_C2()
    println("\n=== C2: Figs. 4 and 5 ===")
    runs = nruns(6)
    Ns = FULL ? [50, 100, 200, 300, 400, 500] : [100, 200, 300, 500]
    S4 = Dict{Float64, DataFrame}()
    for (lab, mu, paper) in (("fig4A", 1e-3, PAPER_FIG4A), ("fig4B", 5e-4, PAPER_FIG4B))
        points = [UMF(N = N, k = 0.25, mu = mu, Vm0 = 5e-3, sigma_chi = 0.012) for N in Ns]
        runs_df, _ = run_design(lab, points, runs; base = lab == "fig4A" ? 20_000_000 : 30_000_000)
        S = summarise(runs_df, points, Float64.(Ns))
        print_table("Fig. 4 $(lab[end]) (k = 0.25, mu = $mu, sigma_chi = 0.012; $runs runs per point)", S,
                    eye_lookup(paper; tol = 1))
        S4[mu] = S
    end
    mus = FULL ? [1e-4, 2.5e-4, 5e-4, 7.5e-4, 1e-3] : [1e-4, 2.5e-4, 5e-4, 1e-3]
    points = [UMF(N = 500, k = 0.1, mu = mu, Vm0 = 5e-3, sigma_chi = 0.012) for mu in mus]
    runs_df, series_df = run_design("fig5", points, runs; base = 40_000_000)
    S5 = summarise(runs_df, points, mus)
    print_table("Fig. 5 (k = 0.1, N = 500, sigma_chi = 0.012; $runs runs per point)", S5,
                eye_lookup(PAPER_FIG5; tol = 1e-5))

    fig = Figure(size = (1100, 420))
    ax = Axis(fig[1, 1]; xlabel = "population size N", ylabel = "rate, -dVm/dt per 1000 generations",
              title = "Fig. 4: k = 0.25, sigma_m(chi) = 0.012, Vm0 = 5e-3")
    rate_panel!(ax, S4[1e-3], PAPER_FIG4A; label = "A: mu = 1e-3", color = :black)
    rate_panel!(ax, S4[5e-4], PAPER_FIG4B; label = "B: mu = 5e-4", color = :tomato)
    axislegend(ax; position = :lt, framevisible = false)
    ax2 = Axis(fig[1, 2]; xlabel = "population size N", ylabel = "rate, -d(Vm/mu)/dt per generation",
               title = "reading (b) of the paper's units")
    rate_panel!(ax2, S4[1e-3], PAPER_FIG4A; color = :black, yunit = :rate_mu, seunit = :se_mu)
    rate_panel!(ax2, S4[5e-4], PAPER_FIG4B; color = :tomato, yunit = :rate_mu, seunit = :se_mu)
    save(figpath("fig4"), fig)

    fig = Figure(size = (1100, 420))
    ax = Axis(fig[1, 1]; xlabel = "per-allele mutation rate", ylabel = "rate, -dVm/dt per 1000 generations",
              title = "Fig. 5: k = 0.1, N = 500, Vm0 = 5e-3")
    rate_panel!(ax, S5, PAPER_FIG5)
    axislegend(ax; position = :lt, framevisible = false)
    ax2 = Axis(fig[1, 2]; xlabel = "per-allele mutation rate", ylabel = "rate, -d(Vm/mu)/dt per generation",
               title = "reading (b) of the paper's units")
    rate_panel!(ax2, S5, PAPER_FIG5; yunit = :rate_mu, seunit = :se_mu)
    save(figpath("fig5"), fig)
    S4, S5
end

# =====================================================================================================
# C3: Fig. 6 (rate against genes per group) and Fig. 8 (window at Vm0 = 0.5 and 0.036)
# =====================================================================================================

function part_C3()
    println("\n=== C3: Figs. 6 and 8 (small default runs) ===")
    runs = nruns(4)
    # Fig. 6: n = 50 genes in groups of m; sigma_m(chi) by the caption's rule; k = 0.1;
    # other parameters as in Fig. 4 (taken as N = 500, mu = 1e-3, Vm = 5e-3)
    ms = FULL ? [2, 5, 10, 25, 50] : [2, 5, 10, 50]
    points = [UMF(m = m, N = 500, k = 0.1, mu = 1e-3, Vm0 = 5e-3, sigma_chi = sigma_fig6(NGENES, m, 1e-3, 5e-3))
              for m in ms]
    runs_df, _ = run_design("fig6", points, runs; base = 50_000_000)
    S6 = summarise(runs_df, points, Float64.(ms))
    print_table("Fig. 6 (k = 0.1, N = 500, mu = 1e-3, sigma_chi = sqrt(Vm/2n mu)/(2m); $runs runs per point)", S6,
                eye_lookup(PAPER_FIG6; tol = 0.5))
    fig = Figure(size = (550, 420))
    ax = Axis(fig[1, 1]; xlabel = "genes per group", ylabel = "rate, -dVm/dt per 1000 generations",
              title = "Fig. 6: k = 0.1, N = 500, mu = 1e-3")
    rate_panel!(ax, S6, PAPER_FIG6)
    axislegend(ax; position = :rb, framevisible = false)
    save(figpath("fig6"), fig)

    # Fig. 8: as Fig. 7 with Vm0 = 0.5 (A) and 0.036 (B)
    S8 = Dict{String, DataFrame}()
    fig = Figure(size = (1100, 420))
    for (c, (lab, Vm0, xs, paper)) in enumerate((
            ("fig8A", 0.5, FULL ? [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.2, 0.4, 0.6, 0.8] : [0.02, 0.06, 0.1, 0.2, 0.4, 0.8], PAPER_FIG8A),
            ("fig8B", 0.036, FULL ? [0.0, 0.01, 0.028, 0.047, 0.073, 0.09, 0.19, 0.4, 0.6, 0.8] : [0.0, 0.01, 0.028, 0.073, 0.19, 0.4], PAPER_FIG8B)))
        points = [UMF(N = 500, k = 0.1, mu = 1e-3, Vm0 = Vm0, sigma_chi = s) for s in xs]
        runs_df, _ = run_design(lab, points, runs; base = c == 1 ? 60_000_000 : 70_000_000)
        S = summarise(runs_df, points, xs)
        print_table("Fig. 8$(lab[end]) (Vm0 = $Vm0, k = 0.1, N = 500, mu = 1e-3; $runs runs per point)", S,
                    eye_lookup(paper; tol = 0.005))
        ax = Axis(fig[1, c]; xlabel = "epistatic mutation effect sigma_m(chi)",
                  ylabel = "rate, -dVm/dt per 1000 generations", title = "Fig. 8$(lab[end]): Vm0 = $Vm0")
        rate_panel!(ax, S, paper)
        c == 1 && axislegend(ax; position = :rt, framevisible = false)
        S8[lab] = S
    end
    save(figpath("fig8"), fig)
    S6, S8
end

# =====================================================================================================

if abspath(PROGRAM_FILE) == @__FILE__
    @printf("UMF model: %d threads, parts %s, %s design, linked y-p = %s, burn-in %d, %d generations\n",
            Threads.nthreads(), join(PARTS, ","), FULL ? "full" : "reduced", LINKED, BURNIN, GENS)
    t0 = time()
    "C0" in PARTS && part_C0()
    "C1" in PARTS && part_C1()
    "C1J" in PARTS && part_C1(joint = true)
    "C1S" in PARTS && part_C1S()
    "C2" in PARTS && part_C2()
    "C3" in PARTS && part_C3()
    @printf("\ntotal %.0f s\n", time() - t0)
end
