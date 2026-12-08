# Recorded statistics and analysis tools, as in evomod2.

trait_names(p) = ["trait$i" for i in 1:p]

"""
    trait_means(pop)

Mean genotypic value (`mean_x`), mean phenotype (`mean_z`) and optimum
(`theta`) of each trait at every recorded generation (long format).
"""
function trait_means(pop::Population)
    r, p = pop.records, ntraits(pop.model)
    DataFrame(generation = repeat(r.generation, inner = p),
              trait = repeat(trait_names(p), length(r.generation)),
              mean_x = reduce(vcat, r.mean_x), mean_z = reduce(vcat, r.mean_z),
              theta = reduce(vcat, r.theta))
end

"Additive genetic (`G`) and phenotypic (`P`) variances and heritability (`h2`) of each trait."
function variances(pop::Population)
    r, p = pop.records, ntraits(pop.model)
    g = reduce(vcat, diag.(r.G))
    pp = reduce(vcat, diag.(r.P))
    DataFrame(generation = repeat(r.generation, inner = p),
              trait = repeat(trait_names(p), length(r.generation)),
              G = g, P = pp, h2 = g ./ pp)
end

"Mean fitness on the surface of the current regime at every recorded generation (NaN under drift)."
mean_fitness(pop::Population) = DataFrame(generation = pop.records.generation,
                                          mean_fitness = pop.records.mean_fitness)

"""
    g_matrices(pop; component = :total)

G matrices by recorded generation (a `Dict`). `component = :genic` or `:ld`
for the genic and linkage disequilibrium parts (architectures whose genotypic
values are sums of allele effects).
"""
function g_matrices(pop::Population; component = :total)
    r = pop.records
    if component != :total && isempty(r.G_genic)
        throw(ArgumentError("the genic part of G is only defined for architectures where genotypic " *
                            "values are sums of allele effects (additive, binary_b)"))
    end
    mats = component == :total ? r.G : component == :genic ? r.G_genic :
           component == :ld ? r.G .- r.G_genic : throw(ArgumentError("component must be :total, :genic or :ld"))
    Dict(zip(r.generation, mats))
end

"P matrices by recorded generation (a `Dict`)."
p_matrices(pop::Population) = Dict(zip(pop.records.generation, pop.records.P))

"""
    locus_values(pop)

Locus values (loci x individuals) of the current population of a
`developmental` model: the vector `u` that each individual's development
starts from, the sum of the two alleles at each locus (or, with
`dominance`, `2 * ((1 - h) * min + h * max)` of them).
"""
function locus_values(pop::Population)
    arch = pop.model.architecture
    arch isa Developmental || throw(ArgumentError("locus_values() is for developmental architectures"))
    g = trait_genomes(pop)
    reduce(hcat, [locus_values(arch, view(g, :, :, i)) for i in 1:pop.n])
end

"""
    locus_means(pop)
    locus_covariances(pop)

For a `developmental` model: the mean locus values at every recorded
generation, as a matrix with one column per record, and the covariance
matrices of the locus values by recorded generation (a `Dict`). Individuals
whose development failed are left out.
"""
function locus_means(pop::Population)
    pop.model.architecture isa Developmental ||
        throw(ArgumentError("locus_means() is for developmental architectures"))
    reduce(hcat, pop.records.mean_u)
end
function locus_covariances(pop::Population)
    pop.model.architecture isa Developmental ||
        throw(ArgumentError("locus_covariances() is for developmental architectures"))
    Dict(zip(pop.records.generation, pop.records.cov_u))
end

"""
    locus_third_moments(pop)

For a `developmental` model run with `evolve(...; third_moments = true)`: the
third central moments of the locus values by recorded generation (a `Dict` of
loci x loci x loci arrays, `E[(u_i - mean_i)(u_j - mean_j)(u_k - mean_k)]`
with divisor `n`). Individuals whose development failed are left out.
"""
function locus_third_moments(pop::Population)
    pop.third_moments ||
        throw(ArgumentError("run evolve() with third_moments = true to record third moments"))
    Dict(zip(pop.records.generation, pop.records.m3_u))
end

"""
    locus_trajectory(pop; loci = ["u1", ...], traits = ["trait1", ...])

For a `developmental` model: one row per recorded generation with the
statistics of the traits and of the locus values, to save a run as a table.
Columns: `generation`, `mean_<trait>` (mean genotypic value), `mean_fitness`,
`failed` (developments that failed), `u_<locus>` (mean locus value),
`cov_<locus>_<locus>` (covariances of the locus values, upper triangle) and,
when the run recorded them, `m3_<locus>_<locus>_<locus>` (third central
moments, for loci `i <= j <= k`). `loci` and `traits` name the columns.
"""
function locus_trajectory(pop::Population; loci = nothing, traits = nothing)
    arch = pop.model.architecture
    arch isa Developmental ||
        throw(ArgumentError("locus_trajectory() is for developmental architectures"))
    r, L, p = pop.records, arch.loci, arch.traits
    ln = loci === nothing ? ["u$l" for l in 1:L] : string.(collect(loci))
    tn = traits === nothing ? trait_names(p) : string.(collect(traits))
    length(ln) == L || throw(ArgumentError("`loci` must have $L names"))
    length(tn) == p || throw(ArgumentError("`traits` must have $p names"))
    df = DataFrame(generation = r.generation)
    for t in 1:p
        df[!, "mean_" * tn[t]] = [x[t] for x in r.mean_x]
    end
    df[!, "mean_fitness"] = r.mean_fitness
    df[!, "failed"] = r.failed
    for l in 1:L
        df[!, "u_" * ln[l]] = [u[l] for u in r.mean_u]
    end
    for i in 1:L, j in i:L
        df[!, "cov_" * ln[i] * "_" * ln[j]] = [c[i, j] for c in r.cov_u]
    end
    if pop.third_moments
        for i in 1:L, j in i:L, k in j:L
            df[!, "m3_" * ln[i] * "_" * ln[j] * "_" * ln[k]] = [m[i, j, k] for m in r.m3_u]
        end
    end
    df
end

"Number of individuals whose development failed at every recorded generation."
development_failures(pop::Population) = DataFrame(generation = pop.records.generation,
                                                  failed = pop.records.failed)

"""
    genomes(pop)

Genomes of the current population (rows x alleles x individuals). With
`variance_control` loci, their alleles are the last `2 * loci` columns.
"""
genomes(pop::Population) = pop.genomes

# The architecture's columns of genomes: drops the variance-control alleles,
# which come after the architecture's 2 * loci columns.
function architecture_columns(g::AbstractArray, arch::Architecture)
    cols = 2 * nloci(arch)
    size(g, 2) > cols || return g
    ndims(g) == 2 ? view(g, :, 1:cols) : view(g, :, 1:cols, :)
end
trait_genomes(pop::Population) = architecture_columns(pop.genomes, pop.model.architecture)

"""
    environmental_variances(pop)

For each trait at every recorded generation: the mean environmental variance
of the population (`Ve`, the mean over individuals of `env_sd^2 * s^2`, or
`env_sd^2` without `variance_control` loci), next to the phenotypic variance
`P`. With variance-control loci, also the mean (`m_mean`) and variance
(`m_var`) of their value `m` (the same for every trait unless `per_trait`).
"""
function environmental_variances(pop::Population)
    r, p = pop.records, ntraits(pop.model)
    out = DataFrame(generation = repeat(r.generation, inner = p),
                    trait = repeat(trait_names(p), length(r.generation)),
                    Ve = reduce(vcat, r.mean_ve), P = reduce(vcat, diag.(r.P)))
    if !isempty(r.mean_m)
        spread(v) = length(v) == p ? v : fill(v[1], p)
        out.m_mean = reduce(vcat, spread.(r.mean_m))
        out.m_var = reduce(vcat, spread.(r.var_m))
    end
    out
end

"""
    age_structure(pop)

For a population under `age_structured()`, at every recorded time step: the
fraction of adults and of juveniles, the mean age, and the fraction of the
adults and of the juveniles that died in the last time step (`NaN` at the
start and for a stage with no individuals).
"""
function age_structure(pop::Population)
    pop.life === nothing && throw(ArgumentError("this population does not have the age_structured() life cycle"))
    r = pop.records
    DataFrame(generation = r.generation, adults = r.adults, juveniles = 1 .- r.adults,
              mean_age = r.mean_age, died_adults = first.(r.died), died_juveniles = last.(r.died))
end

"""
    homozygosity(pop)

The fraction of loci whose two alleles are identical at every recorded
generation, for the architecture's loci (`trait_loci`) and the
variance-control loci (`variance_loci`, `NaN` without them). With continuous
allelic effects two alleles are identical only when they are copies of one
allele, so this tracks the inbreeding coefficient (new mutations aside).
"""
homozygosity(pop::Population) =
    DataFrame(generation = pop.records.generation,
              trait_loci = getindex.(pop.records.homozygosity, 1),
              variance_loci = getindex.(pop.records.homozygosity, 2))

"""
    canalizer_values(pop)

For the current population, the value `m` of the variance-control loci of
every individual (`m`, `k x n`) and the scale of its environmental effect on
each trait (`scale`, `traits x n`).
"""
function canalizer_values(pop::Population)
    m = pop.model
    env = m.environment
    env === nothing && throw(ArgumentError("the model has no variance_control() loci"))
    parts = [env_part(m, view(pop.genomes, :, :, i)) for i in 1:pop.n]
    (m = reduce(hcat, [control_value(env, g) for g in parts]),
     scale = reduce(hcat, [control_scale(env, g, ntraits(m)) for g in parts]))
end

architecture_of(x::Architecture) = x
architecture_of(x::Model) = x.architecture
architecture_of(x::Population) = x.model.architecture

"Genotypic values (traits x individuals) of a genome or an array of genomes."
function genotypic_values(x, g::AbstractArray = genomes(x))
    arch = architecture_of(x)
    g = architecture_columns(g, arch)
    ndims(g) == 2 && return genotypic_value(arch, g)
    reduce(hcat, [genotypic_value(arch, view(g, :, :, i)) for i in 1:size(g, 3)])
end

local_effects(pop::Population; individual = 1) =
    local_effects(pop.model.architecture, view(trait_genomes(pop), :, :, individual))
local_effects(m::Model, g::AbstractMatrix) = local_effects(m.architecture, g)

"""
    shuffle_genomes(g)

Pool the 2n allele copies of each locus and assign them to individuals at
random: keeps allele frequencies and allele states, removes associations
between and within loci.
"""
function shuffle_genomes(g::AbstractArray{<:Real, 3})
    rows, na, n = size(g)
    out = copy(g)
    for l in 1:(na ÷ 2)
        pool = reshape(g[:, (2l - 1):(2l), :], rows, 2n)
        out[:, (2l - 1):(2l), :] = reshape(pool[:, randperm(2n)], rows, 2, n)
    end
    out
end

"""
    g_decomposition(pop; method = :genic, shuffles = 10)

`G = genic + ld`: the G expected without associations between loci, and the
rest. `:genic` is exact for architectures whose genotypic values are sums of
allele effects; `:shuffle` works for any architecture (mean G of shuffled
populations). Melo, Marroig & Wolf (2019); do O & Whitlock (2023).
"""
function g_decomposition(pop::Population; method = :genic, shuffles = 10)
    arch = pop.model.architecture
    G = cov(pop.x')
    if method == :genic
        genic = genic_covariance(arch, Array(trait_genomes(pop)))
        genic === nothing && throw(ArgumentError(
            "the genic part of G is only defined for architectures where genotypic values are sums of " *
            "allele effects (additive, binary_b); use method = :shuffle"))
    elseif method == :shuffle
        genic = sum(cov(genotypic_values(arch, shuffle_genomes(trait_genomes(pop)))') for _ in 1:shuffles) ./ shuffles
    else
        throw(ArgumentError("method must be :genic or :shuffle"))
    end
    (G = G, genic = genic, ld = G .- genic)
end

"""
    additive_covariance(pop)

Least-squares additive genetic covariance from the state of every locus (any
architecture); `nonadditive = G - additive`.
"""
function additive_covariance(pop::Population)
    arch = pop.model.architecture
    n = pop.n
    pred = reduce(vcat, [begin
        g = view(trait_genomes(pop), :, :, i)
        s = arch isa BinaryB ? g[2:end, :] .* g[1, :]' : g
        vec(locus_effects(s))'
    end for i in 1:n])
    size(pred, 2) + 1 < n || throw(ArgumentError("additive_covariance() needs more individuals than loci x traits ($(size(pred, 2)))"))
    D = [ones(n) pred]
    X = Matrix(pop.x')
    fitted = D * (D \ X)
    G = cov(X)
    A = cov(fitted)
    (G = G, additive = A, nonadditive = G .- A)
end

"""
    mutational_covariance(pop; n = 10000, effects = false)

Effects of single mutations on genotypic values, on viable genomes drawn from
the population: mean viable effect, per-mutation covariance among viable mutants,
expected mutations per genome per generation, `M` per generation (scaled by the
viable fraction), and `lethal_fraction` (fraction of mutants whose development
failed). With `effects = true`, also returns `effects` (`traits × n`, with
`NaN` columns for failed mutants).
"""
function mutational_covariance(pop::Population; n::Integer = 10000, effects = false)
    m = pop.model
    p = ntraits(m)
    viable = findall(i -> all(isfinite, view(pop.x, :, i)), 1:pop.n)
    isempty(viable) && throw(ArgumentError("population has no viable individuals"))
    dx = fill(NaN, p, n)
    for s in 1:n
        idx = viable[rand(1:length(viable))]
        g = trait_genomes(pop)[:, :, idx]
        before = genotypic_value(m.architecture, g)
        mutate_one!(m.mutation, g)
        after = genotypic_value(m.architecture, g)
        (all(isfinite, before) && all(isfinite, after)) && (dx[:, s] = after .- before)
    end
    ok = findall(s -> all(isfinite, view(dx, :, s)), 1:n)
    n_ok = length(ok)
    lethal_fraction = (n - n_ok) / n
    rate = expected_mutations(m.mutation, view(trait_genomes(pop), :, :, viable[1]))
    if n_ok == 0
        out = (mean = fill(NaN, p), per_mutation = fill(NaN, p, p), expected_mutations = rate,
               M = fill(NaN, p, p), lethal_fraction = lethal_fraction)
    else
        dx_ok = view(dx, :, ok)
        pm = n_ok > 1 ? cov(dx_ok') : fill(NaN, p, p)
        out = (mean = vec(mean(dx_ok, dims = 2)), per_mutation = pm, expected_mutations = rate,
               M = rate .* (dx_ok * dx_ok' ./ n), lethal_fraction = lethal_fraction)
    end
    effects ? merge(out, (effects = dx,)) : out
end

"""
    avg_corr(m; modules = [first half, second half])

Mean correlation within each module, between modules, and their ratio.
"""
function avg_corr(m::AbstractMatrix; modules = nothing)
    p = size(m, 1)
    modules === nothing && (modules = [collect(1:(p ÷ 2)), collect((p ÷ 2 + 1):p)])
    s = sqrt.(diag(m))
    r = m ./ (s * s')
    within = [mean([r[i, j] for i in mod, j in mod if i > j]) for mod in modules]
    same = falses(p, p)
    for mod in modules
        same[mod, mod] .= true
    end
    between = mean(r[.!same])
    (within = within, between = between, avg_ratio = mean(within) / between)
end

"""
    autonomy(m, beta)
    mean_autonomy(m; n = 1000)
    eigen_variance(m)

Autonomy in direction(s) `beta` (columns), `1 / ((b' G^-1 b)(b' G b))` for unit
`b` (Hansen & Houle 2008); its mean over random directions; and the
proportion of variance on each principal component.
"""
function autonomy(m::AbstractMatrix, beta::AbstractVecOrMat)
    B = beta isa AbstractVector ? reshape(beta, :, 1) : beta
    B = B ./ sqrt.(sum(B .^ 2, dims = 1))
    iv = inv(m)
    vec(1 ./ (sum(B .* (iv * B), dims = 1) .* sum(B .* (m * B), dims = 1)))
end

mean_autonomy(m::AbstractMatrix; n::Integer = 1000) = mean(autonomy(m, randn(size(m, 1), n)))

function eigen_variance(m::AbstractMatrix)
    ev = sort(eigvals(Symmetric(Matrix(m))), rev = true)
    ev ./ sum(ev)
end

"""
    line_variances(lines)

One row per line, recorded generation and trait of the lines from
`found_lines`: the line's trait mean (`mean_z`), phenotypic (`P`), genetic
(`G`) and mean environmental (`Ve`) variances, the homozygosity of the
architecture's and of the variance-control loci and, with variance-control
loci, the mean of `m`.
"""
function line_variances(x::Lines)
    reduce(vcat, [begin
        r, p = pop.records, ntraits(pop.model)
        gens = length(r.generation)
        out = DataFrame(line = fill(i, p * gens), generation = repeat(r.generation, inner = p),
                        trait = repeat(trait_names(p), gens),
                        mean_z = reduce(vcat, r.mean_z), P = reduce(vcat, diag.(r.P)),
                        G = reduce(vcat, diag.(r.G)), Ve = reduce(vcat, r.mean_ve),
                        homozygosity_trait = repeat(getindex.(r.homozygosity, 1), inner = p),
                        homozygosity_variance = repeat(getindex.(r.homozygosity, 2), inner = p))
        if !isempty(r.mean_m)
            out.m_mean = reduce(vcat, [length(v) == p ? v : fill(v[1], p) for v in r.mean_m])
        end
        out
    end for (i, pop) in enumerate(x.lines)])
end

"""
    line_summary(lines)

Per generation and trait, over the lines from `found_lines`: averages of the
within-line variances (`P_within`, `G_within`, `Ve_within`), the variance
among line means (`among`, `NaN` with one line), the mean homozygosities and
the number of lines.
"""
function line_summary(x::Lines)
    v = line_variances(x)
    out = combine(groupby(v, [:generation, :trait]),
                  :P => mean => :P_within, :G => mean => :G_within, :Ve => mean => :Ve_within,
                  :mean_z => (z -> length(z) > 1 ? var(z) : NaN) => :among,
                  :homozygosity_trait => mean => :homozygosity_trait,
                  :homozygosity_variance => mean => :homozygosity_variance,
                  nrow => :lines)
    sort!(out, [:generation, :trait])
end
