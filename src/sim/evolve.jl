# Models, regimes, life cycles and the generation loop, as in evomod2.

# ---- Life cycles ----------------------------------------------------------------------

abstract type LifeCycle end
struct WrightFisher <: LifeCycle
    selfing::Bool
end
struct Moran <: LifeCycle end
struct ViabilitySelection <: LifeCycle
    mates::Int
    offspring_per_mate::Int
end
struct SibMating <: LifeCycle
    pairs::Int
end
struct Selfing <: LifeCycle
    parents::Int
end

"""
    wright_fisher(; selfing = true)
    moran()
    viability_selection(; mates = 2, offspring_per_mate = 2)
    sib_mating(pairs = 1)
    selfing(parents = 1)

Life cycles, as in evomod2.

- `wright_fisher()` (default): discrete generations; every individual
  mutates and the two parents of each of the `n` offspring are drawn with
  probability proportional to fitness. A dam can be her own sire (probability
  about `1/n`); with `selfing = false` she never is.
- `moran()`: overlapping generations (`n` birth-death events per generation).
- `viability_selection()`: separate sexes, `mates` random males per female,
  `offspring_per_mate` offspring each, viability selection on zygotes and
  regulation back to `n` (Jones, Arnold & Burger).
- `sib_mating()`: discrete generations of full-sib mating, the usual way of
  making inbred lines. Every generation, each individual mutates and `pairs`
  pairs of distinct parents are drawn with probability proportional to
  fitness; the `n` offspring are shared among the pairs (offspring `i` comes
  from pair `i` modulo `pairs`). With `pairs = 1` all members of a generation
  are full sibs, and the inbreeding coefficient follows
  `F_t = (1 + 2 F_(t-1) + F_(t-2)) / 4`.
- `selfing()`: discrete generations of self-fertilization. Every generation,
  each individual mutates and `parents` individuals are drawn with
  probability proportional to fitness; each produces its share of the `n`
  offspring by selfing. With `parents = 1` (single-seed descent),
  `F_t = 1 - (1 - F_0) / 2^t`.

`found_lines` uses `sib_mating()` or `selfing()` to make many inbred lines
from one population.
"""
wright_fisher(; selfing::Bool = true) = WrightFisher(selfing)
moran() = Moran()
function viability_selection(; mates = 2, offspring_per_mate = 2)
    mates * offspring_per_mate >= 2 ||
        throw(ArgumentError("each female needs at least 2 offspring (mates x offspring_per_mate)"))
    ViabilitySelection(mates, offspring_per_mate)
end
function sib_mating(pairs::Integer = 1)
    pairs >= 1 || throw(ArgumentError("pairs must be a positive whole number"))
    SibMating(pairs)
end
function selfing(parents::Integer = 1)
    parents >= 1 || throw(ArgumentError("parents must be a positive whole number"))
    Selfing(parents)
end

# life cycles that mate two distinct individuals
needs_two(lc::LifeCycle) = false
needs_two(lc::WrightFisher) = !lc.selfing
needs_two(::SibMating) = true

# ---- Model -------------------------------------------------------------------------------

struct Model{A <: Architecture, M <: Mutation, R <: Recombination, L <: LifeCycle,
             E <: Union{Nothing, VarianceControl}}
    architecture::A
    mutation::M
    recombination::R
    life_cycle::L
    env_sd::Float64
    init_sd::Float64
    environment::E
end

"""
    evomod_model(architecture, mutation; env_sd = 0, init_sd = 0,
                 recombination = free_recombination(), life_cycle = wright_fisher(),
                 environment = nothing)

A simulation model, as in evomod2. `environment` is `nothing` (the
environmental variance is the same for every individual) or
`variance_control` loci, which make it depend on the genotype.
"""
function evomod_model(architecture::Architecture, mutation; env_sd = 0.0, init_sd = 0.0,
                      recombination = free_recombination(), life_cycle = wright_fisher(),
                      environment = nothing)
    env = make_environment(environment, ntraits(architecture), state_rows(architecture),
                           nameof(typeof(architecture)))
    env_loci = env === nothing ? 0 : env.loci
    Model(architecture, make_mutation(architecture, mutation),
          make_recombination(recombination, nloci(architecture) + env_loci), life_cycle,
          float(env_sd), float(init_sd), env)
end

ntraits(m::Model) = ntraits(m.architecture)

# Genome columns 1 .. trait_cols are the architecture's alleles; with
# variance-control loci, the columns after them are theirs. The architecture
# and the mutation model only see their own columns.
trait_cols(m::Model) = 2 * nloci(m.architecture)
trait_part(m::Model, g::AbstractMatrix) = m.environment === nothing ? g : view(g, :, 1:trait_cols(m))
env_part(m::Model, g::AbstractMatrix) = view(g, :, (trait_cols(m) + 1):size(g, 2))

function mutate_genome!(m::Model, g::AbstractMatrix)
    mutate!(m.mutation, trait_part(m, g))
    m.environment === nothing || mutate!(m.environment, env_part(m, g))
    nothing
end

"Scale of the environmental effect on each trait (ones without variance control)."
env_scale(m::Model, g::AbstractMatrix) = m.environment === nothing ? ones(ntraits(m)) :
    control_scale(m.environment, env_part(m, g), ntraits(m))

function Base.show(io::IO, m::Model)
    mu = m.mutation
    pers = hasproperty(mu, :persistence) ? mu.persistence : 1.0
    print(io, "evomod model: ", nameof(typeof(m.architecture)), " (", nloci(m.architecture),
          " loci, ", ntraits(m), " traits), ",
          mu isa PleiotropicVectorMutation ?
              "pleiotropic vector mutation (size rate $(mu.rate_size), direction rate $(mu.rate_direction))" :
              string(nameof(typeof(mu)), pers == 1 ? " (random walk)" : pers == 0 ? " (house of cards)" :
                                                                        " (persistence $pers)"),
          ", ", nameof(typeof(m.recombination)), ", ", nameof(typeof(m.life_cycle)),
          ", env_sd = ", m.env_sd)
    e = m.environment
    e === nothing || print(io, ", variance control: ", e.loci, " loci, ", e.scale, " scale, ",
                           e.per_trait ? "one value per trait" : "one value for all traits",
                           ", dominance ", e.dominance)
end

# ---- Regimes -----------------------------------------------------------------------------

abstract type Regime end
struct Drift <: Regime
    generations::Int
end
struct Stabilizing <: Regime
    generations::Int
    omega::Any
    theta::Any
end
struct Directional <: Regime
    generations::Int
    delta_theta::Vector{Float64}
    omega::Any
    theta::Any
end
struct Fluctuating <: Regime
    generations::Int
    every::Int
    step::Any
    omega::Any
    structure::Any
    bounds::Any
    theta::Any
end

struct Landscape <: Regime
    generations::Int
    fitness::Any
    log::Bool
end

"""
    landscape(generations, fitness; log = false)

Selection on an arbitrary adaptive landscape: `fitness(z)` takes the vector of
an individual's trait values and returns its fitness, which must not be
negative (with `log = true`, it returns the log fitness instead). If
`fitness` has a method `fitness(z, t)`, that one is called with the
generation `t`, for landscapes that change in time. The optimum `theta` of
the other regimes is not used and carries over unchanged. Under
`viability_selection()` the fitness is a survival probability, so keep it at
or below 1.

    landscape(1000, z -> exp(-sum(abs2, z .- [5, 3]) / 8))
"""
landscape(generations::Integer, fitness; log::Bool = false) = Landscape(generations, fitness, log)

"""
    drift(generations)
    stabilizing(generations; omega, theta = nothing)
    directional(generations; delta_theta, omega, theta = nothing)
    fluctuating(generations; every, step, omega, structure = :correlated, bounds = (-1, 1), theta = nothing)

Selection regimes, as in evomod2. `omega` is a covariance matrix or a number
(times the identity). Without `theta` a regime continues from the current
optimum. `fluctuating` moves the optimum by `+-step` after every `every`
generations, for all traits together (`:correlated`), each trait on its own
(`:independent`) or in blocks (a vector of trait index vectors); a jump that
would leave `bounds` is not taken (`bounds = nothing`: unbounded).
"""
drift(generations::Integer) = Drift(generations)
stabilizing(generations::Integer; omega, theta = nothing) = Stabilizing(generations, omega, theta)
directional(generations::Integer; delta_theta, omega, theta = nothing) =
    Directional(generations, collect(float.(delta_theta)), omega, theta)
function fluctuating(generations::Integer; every::Integer, step, omega, structure = :correlated,
                     bounds = (-1.0, 1.0), theta = nothing)
    bounds === nothing || bounds[1] < bounds[2] || throw(ArgumentError("bounds must be (lower, upper) with lower < upper"))
    structure isa Symbol && !(structure in (:correlated, :independent)) &&
        throw(ArgumentError("structure must be :correlated, :independent or a vector of trait blocks"))
    Fluctuating(generations, every, step, omega, structure, bounds, theta)
end

# Log fitness functions of the regimes. Individuals whose development failed
# (NaN phenotype) have log fitness -Inf.
struct GaussianFitness
    theta::Vector{Float64}         # shared with the generation loop, which moves it
    omega_inv::Matrix{Float64}
end
(f::GaussianFitness)(z) = any(isnan, z) ? -Inf : log_fitness(z, f.theta, f.omega_inv)

struct LandscapeFitness{F}
    fitness::F
    log::Bool
    timed::Bool
    generation::Base.RefValue{Int}
end
function (f::LandscapeFitness)(z)
    any(isnan, z) && return -Inf
    w = f.timed ? f.fitness(z, f.generation[]) : f.fitness(z)
    f.log && return isnan(w) ? -Inf : Float64(w)
    w >= 0 || throw(ArgumentError("fitness must not be negative (got $w); use log = true for log fitness"))
    log(w)
end

has_theta(r::Regime) = !(r isa Drift || r isa Landscape)

function regime_fitness(r::Regime, theta, p)
    r isa Drift && return nothing
    r isa Landscape &&
        return LandscapeFitness(r.fitness, r.log, applicable(r.fitness, zeros(p), 0), Ref(0))
    omega = omega_matrix(r.omega, p)
    size(omega) == (p, p) && issymmetric(omega) || throw(ArgumentError("omega must be a symmetric $p x $p matrix"))
    GaussianFitness(theta, inv(omega))
end

set_generation!(f, t) = nothing
set_generation!(f::LandscapeFitness, t) = (f.generation[] = t; nothing)

omega_matrix(omega, p) = omega isa Number ? omega * Matrix{Float64}(I, p, p) : Matrix{Float64}(omega)

function blocks_of(structure, p)
    structure == :correlated && return zeros(Int, p)
    structure == :independent && return collect(0:(p - 1))
    traits = reduce(vcat, structure)
    allunique(traits) && all(1 .<= traits .<= p) ||
        throw(ArgumentError("blocks must be disjoint sets of trait indices between 1 and $p"))
    block = zeros(Int, p)
    for (b, t) in enumerate(structure)
        block[t] .= b - 1
    end
    alone = setdiff(1:p, traits)
    block[alone] = length(structure) .+ (0:(length(alone) - 1))
    block
end

# Each block draws a direction and moves by step unless a trait would leave the bounds.
function fluctuate!(theta, step, block, lower, upper)
    for b in 0:maximum(block)
        traits = findall(==(b), block)
        isempty(traits) && continue
        d = rand() < 0.5 ? -1.0 : 1.0
        moved = theta[traits] .+ d .* step[traits]
        if all(moved .>= lower .- 1e-9) && all(moved .<= upper .+ 1e-9)
            theta[traits] = moved
        end
    end
end

# ---- Population and records -------------------------------------------------------------

mutable struct Records
    generation::Vector{Int}
    theta::Vector{Vector{Float64}}
    mean_x::Vector{Vector{Float64}}
    mean_z::Vector{Vector{Float64}}
    G::Vector{Matrix{Float64}}
    P::Vector{Matrix{Float64}}
    G_genic::Vector{Matrix{Float64}}
    mean_fitness::Vector{Float64}
    failed::Vector{Int}            # individuals whose development failed
    mean_u::Vector{Vector{Float64}}  # developmental architectures: locus values
    cov_u::Vector{Matrix{Float64}}
    mean_ve::Vector{Vector{Float64}}       # per trait: mean of env_sd^2 s^2
    homozygosity::Vector{Vector{Float64}}  # architecture's loci, variance-control loci
    mean_m::Vector{Vector{Float64}}        # variance-control loci: mean and variance of m
    var_m::Vector{Vector{Float64}}
end
Records() = Records(Int[], Vector{Float64}[], Vector{Float64}[], Vector{Float64}[],
                    Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[], Float64[], Int[],
                    Vector{Float64}[], Matrix{Float64}[], Vector{Float64}[], Vector{Float64}[],
                    Vector{Float64}[], Vector{Float64}[])

# Fraction of loci, in the given allele columns, whose two alleles are
# identical, over all individuals; NaN if there are no such loci.
function fraction_homozygous(genomes::AbstractArray{Float64, 3}, cols::AbstractUnitRange)
    loci = length(cols) ÷ 2
    (loci == 0 || size(genomes, 3) == 0) && return NaN
    same = 0
    for i in axes(genomes, 3), l in 1:loci
        a = first(cols) + 2l - 2
        same += all(r -> genomes[r, a, i] == genomes[r, a + 1, i], axes(genomes, 1))
    end
    same / (loci * size(genomes, 3))
end

mutable struct Population
    model::Model
    n::Int
    genomes::Array{Float64, 3}
    x::Matrix{Float64}
    z::Matrix{Float64}
    generation::Int
    theta::Vector{Float64}
    record_every::Int
    records::Records
    regimes::Vector{Any}
end

Base.show(io::IO, p::Population) =
    print(io, "evomod population: ", p.n, " individuals at generation ", p.generation,
          ", ", length(p.records.generation), " records")

"Genic part of G: 2 x sum over loci of the covariance of allele effects (n - 1 scaling)."
function genic_covariance(arch::Architecture, genomes::Array{Float64, 3})
    n = size(genomes, 3)
    E0 = allele_effects(arch, view(genomes, :, :, 1))
    E0 === nothing && return nothing
    p, na = size(E0)
    genic = zeros(p, p)
    A = zeros(p, 2n)
    effects = [Matrix(allele_effects(arch, view(genomes, :, :, i))) for i in 1:n]
    for l in 1:(na ÷ 2)
        for i in 1:n
            A[:, 2i - 1] = effects[i][:, 2l - 1]
            A[:, 2i] = effects[i][:, 2l]
        end
        mu = vec(mean(A, dims = 2))
        genic .+= 2 .* (A * A' ./ (2n) .- mu * mu')
    end
    genic .* (n / (n - 1))
end

function record!(rec::Records, gen, theta, X, Z, model::Model, genomes, w)
    arch = model.architecture
    push!(rec.generation, gen)
    push!(rec.theta, copy(theta))
    # individuals whose development failed are left out of the statistics
    ok = findall(i -> !isnan(X[1, i]) && !isnan(Z[1, i]), axes(X, 2))
    push!(rec.failed, size(X, 2) - length(ok))
    if length(ok) < size(X, 2)
        X, Z, genomes = X[:, ok], Z[:, ok], genomes[:, :, ok]
    end
    # environmental variance and homozygosity (all individuals that developed)
    tc, n = trait_cols(model), size(genomes, 3)
    env = model.environment
    ve = zeros(size(X, 1))
    for i in 1:n
        ve .+= env_scale(model, view(genomes, :, :, i)) .^ 2
    end
    push!(rec.mean_ve, model.env_sd^2 .* ve ./ n)
    push!(rec.homozygosity, [fraction_homozygous(genomes, 1:tc),
                             fraction_homozygous(genomes, (tc + 1):size(genomes, 2))])
    if env !== nothing
        M = reduce(hcat, [control_value(env, env_part(model, view(genomes, :, :, i))) for i in 1:n];
                   init = zeros(env.k, 0))
        push!(rec.mean_m, vec(mean(M, dims = 2)))
        push!(rec.var_m, n > 1 ? vec(var(M, dims = 2)) : zeros(env.k))
        genomes = genomes[:, 1:tc, :]      # the statistics below are for the architecture's loci
    end
    if arch isa Developmental
        U = dropdims(genomes[:, 1:2:end, :] .+ genomes[:, 2:2:end, :]; dims = 1)
        push!(rec.mean_u, vec(mean(U, dims = 2)))
        push!(rec.cov_u, cov(U'))
    end
    push!(rec.mean_x, vec(mean(X, dims = 2)))
    push!(rec.mean_z, vec(mean(Z, dims = 2)))
    push!(rec.G, cov(X'))
    push!(rec.P, cov(Z'))
    g = isempty(ok) ? nothing : genic_covariance(arch, genomes)
    g === nothing || push!(rec.G_genic, g)
    push!(rec.mean_fitness, w)
end

log_fitness(z::AbstractVector, theta, omega_inv) = (d = z .- theta; -0.5 * dot(d, omega_inv * d))

# ---- Weighted sampling --------------------------------------------------------------------

function sample_weighted(cumw::Vector{Float64})
    u = rand() * cumw[end]
    min(searchsortedlast(cumw, u) + 1, length(cumw))
end

# Fenwick tree of weights: O(log n) updates and weighted draws (Moran)
mutable struct Fenwick
    tree::Vector{Float64}
    n::Int
    top::Int
    total::Float64
end
function Fenwick(w::Vector{Float64})
    n = length(w)
    tree = zeros(n)
    for i in 1:n
        tree[i] += w[i]
        j = i + (i & -i)
        j <= n && (tree[j] += tree[i])
    end
    Fenwick(tree, n, prevpow(2, max(n, 1)), sum(w))
end
function add!(f::Fenwick, i::Int, delta)
    f.total += delta
    while i <= f.n
        f.tree[i] += delta
        i += i & -i
    end
end
function draw(f::Fenwick)
    u = rand() * f.total
    pos, step = 0, f.top
    while step > 0
        if pos + step <= f.n && f.tree[pos + step] <= u
            pos += step
            u -= f.tree[pos]
        end
        step >>= 1
    end
    min(pos + 1, f.n)
end

# ---- One generation of each life cycle ------------------------------------------------------

# x from the architecture's alleles; z = x + env_sd * s * Normal(0, I), with the
# scale s from the variance-control loci (1 without them)
function phenotype!(X, Z, i, m::Model, g)
    arch, tg = m.architecture, trait_part(m, g)
    x = genotypic_value(arch, tg)
    X[:, i] = x
    e = m.env_sd .* randn(size(X, 1))
    m.environment === nothing || (e .*= env_scale(m, g))
    Z[:, i] = phenotype(arch, tg, x) .+ e
end

# An index drawn with probability proportional to `w`, other than `exclude`
# (uniformly among the others if they all have weight zero).
function sample_other(w::Vector{Float64}, exclude::Int)
    v = copy(w)
    v[exclude] = 0
    if sum(v) <= 0
        v .= 1
        v[exclude] = 0
    end
    sample_weighted(cumsum(v))
end

# The sire and dam of each of the n offspring, drawn in proportion to fitness.
function draw_parents(lc::WrightFisher, w::Vector{Float64}, n::Int)
    cumw = cumsum(w)
    sires = [sample_weighted(cumw) for _ in 1:n]
    dames = [sample_weighted(cumw) for _ in 1:n]
    if !lc.selfing
        for i in 1:n
            dames[i] == sires[i] && (dames[i] = sample_other(w, sires[i]))
        end
    end
    sires, dames
end

# `pairs` sire-dam pairs of distinct individuals; offspring i comes from pair
# i mod pairs, so with one pair all offspring are full sibs
function draw_parents(lc::SibMating, w::Vector{Float64}, n::Int)
    cumw = cumsum(w)
    sires = [sample_weighted(cumw) for _ in 1:lc.pairs]
    dames = [sample_other(w, s) for s in sires]
    pair = [mod1(i, lc.pairs) for i in 1:n]
    sires[pair], dames[pair]
end

# `parents` individuals, each selfed; offspring i comes from parent i mod parents
function draw_parents(lc::Selfing, w::Vector{Float64}, n::Int)
    cumw = cumsum(w)
    selfers = [sample_weighted(cumw) for _ in 1:lc.parents]
    parent = selfers[[mod1(i, lc.parents) for i in 1:n]]
    parent, parent
end

# Discrete generations: every individual mutates, then the parents of the n
# offspring are drawn in proportion to fitness.
function generation!(lc::Union{WrightFisher, SibMating, Selfing}, pop, buffer, w, selective, logfit, shift)
    m = pop.model
    n = pop.n
    for i in 1:n
        mutate_genome!(m, view(pop.genomes, :, :, i))
    end
    sires, dames = draw_parents(lc, w, n)
    for i in 1:n
        offspring!(m.recombination, view(pop.genomes, :, :, sires[i]), view(pop.genomes, :, :, dames[i]),
                   view(buffer, :, :, i))
    end
    pop.genomes, buffer = buffer, pop.genomes
    for i in 1:n
        phenotype!(pop.x, pop.z, i, m, view(pop.genomes, :, :, i))
    end
    buffer
end

function generation!(::Moran, pop, buffer, w, selective, logfit, shift)
    m = pop.model
    n = pop.n
    f = Fenwick(copy(w))
    kid = zeros(size(pop.genomes, 1), size(pop.genomes, 2))
    for _ in 1:n
        dead = rand(1:n)
        sire, dame = draw(f), draw(f)
        offspring!(m.recombination, view(pop.genomes, :, :, sire), view(pop.genomes, :, :, dame), kid)
        mutate_genome!(m, kid)
        pop.genomes[:, :, dead] = kid
        phenotype!(pop.x, pop.z, dead, m, kid)
        w_new = selective ? exp(logfit(view(pop.z, :, dead)) - shift) :
                isnan(pop.z[1, dead]) ? 0.0 : 1.0
        add!(f, dead, w_new - w[dead])
        w[dead] = w_new
    end
    buffer
end

function generation!(lc::ViabilitySelection, pop, buffer, w, selective, logfit, shift)
    m = pop.model
    n = pop.n
    females = n ÷ 2
    nz = females * lc.mates * lc.offspring_per_mate
    zyg = zeros(size(pop.genomes, 1), size(pop.genomes, 2), nz)
    zx, zz = zeros(size(pop.x, 1), nz), zeros(size(pop.x, 1), nz)
    survivors = Int[]
    k = 0
    for f in 1:females, _ in 1:lc.mates
        male = females + rand(1:(n - females))
        for _ in 1:lc.offspring_per_mate
            k += 1
            g = view(zyg, :, :, k)
            offspring!(m.recombination, view(pop.genomes, :, :, male), view(pop.genomes, :, :, f), g)
            mutate_genome!(m, g)
            phenotype!(zx, zz, k, m, g)
            wz = selective ? exp(logfit(view(zz, :, k))) : isnan(zz[1, k]) ? 0.0 : 1.0
            rand() < wz && push!(survivors, k)
        end
    end
    s = length(survivors)
    s == 0 && error("no zygote survived viability selection")
    for i in 1:n
        if i <= s
            j = i + rand(0:(s - i))
            survivors[i], survivors[j] = survivors[j], survivors[i]
            pick = survivors[i]
        else
            pick = survivors[rand(1:s)]
        end
        pop.genomes[:, :, i] = view(zyg, :, :, pick)
        pop.x[:, i] = zx[:, pick]
        pop.z[:, i] = zz[:, pick]
    end
    buffer
end

# ---- evolve ---------------------------------------------------------------------------------

"""
    evolve(model, regimes; n, record_every = 1, seed = nothing, initial = nothing)
    evolve(pop, regimes; record_every = pop.record_every, seed = nothing)

Run a new population of `n` individuals (or continue `pop`, in place) through
a regime or a vector of regimes, as in evomod2. Statistics are recorded every
`record_every` generations (and at the start of a new population). Random
numbers come from Julia's default generator; `seed` calls `Random.seed!`.
"""
function evolve(model::Model, regimes; n::Integer, record_every::Integer = 1, seed = nothing,
                initial = nothing)
    seed === nothing || Random.seed!(seed)
    model.life_cycle isa ViabilitySelection && isodd(n) &&
        throw(ArgumentError("viability_selection() needs an even population size"))
    arch = model.architecture
    p = ntraits(model)
    env = model.environment
    total = nloci(arch) + (env === nothing ? 0 : env.loci)
    if initial === nothing
        genomes = init_genomes(arch, n, model.init_sd)
        env === nothing || (genomes = add_env_genomes(genomes, env))
    else
        genomes = Array{Float64, 3}(initial)
    end
    size(genomes) == (state_rows(arch), 2 * total, n) ||
        throw(ArgumentError("initial must be $(state_rows(arch)) x $(2 * total) x $n"))
    x = zeros(p, n)
    for i in 1:n
        x[:, i] = genotypic_value(arch, trait_part(model, view(genomes, :, :, i)))
    end
    noise = model.env_sd .* randn(p, n)
    if env !== nothing
        for i in 1:n
            noise[:, i] .*= env_scale(model, view(genomes, :, :, i))
        end
    end
    z = x .+ noise
    if arch isa Developmental && arch.environment !== nothing
        for i in 1:n
            z[:, i] .+= phenotype(arch, trait_part(model, view(genomes, :, :, i)), x[:, i]) .- x[:, i]
        end
    end
    pop = Population(model, n, genomes, x, z, 0, zeros(p), record_every, Records(), Any[])
    run_regimes!(pop, regimes, true)
end

function evolve(pop::Population, regimes; record_every::Integer = pop.record_every, seed = nothing)
    seed === nothing || Random.seed!(seed)
    pop.record_every = record_every
    run_regimes!(pop, regimes, false)
end

function run_regimes!(pop::Population, regimes, record_start::Bool)
    regimes = regimes isa Regime ? [regimes] : collect(regimes)
    m = pop.model
    needs_two(m.life_cycle) && pop.n < 2 &&
        throw(ArgumentError("this life cycle needs at least 2 individuals"))
    p = ntraits(m)
    arch = m.architecture
    theta = copy(pop.theta)
    mean_w(logfit) = mean(exp(logfit(view(pop.z, :, i))) for i in 1:pop.n)
    if record_start
        r1 = regimes[1]
        first_theta = (!has_theta(r1) || r1.theta === nothing) ? theta : collect(float.(r1.theta))
        f0 = regime_fitness(r1, first_theta, p)
        set_generation!(f0, pop.generation)
        record!(pop.records, pop.generation, first_theta, pop.x, pop.z, m, pop.genomes,
                f0 === nothing ? NaN : mean_w(f0))
    end
    buffer = similar(pop.genomes)
    w = ones(pop.n)
    for r in regimes
        selective = !(r isa Drift)
        if has_theta(r) && r.theta !== nothing
            length(r.theta) == p || throw(ArgumentError("theta must have length $p"))
            theta = collect(float.(r.theta))
        end
        logfit = regime_fitness(r, theta, p)
        delta = r isa Directional ? r.delta_theta : zeros(p)
        length(delta) == p || throw(ArgumentError("delta_theta must have length $p"))
        if r isa Fluctuating
            step = r.step isa Number ? fill(float(r.step), p) : collect(float.(r.step))
            block = blocks_of(r.structure, p)
            lower, upper = r.bounds === nothing ? (-Inf, Inf) : r.bounds
            any((theta .< lower) .| (theta .> upper)) &&
                throw(ArgumentError("the optimum at the start of a fluctuating regime is outside bounds"))
        end
        for g in 0:(r.generations - 1)
            theta .+= delta
            if r isa Fluctuating && g > 0 && g % r.every == 0
                fluctuate!(theta, step, block, lower, upper)
            end
            set_generation!(logfit, pop.generation)
            shift = 0.0
            if selective
                logw = [logfit(view(pop.z, :, i)) for i in 1:pop.n]
                shift = maximum(logw)
                shift == -Inf && error("no individual can reproduce at generation $(pop.generation): " *
                                       "all developments failed or all fitness values are zero")
                w = exp.(logw .- shift)
            else
                # individuals whose development failed do not reproduce under drift either
                w = [isnan(pop.z[1, i]) ? 0.0 : 1.0 for i in 1:pop.n]
                sum(w) > 0 || error("no individual developed at generation $(pop.generation)")
            end
            buffer = generation!(m.life_cycle, pop, buffer, w, selective, logfit, shift)
            pop.generation += 1
            if pop.generation % pop.record_every == 0
                set_generation!(logfit, pop.generation)
                record!(pop.records, pop.generation, theta, pop.x, pop.z, m, pop.genomes,
                        selective ? mean_w(logfit) : NaN)
            end
        end
        push!(pop.regimes, r)
    end
    pop.theta = theta
    pop
end

# ---- Inbred lines ---------------------------------------------------------------------------

"""
The result of `found_lines`: `lines` (the line populations), `base` (the
generation of the base population at founding), `size` and `life_cycle`.
"""
struct Lines
    lines::Vector{Population}
    base::Int
    size::Int
    life_cycle::LifeCycle
end

Base.show(io::IO, x::Lines) =
    print(io, "evomod lines: ", length(x.lines), " lines of ", x.size, " individuals, ",
          nameof(typeof(x.life_cycle)), " for ", x.lines[1].generation - x.base,
          " generations from generation ", x.base)

"""
    found_lines(pop, lines, size, regimes; life_cycle = sib_mating(), record_every = 1,
                seed = nothing, threads = false)

Found inbred lines from a population, as in evomod2: sample founders and run
each set through a new life cycle, usually `sib_mating()` or `selfing()`, as
in the classical experiments that compare the phenotypic variance of inbred
lines with that of an outbred base population.

Each line starts from `size` individuals drawn at random, without
replacement, from `pop` (founders keep their genomes and phenotypes), and
inherits the model, generation count and optimum of `pop`; only the life
cycle changes. Each line then evolves through `regimes` (a regime or a vector
of regimes) with its own records, which start with the founders. Every line
gets its own seed, drawn after `Random.seed!(seed)`, so results do not depend
on `threads`.

`threads = true` runs the lines on the available threads. Do not use it when
the model keeps state between developments (a `developmental` architecture
with `memoize`, or a function that remembers earlier calls).

Returns a `Lines` object; summarise it with `line_variances` and
`line_summary`. The line populations are in its `lines` field.

    model = evomod_model(additive(10, 1), mutation(0.01, 0.1); env_sd = 1, init_sd = 0.3,
                         environment = variance_control(5; rate = 0.01, sd = 0.1, init_sd = 0.3,
                                                        dominance = 0.2))
    base = evolve(model, stabilizing(50; omega = 5); n = 200, seed = 1)
    lines = found_lines(base, 20, 10, drift(10); seed = 2)
    line_summary(lines)
"""
function found_lines(pop::Population, lines::Integer, size::Integer, regimes;
                     life_cycle::LifeCycle = sib_mating(), record_every::Integer = 1,
                     seed = nothing, threads::Bool = false)
    lines >= 1 || throw(ArgumentError("lines must be a positive whole number"))
    size >= 1 || throw(ArgumentError("size must be a positive whole number"))
    record_every >= 1 || throw(ArgumentError("record_every must be a positive whole number"))
    size <= pop.n || throw(ArgumentError("size ($size) is larger than the population ($(pop.n))"))
    life_cycle isa ViabilitySelection && isodd(size) &&
        throw(ArgumentError("viability_selection() needs an even line size (half females)"))
    seed === nothing || Random.seed!(seed)
    seeds = rand(UInt64, lines)
    m = pop.model
    model = Model(m.architecture, m.mutation, m.recombination, life_cycle, m.env_sd, m.init_sd,
                  m.environment)
    function one_line(i)
        Random.seed!(seeds[i])
        founders = sort(randperm(pop.n)[1:size])
        line = Population(model, size, pop.genomes[:, :, founders], pop.x[:, founders],
                          pop.z[:, founders], pop.generation, copy(pop.theta), record_every,
                          Records(), Any[])
        run_regimes!(line, regimes, true)
    end
    out = Vector{Population}(undef, lines)
    if threads
        Threads.@threads for i in 1:lines
            out[i] = one_line(i)
        end
    else
        for i in 1:lines
            out[i] = one_line(i)
        end
    end
    Lines(out, pop.generation, size, life_cycle)
end
