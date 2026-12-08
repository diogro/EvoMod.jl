# Models, regimes, life cycles and the generation loop, as in evomod2.

# ---- Life cycles ----------------------------------------------------------------------

abstract type LifeCycle end
struct WrightFisher <: LifeCycle
    selfing::Bool
end
struct Moran <: LifeCycle end
struct Clonal <: LifeCycle end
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
struct AgeStructured{S, J} <: LifeCycle
    maturity::Int
    survival::S
    juvenile_survival::J
    max_age::Int                   # typemax(Int): no limit
    fecundity_selection::Bool
    init_age::Any
end

"""
    wright_fisher(; selfing = true)
    clonal()
    moran()
    viability_selection(; mates = 2, offspring_per_mate = 2)
    sib_mating(pairs = 1)
    selfing(parents = 1)

Life cycles, as in evomod2.

- `wright_fisher()` (default): discrete generations; every individual
  mutates and the two parents of each of the `n` offspring are drawn with
  probability proportional to fitness. A dam can be her own sire (probability
  about `1/n`); with `selfing = false` she never is.
- `clonal()`: discrete generations of asexual reproduction, which evomod2
  does not have. Each of the `n` offspring copies the whole genome of one
  parent, drawn with probability proportional to fitness, and then mutates.
  There is no recombination, so the model's `recombination` is not used and
  lineages keep their combinations of alleles. Genomes still have two alleles
  per locus. Where the value of a locus is the sum of its alleles (the
  default of `developmental`, and `additive`), a clonal locus behaves as a
  haploid locus that mutates at twice the rate per allele. The genotypic
  value of an offspring with no new mutation is copied from its parent and
  not computed again, so slow development costs only as much as the mutants.
- `moran()`: overlapping generations (`n` birth-death events per generation).
  See `age_structured` for overlapping generations with ages and stages.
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
clonal() = Clonal()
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

"""
    logistic_survival(w)

The default survival probability of `age_structured()`, as a function of the
fitness `w` relative to the fittest individual of the same stage:
`1 / (1 + exp(5 - 10 w))`, from 0.7% for `w = 0` to 99.3% for `w = 1`.
"""
logistic_survival(w) = 1 / (1 + exp(5 - 10 * w))

"""
    age_structured(; maturity = 1, survival = logistic_survival, juvenile_survival = survival,
                   max_age = nothing, fecundity_selection = true,
                   init_age = 1:max(1, 2 * maturity))

A life cycle with overlapping generations, ages and two stages, which evomod2
does not have. The age of an individual is the number of time steps it has
been in, counting the current one. It is a juvenile while its age is at most
`maturity`, that is, for its first `maturity` time steps, and an adult after
that (`maturity = 0`: no juvenile stage). The
population size is constant. One generation of a regime is one time step:

1. Fitness comes from the regime. With a `by_stage` regime, adults and
   juveniles are under different selection. Fitness is taken relative to the
   fittest individual of the same stage (between 0 and 1).
2. Each individual survives with probability `survival(w)` (adults) or
   `juvenile_survival(w)` (juveniles), functions of its relative fitness `w`.
   Individuals older than `max_age` and individuals whose development failed
   die.
3. Each dead individual is replaced by a newborn of two adults that
   survived the step, drawn with probability proportional to fitness, or
   uniformly with `fecundity_selection = false`. Mutation happens in the
   newborn. If no adult can reproduce, nobody dies in that step.
4. Everybody ages by one step.

Under `drift` every individual has relative fitness 1, so mortality is
`1 - survival(1)` per step. The ages of a new population are drawn from
`init_age` (a range or a vector).

`age_structure(pop)` gives the fraction of adults, the mean age and the
mortality of each stage at the recorded time steps, and `pop.life.age` the
current ages.

    lc = age_structured(maturity = 5)
    model = evomod_model(additive(20, 2), mutation(0.01, 0.1); life_cycle = lc)
    regime = by_stage(adults = directional(2000; omega = 5, delta_theta = [0.01, 0]),
                      juveniles = stabilizing(2000; omega = 5))
    pop = evolve(model, regime; n = 500, record_every = 50)
"""
function age_structured(; maturity::Integer = 1, survival = logistic_survival,
                        juvenile_survival = survival, max_age = nothing,
                        fecundity_selection::Bool = true, init_age = 1:max(1, 2 * maturity))
    maturity >= 0 || throw(ArgumentError("maturity must not be negative"))
    max_age === nothing || max_age > maturity ||
        throw(ArgumentError("max_age must be larger than maturity, or no individual reproduces"))
    (!isempty(init_age) && all(a -> a isa Integer && a >= 0, init_age)) ||
        throw(ArgumentError("init_age must be a range or vector of whole numbers, none negative"))
    AgeStructured(Int(maturity), survival, juvenile_survival,
                  max_age === nothing ? typemax(Int) : Int(max_age), fecundity_selection, init_age)
end

# Ages and the juvenile optimum of a population under age_structured()
mutable struct AgeState
    age::Vector{Int}
    juvenile_theta::Vector{Float64}
    died::Vector{Float64}          # fraction of adults and of juveniles that died in the last step
end
life_state(::LifeCycle, n, p) = nothing
life_state(lc::AgeStructured, n, p) = AgeState(rand(lc.init_age, n), zeros(p), [NaN, NaN])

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
    a = m.architecture
    a isa Developmental && any(!=(0.5), a.dominance) &&
        print(io, ", locus-value dominance ", allequal(a.dominance) ? a.dominance[1] : a.dominance)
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

struct ByStage <: Regime
    generations::Int
    adults::Regime
    juveniles::Regime
end

"""
    by_stage(; adults, juveniles)

A regime for the `age_structured()` life cycle with different selection on
adults and on juveniles. Each is any other regime (`drift`, `stabilizing`,
`directional`, `fluctuating`, `landscape`), with the same number of
generations. The juvenile optimum is kept apart from the adult one: a
juvenile regime without `theta` continues from the juvenile optimum of the
previous regime (zero at the start), and a regime that is not `by_stage`
selects both stages alike and sets the juvenile optimum to the adult one.

    by_stage(adults = directional(1000; omega = 5, delta_theta = [0.01, 0]),
             juveniles = stabilizing(1000; omega = 5, theta = [0, 0]))
"""
function by_stage(; adults::Regime, juveniles::Regime)
    (adults isa ByStage || juveniles isa ByStage) && throw(ArgumentError("by_stage regimes do not nest"))
    adults.generations == juveniles.generations ||
        throw(ArgumentError("the adult and juvenile regimes must have the same number of generations"))
    ByStage(adults.generations, adults, juveniles)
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

has_theta(r::Regime) = !(r isa Drift || r isa Landscape || r isa ByStage)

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

# The selection of one regime while it runs: the optimum, which moves, and the
# log fitness function
struct Selection
    regime::Regime
    selective::Bool
    theta::Vector{Float64}         # shared with the fitness function
    logfit::Any
    delta::Vector{Float64}
    step::Vector{Float64}          # fluctuating regimes
    block::Vector{Int}
    lower::Float64
    upper::Float64
end

# `theta` is the current optimum; it is moved in place unless the regime sets its own
function Selection(r::Regime, theta::Vector{Float64}, p::Int)
    if has_theta(r) && r.theta !== nothing
        length(r.theta) == p || throw(ArgumentError("theta must have length $p"))
        theta = collect(float.(r.theta))
    end
    logfit = regime_fitness(r, theta, p)
    delta = r isa Directional ? r.delta_theta : zeros(p)
    length(delta) == p || throw(ArgumentError("delta_theta must have length $p"))
    step, block, lower, upper = Float64[], Int[], -Inf, Inf
    if r isa Fluctuating
        step = r.step isa Number ? fill(float(r.step), p) : collect(float.(r.step))
        block = blocks_of(r.structure, p)
        lower, upper = r.bounds === nothing ? (-Inf, Inf) : r.bounds
        any((theta .< lower) .| (theta .> upper)) &&
            throw(ArgumentError("the optimum at the start of a fluctuating regime is outside bounds"))
    end
    Selection(r, !(r isa Drift), theta, logfit, delta, step, block, lower, upper)
end

# Move the optimum for generation `g` of the regime (0-based)
function advance!(s::Selection, g::Int, generation::Int)
    s.theta .+= s.delta
    r = s.regime
    if r isa Fluctuating && g > 0 && g % r.every == 0
        fluctuate!(s.theta, s.step, s.block, s.lower, s.upper)
    end
    set_generation!(s.logfit, generation)
end

# Individuals whose development failed do not reproduce under drift either
log_weight(s::Selection, z) = s.selective ? s.logfit(z) : isnan(z[1]) ? -Inf : 0.0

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
    m3_u::Vector{Array{Float64, 3}}  # third central moments, with third_moments = true
    mean_ve::Vector{Vector{Float64}}       # per trait: mean of env_sd^2 s^2
    homozygosity::Vector{Vector{Float64}}  # architecture's loci, variance-control loci
    mean_m::Vector{Vector{Float64}}        # variance-control loci: mean and variance of m
    var_m::Vector{Vector{Float64}}
    adults::Vector{Float64}                # age_structured: fraction of adults, mean age,
    mean_age::Vector{Float64}              # mortality of adults and juveniles in the last
    died::Vector{Vector{Float64}}          # step, and the juvenile optimum
    juvenile_theta::Vector{Vector{Float64}}
end
Records() = Records(Int[], Vector{Float64}[], Vector{Float64}[], Vector{Float64}[],
                    Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[], Float64[], Int[],
                    Vector{Float64}[], Matrix{Float64}[], Array{Float64, 3}[],
                    Vector{Float64}[], Vector{Float64}[],
                    Vector{Float64}[], Vector{Float64}[],
                    Float64[], Float64[], Vector{Float64}[], Vector{Float64}[])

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
    life::Union{Nothing, AgeState}   # ages, under age_structured()
    third_moments::Bool              # record the third moments of the locus values
end

is_adult(pop::Population, i::Int) = pop.life === nothing || pop.life.age[i] > pop.model.life_cycle.maturity

function record_life!(rec::Records, pop::Population, juvenile_theta)
    st = pop.life
    st === nothing && return
    push!(rec.adults, count(i -> is_adult(pop, i), 1:pop.n) / pop.n)
    push!(rec.mean_age, mean(st.age))
    push!(rec.died, copy(st.died))
    push!(rec.juvenile_theta, copy(juvenile_theta))
    nothing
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

"""
Third central moments of the rows of `U` (variables x individuals):
`E[(u_i - mean_i)(u_j - mean_j)(u_k - mean_k)]`, with divisor `n`.
"""
function third_central_moments(U::AbstractMatrix)
    L, n = size(U)
    n == 0 && return fill(NaN, L, L, L)
    D = U .- mean(U, dims = 2)
    M = zeros(L, L, L)
    for i in 1:L, j in i:L, k in j:L
        v = 0.0
        @inbounds for c in 1:n
            v += D[i, c] * D[j, c] * D[k, c]
        end
        v /= n
        M[i, j, k] = M[i, k, j] = M[j, i, k] = M[j, k, i] = M[k, i, j] = M[k, j, i] = v
    end
    M
end

function record!(rec::Records, gen, theta, X, Z, model::Model, genomes, w; third_moments::Bool = false)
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
        M = reduce(hcat, [control_value(env, env_part(model, view(genomes, :, :, i))) for i in 1:n])
        push!(rec.mean_m, vec(mean(M, dims = 2)))
        push!(rec.var_m, n > 1 ? vec(var(M, dims = 2)) : zeros(env.k))
        genomes = genomes[:, 1:tc, :]      # the statistics below are for the architecture's loci
    end
    if arch isa Developmental
        U = Matrix{Float64}(undef, arch.loci, size(genomes, 3))
        for i in axes(U, 2)
            U[:, i] = locus_values(arch, view(genomes, :, :, i))
        end
        push!(rec.mean_u, vec(mean(U, dims = 2)))
        push!(rec.cov_u, cov(U'))
        third_moments && push!(rec.m3_u, third_central_moments(U))
    end
    push!(rec.mean_x, vec(mean(X, dims = 2)))
    push!(rec.mean_z, vec(mean(Z, dims = 2)))
    push!(rec.G, cov(X'))
    push!(rec.P, cov(Z'))
    g = isempty(ok) ? nothing : genic_covariance(arch, genomes)
    g === nothing || push!(rec.G_genic, g)
    push!(rec.mean_fitness, w)
end

function log_fitness(z::AbstractVector, theta, omega_inv)
    s = 0.0
    @inbounds for j in eachindex(theta)
        dj = z[j] - theta[j]
        for i in eachindex(theta)
            s += (z[i] - theta[i]) * omega_inv[i, j] * dj
        end
    end
    -0.5 * s
end

# ---- Weighted sampling --------------------------------------------------------------------

function sample_weighted(cumw::Vector{Float64})
    u = rand() * cumw[end]
    min(searchsortedlast(cumw, u) + 1, length(cumw))
end

# `length(out)` draws with probability proportional to the weights at once, in
# increasing order of index: sorted uniforms (from exponential spacings) merged
# with the cumulative weights in one pass. For draws whose order does not
# matter, such as the single parents of clonal offspring.
function sample_weighted_sorted!(out::Vector{Int}, cumw::Vector{Float64})
    n, m = length(out), length(cumw)
    e = randexp(n + 1)
    scale = cumw[end] / sum(e)
    s, j = 0.0, 1
    @inbounds for i in 1:n
        s += e[i]
        u = s * scale
        while j < m && cumw[j] <= u
            j += 1
        end
        out[i] = j
    end
    out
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

# `pop.model` and the fitness function of a regime have no concrete type in
# their containers, so every `generation!` takes the model and the fitness
# function as arguments: one dynamic call per generation, and compiled code
# for the model's own architecture, mutation and life cycle inside.

# x from the architecture's alleles; z = x + env_sd * s * Normal(0, I), with the
# scale s from the variance-control loci (1 without them)
phenotype!(X, Z, i, m::Model, g) =
    phenotype!(X, Z, i, m, g, genotypic_value(m.architecture, trait_part(m, g)))
function phenotype!(X, Z, i, m::Model, g, x)
    arch, tg = m.architecture, trait_part(m, g)
    p = size(X, 1)
    @inbounds for k in 1:p
        X[k, i] = x[k]
        Z[k, i] = m.env_sd * randn()
    end
    if m.environment !== nothing
        s = env_scale(m, g)
        @inbounds for k in 1:p
            Z[k, i] *= s[k]
        end
    end
    ph = phenotype(arch, tg, x)
    @inbounds for k in 1:p
        Z[k, i] += ph[k]
    end
    nothing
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
function generation!(lc::Union{WrightFisher, SibMating, Selfing}, m::Model, pop, buffer, w, selective, logfit, shift)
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

# Asexual reproduction: each offspring copies one parent, drawn in proportion
# to fitness, and then mutates. The genotypic value of the parent is reused
# when no mutation changed the architecture's alleles.
function generation!(::Clonal, m::Model, pop, buffer, w, selective, logfit, shift)
    n = pop.n
    parents = sample_weighted_sorted!(Vector{Int}(undef, n), cumsum(w))
    x_parents = copy(pop.x)
    genomes = pop.genomes
    rows, cols, tc = size(genomes, 1), size(genomes, 2), trait_cols(m)
    for i in 1:n
        par = parents[i]
        @inbounds for c in 1:cols, r in 1:rows
            buffer[r, c, i] = genomes[r, c, par]
        end
        kid = view(buffer, :, :, i)
        mutate_genome!(m, kid)
        same = true
        @inbounds for c in 1:tc, r in 1:rows
            same &= buffer[r, c, i] == genomes[r, c, par]
        end
        if same
            phenotype!(pop.x, pop.z, i, m, kid, view(x_parents, :, par))
        else
            phenotype!(pop.x, pop.z, i, m, kid)
        end
    end
    pop.genomes, buffer = buffer, pop.genomes
    buffer
end

function generation!(::Moran, m::Model, pop, buffer, w, selective, logfit, shift)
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

# One time step with overlapping generations: `w` is the fitness relative to
# the fittest individual of the same stage.
function generation!(lc::AgeStructured, m::Model, pop, buffer, w, selective, logfit, shift)
    n, st = pop.n, pop.life
    adult = [is_adult(pop, i) for i in 1:n]
    dies = falses(n)
    for i in 1:n
        if isnan(pop.z[1, i]) || st.age[i] > lc.max_age
            dies[i] = true
        else
            s = adult[i] ? lc.survival(w[i]) : lc.juvenile_survival(w[i])
            0 <= s <= 1 || throw(ArgumentError("survival must return a probability (got $s)"))
            dies[i] = rand() >= s
        end
    end
    parents = [i for i in 1:n if adult[i] && !dies[i] && w[i] > 0]
    if isempty(parents)
        st.died = [any(adult) ? 0.0 : NaN, all(adult) ? NaN : 0.0]
    else
        na = count(adult)
        st.died = [na == 0 ? NaN : count(dies .& adult) / na,
                   na == n ? NaN : count(dies .& .!adult) / (n - na)]
        cumw = cumsum(lc.fecundity_selection ? w[parents] : ones(length(parents)))
        kid = zeros(size(pop.genomes, 1), size(pop.genomes, 2))
        for i in findall(dies)
            sire, dame = parents[sample_weighted(cumw)], parents[sample_weighted(cumw)]
            offspring!(m.recombination, view(pop.genomes, :, :, sire), view(pop.genomes, :, :, dame), kid)
            mutate_genome!(m, kid)
            pop.genomes[:, :, i] = kid
            phenotype!(pop.x, pop.z, i, m, kid)
            st.age[i] = 0                  # age 1 in its first time step
        end
    end
    st.age .+= 1
    buffer
end

function generation!(lc::ViabilitySelection, m::Model, pop, buffer, w, selective, logfit, shift)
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
    evolve(model, regimes; n, record_every = 1, seed = nothing, initial = nothing,
           third_moments = false)
    evolve(pop, regimes; record_every = pop.record_every, seed = nothing)

Run a new population of `n` individuals (or continue `pop`, in place) through
a regime or a vector of regimes, as in evomod2. Statistics are recorded every
`record_every` generations (and at the start of a new population). Random
numbers come from Julia's default generator; `seed` calls `Random.seed!`.

With `third_moments = true`, a `developmental` model also records the third
central moments of the locus values (`locus_third_moments`), next to their
means and covariances.
"""
function evolve(model::Model, regimes; n::Integer, record_every::Integer = 1, seed = nothing,
                initial = nothing, third_moments::Bool = false)
    seed === nothing || Random.seed!(seed)
    model.life_cycle isa ViabilitySelection && isodd(n) &&
        throw(ArgumentError("viability_selection() needs an even population size"))
    arch = model.architecture
    third_moments && !(arch isa Developmental) &&
        throw(ArgumentError("third_moments is for developmental architectures"))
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
    pop = Population(model, n, genomes, x, z, 0, zeros(p), record_every, Records(), Any[],
                     life_state(model.life_cycle, n, p), third_moments)
    run_regimes!(pop, regimes, true)
end

function evolve(pop::Population, regimes; record_every::Integer = pop.record_every, seed = nothing)
    seed === nothing || Random.seed!(seed)
    pop.record_every = record_every
    run_regimes!(pop, regimes, false)
end

# The selection on adults and on juveniles for a regime (the same object unless
# the regime is by_stage)
function stage_selections(r::Regime, theta, juvenile_theta, p)
    r isa ByStage || (s = Selection(r, theta, p); return s, s)
    Selection(r.adults, theta, p), Selection(r.juveniles, juvenile_theta, p)
end

log_weights(pop::Population, sa::Selection, sj::Selection) = sa === sj ?
    log_weights(sa.logfit, sa.selective, pop.z) :
    [log_weight(is_adult(pop, i) ? sa : sj, view(pop.z, :, i)) for i in 1:pop.n]
# compiled for the fitness function of the regime
function log_weights(logfit::F, selective::Bool, Z::Matrix{Float64}) where {F}
    out = Vector{Float64}(undef, size(Z, 2))
    for i in eachindex(out)
        z = view(Z, :, i)
        out[i] = selective ? logfit(z) : isnan(z[1]) ? -Inf : 0.0
    end
    out
end

mean_w(pop::Population, sa::Selection, sj::Selection) =
    (sa.selective || sj.selective) ? mean(exp, log_weights(pop, sa, sj)) : NaN

# Fitness relative to the fittest individual: of the population, or of the
# same stage under age_structured()
relative_weights(::LifeCycle, pop, logw) = (shift = maximum(logw); (exp.(logw .- shift), shift))
function relative_weights(::AgeStructured, pop, logw)
    w = zeros(pop.n)
    for stage in (true, false)
        idx = findall(i -> is_adult(pop, i) == stage, 1:pop.n)
        isempty(idx) && continue
        shift = maximum(view(logw, idx))
        shift == -Inf || (w[idx] = exp.(logw[idx] .- shift))
    end
    w, 0.0
end

function run_regimes!(pop::Population, regimes, record_start::Bool)
    regimes = regimes isa Regime ? [regimes] : collect(regimes)
    m = pop.model
    needs_two(m.life_cycle) && pop.n < 2 &&
        throw(ArgumentError("this life cycle needs at least 2 individuals"))
    staged = pop.life !== nothing
    staged || !any(r -> r isa ByStage, regimes) ||
        throw(ArgumentError("by_stage regimes need the age_structured() life cycle"))
    p = ntraits(m)
    theta = copy(pop.theta)
    juvenile_theta = staged ? copy(pop.life.juvenile_theta) : theta
    if record_start
        sa, sj = stage_selections(regimes[1], copy(theta), copy(juvenile_theta), p)
        set_generation!(sa.logfit, pop.generation)
        set_generation!(sj.logfit, pop.generation)
        record!(pop.records, pop.generation, sa.theta, pop.x, pop.z, m, pop.genomes, mean_w(pop, sa, sj);
                third_moments = pop.third_moments)
        record_life!(pop.records, pop, sj.theta)
    end
    buffer = similar(pop.genomes)
    for r in regimes
        sa, sj = stage_selections(r, theta, juvenile_theta, p)
        theta, juvenile_theta = sa.theta, sj.theta
        for g in 0:(r.generations - 1)
            advance!(sa, g, pop.generation)
            sa === sj || advance!(sj, g, pop.generation)
            logw = log_weights(pop, sa, sj)
            if maximum(logw) == -Inf
                sa.selective || sj.selective ||
                    error("no individual developed at generation $(pop.generation)")
                error("no individual can reproduce at generation $(pop.generation): " *
                      "all developments failed or all fitness values are zero")
            end
            w, shift = relative_weights(m.life_cycle, pop, logw)
            buffer = generation!(m.life_cycle, m, pop, buffer, w, sa.selective, sa.logfit, shift)
            pop.generation += 1
            if pop.generation % pop.record_every == 0
                set_generation!(sa.logfit, pop.generation)
                set_generation!(sj.logfit, pop.generation)
                record!(pop.records, pop.generation, theta, pop.x, pop.z, m, pop.genomes, mean_w(pop, sa, sj);
                third_moments = pop.third_moments)
                record_life!(pop.records, pop, juvenile_theta)
            end
        end
        push!(pop.regimes, r)
    end
    pop.theta = theta
    staged && (pop.life.juvenile_theta = copy(juvenile_theta))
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
                          Records(), Any[], life_state(life_cycle, size, ntraits(model)),
                          pop.third_moments)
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
