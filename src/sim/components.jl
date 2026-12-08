# Components of a model: genetic architectures, mutation and recombination.
#
# Genomes are matrices with one column per allele (alleles 2l - 1 and 2l are
# the paternal and maternal copies of locus l) and rows holding the allele's
# state: an effect vector (one row per trait) for additive and multilinear
# architectures; `y` followed by the column of B for `binary_b`; one scalar
# for `contribution_matrix`. Populations store genomes as arrays
# rows x alleles x individuals, as evomod2 does.

# ---- Architectures ---------------------------------------------------------------

abstract type Architecture end

"Additive: `x = sum_l Y_l`, with `Y_l` the sum of the two allele vectors of locus `l`."
struct Additive <: Architecture
    loci::Int
    traits::Int
end

"Pairwise multilinear epistasis with one tensor shared by all pairs of loci (Hansen & Wagner 2001)."
struct Multilinear <: Architecture
    loci::Int
    traits::Int
    epsilon::Array{Float64, 3}     # epsilon[k, a, b], symmetric in a, b
end

"Pairwise multilinear epistasis with a tensor for every pair of loci (Jones, Burger & Arnold 2014)."
struct MultilinearPairwise <: Architecture
    loci::Int
    traits::Int
    epsilon::Array{Float64, 5}     # epsilon[k, a, b, i, j], used for i < j
end

"Binary ontogenetic matrix (Melo & Marroig 2015): each allele has `y` and a 0/1 column of `B`, `x = B y`."
struct BinaryB <: Architecture
    loci::Int
    traits::Int
    init_b::Float64
    init_y::Symbol                 # :normal or :mutations
end

"Contribution matrix (do O & Whitlock 2023): `x = C a`, weight genes `a` and contribution genes `C` as loci."
struct ContributionMatrix <: Architecture
    traits::Int
    genes::Int
    init_weights::Vector{Float64}
    init_contributions::Matrix{Float64}
end

"""
Developmental: each allele is one number, the value of a locus combines its
two alleles (their sum unless `dominance` is set), and the genotypic value is
`develop(u)` for the vector `u` of locus values, where `develop` is any
function. See `developmental`.
"""
struct Developmental{F, E} <: Architecture
    loci::Int
    traits::Int
    develop::F
    start::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    dominance::Vector{Float64}     # h of the larger allele, per locus (0.5: sum of alleles)
    environment::E                 # nothing, or () -> e
    reference::Any                 # the environment that defines the genotypic value
    lethal::Tuple                  # exception types that mean "development failed"
    memoize::Int
    cache::Dict{Vector{Float64}, Vector{Float64}}
end

nloci(a::Architecture) = a.loci
nloci(a::ContributionMatrix) = a.genes + a.traits * a.genes
ntraits(a::Architecture) = a.traits
state_rows(a::Architecture) = a.traits
state_rows(a::BinaryB) = a.traits + 1
state_rows(::ContributionMatrix) = 1
state_rows(::Developmental) = 1

"""
    additive(loci, traits)
    multilinear(loci, traits, epsilon)
    binary_b(loci, traits; init_b = 0.25, init_y = :normal)
    contribution_matrix(traits, genes = traits; init_weights, init_contributions)

Genetic architectures, as in evomod2. `epsilon` for `multilinear` is either a
`traits x traits x traits` array shared by all pairs of loci (symmetric in its
last two indices; see `random_epsilon`) or a `traits x traits x traits x loci
x loci` array with a tensor per pair of loci (see `pairwise_epsilon`).
"""
additive(loci::Integer, traits::Integer) = Additive(loci, traits)

function multilinear(loci::Integer, traits::Integer, epsilon::AbstractArray)
    p = traits
    if ndims(epsilon) == 5
        size(epsilon) == (p, p, p, loci, loci) ||
            throw(ArgumentError("pairwise epsilon must be $p x $p x $p x $loci x $loci"))
        return MultilinearPairwise(loci, traits, Array{Float64, 5}(epsilon))
    end
    size(epsilon) == (p, p, p) || throw(ArgumentError("epsilon must be $p x $p x $p"))
    all(k -> issymmetric(epsilon[k, :, :]), 1:p) ||
        throw(ArgumentError("epsilon[k, :, :] must be symmetric"))
    Multilinear(loci, traits, Array{Float64, 3}(epsilon))
end

function binary_b(loci::Integer, traits::Integer; init_b = 0.25, init_y = :normal)
    0 <= init_b <= 1 || throw(ArgumentError("init_b must be a probability"))
    init_y in (:normal, :mutations) || throw(ArgumentError("init_y must be :normal or :mutations"))
    BinaryB(loci, traits, init_b, init_y)
end

function contribution_matrix(traits::Integer, genes::Integer = traits;
                             init_weights = ones(genes),
                             init_contributions = Matrix{Float64}(I, traits, genes))
    length(init_weights) == genes || throw(ArgumentError("one initial weight per gene"))
    size(init_contributions) == (traits, genes) ||
        throw(ArgumentError("init_contributions must be $traits x $genes"))
    ContributionMatrix(traits, genes, collect(float.(init_weights)), Matrix{Float64}(init_contributions))
end

per_locus(v::Real, loci, what) = fill(Float64(v), loci)
per_locus(v::AbstractVector, loci, what) = length(v) == loci ? collect(Float64, v) :
    throw(ArgumentError("`$what` must be a number or have one value per locus ($loci)"))

"""
    developmental(develop, start; traits = nothing, lower = -Inf, upper = Inf,
                  dominance = 0.5, environment = nothing, reference = nothing,
                  lethal = (), memoize = 0)

An architecture where development is any function. Each locus holds one
number (by default the sum of its two alleles), and `develop(u)` turns the
vector `u` of locus values into the genotypic value: a number or a vector of
traits.
`develop` can be a phenotype landscape, the steady state of a gene regulatory
network, an integrated developmental process, or anything else that Julia can
compute. A tuple of functions, one per trait, is also accepted.

`start` gives the locus values of the starting population (`init_sd` in
`evomod_model` adds normal variation to each allele), so it also sets the
number of loci. Locus values are kept within `[lower, upper]` (numbers, or one
value per locus). Use `mutation(rate, sd)` with this architecture: `sd` is the
standard deviation of a mutation's effect on an allele, a number or one value
per locus.

Dominance. By default a locus value is the sum of its two alleles, so a
heterozygote lies halfway between the two homozygotes in `u`. Any dominance
in the traits then comes from the curvature of `develop` alone, as in
metabolic theories of dominance (Kacser & Burns 1981). `dominance = h` (a
number or one value per locus, between 0 and 1) adds dominance at the level
of the locus value, with the same rule as `variance_control`: alleles `a1`,
`a2` give `u = 2 * ((1 - h) * min(a1, a2) + h * max(a1, a2))`, which is
`a1 + a2` when `h = 0.5`. With `h < 0.5` the allele with the larger value is
partially recessive. Homozygotes (`u = 2a`) do not depend on `h`, so it
changes only heterozygotes, the genotypes that inbreeding removes.
This option is phenomenological: no mechanism sits behind it. Which allele
dominates follows from its value alone (the larger one, with weight `h`).
Use it to set dominance and the curvature of `develop` independently, for
example to compare a map that is linear in `u` with dominance against a
curved map without it. Leave it at 0.5 when dominance should emerge from
the developmental map itself. `locus_values` and the records (`locus_means`,
`locus_covariances`) use the same rule.

Failed development. An individual whose `develop` returns a non-finite value,
or throws an exception of one of the types in `lethal`, has `NaN` genotypic
values and does not reproduce. Records skip such individuals, and
`development_failures(pop)` counts them. Other exceptions are errors.

Environment. With `environment = () -> e`, each individual gets its own draw
and its phenotype is `develop(u, e)` (plus the model's `env_sd` noise, if
any). Its genotypic value is then `develop(u, reference)`, the phenotype in
the reference environment, so give `reference` too. This covers
non-heritable developmental factors, developmental noise and plasticity.

`traits` is found by developing `start`; give it when that fails.
`memoize = k` keeps up to `k` developed genotypes, which pays off when
development is slow and genotypes repeat (few loci, low mutation rates).
`develop` must then be deterministic.

    using EvoMod.Sim
    arch = developmental(u -> u[1] * u[2], [0.5, 3.0])
    model = evomod_model(arch, mutation(0.01, 0.05))
    pop = evolve(model, landscape(2000, z -> exp(-(z[1] - 4)^2 / 2)); n = 500, record_every = 10)
    locus_means(pop)
"""
function developmental(develop, start::AbstractVector{<:Real}; traits = nothing, lower = -Inf,
                       upper = Inf, dominance = 0.5, environment = nothing, reference = nothing,
                       lethal = (), memoize::Integer = 0)
    f = develop isa Tuple ? (u, e...) -> [φ(u, e...) for φ in develop] : develop
    loci = length(start)
    loci >= 1 || throw(ArgumentError("start must have at least one locus"))
    lo, hi = per_locus(lower, loci, "lower"), per_locus(upper, loci, "upper")
    all(lo .< hi) || throw(ArgumentError("lower must be below upper"))
    h = per_locus(dominance, loci, "dominance")
    all(x -> 0 <= x <= 1, h) || throw(ArgumentError("dominance must be between 0 and 1"))
    s = collect(Float64, start)
    all(lo .<= s .<= hi) || throw(ArgumentError("start must be within [lower, upper]"))
    environment === nothing || reference !== nothing || throw(ArgumentError(
        "give `reference`, the environment that defines the genotypic value, with `environment`"))
    environment === nothing && reference !== nothing &&
        throw(ArgumentError("`reference` needs `environment`"))
    memoize >= 0 || throw(ArgumentError("memoize must be non-negative"))
    leth = lethal isa Tuple ? lethal : (lethal,)
    if traits === nothing
        z = try
            reference === nothing ? f(s) : f(s, reference)
        catch err
            any(T -> err isa T, leth) || rethrow()
            throw(ArgumentError("development failed at `start`; give `traits`"))
        end
        traits = length(z)
    end
    Developmental(loci, Int(traits), f, s, lo, hi, h, environment, reference, leth, Int(memoize),
                  Dict{Vector{Float64}, Vector{Float64}}())
end

"""
Value of a locus with alleles `a1`, `a2`, where the larger allele has
dominance `h`: `2 * ((1 - h) * min(a1, a2) + h * max(a1, a2))`, which is
`a1 + a2` when `h = 0.5`. Shared by `developmental` and `variance_control`.
"""
dominant_sum(a1, a2, h) = h == 0.5 ? a1 + a2 : 2 * ((1 - h) * min(a1, a2) + h * max(a1, a2))

"Locus values of a `developmental` genome (see `dominant_sum`)."
locus_values(a::Developmental, g::AbstractMatrix) =
    [dominant_sum(g[1, 2l - 1], g[1, 2l], a.dominance[l]) for l in 1:(size(g, 2) ÷ 2)]

# Develop the locus values u in environment e (nothing: no environment argument).
function develop_values(a::Developmental, u::Vector{Float64}, e)
    z = try
        e === nothing ? a.develop(u) : a.develop(u, e)
    catch err
        any(T -> err isa T, a.lethal) || rethrow()
        return fill(NaN, a.traits)
    end
    zv = z isa Number ? [Float64(z)] : collect(Float64, z)
    length(zv) == a.traits ||
        throw(DimensionMismatch("develop returned $(length(zv)) traits, expected $(a.traits)"))
    all(isfinite, zv) ? zv : fill(NaN, a.traits)
end

"Epistasis tensor with entries Normal(mean, sd), symmetrised in its last two indices."
function random_epsilon(traits::Integer; sd = 1.0, mean = 0.0)
    e = mean .+ sd .* randn(traits, traits, traits)
    for k in 1:traits
        e[k, :, :] = (e[k, :, :] + e[k, :, :]') / 2
    end
    e
end

"""
    pairwise_epsilon(loci, traits; sd = 1, mean = 0, within_trait = false, traits_with_epistasis = 1:traits)

A random tensor for every pair of loci `i < j` (zero for `i >= j`).
"""
function pairwise_epsilon(loci::Integer, traits::Integer; sd = 1.0, mean = 0.0,
                          within_trait = false, traits_with_epistasis = 1:traits)
    p = traits
    e = zeros(p, p, p, loci, loci)
    for i in 1:(loci - 1), j in (i + 1):loci
        t = mean .+ sd .* randn(p, p, p)
        if within_trait
            keep = zeros(p, p, p)
            for k in 1:p
                keep[k, k, k] = 1
            end
            t .*= keep
        end
        t[setdiff(1:p, traits_with_epistasis), :, :] .= 0
        e[:, :, :, i, j] = t
    end
    e
end

"Locus effects (rows x loci): the sum of the two allele columns of each locus."
function locus_effects(g::AbstractMatrix)
    L = size(g, 2) ÷ 2
    [g[r, 2l - 1] + g[r, 2l] for r in 1:size(g, 1), l in 1:L]
end

function genotypic_value(::Additive, g::AbstractMatrix)
    x = zeros(eltype(g), size(g, 1))
    @inbounds for a in axes(g, 2), k in axes(g, 1)
        x[k] += g[k, a]
    end
    x
end

function genotypic_value(a::Multilinear, g::AbstractMatrix)
    Y = locus_effects(g)
    S = vec(sum(Y, dims = 2))
    YY = Y * Y'
    [S[k] + (dot(S, view(a.epsilon, k, :, :), S) - dot(view(a.epsilon, k, :, :), YY)) / 2
     for k in 1:a.traits]
end

function genotypic_value(a::MultilinearPairwise, g::AbstractMatrix)
    Y = locus_effects(g)
    x = vec(sum(Y, dims = 2))
    p, L = a.traits, a.loci
    @inbounds for i in 1:(L - 1), j in (i + 1):L, k in 1:p
        t = 0.0
        for b in 1:p, c in 1:p
            t += a.epsilon[k, b, c, i, j] * Y[b, i] * Y[c, j]
        end
        x[k] += t
    end
    x
end

function genotypic_value(a::BinaryB, g::AbstractMatrix)
    x = zeros(eltype(g), size(g, 1) - 1)
    @inbounds for c in axes(g, 2)
        y = g[1, c]
        for k in eachindex(x)
            x[k] += g[k + 1, c] * y
        end
    end
    x
end

function genotypic_value(a::Developmental, g::AbstractMatrix)
    u = locus_values(a, g)
    a.memoize == 0 && return develop_values(a, u, a.reference)
    x = get(a.cache, u, nothing)
    if x === nothing
        length(a.cache) >= a.memoize && empty!(a.cache)
        x = a.cache[u] = develop_values(a, u, a.reference)
    end
    copy(x)
end

"""
Phenotype before the model's `env_sd` noise, for a genome with genotypic
value `x`: `x` itself, or a new development in the individual's own
environment for a `developmental` architecture with `environment`.
"""
phenotype(::Architecture, g::AbstractMatrix, x) = x
phenotype(a::Developmental, g::AbstractMatrix, x) =
    a.environment === nothing ? x : develop_values(a, locus_values(a, g), a.environment())

function contributions(a::ContributionMatrix, g::AbstractMatrix)
    k, p = a.genes, a.traits
    w = [g[1, 2j - 1] + g[1, 2j] for j in 1:k]
    C = [g[1, 2(k + (j - 1) * p + i) - 1] + g[1, 2(k + (j - 1) * p + i)] for i in 1:p, j in 1:k]
    w, C
end

function genotypic_value(a::ContributionMatrix, g::AbstractMatrix)
    w, C = contributions(a, g)
    C * w
end

"""
    local_effects(arch, genome)

Effect of each locus in the background of the rest of the genome (traits x
loci): the change in genotypic value when the locus is set to the reference
genotype (all effects zero).
"""
local_effects(::Additive, g::AbstractMatrix) = locus_effects(g)

function local_effects(a::Multilinear, g::AbstractMatrix)
    Y = locus_effects(g)
    S = vec(sum(Y, dims = 2))
    reduce(hcat, [Y[:, i] + [dot(Y[:, i], view(a.epsilon, k, :, :), S - Y[:, i]) for k in 1:a.traits]
                  for i in 1:a.loci])
end

function local_effects(a::MultilinearPairwise, g::AbstractMatrix)
    Y = locus_effects(g)
    out = copy(Y)
    p, L = a.traits, a.loci
    for i in 1:(L - 1), j in (i + 1):L, k in 1:p
        t = sum(a.epsilon[k, b, c, i, j] * Y[b, i] * Y[c, j] for b in 1:p, c in 1:p)
        out[k, i] += t
        out[k, j] += t
    end
    out
end

function local_effects(a::BinaryB, g::AbstractMatrix)
    E = g[2:end, :] .* g[1, :]'
    locus_effects(E)
end

function local_effects(a::ContributionMatrix, g::AbstractMatrix)
    w, C = contributions(a, g)
    k, p = a.genes, a.traits
    L = zeros(p, k + p * k)
    for j in 1:k
        L[:, j] = C[:, j] * w[j]
        for i in 1:p
            L[i, k + (j - 1) * p + i] = C[i, j] * w[j]
        end
    end
    L
end

# the reference genotype of a locus is its starting value
function local_effects(a::Developmental, g::AbstractMatrix)
    x = genotypic_value(a, g)
    reduce(hcat, [begin
        h = copy(g)
        h[1, 2l - 1] = h[1, 2l] = a.start[l] / 2
        x .- genotypic_value(a, h)
    end for l in 1:a.loci])
end

"Effect vector of each allele when genotypic values are sums of them; `nothing` otherwise."
allele_effects(::Architecture, g) = nothing
allele_effects(::Additive, g::AbstractMatrix) = g
allele_effects(::BinaryB, g::AbstractMatrix) = g[2:end, :] .* g[1, :]'

"Genomes of a new population (rows x alleles x n)."
function init_genomes(a::Architecture, n::Integer, init_sd::Real)
    init_sd .* randn(state_rows(a), 2 * nloci(a), n)
end

function init_genomes(a::BinaryB, n::Integer, init_sd::Real)
    m = 2 * a.loci
    g = zeros(a.traits + 1, m, n)
    for i in 1:n
        if a.init_y == :normal
            g[1, :, i] = init_sd .* randn(m)
        else   # as the C code: 2 x loci mutations scattered over the genome
            hits = zeros(Int, m)
            for _ in 1:m
                hits[rand(1:m)] += 1
            end
            g[1, :, i] = init_sd .* sqrt.(hits) .* randn(m)
        end
        g[2:end, :, i] = rand(a.traits, m) .< a.init_b
    end
    g
end

function init_genomes(a::Developmental, n::Integer, init_sd::Real)
    g = zeros(1, 2 * a.loci, n)
    for i in 1:n, l in 1:a.loci, c in 1:2
        g[1, 2l - 2 + c, i] = clamp(a.start[l] / 2 + init_sd * randn(), a.lower[l] / 2, a.upper[l] / 2)
    end
    g
end

function init_genomes(a::ContributionMatrix, n::Integer, init_sd::Real)
    values = [a.init_weights; vec(a.init_contributions)]
    g = repeat(reshape(repeat(values ./ 2, inner = 2), 1, :), 1, 1, n)
    g .+ init_sd .* randn(size(g))
end

# ---- Mutation ----------------------------------------------------------------------

abstract type Mutation end

"Each allele mutates with probability `rate`; new effect `persistence * e + MvNormal(0, cov)`."
struct GaussianMutation <: Mutation
    rate::Float64
    cov::Matrix{Float64}
    chol::Matrix{Float64}          # lower Cholesky factor of cov
    persistence::Float64
end

"Pleiotropic vector mutation: the size and the direction of an allele's effect vector mutate separately."
struct PleiotropicVectorMutation <: Mutation
    rate_size::Float64
    sd_size::Float64
    rate_direction::Float64
    sd_direction::Float64
end

"Binary B mutation: `y` mutates at `rate`, entries of `B` at `rate_b` (flip, or random value)."
struct BinaryBMutation <: Mutation
    rate::Float64
    sd::Float64
    rate_b::Float64
    random_state::Bool
    persistence::Float64
end

"Contribution matrix mutation: separate rates for weight and contribution genes."
struct ContributionMutation <: Mutation
    rate_weight::Float64
    rate_contribution::Float64
    sd::Float64
    weight_loci::Int
    persistence::Float64
end

"""
Mutation of a `developmental` genome: each copy of a mutation unit `u` mutates
with probability `rate[u]`; its new allelic values are
`center + persistence * (e - center) + Normal(0, sd)`, kept within the bounds,
where `center` is the allele's starting value.
`units` lists the loci that mutate in the same event (one locus each unless
`mutation(...; joint = ...)` groups them).
"""
struct ScalarMutation <: Mutation
    rate::Vector{Float64}                             # per unit (length(units))
    uniform::Bool                                     # true when all units share rate[1]
    rate_groups::Vector{Tuple{Float64, Vector{Int}}}  # positive distinct rates -> unit indices
    cum_rates::Vector{Float64}                        # cumulative rates for mutate_one!
    units::Vector{Vector{Int}}                        # loci changed together by one mutation event
    sd::Vector{Float64}                               # per locus
    center::Vector{Float64}                           # per locus: starting allelic value
    lower::Vector{Float64}                            # per locus, allelic
    upper::Vector{Float64}
    persistence::Float64
end

check_persistence(p) = 0 <= p <= 1 || throw(ArgumentError("persistence must be between 0 and 1"))
check_rate(r::Real) = 0 <= r <= 1 || throw(ArgumentError("mutation rates must be probabilities"))
check_rate(r::AbstractVector{<:Real}) =
    all(x -> 0 <= x <= 1, r) || throw(ArgumentError("mutation rates must be probabilities"))
check_rate(r) = throw(ArgumentError("mutation rates must be a probability or a vector of probabilities"))

"""
    mutation(rate, cov; persistence = 1)
    hoc_mutation(rate, cov)
    binary_b_mutation(rate, sd, rate_b; b_mutation = :flip, persistence = 1)
    contribution_mutation(rate_weight, rate_contribution, sd; persistence = 1)

Mutation models, as in evomod2. `cov` is a covariance matrix or a number `s`
(the standard deviation per trait). `persistence = 1` is a random walk, `0`
the house of cards model. For a `developmental` architecture, `cov` is the standard deviation of the
effect on an allele (a number, or one per locus), `rate` may be a number, one
value per locus, or one value per `joint` unit, and the house of cards model
draws new alleles around the starting value.

`joint` (only for `developmental`) lists groups of loci that mutate together,
for genes that carry several values: `joint = [[1, 2], [3, 4]]` makes loci 1
and 2 one gene and loci 3 and 4 another. Each copy of a gene then mutates with
its probability `rate`, and one mutation changes the allele of that copy at
every locus of the group, each by its own independent `Normal(0, sd)` draw.
Loci in no group mutate on their own, as without `joint`. The two copies of a
gene are the first alleles and the second alleles of its loci: put the loci next
to each other with `linkage` rate 0 between them, so that a copy is also
inherited as a unit.

    # 3 genes, each with a direct value (sd 1) and a scaling value (sd 0.02)
    arch = developmental(u -> sum(u[1:2:5] .* u[2:2:6]), repeat([0.0, 1.0], 3))
    evomod_model(arch, mutation(1e-3, repeat([1.0, 0.02], 3); joint = [[1, 2], [3, 4], [5, 6]]);
                 recombination = linkage([0, 0.5, 0, 0.5, 0]))
"""
mutation(rate, cov; persistence = 1.0, joint = nothing) = (check_rate(rate); check_persistence(persistence);
    (rate = rate isa Real ? float(rate) : Float64.(collect(rate)), cov = cov,
     persistence = float(persistence), type = :gaussian, joint = joint))
hoc_mutation(rate, cov) = mutation(rate, cov; persistence = 0.0)

"""
    pleiotropic_mutation(rate_size, sd_size, rate_direction, sd_direction)
    pleiotropic_mutation(; rate_size, sd_size, rate_direction, sd_direction)

A mutation model for `additive` and `multilinear` architectures, as in
evomod2, in which the size and the direction of an allele's effect vector
mutate separately, so the pattern of pleiotropy of an allele can change more
slowly than the size of its effect (Draghi & Wagner 2008). Write an allele's
effect as `e = r * u`, with `u` a unit vector.

- A size mutation (probability `rate_size` per allele per generation) adds
  `Normal(0, sd_size)` to `r`, keeping the direction (if `r` changes sign,
  the vector reverses).
- A direction mutation (probability `rate_direction`) replaces `u` by
  `normalise(u + delta)`, with `delta ~ Normal(0, sd_direction^2 I)`, keeping
  the size. For small `sd_direction` the root mean square angle turned is
  about `sd_direction * sqrt(traits - 1)` radians.

An allele with no effect (the reference allele when `init_sd = 0`) has no
direction: a size mutation gives it a direction drawn uniformly on the
sphere, and a direction mutation leaves it unchanged. Start populations with
`init_sd > 0` to give every allele a direction.

With `rate_direction = 0` every allele keeps its direction for ever (up to
sign), so selection can only sort existing directions; a large
`sd_direction` makes every direction mutation a fresh, uniform direction.

    # direction changes ten times more slowly than size
    evomod_model(additive(50, 4), pleiotropic_mutation(1e-4, sqrt(0.1), 1e-5, sqrt(0.1));
                 init_sd = 0.1, env_sd = 1)
"""
function pleiotropic_mutation(rate_size, sd_size, rate_direction, sd_direction)
    (0 <= rate_size <= 1 && 0 <= rate_direction <= 1) ||
        throw(ArgumentError("rate_size and rate_direction must be probabilities"))
    (sd_size >= 0 && sd_direction >= 0) ||
        throw(ArgumentError("sd_size and sd_direction must be non-negative numbers"))
    PleiotropicVectorMutation(rate_size, sd_size, rate_direction, sd_direction)
end
pleiotropic_mutation(; rate_size, sd_size, rate_direction, sd_direction) =
    pleiotropic_mutation(rate_size, sd_size, rate_direction, sd_direction)

function binary_b_mutation(rate, sd, rate_b; b_mutation = :flip, persistence = 1.0)
    check_rate(rate); check_rate(rate_b); check_persistence(persistence)
    b_mutation in (:flip, :random) || throw(ArgumentError("b_mutation must be :flip or :random"))
    BinaryBMutation(rate, sd, rate_b, b_mutation == :random, persistence)
end

function contribution_mutation(rate_weight, rate_contribution, sd; persistence = 1.0)
    check_rate(rate_weight); check_rate(rate_contribution); check_persistence(persistence)
    (rate_weight = float(rate_weight), rate_contribution = float(rate_contribution),
     sd = float(sd), persistence = float(persistence), type = :contribution)
end

# build the mutation component for an architecture (checks that they match)
function make_mutation(a::Architecture, spec)
    a isa BinaryB && throw(ArgumentError("the binary_b architecture needs binary_b_mutation()"))
    a isa ContributionMatrix && throw(ArgumentError("the contribution_matrix architecture needs contribution_mutation()"))
    spec isa PleiotropicVectorMutation && return spec
    (spec isa NamedTuple && spec.type == :gaussian) ||
        throw(ArgumentError("additive and multilinear architectures need mutation(), hoc_mutation() " *
                            "or pleiotropic_mutation()"))
    spec.joint === nothing ||
        throw(ArgumentError("joint mutation is only available for the developmental architecture"))
    spec.rate isa Real ||
        throw(ArgumentError("per-locus mutation rates are only available for the developmental architecture"))
    p = a.traits
    cov = spec.cov isa Number ? spec.cov^2 * Matrix{Float64}(I, p, p) : Matrix{Float64}(spec.cov)
    size(cov) == (p, p) && issymmetric(cov) || throw(ArgumentError("mutational cov must be a symmetric $p x $p matrix"))
    isposdef(cov) || throw(ArgumentError("mutational cov must be positive definite"))
    GaussianMutation(Float64(spec.rate), cov, Matrix(cholesky(Symmetric(cov)).L), spec.persistence)
end

function make_mutation(a::Developmental, spec)
    (spec isa NamedTuple && spec.type == :gaussian) ||
        throw(ArgumentError("the developmental architecture needs mutation() or hoc_mutation()"))
    spec.cov isa AbstractMatrix && throw(ArgumentError(
        "for the developmental architecture, give mutation() a standard deviation (a number or one per locus)"))
    sd = per_locus(spec.cov, a.loci, "sd")
    all(>=(0), sd) || throw(ArgumentError("mutational standard deviations must be non-negative"))
    units = mutation_units(spec.joint, a.loci)
    nu = length(units)
    rates = if spec.rate isa Real
        fill(Float64(spec.rate), nu)
    elseif length(spec.rate) == nu
        Float64.(collect(spec.rate))
    elseif length(spec.rate) == a.loci
        for u in units
            all(l -> spec.rate[l] == spec.rate[u[1]], u) ||
                throw(ArgumentError("loci in the same joint group must share one mutation rate"))
        end
        Float64[spec.rate[u[1]] for u in units]
    else
        throw(ArgumentError("`rate` must be a number, one value per locus ($(a.loci)), or one value per mutation unit ($nu)"))
    end
    uniform = isempty(rates) || all(==(rates[1]), rates)
    rate_groups = Tuple{Float64, Vector{Int}}[]
    if !uniform
        for (i, r) in enumerate(rates)
            r == 0 && continue
            pos = findfirst(g -> g[1] == r, rate_groups)
            if pos === nothing
                push!(rate_groups, (r, [i]))
            else
                push!(rate_groups[pos][2], i)
            end
        end
    end
    cum_rates = cumsum(rates)
    ScalarMutation(rates, uniform, rate_groups, cum_rates, units, sd,
                   a.start ./ 2, a.lower ./ 2, a.upper ./ 2, spec.persistence)
end

# the loci changed by one mutation event: the groups of `joint`, and every other locus alone,
# ordered by their first locus (so without `joint` unit l is locus l)
function mutation_units(joint, loci)
    joint === nothing && return [[l] for l in 1:loci]
    groups = [collect(Int, g) for g in joint]
    used = reduce(vcat, groups; init = Int[])
    (all(l -> 1 <= l <= loci, used) && allunique(used) && all(!isempty, groups)) ||
        throw(ArgumentError("joint must be groups of distinct loci between 1 and $loci, each locus in one group at most"))
    sort!(vcat(groups, [[l] for l in setdiff(1:loci, used)]); by = first)
end

make_mutation(a::BinaryB, spec::BinaryBMutation) = spec
make_mutation(a::BinaryB, spec) = throw(ArgumentError("the binary_b architecture needs binary_b_mutation()"))

function make_mutation(a::ContributionMatrix, spec)
    (spec isa NamedTuple && spec.type == :contribution) ||
        throw(ArgumentError("the contribution_matrix architecture needs contribution_mutation()"))
    ContributionMutation(spec.rate_weight, spec.rate_contribution, spec.sd, a.genes, spec.persistence)
end

# Number of mutations among `n` sites with probability `p` each. For the few
# sites of one genome this is called once per individual and generation, so
# small `n` uses inversion of the distribution function: one uniform draw and,
# nearly always, no loop.
function randbinom(n, p)
    (p == 0 || n == 0) && return 0
    p >= 1 && return Int(n)
    n > 256 && return rand(Binomial(n, p))
    u = rand()
    u <= 1 - n * p && return 0          # (1 - p)^n >= 1 - n p: no power needed
    q = 1 - p
    pk = q^n
    pk > 0 || return rand(Binomial(n, p))     # (1 - p)^n underflowed: general sampler
    c, k, r = pk, 0, p / q
    while u > c && k < n
        k += 1
        pk *= r * (n - k + 1) / k
        c += pk
    end
    k
end

function mutate!(m::GaussianMutation, g::AbstractMatrix)
    na = size(g, 2)
    for _ in 1:randbinom(na, m.rate)
        mutate_allele!(m, g, rand(1:na))
    end
end

mutate_allele!(m::GaussianMutation, g, a) =
    (g[:, a] .= m.persistence .* view(g, :, a) .+ m.chol * randn(size(g, 1)))
mutate_one!(m::GaussianMutation, g::AbstractMatrix) = mutate_allele!(m, g, rand(1:size(g, 2)))
expected_mutations(m::GaussianMutation, g::AbstractMatrix) = m.rate * size(g, 2)

function mutate_allele!(m::ScalarMutation, g, a)
    l = (a + 1) ÷ 2
    g[1, a] = clamp(m.center[l] + m.persistence * (g[1, a] - m.center[l]) + m.sd[l] * randn(),
                    m.lower[l], m.upper[l])
end
# copy `c` (1..2 * units) is copy 1 (odd) or 2 (even) of unit (c + 1) ÷ 2: one event
# mutates that copy's allele at every locus of the unit
function mutate_copy!(m::ScalarMutation, g, c)
    for l in m.units[(c + 1) ÷ 2]
        mutate_allele!(m, g, 2l - isodd(c))
    end
end
function mutate!(m::ScalarMutation, g::AbstractMatrix)
    if m.uniform
        nc = 2 * length(m.units)
        for _ in 1:randbinom(nc, m.rate[1])
            mutate_copy!(m, g, rand(1:nc))
        end
    else
        for (r, idxs) in m.rate_groups
            nc = 2 * length(idxs)
            for _ in 1:randbinom(nc, r)
                k = rand(1:nc)
                u = idxs[(k + 1) ÷ 2]
                mutate_copy!(m, g, 2u - isodd(k))
            end
        end
    end
end
function mutate_one!(m::ScalarMutation, g::AbstractMatrix)
    if m.uniform || m.cum_rates[end] == 0
        mutate_copy!(m, g, rand(1:(2 * length(m.units))))
    else
        t = rand() * m.cum_rates[end]
        u = min(searchsortedfirst(m.cum_rates, t), length(m.units))
        while u < length(m.units) && m.rate[u] == 0
            u += 1
        end
        mutate_copy!(m, g, 2u - rand(0:1))
    end
end
expected_mutations(m::ScalarMutation, g::AbstractMatrix) = 2 * sum(m.rate)

function size_event!(m::PleiotropicVectorMutation, g, a)
    e = view(g, :, a)
    r = norm(e)
    u = r > 0 ? e ./ r : normalize(randn(size(g, 1)))
    e .= u .* (r + m.sd_size * randn())
end
function direction_event!(m::PleiotropicVectorMutation, g, a)
    e = view(g, :, a)
    r = norm(e)
    r == 0 && return
    v = e ./ r .+ m.sd_direction .* randn(size(g, 1))
    nv = norm(v)
    nv == 0 && return
    e .= v .* (r / nv)
end
function mutate!(m::PleiotropicVectorMutation, g::AbstractMatrix)
    na = size(g, 2)
    for _ in 1:randbinom(na, m.rate_size)
        size_event!(m, g, rand(1:na))
    end
    for _ in 1:randbinom(na, m.rate_direction)
        direction_event!(m, g, rand(1:na))
    end
end
function mutate_one!(m::PleiotropicVectorMutation, g::AbstractMatrix)
    a = rand(1:size(g, 2))
    rand() * (m.rate_size + m.rate_direction) < m.rate_size ? size_event!(m, g, a) :
                                                               direction_event!(m, g, a)
end
expected_mutations(m::PleiotropicVectorMutation, g::AbstractMatrix) =
    (m.rate_size + m.rate_direction) * size(g, 2)

function flip_b!(m::BinaryBMutation, g, pos)
    p = size(g, 1) - 1
    a, k = (pos - 1) ÷ p + 1, (pos - 1) % p + 2
    if !m.random_state || rand() < 0.5
        g[k, a] = 1 - g[k, a]
    end
end

function mutate!(m::BinaryBMutation, g::AbstractMatrix)
    na, p = size(g, 2), size(g, 1) - 1
    for _ in 1:randbinom(na, m.rate)
        a = rand(1:na)
        g[1, a] = m.persistence * g[1, a] + m.sd * randn()
    end
    for _ in 1:randbinom(na * p, m.rate_b)
        flip_b!(m, g, rand(1:(na * p)))
    end
end

function mutate_one!(m::BinaryBMutation, g::AbstractMatrix)
    na, p = size(g, 2), size(g, 1) - 1
    ey, eb = m.rate * na, m.rate_b * na * p
    if rand() * (ey + eb) < ey
        a = rand(1:na)
        g[1, a] = m.persistence * g[1, a] + m.sd * randn()
    else
        flip_b!(m, g, rand(1:(na * p)))
    end
end

expected_mutations(m::BinaryBMutation, g::AbstractMatrix) =
    m.rate * size(g, 2) + m.rate_b * size(g, 2) * (size(g, 1) - 1)

function mutate!(m::ContributionMutation, g::AbstractMatrix)
    w = 2 * m.weight_loci
    c = size(g, 2) - w
    for _ in 1:randbinom(w, m.rate_weight)
        a = rand(1:w)
        g[1, a] = m.persistence * g[1, a] + m.sd * randn()
    end
    for _ in 1:randbinom(c, m.rate_contribution)
        a = w + rand(1:c)
        g[1, a] = m.persistence * g[1, a] + m.sd * randn()
    end
end

function mutate_one!(m::ContributionMutation, g::AbstractMatrix)
    w = 2 * m.weight_loci
    c = size(g, 2) - w
    a = rand() * (m.rate_weight * w + m.rate_contribution * c) < m.rate_weight * w ?
        rand(1:w) : w + rand(1:c)
    g[1, a] = m.persistence * g[1, a] + m.sd * randn()
end

expected_mutations(m::ContributionMutation, g::AbstractMatrix) =
    m.rate_weight * 2 * m.weight_loci + m.rate_contribution * (size(g, 2) - 2 * m.weight_loci)

# ---- Recombination -------------------------------------------------------------------

abstract type Recombination end
struct FreeRecombination <: Recombination end
struct LinkageMap <: Recombination
    rates::Vector{Float64}         # crossover probability between loci l and l + 1
end

"""
    free_recombination()
    genetic_map(chromosomes, length)
    linkage(rates)

Recombination: unlinked loci (default); loci evenly spaced on `chromosomes`
chromosomes of `length` Morgans (Haldane map function); or explicit
recombination fractions between neighbouring loci.
"""
free_recombination() = FreeRecombination()
genetic_map(chromosomes::Integer, length::Real) = (type = :genetic_map, chromosomes = chromosomes, length = length)
function linkage(rates::AbstractVector)
    all(0 .<= rates .<= 0.5) || throw(ArgumentError("rates must be recombination fractions between 0 and 0.5"))
    (type = :linkage, rates = collect(float.(rates)))
end

haldane(d) = (1 - exp(-2d)) / 2

make_recombination(r::FreeRecombination, loci) = r
function make_recombination(r::NamedTuple, loci)
    if r.type == :linkage
        length(r.rates) == loci - 1 || throw(ArgumentError("rates must have $(loci - 1) values"))
        return LinkageMap(r.rates)
    end
    k = r.chromosomes
    k <= loci || throw(ArgumentError("more chromosomes than loci"))
    chrom = sort(repeat(1:k, outer = cld(loci, k))[1:loci])
    per = [count(==(c), chrom) for c in 1:k]
    LinkageMap([chrom[l] != chrom[l + 1] ? 0.5 : haldane(r.length / (per[chrom[l]] - 1))
                for l in 1:(loci - 1)])
end

function offspring!(::FreeRecombination, sire, dame, kid)
    @inbounds for l in 1:(size(kid, 2) ÷ 2)
        a = 2l - 2 + rand(1:2)
        b = 2l - 2 + rand(1:2)
        for k in axes(kid, 1)
            kid[k, 2l - 1] = sire[k, a]
            kid[k, 2l] = dame[k, b]
        end
    end
    kid
end

function gamete!(r::LinkageMap, parent, kid, slot)
    h = rand(0:1)
    for l in 1:(size(kid, 2) ÷ 2)
        if l > 1 && rand() < r.rates[l - 1]
            h = 1 - h
        end
        @inbounds for k in axes(kid, 1)
            kid[k, 2l - 1 + slot] = parent[k, 2l - 1 + h]
        end
    end
end

offspring!(r::LinkageMap, sire, dame, kid) = (gamete!(r, sire, kid, 0); gamete!(r, dame, kid, 1); kid)

# ---- Environmental variance ---------------------------------------------------------

"""
Loci that control the environmental variance (see `variance_control`). Their
alleles are the genome columns after the architecture's `2 * loci` columns;
each allele uses the first `k` rows (1, or one per trait) and leaves the
others at zero.
"""
struct VarianceControl
    loci::Int
    scale::Symbol                  # :exponential, :linear or :quadratic
    per_trait::Bool
    k::Int                         # rows used: traits if per_trait, else 1
    dominance::Float64
    rate::Float64
    sd::Float64
    persistence::Float64
    init_sd::Float64
end

"""
    variance_control(loci; scale = :exponential, per_trait = false, dominance = 0.5,
                     rate, sd, persistence = 1, init_sd = 0)

Loci whose genotype sets the environmental variance of an individual, as in
evomod2: models of the genetic control of environmental variance (Hill &
Mulder 2010) and of the evolution of environmental canalization (Wagner,
Booth & Bagheri-Chaichian 1997). Pass the result to `evomod_model` as
`environment`. The phenotype becomes `z = x + env_sd * s(m) .* e`, with
`e ~ Normal(0, I)`, where `m` is the value of the variance-control loci and
`s` is applied trait by trait:

- `scale = :exponential`: `s = exp(m / 2)`, so the environmental variance is
  `env_sd^2 * exp(m)`. Convex in `m`, so inbreeding raises the mean
  environmental variance even without dominance.
- `scale = :linear`: `s = sqrt(max(0, 1 + m))`, so the environmental variance
  is `env_sd^2 * max(0, 1 + m)`. Linear in `m` (while `m > -1`), so only
  dominance makes inbreeding change the mean environmental variance.
- `scale = :quadratic`: `s = max(0, 1 + m)`, so the environmental variance is
  `env_sd^2 * max(0, 1 + m)^2`. Convex in `m`.

Each locus has two alleles with values `a1`, `a2`; it contributes
`2 * ((1 - h) * min(a1, a2) + h * max(a1, a2))` to `m`, with `h = dominance`
(componentwise when `per_trait`). With `h = 0.5` this is `a1 + a2`
(additive). With `h < 0.5` alleles that raise the environmental variance are
partially recessive, so inbreeding raises it.

Each allele mutates with probability `rate` per generation; a mutation
replaces its value `a` by `persistence * a + Normal(0, sd)` (per trait when
`per_trait`). `init_sd` is the standard deviation of allele values in a new
population. With `per_trait = true` there is one value of `m` per trait;
otherwise one value scales every trait.

In the genomes (`genomes(pop)`) the variance-control loci come after the
architecture's loci: the last `2 * loci` columns. Each allele uses the first
row (or the first `traits` rows when `per_trait`); the other rows stay zero.
Under a genetic map they are placed after the architecture's loci; `linkage`
can place them anywhere. The architecture, its mutation model,
`genotypic_values`, `g_decomposition`, `additive_covariance` and
`mutational_covariance` only use the architecture's loci.

    model = evomod_model(additive(20, 2), mutation(0.005, 0.1); env_sd = 1,
                         environment = variance_control(5; rate = 0.005, sd = 0.2, dominance = 0.25))
    pop = evolve(model, stabilizing(50; omega = 5); n = 100, seed = 1)
    environmental_variances(pop)
"""
function variance_control(loci::Integer; scale::Symbol = :exponential, per_trait::Bool = false,
                          dominance::Real = 0.5, rate::Real, sd::Real, persistence::Real = 1.0,
                          init_sd::Real = 0.0)
    loci >= 1 || throw(ArgumentError("loci must be a positive whole number"))
    scale in (:exponential, :linear, :quadratic) ||
        throw(ArgumentError("scale must be :exponential, :linear or :quadratic"))
    0 <= dominance <= 1 || throw(ArgumentError("dominance must be a number between 0 and 1"))
    check_rate(rate)
    (sd >= 0 && init_sd >= 0) || throw(ArgumentError("sd and init_sd must be non-negative numbers"))
    check_persistence(persistence)
    # k is set by evomod_model, which knows the number of traits
    VarianceControl(loci, scale, per_trait, 0, dominance, rate, sd, persistence, init_sd)
end

# the component of a model with `traits` traits and genomes of `rows` rows
function make_environment(e::VarianceControl, traits::Integer, rows::Integer, arch_name)
    k = e.per_trait ? traits : 1
    k <= rows || throw(ArgumentError("per_trait = true needs genomes with at least one row per " *
                                     "trait; the $arch_name architecture has $rows"))
    VarianceControl(e.loci, e.scale, e.per_trait, k, e.dominance, e.rate, e.sd, e.persistence, e.init_sd)
end
make_environment(::Nothing, traits, rows, arch_name) = nothing
make_environment(e, traits, rows, arch_name) =
    throw(ArgumentError("environment must be nothing or created with variance_control()"))

"Value `m` (length `k`) of the variance-control loci, from their allele columns."
function control_value(e::VarianceControl, env_alleles::AbstractMatrix)
    m = zeros(e.k)
    h = e.dominance
    for l in 1:(size(env_alleles, 2) ÷ 2), r in 1:e.k
        a1, a2 = env_alleles[r, 2l - 1], env_alleles[r, 2l]
        m[r] += dominant_sum(a1, a2, h)
    end
    m
end

"Scale of the environmental effect on each of `traits` traits."
function control_scale(e::VarianceControl, env_alleles::AbstractMatrix, traits::Integer)
    m = control_value(e, env_alleles)
    s = e.scale == :exponential ? exp.(m ./ 2) :
        e.scale == :linear ? sqrt.(max.(1 .+ m, 0.0)) : max.(1 .+ m, 0.0)
    e.k == traits ? s : fill(s[1], traits)
end

function mutate!(e::VarianceControl, env_alleles::AbstractMatrix)
    na = size(env_alleles, 2)
    for _ in 1:randbinom(na, e.rate)
        a = rand(1:na)
        for r in 1:e.k
            env_alleles[r, a] = e.persistence * env_alleles[r, a] + e.sd * randn()
        end
    end
end

# genomes with the variance-control alleles added after the architecture's
function add_env_genomes(genomes::Array{Float64, 3}, e::VarianceControl)
    rows, _, n = size(genomes)
    env = zeros(rows, 2 * e.loci, n)
    env[1:e.k, :, :] = e.init_sd .* randn(e.k, 2 * e.loci, n)
    cat(genomes, env; dims = 2)
end
