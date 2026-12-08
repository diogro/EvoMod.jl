EvoMod
======

Individual-based simulations of the evolution of modularity in complex traits,
following Melo, D., & Marroig, G. (2015). Directional selection can drive the
evolution of modularity in complex traits. *PNAS* 112 (2) 470-475,
doi:10.1073/pnas.1322632112.

The original simulations of the paper are the C code in
[lem-usp/evomod](https://github.com/lem-usp/evomod). This repository is a Julia
package with that model and several extensions.

`EvoMod.Sim` is the main engine: a port of the R package
[evomod2](https://github.com/diogro/evomod2), used to prototype models and to
cross-check it. It includes the model of the paper (`binary_b`) and
pleiotropic vector mutation (`pleiotropic_mutation`).

The older modules of this package, each with its own simulation loop, were
removed because `Sim` covers them (see "Older modules" below): `BinaryB`,
`PleiotropicVectors` and `BMatrix` in 0.5.0, `Antagonistic` in 0.6.0, and
`Growth` and `Multilinear` in 0.7.0.

### EvoMod.Sim: the evomod2 engine in Julia

`EvoMod.Sim` has everything evomod2 has, with the same function names:

| Component | Functions |
|---|---|
| Architectures | `additive`, `multilinear` (with `random_epsilon` or `pairwise_epsilon`), `binary_b`, `contribution_matrix` |
| Development as a function (Julia only) | `developmental(develop, start)`: the genotypic value is any function of the locus values (`dominance` keyword for dominance at the locus level) |
| Mutation | `mutation` (`joint` and `persistence` keywords), `hoc_mutation`, `binary_b_mutation`, `contribution_mutation` (`persistence` keyword); `pleiotropic_mutation` (size and direction of effect vectors mutate at separate rates) |
| Recombination | `free_recombination`, `genetic_map`, `linkage` |
| Life cycles | `wright_fisher` (`selfing = false` forbids selfing), `moran`, `viability_selection`, `sib_mating`, `selfing`; `clonal` (asexual reproduction, Julia only) |
| Ages and stages (Julia only) | `age_structured` life cycle (juveniles and adults, mortality by fitness), `by_stage` regime, `age_structure` |
| Inbred lines | `found_lines`, `line_variances`, `line_summary` |
| Environment | `variance_control`: loci that set each individual's environmental variance (exponential, linear or quadratic scale, dominance, per trait or shared) |
| Regimes | `drift`, `stabilizing`, `directional`, `fluctuating`; `landscape(generations, fitness)` for any fitness function (Julia only) |
| Results | `trait_means`, `variances`, `g_matrices` (`component = :genic` / `:ld`), `p_matrices`, `mean_fitness`, `genomes`; for `developmental`: `locus_values`, `locus_means`, `locus_covariances`, `locus_third_moments`, `locus_trajectory`, `development_failures`; `environmental_variances`, `homozygosity`, `canalizer_values` |
| Analysis | `g_decomposition` (`method = :shuffle`), `shuffle_genomes`, `additive_covariance`, `mutational_covariance` (skips lethal mutants and reports `lethal_fraction`), `genotypic_values`, `local_effects`, `avg_corr`, `autonomy`, `mean_autonomy`, `eigen_variance` |

```julia
julia> using EvoMod.Sim, LinearAlgebra
julia> model = evomod_model(binary_b(50, 4), binary_b_mutation(0.0005, 0.2, 0.0001);
                            env_sd = 0.8, init_sd = 0.2, life_cycle = moran())
julia> pop = evolve(model, [drift(500), stabilizing(2000; omega = 10),
                            fluctuating(2000; every = 10, step = 0.2, omega = 10, structure = [[1, 2], [3, 4]])];
                    n = 1000, record_every = 50, seed = 1)
julia> trait_means(pop); g_matrices(pop); mutational_covariance(pop)
```

Keyword arguments replace R's named arguments (`stabilizing(2000; omega = 10)`),
symbols replace strings (`structure = :independent`, `method = :shuffle`),
and recorded matrices are `Dict`s keyed by generation. Random numbers come
from Julia's generator, so results agree with evomod2 in distribution, not
number for number; `validation/cross_check.R` in evomod2 compares the
two.

### Genetic control of the environmental variance

`variance_control` adds loci whose genotype sets the environmental variance
of each individual, as in evomod2, to study the evolution of environmental
canalization. The phenotype is `z = x + env_sd * s(m) .* e`, where `m` is the
value of these loci and `s` is one of three scales (`:exponential`, `:linear`,
`:quadratic`). `dominance` below 0.5 makes alleles that raise the variance
partially recessive.

```julia
julia> vc = variance_control(10; rate = 0.01, sd = 0.1, init_sd = 0.3)
julia> model = evomod_model(additive(10, 1), mutation(0.01, 0.05); env_sd = 1, environment = vc)
julia> pop = evolve(model, stabilizing(40; omega = 1); n = 500, seed = 6)
julia> environmental_variances(pop)     # Ve, P and the mean and variance of m, by generation
julia> canalizer_values(pop)            # m and the scale s of every individual
julia> homozygosity(pop)                # fraction of loci with two identical alleles
```

The variance-control alleles are the last `2 * loci` columns of the genomes.
They recombine with the other loci and can be placed on a map. Replicate runs
agree with evomod2 0.3.1 in distribution for the three scales and the three
life cycles.

### Inbred lines

`found_lines` samples founders from a population and runs each set through a
new life cycle, usually `sib_mating()` (full sibs) or `selfing()`, as in
experiments that compare inbred lines with an outbred base population.
`line_summary` gives, per generation, the mean within-line variances
(`P_within`, `G_within`, `Ve_within`), the variance among line means and the
mean homozygosity. With continuous allelic effects two alleles are identical
only by descent, so homozygosity tracks the inbreeding coefficient when the
base population has distinct alleles (`init_sd > 0`).

```julia
julia> model = evomod_model(additive(10, 1), mutation(0.01, 0.1); env_sd = 1, init_sd = 0.3,
                            environment = variance_control(5; rate = 0.01, sd = 0.1, init_sd = 0.3, dominance = 0.2))
julia> base = evolve(model, stabilizing(50; omega = 5); n = 200, seed = 1)
julia> lines = found_lines(base, 20, 10, drift(10); seed = 2)             # 20 full-sib lines of 10
julia> line_summary(lines)
julia> found_lines(base, 20, 10, drift(10); life_cycle = selfing(), seed = 2)
```

Every line has its own seed, so results do not depend on `threads = true`.

### Development as any function

`developmental(develop, start)` is an architecture that evomod2 does not
have. Each locus holds one number (by default the sum of its two alleles), and
`develop(u)` turns the vector of locus values into the genotypic value. It can
be a phenotype landscape, the steady state of a gene regulatory network, a
developmental process integrated in time, or any other Julia function. The
rest of the engine (mutation, linkage, life cycles, records, analysis tools)
works as for the other architectures. `landscape(generations, fitness)` is a
regime with an arbitrary fitness function of the traits, `fitness(z)` or
`fitness(z, generation)`.

```julia
julia> using EvoMod.Sim
julia> arch = developmental(u -> u[1] * u[2], [0.5, 3.0])     # one trait, two loci
julia> model = evomod_model(arch, mutation(0.02, 0.1))        # sd of the effect on an allele
julia> pop = evolve(model, landscape(3000, z -> exp(-(z[1] - 4)^2 / 2)); n = 500, record_every = 100, seed = 2)
julia> locus_means(pop)                                       # loci x records
```

Options of `developmental` (see its docstring):

- `lower`, `upper`: bounds on the locus values.
- `lethal`: exception types that mean development failed. Such individuals,
  and those with non-finite values, do not reproduce and are left out of the
  records; `development_failures(pop)` counts them, and
  `mutational_covariance(pop)` skips lethal mutants and reports `lethal_fraction`.
- `environment = () -> e` with `reference`: each individual develops as
  `develop(u, e)` in its own environment, and its genotypic value is
  `develop(u, reference)`. Use it for developmental noise and plasticity.
- `memoize`: keep developed genotypes, for slow development with repeated
  genotypes.
- `dominance = h` (a number or one per locus): the locus value becomes
  `2 * ((1 - h) * min(a1, a2) + h * max(a1, a2))`, the rule of
  `variance_control`, instead of `a1 + a2`. By default a heterozygote lies
  halfway between the homozygotes in `u`, so dominance in the traits comes
  only from the curvature of `develop` (as in metabolic theories of
  dominance). `h` adds dominance with no mechanism behind it, so that
  dominance and curvature can be set independently. Homozygotes do not depend
  on `h`.

`clonal()` is a life cycle for asexual populations: each offspring copies the
whole genome of one parent, drawn in proportion to fitness, and then mutates.
An offspring with no new mutation keeps its parent's genotypic value, so only
mutants are developed. With `evolve(...; third_moments = true)` a
`developmental` model also records the third central moments of the locus
values, and `locus_trajectory(pop)` gives one row per record with the trait
means, mean fitness, failed developments and the means, covariances and third
moments of the locus values, ready to be saved.

```julia
julia> model = evomod_model(arch, mutation(0.005, 0.1); life_cycle = clonal())
julia> pop = evolve(model, landscape(3000, z -> exp(-(z[1] - 4)^2 / 2)); n = 500, record_every = 100, seed = 2,
                    third_moments = true)
julia> locus_third_moments(pop)[3000]                         # loci x loci x loci
julia> locus_trajectory(pop; loci = ["a", "b"], traits = ["z"])
```

A gene can carry several values that mutate together.
`mutation(rate, sd; joint = [[1, 2], [3, 4]])` makes loci 1 and 2 one gene and
loci 3 and 4 another: each copy of a gene mutates with probability `rate`, and
one mutation changes that copy's allele at every locus of the gene. Give the
loci of a gene a `linkage` rate of 0 so that a copy is also inherited whole.

[DevModeling.jl](https://github.com/diogro/DevModeling) has an extension that
bridges `Sim` across all of its `DevelopmentalMap` types (metabolic pathways,
resource allocation trees, UMF and quadratic epistasis maps, reaction norms,
ontogenetic growth curves, morphogen gradients and thresholds, Hill and
Wagner GRNs, bistable switches, and `LogMap`/`NoisyMap` wrappers).
`developmental(map)` automatically wires locus bounds, `lethal` errors,
`default_environment`/`reference`, Newton warm-starts for `SteadyStateMap`s, and
`gene_groups(map)` for `joint` mutation, while `trait_landscapes`,
`env_landscapes`, `PointDistribution(pop)`, `sample_moments(pop, n)`, and
`gaussian_fitness` bring Rice's phenotype-landscape theory directly onto
simulated populations:

```julia
julia> using DevModeling, EvoMod.Sim
julia> m = log_map(branched_pathway(2; upstream = 0.4, branch_enzymes = [1.0, 1.0]))
julia> model = evomod_model(developmental(m), mutation(0.02, 0.05); init_sd = 0.05)
julia> pop = evolve(model, stabilizing(200; omega = 1.0); n = 500, seed = 1)
julia> mutational_covariance(pop).M     # compare against m_matrix(m, ...)
julia> PointDistribution(pop)           # exact population factor distribution
```

See [`examples/wagner1997`](examples/wagner1997/README.md) for the Wagner,
Booth & Bagheri-Chaichian (1997) canalization simulations built with
`developmental`, `variance_control`, and `joint` mutation.

### Ages and stages

`age_structured()` is a life cycle with overlapping generations in which
individuals have an age and are juveniles for their first `maturity` time
steps. It replaces the old `Growth` module and works with every
architecture, mutation model, recombination map and regime, with variance
control and with `developmental`. In each time step individuals die with a
probability that depends on their fitness relative to the fittest of their
stage, and each one is replaced by an offspring of two surviving adults.
`by_stage` puts adults and juveniles under different selection.

```julia
julia> lc = age_structured(maturity = 5)
julia> model = evomod_model(additive(20, 2), mutation(0.01, 0.1); init_sd = 0.1, env_sd = 0.5, life_cycle = lc)
julia> regime = by_stage(adults = directional(2000; omega = 5, delta_theta = [0.01, 0]),
                         juveniles = stabilizing(2000; omega = 5))
julia> pop = evolve(model, regime; n = 500, record_every = 100, seed = 1)
julia> age_structure(pop)     # adults, juveniles, mean age and mortality of each stage
julia> pop.life.age           # current ages
```

Options (see `?age_structured`):

- `survival`, `juvenile_survival`: survival probability as a function of
  relative fitness. The default, `logistic_survival`, is the rule of the old
  module, `1 / (1 + exp(5 - 10 w))`.
- `max_age`: individuals older than this die.
- `fecundity_selection = false`: parents are drawn uniformly among surviving
  adults, so selection acts on survival only.
- `init_age`: the ages of a new population.

With `binary_b`, `init_b = 0.5` and `init_age = 1:100` this is the model of
the old module, and replicate runs of the two agree in distribution.

### Older modules

The models of the removed modules in `Sim`:

| Removed | In `EvoMod.Sim` |
|---|---|
| `Growth` | `age_structured(maturity = ...)` with `binary_b`, and `by_stage` for the adult and juvenile surfaces |
| `BinaryB` | `binary_b(loci, traits)` with `binary_b_mutation(rate, sd, rate_b)` and `env_sd` |
| `PleiotropicVectors` | `additive(loci, traits)` with `pleiotropic_mutation`, which mutates size and direction at separate rates (the old module changed both in every mutation) |
| `Multilinear` | `additive` or `multilinear` (with `random_epsilon`) and `mutation(rate, sd)` |
| `PleiotropicVectors` with epistasis | `multilinear` with `pairwise_epsilon` (a tensor per pair of loci, not the old coefficients per pair of alleles) |

`classify_direction` (the old `PleiotropicVectors.classifyBj`) classifies
continuous effect vectors, such as the columns of `allele_effects`, as Local,
Modular, Antagonistic, Integrated or Intra module.

Requirements
------------

Julia 1.10 or later (install with [juliaup](https://github.com/JuliaLang/juliaup)).

Using the package
-----------------

```julia
julia> ]activate .
julia> ]instantiate
julia> using EvoMod, EvoMod.Sim
julia> p = 8; delta = 0.02 * [ones(4); -ones(4)]
julia> model = evomod_model(binary_b(100, p), binary_b_mutation(0.0005, 0.02, 0.0001); env_sd = 0.8)
julia> pop = evolve(model, [drift(500), stabilizing(1500; omega = 10), directional(2000; omega = 10, delta_theta = delta)];
                    n = 1000, record_every = 100)
julia> G = g_matrices(pop)[4000]      # recorded matrices are keyed by generation
julia> avg_corr(G)                    # mean correlation within modules, between modules, and their ratio
```

Run the tests with `]test`.
