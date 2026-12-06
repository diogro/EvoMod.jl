EvoMod
======

Individual-based simulations of the evolution of modularity in complex traits,
following Melo, D., & Marroig, G. (2015). Directional selection can drive the
evolution of modularity in complex traits. *PNAS* 112 (2) 470-475,
doi:10.1073/pnas.1322632112.

The original simulations of the paper are the C code in
[lem-usp/evomod](https://github.com/lem-usp/evomod). This repository is a Julia
package with that model and several extensions:

| Module | Model |
|---|---|
| `EvoMod.BinaryB` | Binary ontogenetic matrix `b`, `z = b * y + e` (as the C model) |
| `EvoMod.Antagonistic` | Entries of `b` in {-1, 0, 1}; classification of effect vectors |
| `EvoMod.PleiotropicVectors` | Continuous pleiotropic vectors, optional pairwise epistasis |
| `EvoMod.Growth` | Overlapping generations: juveniles, adults, mortality |
| `EvoMod.BMatrix` | Annealing search for a `b` whose row correlations match a target |
| `EvoMod.Multilinear` | Allelic effect vectors; additive, or pairwise multilinear epistasis (Hansen & Wagner 2001) |

Each model module documents its assumptions (`?EvoMod.BinaryB` in the REPL).

This package is used to prototype models and to cross-check the R package
[evomod2](https://github.com/diogro/evomod2).

### EvoMod.Sim: the evomod2 engine in Julia

`EvoMod.Sim` has everything evomod2 has, with the same function names:

| Component | Functions |
|---|---|
| Architectures | `additive`, `multilinear` (with `random_epsilon` or `pairwise_epsilon`), `binary_b`, `contribution_matrix` |
| Development as a function (Julia only) | `developmental(develop, start)`: the genotypic value is any function of the locus values |
| Mutation | `mutation`, `hoc_mutation`, `binary_b_mutation`, `contribution_mutation` (`persistence` keyword); `pleiotropic_mutation` (size and direction of effect vectors mutate at separate rates) |
| Recombination | `free_recombination`, `genetic_map`, `linkage` |
| Life cycles | `wright_fisher` (`selfing = false` forbids selfing), `moran`, `viability_selection`, `sib_mating`, `selfing` |
| Inbred lines | `found_lines`, `line_variances`, `line_summary` |
| Environment | `variance_control`: loci that set each individual's environmental variance (exponential, linear or quadratic scale, dominance, per trait or shared) |
| Regimes | `drift`, `stabilizing`, `directional`, `fluctuating`; `landscape(generations, fitness)` for any fitness function (Julia only) |
| Results | `trait_means`, `variances`, `g_matrices` (`component = :genic` / `:ld`), `p_matrices`, `mean_fitness`, `genomes`; for `developmental`: `locus_values`, `locus_means`, `locus_covariances`, `development_failures`; `environmental_variances`, `homozygosity`, `canalizer_values` |
| Analysis | `g_decomposition` (`method = :shuffle`), `shuffle_genomes`, `additive_covariance`, `mutational_covariance`, `genotypic_values`, `local_effects`, `avg_corr`, `autonomy`, `mean_autonomy`, `eigen_variance` |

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
number for number; `validation/cross_check_sim.R` in evomod2 compares the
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
have. Each locus holds one number (the sum of its two alleles), and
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
  records; `development_failures(pop)` counts them.
- `environment = () -> e` with `reference`: each individual develops as
  `develop(u, e)` in its own environment, and its genotypic value is
  `develop(u, reference)`. Use it for developmental noise and plasticity.
- `memoize`: keep developed genotypes, for slow development with repeated
  genotypes.

[DevModeling.jl](https://github.com/diogro/DevModeling) has an extension for
this architecture: `developmental(grn)` for its Hill gene regulatory
networks, and `PointDistribution(pop)` and `sample_moments(pop, n)` to apply
Rice's phenotype-landscape theory to a simulated population.

### Other models

The original models of this package are submodules of their own. The multilinear model, for example:

```julia
julia> using EvoMod, EvoMod.Multilinear, LinearAlgebra
julia> eps = random_epsilon(2; sd = 0.05)          # p x p x p, symmetric in the last two indices
julia> par = Params(50, 2; mu = 0.005, mutation_cov = 0.05, v_e = 1.0, epsilon = eps)
julia> pop = run_pop(par, 1000, ["Stab", "Direct"], [2000, 2000];
                     delta_theta = [0.005, 0.0], omega = 20 * Matrix(1.0I, 2, 2), thin = 20)
```

Requirements
------------

Julia 1.10 or later for the package, 1.11 or later for the notebooks
(install with [juliaup](https://github.com/JuliaLang/juliaup)).

Using the package
-----------------

```julia
julia> ]activate .
julia> ]instantiate
julia> using EvoMod, EvoMod.BinaryB, LinearAlgebra
julia> ind = Individual(100, 8, 0.8, 0.0005, 0.0001, 0.02)  # loci, traits, v_e, mu, mu_b, mu_sigma
julia> p = 8; delta = 0.02 * [ones(4); -ones(4)]
julia> pop = run_pop(ind, 1000, ["Drift", "Stab", "Direct"], [500, 1500, 2000];
                     delta_theta = delta, omega = 10 * Matrix(1.0I, p, p), thin = 100)
julia> AVGcorr(pop.moments[end]["corrG"])   # (within-module correlations, between-module)
```

`run_pop` takes a list of regimes ("Drift": no selection; names starting with
"Dire": the optimum moves by `delta_theta` each generation; anything else:
stabilizing selection) and records `moments(pop)` every `thin` generations in
`pop.moments`.

Run the tests with `]test`.

Notebooks
---------

`notebooks/` has one notebook per model, with the parameters used in the
original explorations. They use their own environment (`notebooks/Project.toml`,
which loads this package from `..`) and Gadfly for plots; figures are written to
`notebooks/figures/`. To run them in Jupyter, install the Julia kernel once:

```julia
using Pkg; Pkg.add("IJulia"); using IJulia; installkernel("Julia")
```

The default parameters are for full runs (thousands of individuals and
generations) and can take a long time; reduce `n_e` and the generation counts
to explore.
