# Wagner, Booth & Bagheri-Chaichian (1997) with EvoMod.Sim

These scripts reproduce the models of "A population genetic theory of
canalization" (Evolution 51:329-347) with `EvoMod.Sim`. They use the
`developmental` architecture (any function from locus values to the
phenotype) and `variance_control` (loci that set the environmental variance).

| Script | Part of the paper | What it does |
|---|---|---|
| `environmental.jl` | Environmental canalization, eqs. 7-14, and Gavrilets & Hastings (1994) | Measures selection on an allele that lowers the environmental variance, with and without a direct effect or a pleiotropic cost |
| `modifier.jl` | Modifier model of genetic canalization, eqs. 15-29, Figs. 1-3 | Selection on a modifier that scales the effects of 50 loci at mutation-selection balance |
| `umf.jl` | Universal mapping function model, eq. 39, Figs. 4-8 | Rate of decrease of the mutational variance when every gene has a direct and a scaling value |

## Running

From the EvoMod.jl folder:

```
julia --project=examples/wagner1997 -e 'using Pkg; Pkg.instantiate()'
julia -t 4 --project=examples/wagner1997 examples/wagner1997/environmental.jl
julia -t 4 --project=examples/wagner1997 examples/wagner1997/modifier.jl
julia -t 4 --project=examples/wagner1997 examples/wagner1997/umf.jl
```

Each script writes CSV files and figures to `output/`. The default designs
are reduced and take 7 to 15 minutes each on 4 threads. `--full` runs the
paper's designs (500 replicates per point for Figs. 1-3, 20 runs per point
for Figs. 4-8), which take about 3 hours in total on 4 threads.
`modifier.jl` and `umf.jl` accept `--parts=` to run one part at a time, and
`modifier.jl --plot-only` redraws tables and figures from the CSV files.

## Choices the paper leaves open

The paper does not state these, so they are decisions of this reproduction.

- The environmental variance is 1 in the genetic models.
- Reproduction is `wright_fisher(selfing = false)`. The paper culls
  offspring by viability with separate sexes. Three points of Fig. 1 rerun
  with `viability_selection` agree with the Wright-Fisher values within 10%.
- Fitness is `exp(-k z^2)`. The paper's formulas use the quadratic
  approximation `1 - k z^2`.
- The "average initial mutation effect" is the standard deviation of the
  effect of one allele's mutation, and the mutation rate is per allele. This
  gives the stated mutational variance of 0.005.
- The paper inverts the mean fixation time to get an "effective selection
  coefficient" and cites Ewens (1979) without the formula. `modifier.jl`
  uses the mean time to fixation of the alleles that fix, from a frequency of
  0.5, under genic selection (Kimura & Ohta 1969). On a single-locus model
  with a known coefficient this recovers it within 4%.
- Fig. 3 does not give k. Its points at N = 200 equal those of Fig. 1 at
  k = 0.05, so k = 0.05 is used.
- In the UMF model the starting value of the scaling variables is not given.
  It is set from the stated starting mutational variance (see below).

## Results of the full designs

Values of the paper's figures were read by eye, to about two digits.

### Environmental canalization

The paper derives these results and does not simulate them.

- Selection on an allele that lowers the environmental variance is
  proportional to k only for weak selection. At k = 0.1 it is 11% below the
  paper's `k Ve (1 - d)`, and at k = 1 it is 60% below.
- With a direct effect on the trait, the paper's invasion condition
  `Ve (1 - d) > delta^2` does not depend on k. The simulated boundary is at
  0.98 of that value for k = 0.05 and 0.82 for k = 1.
- With a pleiotropic cost of 0.1 in heterozygotes, the allele is favoured
  above k = 0.31, against the paper's 0.20.
- All three departures come from the quadratic approximation. The
  simulations agree with the exact prediction for Gaussian fitness, which is
  derived in the script.
- The worked example of Gavrilets & Hastings (G = 0.23, E = 0.56, h2 = 0.29
  after one generation) cannot be simulated as written, because its fitness
  `1 - 0.25 z^2` is negative for |z| > 2. With fitness set to 0 there, E is
  0.668, as an exact prediction with the same rule gives. With s = 0.05 the
  simulation matches their equations.

### Modifier model

Effective selection coefficient of the modifier (Fig. 1), N = 200, with
standard errors of 0.001 to 0.002:

| Scenario | | k = 0.02 | 0.05 | 0.25 | 0.5 | 0.83 |
|---|---|---|---|---|---|---|
| High mutation, strong canalization | here | 0.022 | 0.038 | 0.068 | 0.078 | 0.089 |
| | paper | 0.024 | 0.036 | 0.060 | 0.070 | 0.074 |
| Low mutation, strong canalization | here | 0.013 | 0.016 | 0.023 | 0.025 | 0.027 |
| | paper | 0.014 | 0.018 | 0.026 | 0.029 | 0.030 |
| Low mutation, weak canalization | here | 0.009 | 0.012 | 0.014 | 0.014 | 0.017 |
| | paper | 0.011 | 0.015 | 0.015 | 0.015 | 0.017 |

- The curves have the paper's shape. With high mutation the values at
  k of 0.25 and above are 10 to 20% higher than the paper's, and with low
  mutation and strong canalization they are about 10% lower.
- Under weak canalization the fixation time is close to the neutral one and
  the estimate is noisier than its standard error suggests: three sets of
  500 replicates at k = 0.05 gave 0.012, 0.008 and 0.011.
- The selection coefficient when the modifier is introduced does not depend
  on k under low mutation (0.009 to 0.014, house-of-cards prediction 0.0099).
  This is the paper's main analytical result.
- The effective coefficient is 1.5 to 2.5 times the initial one, because the
  variance of the primary loci grows as the modifier spreads (Fig. 2: ratios
  of 2.5 to 9.0 against the paper's 2.2 to 7.5 for strong canalization, and
  1.7 to 2.8 against 1.5 to 2.5 for weak canalization).
- The coefficient rises with population size only under high mutation
  (Fig. 3: 0.031, 0.038, 0.044 at N = 100, 200, 500, against the paper's
  0.030, 0.036, 0.046).
- A modifier with a direct effect on the trait (eq. 28) is selected for
  below k of about 0.1 and against above k of 0.15, where the paper puts
  the limit at 0.10.
- Mean fitness is higher after canalization when canalization is strong
  (by 0.037 with high mutation at k = 0.05). The paper's statement that
  canalization brings no fitness benefit holds in the house-of-cards limit.
  The differences follow its own finite-population formula (eq. 24).
- The paper argues that linkage between the modifier and the primary loci
  removes the selection for canalization. The effective coefficient falls
  from 0.023 with free recombination to 0.018 with complete linkage, and
  the initial coefficient does not change. The modifier is introduced at
  linkage equilibrium and spreads about as fast as the backgrounds
  equilibrate, so the paper's condition is not met in this design.

### UMF model

The paper's rate of canalization is the slope of the mutational variance Vm
over 4000 generations. Its values are only consistent with the text if they
are per 1000 generations, or the slope of Vm divided by the mutation rate.

The starting scaling factor of the genes is not given. "The initial
mutational variance was 0.005" has two readings: eq. 39 as printed, which has
no factor 1/2 for the mean of the two alleles (starting factor 0.32), or the
exact variance (0.45). The scripts use the first, because it gives the height
and position of the maximum of Fig. 7. `--parts=C1S` runs Fig. 7 with the
second, where the maximum is twice as high (14e-4 at 0.03).

- Without mutation of the scaling values the mutational variance stays
  constant, and it falls when they mutate.
- The rate has a maximum at intermediate sizes of scaling mutations (Fig. 7):
  0.9, 4.0, 6.5, 6.4, 4.7 and 1.7 e-4 at sizes 0.005, 0.011, 0.02, 0.03, 0.05
  and 0.112, against the paper's 1.4, 4.7, 6.3, 5.3, 3.2 and 0. The maximum
  matches. The rate falls more slowly past it and reaches zero near 0.2, where
  the paper's does near 0.11. At 0.3 the mutational variance increases.
- The maxima for the other starting variances (Fig. 8) are 0.064 at 0.2
  against the paper's 0.070 at 0.19, and 0.0051 at 0.047 against 0.0051 at
  0.028. In all three windows the maximum rate is 0.13 to 0.14 of the starting
  mutational variance, and the paper gives 0.14.
- The rate rises with population size (Fig. 4A: 0, 0.8, 2.4, 3.1, 4.0, 4.2
  e-4 at N = 50, 100, 200, 300, 400, 500, against 0, 0.3, 1.6, 2.8, 3.4, 4.8).
  At half the mutation rate (Fig. 4B) it is lower than the paper's (2.4e-4
  against 3.8e-4 at N = 500).
- It rises with the mutation rate (Fig. 5: 4.1e-4 at 0.001 against 4.8e-4).
- It is lower with 2 genes per group and changes little from 5 to 50 (Fig. 6:
  2.0, 3.1, 3.3, 3.8, 3.8 e-4 against 1.7, 3.3, 4.7, 4.8, 4.4).
- Past the maximum the mutational variance falls quickly and then stays on a
  floor, so the fitted slope averages a fast fall with a plateau.
- In the paper one mutation changes both values of a gene. With
  `mutation(rate, sd; joint = ...)` (`--joint`) the Fig. 7 curve is nearly
  the same, the rates of Figs. 4 to 6 are 15 to 50% lower, and the maximum of
  Fig. 8A moves from 0.2 to 0.4.

A vignette with the figures is on the DevModeling site:
<https://diogro.github.io/DevModeling/wagner1997/>.

## Sources

- Wagner GP, Booth G, Bagheri-Chaichian H (1997) A population genetic theory
  of canalization. Evolution 51:329-347.
- Gavrilets S, Hastings A (1994) A quantitative-genetic model for selection
  on developmental noise. Evolution 48:1478-1486.
- Kimura M, Ohta T (1969) The average number of generations until fixation
  of a mutant gene in a finite population. Genetics 61:763-771.
