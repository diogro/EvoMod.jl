"""
Individual-based simulations of the evolution of modularity
(Melo & Marroig 2015, PNAS) and their extensions.

- `EvoMod.Sim`: the evomod2 engine (all architectures, mutation models, recombination,
  life cycles, regimes and analysis tools of the R package evomod2, same names).
  It includes the model of the paper (`binary_b`) and pleiotropic vector
  mutation (`pleiotropic_mutation`).

Models that `Sim` does not have are submodules with an older interface
(`Individual`, `Population`, `run_pop`, `moments`, ...):

- `EvoMod.Growth`: overlapping generations with juveniles and adults
- `EvoMod.Multilinear`: multivariate allelic effects, additive or with pairwise
  multilinear epistasis; an independent implementation used to cross-check evomod2

Load one of these at a time with `using EvoMod.Growth`; shared helpers
(`twoModuleMatrix`, `AVGcorr`, `classify_direction`, ...) are in `EvoMod.Common`.
"""
module EvoMod

include("common.jl")
include("Growth.jl")
include("Multilinear.jl")
include("Sim.jl")

using .Common
export Common, Growth, Multilinear, Sim,
       twoModuleMatrix, lowerTri, AVGcorr, AVGratio, classify_direction, directional_matrices

end
