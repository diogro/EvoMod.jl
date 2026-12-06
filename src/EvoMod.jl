"""
Individual-based simulations of the evolution of modularity
(Melo & Marroig 2015, PNAS) and their extensions.

- `EvoMod.Sim`: the evomod2 engine (all architectures, mutation models, recombination,
  life cycles, regimes and analysis tools of the R package evomod2, same names).
  It includes the model of the paper (`binary_b`) and pleiotropic vector
  mutation (`pleiotropic_mutation`).

`EvoMod.Common` has helpers for modular traits (`twoModuleMatrix`,
`classify_direction`, ...).
"""
module EvoMod

include("common.jl")
include("Sim.jl")

using .Common
export Common, Sim, twoModuleMatrix, lowerTri, classify_direction, directional_matrices

end
