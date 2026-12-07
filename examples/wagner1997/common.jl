# Helpers shared by the scripts that reproduce Wagner, Booth & Bagheri-Chaichian
# (1997, Evolution 51:329-347) with EvoMod.Sim.

using EvoMod.Sim, Random, Statistics

const OUTPUT = joinpath(@__DIR__, "output")

"`--full` on the command line asks for runs of the size used in the paper."
const FULL = "--full" in ARGS

"""
    selection(generations, k)

Stabilizing selection with fitness `exp(-k z^2)` around zero, as in the paper
(its eq. 2 with `k = 1 / (2 omega^2)`), or drift when `k == 0`.
"""
selection(generations::Integer, k::Real) =
    k == 0 ? drift(generations) : stabilizing(generations; omega = 1 / (2k))

"""
    replicates(f, seeds)

`[f(seed) for seed in seeds]`, run on the available threads (start Julia with
`-t N`). `f` must draw all its random numbers after seeding from `seed`, for
example by passing `seed` to `evolve`.
"""
function replicates(f, seeds)
    out = Vector{Any}(undef, length(seeds))
    Threads.@threads for i in eachindex(seeds)
        out[i] = f(seeds[i])
    end
    [x for x in out]
end

"Mean and standard error of the mean."
mean_se(x) = (mean(x), std(x) / sqrt(length(x)))
