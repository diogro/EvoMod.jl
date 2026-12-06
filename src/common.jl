"""
Helpers for modular traits: fitness surfaces with two modules and the
classification of effect vectors.
"""
module Common

using LinearAlgebra
using Statistics

export twoModuleMatrix, lowerTri, classify_direction, directional_matrices

"""
    twoModuleMatrix(vars, cor1, cor2)

Covariance matrix with two modules (first and second half of the traits),
within-module correlations `cor1` and `cor2`, no correlation between modules,
and variances `vars`.
"""
function twoModuleMatrix(vars::AbstractVector{<:Real}, cor1, cor2)
    n = length(vars)
    n_1 = n ÷ 2
    module_1 = [ones(n_1); zeros(n - n_1)]
    module_2 = [zeros(n_1); ones(n - n_1)]
    omega = (module_1 * module_1') * cor1 + (module_2 * module_2') * cor2
    omega[diagind(omega)] .= 1
    omega .* (sqrt.(vars) * sqrt.(vars)')
end

"Upper-triangle elements (i < j) of a square matrix, row by row."
function lowerTri(mat)
    p = size(mat, 1)
    [mat[i, j] for i in 1:p for j in 1:p if i < j]
end

# Reference directions for classifying effect vectors (4 traits, modules 1:2 and 3:4)
const directional_matrices = [
    "Local" => Float64[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1;
                       -1 0 0 0; 0 -1 0 0; 0 0 -1 0; 0 0 0 -1],
    "Modular" => Float64[1 1 0 0; -1 -1 0 0; 0 0 1 1; 0 0 -1 -1;
                         1 0.5 0 0; 0.5 1 0 0; -0.5 -1 0 0; -1 -0.5 0 0;
                         0 0 0.5 1; 0 0 1 0.5; 0 0 -0.5 -1; 0 0 -1 -0.5],
    "Antagonistic" => Float64[1 1 0 -1; 1 1 -1 0; 1 1 -1 -1; 1 0 0 -1; 1 0 -1 0;
                              1 0 -1 -1; 0 1 0 -1; 0 1 -1 0; 0 1 -1 -1; 0 -1 1 1;
                              0 -1 1 0; 0 -1 0 1; -1 0 1 1; -1 0 1 0; -1 0 0 1;
                              -1 -1 1 1; -1 -1 1 0],
    "Integrated" => Float64[1 1 1 1; 1 1 1 0; 1 1 0 1; 1 0 1 1; -1 -1 -1 -1;
                            0 1 1 1; 0 -1 -1 -1; -1 0 -1 -1; -1 -1 0 -1; -1 -1 -1 0;
                            0 1 0 1; 1 0 1 0; 0 1 1 0; 1 0 0 1; 0 -1 0 -1;
                            -1 0 -1 0; 0 -1 -1 0; -1 0 0 -1],
    "Intra module" => Float64[1 1 1 -1; 1 1 -1 1; 1 0 1 -1; 1 0 -1 1; 1 -1 1 1;
                              1 -1 1 0; 1 -1 1 -1; 1 -1 0 1; 1 -1 0 0; 1 -1 0 -1;
                              1 -1 -1 1; 1 -1 -1 0; 1 -1 -1 -1; 0 1 1 -1; 0 1 -1 1;
                              0 0 1 -1; 0 0 -1 1; 0 -1 -1 1; -1 1 1 1; -1 1 1 0;
                              -1 1 1 -1; -1 1 0 1; -1 1 0 0; -1 1 0 -1; -1 1 -1 1;
                              -1 1 -1 0; -1 1 -1 -1; -1 0 1 -1; -1 0 -1 1; -1 -1 -1 1],
]

vectorCor(x, y) = dot(normalize(x), normalize(y))

"""
    classify_direction(v)

Class of a continuous effect vector `v` (4 traits, modules 1:2 and 3:4): the
class in `directional_matrices` with the reference direction closest to `v`
by cosine, or "Neutral" if no reference direction has a positive cosine. A
matrix is classified column by column, as the effect vectors returned by
`Sim.allele_effects`.
"""
function classify_direction(v::AbstractVector{<:Real})
    length(v) == 4 || throw(ArgumentError("classify_direction is defined for 4 traits"))
    best = 0.0
    key = "Neutral"
    for (class, mat) in directional_matrices, i in axes(mat, 1)
        corr = vectorCor(v, view(mat, i, :))
        if corr > best
            key = class
            best = corr
        end
    end
    key
end

classify_direction(b::AbstractMatrix{<:Real}) = [classify_direction(view(b, :, j)) for j in axes(b, 2)]

end
