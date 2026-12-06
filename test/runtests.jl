using EvoMod
using LinearAlgebra
using Random
using Statistics
using Test

@testset "EvoMod" begin

@testset "Common" begin
    omega = twoModuleMatrix(fill(2.0, 4), 0.8, 0.5)
    @test omega ≈ [2 1.6 0 0; 1.6 2 0 0; 0 0 2 1; 0 0 1 2]
    c = [1 0.8 0.1 0.1; 0.8 1 0.1 0.1; 0.1 0.1 1 0.6; 0.1 0.1 0.6 1]
    @test lowerTri(c) == [0.8, 0.1, 0.1, 0.1, 0.1, 0.6]
end

@testset "classify_direction" begin
    @test classify_direction([1.0, 1.0, 0.0, 0.0]) == "Modular"
    @test classify_direction([0.0, 0.0, -2.0, 0.1]) == "Local"
    @test classify_direction([1.0, 0.9, -1.1, -1.0]) == "Antagonistic"
    @test classify_direction([0.5, 0.5, 0.5, 0.5]) == "Integrated"
    @test classify_direction([0.0, 0.0, 0.0, 0.0]) == "Neutral"
    @test classify_direction([1.0 0; 1 0; 0 1; 0 0]) == ["Modular", "Local"]
    @test_throws ArgumentError classify_direction([1.0, 0.0])
end

end
include("sim.jl")
