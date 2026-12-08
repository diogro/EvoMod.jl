# Tests of EvoMod.Sim, ported from the evomod2 R test suite.
using EvoMod.Sim
using EvoMod.Sim: locus_effects, ntraits, mutate!, mutate_one!, Fenwick, draw, add!
using LinearAlgebra, Random, Statistics, Test
using Distributions: Normal, cdf

const S = EvoMod.Sim

naive_pairwise(y, eps) = begin
    Y = locus_effects(y); p, L = size(Y)
    x = vec(sum(Y, dims = 2))
    for i in 1:(L - 1), j in (i + 1):L, k in 1:p
        x[k] += Y[:, i]' * eps[k, :, :, i, j] * Y[:, j]
    end
    x
end

@testset "Sim" begin

@testset "architectures" begin
    Random.seed!(1)
    y = randn(3, 12)
    @test genotypic_value(additive(6, 3), y) ≈ vec(sum(y, dims = 2))
    e = random_epsilon(3; sd = 0.5)
    Y = locus_effects(y)
    naive = vec(sum(Y, dims = 2))
    for i in 1:6, j in (i + 1):6, k in 1:3
        naive[k] += Y[:, i]' * e[k, :, :] * Y[:, j]
    end
    @test genotypic_value(multilinear(6, 3, e), y) ≈ naive
    pe = pairwise_epsilon(6, 3; sd = 0.5)
    @test genotypic_value(multilinear(6, 3, pe), y) ≈ naive_pairwise(y, pe)
    # identical tensors for every pair = shared model
    same = zeros(3, 3, 3, 6, 6)
    for i in 1:5, j in (i + 1):6
        same[:, :, :, i, j] = e
    end
    @test genotypic_value(multilinear(6, 3, same), y) ≈ genotypic_value(multilinear(6, 3, e), y)
    # local effects: change from removing a locus
    for arch in (multilinear(6, 3, e), multilinear(6, 3, pe), additive(6, 3))
        L = local_effects(arch, y)
        for l in 1:6
            y0 = copy(y); y0[:, (2l - 1):(2l)] .= 0
            @test genotypic_value(arch, y) - genotypic_value(arch, y0) ≈ L[:, l]
        end
    end
    # binary B: x = B y
    g = [randn(1, 20); Float64.(rand(4, 20) .< 0.5)]
    @test genotypic_value(binary_b(10, 4), g) ≈ g[2:end, :] * g[1, :]
    # contribution matrix: x = C a
    a = [0.5, -2.0]; C = [1 0.2; -1 0; 3 0.5]
    gc = reshape(repeat([a; vec(C)] ./ 2, inner = 2), 1, :)
    arch = contribution_matrix(3, 2; init_contributions = Matrix(1.0I, 3, 2))
    @test genotypic_value(arch, gc) ≈ C * a
    Lc = local_effects(arch, gc)
    for l in 1:8
        g0 = copy(gc); g0[:, (2l - 1):(2l)] .= 0
        @test genotypic_value(arch, gc) - genotypic_value(arch, g0) ≈ Lc[:, l]
    end
    @test_throws ArgumentError multilinear(6, 3, rand(3, 3, 3))
    @test_throws ArgumentError evomod_model(binary_b(5, 2), mutation(0.1, 0.1))
    @test_throws ArgumentError evomod_model(additive(5, 2), binary_b_mutation(0.1, 0.1, 0.1))
    @test_throws ArgumentError evomod_model(contribution_matrix(2), mutation(0.1, 0.1))
end

@testset "mutation" begin
    Random.seed!(2)
    M = [1 0.5 0; 0.5 1 0; 0 0 0.2]
    m = evomod_model(additive(1, 3), mutation(1.0, M))
    steps = reduce(hcat, [begin g = zeros(3, 2); mutate_one!(m.mutation, g); vec(sum(g, dims = 2)) end for _ in 1:20000])
    @test cov(steps') ≈ M atol = 0.05
    # house of cards forgets the old effect; persistence regresses
    h = evomod_model(additive(500, 2), hoc_mutation(1.0, 0.5))
    g = fill(100.0, 2, 1000); mutate!(h.mutation, g)
    changed = g[:, vec(any(g .!= 100, dims = 1))]
    @test abs(mean(changed)) < 0.05
    @test std(changed) ≈ 0.5 atol = 0.03
    pm = evomod_model(additive(100000, 1), mutation(0.01, 0.1; persistence = 0.5))
    g = fill(10.0, 1, 200000); mutate!(pm.mutation, g)
    @test median(g[g .!= 10]) ≈ 5 atol = 0.05
    # binary B: flip rate
    bb = binary_b_mutation(0.1, 0.5, 0.1; b_mutation = :flip)
    g = zeros(5, 20000); mutate!(bb, g)
    # entries hit twice flip back: the fraction of 1s is (1 - exp(-2 rate)) / 2
    @test mean(g[2:end, :]) ≈ (1 - exp(-0.2)) / 2 atol = 0.004
    @test all(x -> x in (0.0, 1.0), g[2:end, :])
    @test Sim.expected_mutations(bb, g) ≈ 0.1 * 20000 + 0.1 * 20000 * 4
    @test_throws ArgumentError mutation(0.1, 0.1; persistence = 2)
end

@testset "genotypic values keep the element type" begin
    # so that automatic differentiation can pass through them (DevModeling)
    g = big.(randn(3, 8))
    @test genotypic_value(additive(4, 3), g) isa Vector{BigFloat}
    @test genotypic_value(additive(4, 3), g) ≈ vec(sum(g, dims = 2))
    @test genotypic_value(binary_b(4, 2), g) isa Vector{BigFloat}
    @test genotypic_value(binary_b(4, 2), g) ≈ g[2:end, :] * g[1, :]
end

@testset "number of mutations" begin
    Random.seed!(31)
    for (n, p) in ((6, 0.005), (12, 0.3), (200, 0.01), (256, 0.9), (1000, 0.02))
        k = [S.randbinom(n, p) for _ in 1:200_000]
        @test all(0 .<= k .<= n)
        @test mean(k) ≈ n * p rtol = 0.02
        @test var(k) ≈ n * p * (1 - p) rtol = 0.03
        @test mean(k .== 0) ≈ (1 - p)^n atol = 0.004
    end
    @test S.randbinom(10, 0.0) == 0 && S.randbinom(0, 0.5) == 0 && S.randbinom(10, 1.0) == 10
    @test S.randbinom(200, 0.999999) in 199:200          # (1 - p)^n underflows to 0
end

@testset "recombination" begin
    m = evomod_model(additive(6, 1), mutation(0.0, 0.1); recombination = genetic_map(2, 0.5))
    d = 0.5 / 2
    @test m.recombination.rates ≈ [fill((1 - exp(-2d)) / 2, 2); 0.5; fill((1 - exp(-2d)) / 2, 2)]
    coupled(L, n) = (g = zeros(1, 2L, n); g[:, 1:2:(2L), :] .= 1; g)
    rates = [0.05, 0.3, 0.5, 0.0]
    m = evomod_model(additive(5, 1), mutation(0.0, 0.1); recombination = linkage(rates))
    pop = evolve(m, drift(1); n = 20000, initial = coupled(5, 20000), seed = 3)
    g = genomes(pop)
    for l in 1:4
        sw = mean([g[1, 2l - 1, :] .!= g[1, 2l + 1, :]; g[1, 2l, :] .!= g[1, 2l + 2, :]])
        @test abs(sw - rates[l]) < 0.01
    end
    # LD decay: D1 = 0.25 (1 - 2r) from double heterozygotes, then (1 - r) per generation
    r = 0.1; n = 5000
    m = evomod_model(additive(2, 1), mutation(0.0, 0.1); recombination = linkage([r]))
    pop = evolve(m, drift(1); n = n, initial = coupled(2, n), seed = 4)
    D(g) = (a = [g[1, 1, :]; g[1, 2, :]]; b = [g[1, 3, :]; g[1, 4, :]]; mean(a .* b) - mean(a) * mean(b))
    @test D(genomes(pop)) ≈ 0.25 * (1 - 2r) atol = 0.01
    for _ in 2:10
        evolve(pop, drift(1))
    end
    @test D(genomes(pop)) ≈ 0.25 * (1 - 2r) * (1 - r)^9 rtol = 0.1
end

@testset "life cycles" begin
    Random.seed!(5)
    w = [1, 0, 3, 0.5, 2, 0, 1.5]
    f = Fenwick(Float64.(w))
    counts = zeros(7)
    for _ in 1:70000
        counts[draw(f)] += 1
    end
    @test counts ./ 70000 ≈ w ./ sum(w) atol = 0.01
    add!(f, 3, -3.0)
    @test all(draw(f) != 3 for _ in 1:5000)
    # all draws at once, sorted: the same distribution, and exactly n draws
    out = zeros(Int, 70000)
    S.sample_weighted_sorted!(out, cumsum(Float64.(w)))
    @test issorted(out) && all(1 .<= out .<= 7)
    @test [mean(out .== i) for i in 1:7] ≈ w ./ sum(w) atol = 0.01
    pairs = [(S.sample_weighted_sorted!(zeros(Int, 2), cumsum([1.0, 1.0, 2.0])); ) for _ in 1:40000]
    @test mean(p -> p == [3, 3], pairs) ≈ 0.25 atol = 0.01      # draws are independent
    @test mean(p -> p == [1, 3], pairs) ≈ 0.25 atol = 0.01      # (1,3) or (3,1), sorted
    # neutral drift: genic variance decays by (1 - 1/(2 Ne)) per generation
    n, t = 100, 40
    decay(lc) = mean(begin
        m = evomod_model(additive(200, 1), mutation(0.0, 0.1); init_sd = 1, life_cycle = lc)
        pop = evolve(m, drift(t); n = n, record_every = t)
        g = g_matrices(pop; component = :genic)
        g[t][1, 1] / g[0][1, 1]
    end for _ in 1:8)
    Random.seed!(6)
    @test decay(wright_fisher()) ≈ (1 - 1 / (2n))^t rtol = 0.05
    @test decay(viability_selection()) ≈ (1 - 1 / (2n))^t rtol = 0.05
    @test decay(moran()) ≈ (1 - 1 / n)^t rtol = 0.07
    # viability selection: mothers from the first half, fathers from the second
    g = zeros(1, 4, 40); g[1, 1:2, :] .= repeat(collect(1.0:40)', 2)
    m = evomod_model(additive(2, 1), mutation(0.0, 0.1); life_cycle = viability_selection())
    kids = genomes(evolve(m, drift(1); n = 40, initial = g, seed = 7))
    @test all(kids[1, 1, :] .> 20) && all(kids[1, 2, :] .<= 20)
    @test_throws ArgumentError evolve(m, drift(1); n = 41)
    # Moran overlap: about exp(-1) of individuals survive a generation
    m = evomod_model(additive(5, 1), mutation(0.0, 0.1); init_sd = 1, life_cycle = moran())
    pop = evolve(m, drift(1); n = 2000, seed = 8)
    before = Set(eachslice(copy(genomes(pop)), dims = 3))
    evolve(pop, drift(1))
    @test mean(s in before for s in eachslice(genomes(pop), dims = 3)) ≈ exp(-1) atol = 0.03
end

@testset "regimes and records" begin
    m = evomod_model(additive(10, 2), mutation(0.01, 0.1); env_sd = 0.5, init_sd = 0.2)
    pop = evolve(m, [drift(10), directional(10; delta_theta = [0.5, -0.5], omega = 5), stabilizing(10; omega = 5)];
                 n = 40, record_every = 5, seed = 9)
    tm = trait_means(pop)
    @test unique(tm.generation) == 0:5:30
    @test tm.theta[tm.trait .== "trait1"] ≈ [0, 0, 0, 2.5, 5, 5, 5]
    @test pop.theta ≈ [5, -5]
    evolve(pop, stabilizing(5; omega = 5, theta = [1, 1]))
    @test pop.theta == [1.0, 1.0]
    # fluctuating: jumps after every `every` generations, structures, bounds
    m4 = evomod_model(additive(5, 4), mutation(0.01, 0.1); env_sd = 0.5, init_sd = 0.1)
    pop = evolve(m4, fluctuating(200; every = 10, step = 0.2, omega = 1, bounds = nothing); n = 20, seed = 10)
    th = reduce(hcat, pop.records.theta)
    changes = findall(vec(sum(abs.(diff(th, dims = 2)), dims = 1)) .> 0)
    @test all(changes .% 10 .== 1)
    @test all(th[1, :] .≈ th[4, :])
    pop = evolve(m4, fluctuating(3000; every = 10, step = 0.2, omega = 1, bounds = nothing,
                                 structure = [[1, 2], [3, 4]]); n = 20, record_every = 10, seed = 11)
    th = reduce(hcat, pop.records.theta)
    @test th[1, :] ≈ th[2, :] && th[3, :] ≈ th[4, :]
    @test abs(cor(diff(th[1, :]), diff(th[3, :]))) < 0.15
    pop = evolve(m4, fluctuating(20000; every = 10, step = 0.2, omega = 1, structure = :independent);
                 n = 10, record_every = 10, seed = 12)
    th = reduce(hcat, pop.records.theta)
    @test all(-1 - 1e-9 .<= th .<= 1 + 1e-9)
    x = th[1, :]; top = findall(abs.(x[1:(end - 1)] .- 1) .< 1e-9)
    @test mean(abs.(x[top .+ 1] .- 1) .< 1e-9) ≈ 0.5 atol = 0.08
    # reproducibility and continuation
    m = evomod_model(binary_b(10, 3), binary_b_mutation(0.01, 0.2, 0.005); env_sd = 0.5, init_sd = 0.2,
                     life_cycle = moran())
    regs = [stabilizing(10; omega = 5), fluctuating(20; every = 5, step = 0.2, omega = 5)]
    one = evolve(m, regs; n = 60, record_every = 5, seed = 13)
    two = evolve(evolve(m, regs[1:1]; n = 60, record_every = 5, seed = 13), regs[2:2])
    @test one.genomes == two.genomes
    @test one.records.G == two.records.G
    @test mean_fitness(one).mean_fitness[end] > 0
end

@testset "analysis" begin
    m = evomod_model(additive(10, 2), mutation(0.02, 0.3); init_sd = 0.4, recombination = linkage(fill(0.01, 9)))
    pop = evolve(m, stabilizing(200; omega = 2); n = 200, seed = 14)
    exact = g_decomposition(pop)
    @test exact.G ≈ exact.genic + exact.ld
    Random.seed!(15)
    shuf = g_decomposition(pop; method = :shuffle, shuffles = 400)
    @test shuf.genic ≈ exact.genic rtol = 0.05
    @test g_matrices(pop; component = :genic)[200] ≈ exact.genic
    a = additive_covariance(pop)
    @test a.additive ≈ a.G atol = 1e-8
    Random.seed!(16)
    me = evomod_model(multilinear(10, 2, pairwise_epsilon(10, 2; sd = 2)), mutation(0.01, 0.2); env_sd = 1, init_sd = 0.3)
    pe = evolve(me, stabilizing(50; omega = 20); n = 300, seed = 17)
    a = additive_covariance(pe)
    @test all(diag(a.additive) .< diag(a.G))
    @test_throws ArgumentError g_decomposition(pe)
    # multilinear mutation effects scale as (1 + eps (S - Y_l))
    L, v, eps, s = 10, 0.1, 0.3, 0.05
    mm = evomod_model(multilinear(L, 1, fill(eps, 1, 1, 1)), mutation(0.01, s))
    p1 = evolve(mm, drift(1); n = 20, initial = fill(v, 1, 2L, 20), seed = 18)
    p1.genomes .= v
    Random.seed!(19)
    mc = mutational_covariance(p1; n = 40000)
    @test mc.per_mutation[1, 1] ≈ s^2 * (1 + eps * 2v * (L - 1))^2 rtol = 0.03
    # neutral house of cards equilibrium
    n, mu, loci, sd = 200, 0.00125, 100, 0.5
    th = 4 * n * mu
    h = evomod_model(additive(loci, 1), hoc_mutation(mu, sd); init_sd = sd * sqrt(th / (1 + th)))
    ph = evolve(h, drift(3000); n = n, record_every = 100, seed = 20)
    gg = g_matrices(ph; component = :genic)
    @test mean(gg[t][1, 1] for t in 600:100:3000) ≈ 2 * loci * sd^2 * th / (1 + th) rtol = 0.1
    # matrix statistics
    G = [2 0.8 0.3; 0.8 1 0.1; 0.3 0.1 0.5]
    @test autonomy(G, eigvecs(G)) ≈ ones(3)
    @test sum(eigen_variance(G)) ≈ 1
    c = [1 .8 .1 .1; .8 1 .1 .1; .1 .1 1 .6; .1 .1 .6 1]
    ac = avg_corr(c)
    @test ac.within ≈ [0.8, 0.6] && ac.between ≈ 0.1 && ac.avg_ratio ≈ 7
end

@testset "developmental architecture" begin
    # development is any function of the locus values
    f(u) = [u[1] * u[2], u[1] + u[3]^2]
    arch = developmental(f, [0.5, 3.0, 1.0])
    @test (arch.loci, arch.traits) == (3, 2)
    g = [0.2 0.3 1.0 2.0 0.5 0.5]
    @test genotypic_value(arch, g) ≈ [1.5, 1.5]
    @test genotypic_value(developmental((u -> u[1] * u[2], u -> u[1] + u[3]^2), [0.5, 3.0, 1.0]), g) ≈ [1.5, 1.5]
    @test genotypic_value(developmental(u -> u[1] * u[2], [0.5, 3.0]), g[:, 1:4]) ≈ [1.5]
    @test genotypic_value(developmental(f, [0.5, 3.0, 1.0]; memoize = 10), g) ≈ [1.5, 1.5]
    # effect of each locus against its starting value
    @test local_effects(arch, g) ≈ hcat(f([0.5, 3, 1]) - f([0.5, 3, 1]), f([0.5, 3, 1]) - f([0.5, 3, 1]),
                                         zeros(2)) atol = 1e-12
    @test local_effects(arch, [1.0 1.0 1.5 1.5 0.5 0.5])[:, 1] ≈ f([2, 3, 1]) - f([0.5, 3, 1])
    @test_throws ArgumentError developmental(f, [0.5, 3.0, 1.0]; lower = 1)
    @test_throws ArgumentError developmental((u, e) -> u[1] + e, [1.0]; environment = randn)
    @test_throws ArgumentError evomod_model(arch, mutation(0.01, [1.0 0; 0 1]))
    @test_throws ArgumentError evomod_model(arch, binary_b_mutation(0.01, 0.1, 0.01))

    # dominance at the level of the locus value: the larger allele has weight h
    g2 = [0.1 0.5 0.3 0.3]       # locus 1 heterozygous, locus 2 homozygous
    @test S.locus_values(developmental(sum, [0.0, 0.0]), g2) ≈ [0.6, 0.6]
    dom = developmental(sum, [0.0, 0.0]; dominance = 0.1)
    @test S.locus_values(dom, g2) ≈ [2 * (0.9 * 0.1 + 0.1 * 0.5), 0.6]
    @test genotypic_value(dom, g2) ≈ [2 * (0.9 * 0.1 + 0.1 * 0.5) + 0.6]
    @test S.locus_values(developmental(sum, [0.0, 0.0]; dominance = [1, 0]), g2) ≈ [1.0, 0.6]
    @test S.locus_values(developmental(sum, [0.0, 0.0]; dominance = [0, 1]), g2) ≈ [0.2, 0.6]
    @test_throws ArgumentError developmental(sum, [0.0, 0.0]; dominance = 1.5)
    @test_throws ArgumentError developmental(sum, [0.0, 0.0]; dominance = [0.5])
    @test occursin("locus-value dominance 0.1", sprint(show, evomod_model(dom, mutation(0.01, 0.1))))
    @test !occursin("locus-value dominance", sprint(show, evomod_model(arch, mutation(0.01, 0.1))))
    # the records and locus_values() follow the same rule
    m = evomod_model(developmental(u -> u[1], [0.0]; dominance = 0.2), mutation(0.0, 0.1); init_sd = 0.3)
    pop = evolve(m, drift(2); n = 200, record_every = 2, seed = 40)
    @test pop.x[1, :] ≈ locus_values(pop)[1, :]
    @test locus_means(pop)[:, end] ≈ vec(mean(locus_values(pop), dims = 2))
    @test locus_covariances(pop)[pop.generation] ≈ cov(locus_values(pop)')
    # with h < 0.5 the larger allele is partially recessive, so heterozygotes
    # sit below the midpoint of the two alleles
    @test mean(locus_values(pop)) < mean(sum(genomes(pop), dims = 2)) - 0.05

    # a monomorphic start, then mutation with one sd per locus and bounds
    m = evomod_model(developmental(f, [0.5, 3.0, 1.0]; lower = [0, 0, 0.99], upper = [Inf, Inf, 1.01]),
                     mutation(0.5, [0.1, 0.0, 5.0]))
    pop = evolve(m, drift(0); n = 30, seed = 21)
    @test all(locus_values(pop) .== [0.5, 3.0, 1.0])
    @test pop.x ≈ repeat(f([0.5, 3.0, 1.0]), 1, 30)
    evolve(pop, drift(20))
    u = locus_values(pop)
    @test var(u[1, :]) > 0 && all(u[1, :] .>= 0)
    @test all(u[2, :] .== 3.0)
    @test all(0.99 - 1e-12 .<= u[3, :] .<= 1.01 + 1e-12) && var(u[3, :]) > 0
    @test locus_means(pop)[:, end] ≈ vec(mean(u, dims = 2))
    @test locus_covariances(pop)[20] ≈ cov(u')
    @test mutational_covariance(pop; n = 100).expected_mutations == 0.5 * 6

    # one generation of selection without mutation moves the mean locus values
    # by the selection differential, Cov(w, u) / mean(w)
    w(z) = exp(-(z[1] - 4)^2 / 8)
    m = evomod_model(developmental(u -> u[1] * u[2], [1.0, 3.0]), mutation(0.0, 0.1); init_sd = 0.3)
    pop = evolve(m, landscape(0, w); n = 100_000, seed = 22)
    u0 = locus_values(pop)
    w0 = [w(pop.z[:, i]) for i in 1:pop.n]
    expected = u0 * w0 ./ sum(w0)
    @test norm(expected - vec(mean(u0, dims = 2))) > 0.03
    evolve(pop, landscape(1, w))
    @test vec(mean(locus_values(pop), dims = 2)) ≈ expected atol = 5 * 0.45 / sqrt(100_000)
    @test mean_fitness(pop).mean_fitness[1] ≈ mean(w0)
    # log fitness gives the same run
    a = evolve(m, landscape(5, w); n = 50, seed = 23)
    b = evolve(m, landscape(5, z -> -(z[1] - 4)^2 / 8; log = true); n = 50, seed = 23)
    @test a.genomes ≈ b.genomes
    @test_throws ArgumentError evolve(m, landscape(2, z -> -1.0); n = 10, seed = 23)

    # neutral equilibrium: locus values have variance 4 n mu sd^2
    n, mu, sd, loci = 100, 0.05, 0.1, 20
    m = evomod_model(developmental(u -> sum(u), zeros(loci)), mutation(mu, sd))
    pop = evolve(m, drift(4000); n = n, record_every = 10, seed = 24)
    cu = locus_covariances(pop)
    @test mean(mean(diag(cu[t])) for t in 1000:10:4000) ≈ 4 * n * mu * sd^2 rtol = 0.15

    # adaptation on a curved landscape, with every life cycle
    for lc in (wright_fisher(), moran(), viability_selection())
        m = evomod_model(developmental(u -> u[1] * u[2], [0.5, 3.0]), mutation(0.02, 0.05); life_cycle = lc)
        pop = evolve(m, landscape(600, w); n = 200, record_every = 100, seed = 25)
        mf = mean_fitness(pop).mean_fitness
        @test mf[end] > 0.9 > mf[1]
        @test trait_means(pop).mean_z[end] ≈ 4 atol = 0.5
    end

    # joint mutation: one event changes the same copy of every locus of a group
    arch4 = developmental(u -> sum(u), zeros(4))
    mj = evomod_model(arch4, mutation(0.02, [1.0, 0.5, 2.0, 1.0]; joint = [[1, 2]]))
    @test mj.mutation.units == [[1, 2], [3], [4]]
    @test evomod_model(arch4, mutation(0.3, 1.0; joint = [[3, 4]])).mutation.units == [[1], [2], [3, 4]]
    @test evomod_model(arch4, mutation(0.3, 1.0)).mutation.units == [[1], [2], [3], [4]]
    Random.seed!(27)
    both, alone, paired, sq, R = 0, 0, true, zeros(4), 200_000
    for _ in 1:R
        g = zeros(1, 8)
        EvoMod.Sim.mutate!(mj.mutation, g)
        hit = g[1, :] .!= 0
        paired &= hit[1] == hit[3] && hit[2] == hit[4]
        both += hit[1] + hit[2]
        alone += count(hit[5:8])
        sq .+= [g[1, 1]^2 + g[1, 2]^2, g[1, 3]^2 + g[1, 4]^2, g[1, 5]^2 + g[1, 6]^2, g[1, 7]^2 + g[1, 8]^2]
    end
    @test paired                                          # both loci of a copy mutate together
    @test both / R ≈ 2 * 0.02 rtol = 0.05                  # rate per copy of the group
    @test alone / R ≈ 4 * 0.02 rtol = 0.05                 # rate per allele elsewhere
    @test sq ./ R ≈ 2 * 0.02 .* [1.0, 0.25, 4.0, 1.0] rtol = 0.1
    @test EvoMod.Sim.expected_mutations(mj.mutation, zeros(1, 8)) ≈ 0.02 * 6
    @test_throws ArgumentError evomod_model(arch4, mutation(0.3, 1.0; joint = [[1, 2], [2, 3]]))
    @test_throws ArgumentError evomod_model(arch4, mutation(0.3, 1.0; joint = [[1, 5]]))
    @test_throws ArgumentError evomod_model(additive(4, 1), mutation(0.3, 1.0; joint = [[1, 2]]))
    # without joint the random stream is unchanged
    pj = evolve(evomod_model(arch4, mutation(0.05, 0.1; joint = [[1], [2]])), drift(20); n = 20, seed = 28)
    pn = evolve(evomod_model(arch4, mutation(0.05, 0.1)), drift(20); n = 20, seed = 28)
    @test pj.genomes == pn.genomes

    # per-locus and per-unit mutation rates on developmental architectures
    pu = evolve(evomod_model(arch4, mutation(fill(0.05, 4), 0.1)), drift(20); n = 20, seed = 28)
    @test pu.genomes == pn.genomes

    rates4 = [0.05, 0.0, 0.01, 0.02]
    sds4 = [1.0, 1.0, 0.5, 2.0]
    mr = evomod_model(arch4, mutation(rates4, sds4))
    @test EvoMod.Sim.expected_mutations(mr.mutation, zeros(1, 8)) ≈ 2 * sum(rates4)
    Random.seed!(29)
    hits = zeros(Int, 4)
    for _ in 1:100_000
        g = zeros(1, 8)
        EvoMod.Sim.mutate!(mr.mutation, g)
        for l in 1:4
            hits[l] += (g[1, 2l - 1] != 0) + (g[1, 2l] != 0)
        end
    end
    @test hits[2] == 0
    @test hits[[1, 3, 4]] ./ 100_000 ≈ 2 .* rates4[[1, 3, 4]] rtol = 0.05

    arch_lin2 = developmental(u -> [u[1] + 2u[3], u[2] - u[4]], zeros(4))
    pop_lin2 = evolve(evomod_model(arch_lin2, mutation(rates4, sds4)), drift(0); n = 50, seed = 30)
    mc_rates = mutational_covariance(pop_lin2; n = 40_000)
    S_lin2 = [1.0 0.0 2.0 0.0; 0.0 1.0 0.0 -1.0]
    M_theo = S_lin2 * diagm(2 .* rates4 .* sds4 .^ 2) * S_lin2'
    @test mc_rates.expected_mutations ≈ 2 * sum(rates4)
    @test mc_rates.M ≈ M_theo rtol = 0.08

    # per-unit vs matching per-locus rates with joint groups
    m_unit = evomod_model(arch4, mutation([0.04, 0.01, 0.0], 0.1; joint = [[1, 2]]))
    m_loci = evomod_model(arch4, mutation([0.04, 0.04, 0.01, 0.0], 0.1; joint = [[1, 2]]))
    @test m_unit.mutation.rate == [0.04, 0.01, 0.0]
    @test m_loci.mutation.rate == [0.04, 0.01, 0.0]
    @test EvoMod.Sim.expected_mutations(m_unit.mutation, zeros(1, 8)) ≈ 2 * 0.05
    Random.seed!(31)
    hits_u = zeros(Int, 4)
    paired_u = true
    for _ in 1:100_000
        g = zeros(1, 8)
        EvoMod.Sim.mutate!(m_unit.mutation, g)
        h = g[1, :] .!= 0
        paired_u &= h[1] == h[3] && h[2] == h[4]
        for l in 1:4
            hits_u[l] += h[2l - 1] + h[2l]
        end
    end
    @test paired_u && hits_u[4] == 0
    @test hits_u[1:3] ./ 100_000 ≈ 2 .* [0.04, 0.04, 0.01] rtol = 0.05

    @test evomod_model(arch4, hoc_mutation(rates4, 0.1)).mutation.persistence == 0.0
    @test_throws ArgumentError evomod_model(arch4, mutation([0.04, 0.02, 0.01, 0.0], 0.1; joint = [[1, 2]]))
    @test_throws ArgumentError evomod_model(arch4, mutation([0.04, 0.01], 0.1))
    @test_throws ArgumentError mutation([-0.1, 0.1], 0.1)
    @test_throws ArgumentError mutation([0.1, 1.2], 0.1)
    @test_throws ArgumentError evomod_model(additive(4, 1), mutation([0.01, 0.02, 0.01, 0.02], 0.1))

    # a landscape that changes in time: fitness(z, t)
    moving(z, t) = exp(-(z[1] - 0.01t)^2 / 2)
    m = evomod_model(developmental(u -> u[1], [0.0]), mutation(0.05, 0.1))
    pop = evolve(m, landscape(500, moving); n = 200, record_every = 100, seed = 26)
    @test trait_means(pop).mean_z[end] ≈ 5 atol = 1

    # environment inside development: genotypic value in the reference environment
    arch = developmental((u, e) -> u[1] * (1 + e), [2.0]; environment = () -> 0.25 * randn(), reference = 0.0)
    m = evomod_model(arch, mutation(0.0, 0.1); init_sd = 0.2)
    pop = evolve(m, drift(1); n = 20_000, seed = 27)
    @test pop.x[1, :] ≈ locus_values(pop)[1, :]
    @test var(pop.z[1, :]) ≈ var(pop.x[1, :]) + 0.25^2 * mean(abs2, pop.x[1, :]) rtol = 0.05
    @test variances(pop).h2[end] < 0.4

    # failed development: no offspring, and left out of the records
    arch = developmental(u -> sqrt(u[1]), [0.05]; lethal = DomainError)
    m = evomod_model(arch, mutation(0.0, 0.1); init_sd = 0.1)
    pop = evolve(m, drift(0); n = 2000, seed = 28)
    failed = development_failures(pop).failed
    @test 200 < failed[1] < 1200
    @test failed[1] == count(isnan, pop.x[1, :]) == count(<(0), locus_values(pop)[1, :])
    @test isfinite(trait_means(pop).mean_x[1]) && isfinite(locus_means(pop)[1, 1])
    # alleles come from viable parents only, so fewer offspring fail (no mutation)
    evolve(pop, drift(1))
    @test development_failures(pop).failed[end] < 0.8 * failed[1]
    pop = evolve(m, landscape(1, z -> 1.0); n = 2000, seed = 28)
    @test development_failures(pop).failed[end] < 0.8 * failed[1]
    @test_throws DomainError evolve(evomod_model(developmental(u -> sqrt(u[1]), [0.05]), mutation(0.0, 0.1);
                                                 init_sd = 0.1), drift(0); n = 2000, seed = 28)
    # non-finite values are failures too
    m = evomod_model(developmental(u -> log(max(u[1], 0)), [0.05]), mutation(0.0, 0.1); init_sd = 0.1)
    @test development_failures(evolve(m, drift(0); n = 500, seed = 29)).failed[1] > 0
    @test_throws ErrorException evolve(evomod_model(developmental(u -> NaN, [1.0]; traits = 1), mutation(0.0, 0.1)),
                                       landscape(1, z -> 1.0); n = 10, seed = 30)

    # the analysis tools work on developmental populations
    m = evomod_model(developmental(f, [0.5, 3.0, 1.0]), mutation(0.02, 0.1); init_sd = 0.1)
    pop = evolve(m, landscape(50, z -> exp(-sum(abs2, z .- [2, 2]) / 8)); n = 300, seed = 31)
    a = additive_covariance(pop)
    @test all(diag(a.additive) .<= diag(a.G) .+ 1e-10)
    Random.seed!(32)
    d = g_decomposition(pop; method = :shuffle)
    @test d.G ≈ d.genic + d.ld
    @test size(mutational_covariance(pop; n = 200).M) == (2, 2)
end

# ported from evomod2's test-variance-control.R
@testset "variance control" begin
    # value of the variance-control loci, computed directly from the genomes
    naive_m(g, loci, k, h) = reduce(hcat, [begin
        e = g[1:k, (size(g, 2) - 2 * loci + 1):end, i]
        m = zeros(k)
        for l in 1:loci
            a1, a2 = e[:, 2l - 1], e[:, 2l]
            m .+= 2 .* ((1 - h) .* min.(a1, a2) .+ h .* max.(a1, a2))
        end
        m
    end for i in 1:size(g, 3)])

    # arguments
    @test_throws ArgumentError variance_control(0; rate = 0.1, sd = 0.1)
    @test_throws ArgumentError variance_control(3; rate = 2, sd = 0.1)
    @test_throws ArgumentError variance_control(3; rate = 0.1, sd = -1)
    @test_throws ArgumentError variance_control(3; rate = 0.1, sd = 0.1, dominance = 1.5)
    @test_throws ArgumentError variance_control(3; scale = :log, rate = 0.1, sd = 0.1)
    @test_throws ArgumentError evomod_model(additive(5, 2), mutation(0.01, 0.1); environment = (a = 1,))
    # per_trait needs one genome row per trait; contribution_matrix() has one
    @test_throws ArgumentError evomod_model(contribution_matrix(2), contribution_mutation(0.01, 0.01, 0.1);
                                            environment = variance_control(2; rate = 0.1, sd = 0.1, per_trait = true))
    @test occursin("variance control: 3 loci",
                   sprint(show, evomod_model(additive(5, 2), mutation(0.01, 0.1);
                                             environment = variance_control(3; rate = 0.1, sd = 0.1))))

    # the scale of the environmental effect
    for scale in (:exponential, :linear, :quadratic), per_trait in (false, true), h in (0, 0.25, 0.5, 1)
        vc = variance_control(3; scale, per_trait, dominance = h, rate = 0.2, sd = 0.3, init_sd = 0.4)
        model = evomod_model(additive(4, 2), mutation(0.05, 0.1); env_sd = 1, init_sd = 0.1, environment = vc)
        pop = evolve(model, drift(3); n = 25, seed = 7)
        k = per_trait ? 2 : 1
        g = genomes(pop)
        m = naive_m(g, 3, k, h)
        cv = canalizer_values(pop)
        @test cv.m ≈ m
        sc = scale == :exponential ? exp.(m ./ 2) : scale == :linear ? sqrt.(max.(1 .+ m, 0)) : max.(1 .+ m, 0)
        per_trait || (sc = vcat(sc, sc))
        @test cv.scale ≈ sc
        # rows of the variance-control alleles past k stay zero
        k < size(g, 1) && @test all(g[(k + 1):end, 9:14, :] .== 0)
    end

    # recorded Ve is the population mean of env_sd^2 s^2
    vc = variance_control(4; per_trait = true, rate = 0.1, sd = 0.2, init_sd = 0.3, dominance = 0.3)
    model = evomod_model(additive(5, 2), mutation(0.01, 0.1); env_sd = 1.5, init_sd = 0.1, environment = vc)
    pop = evolve(model, stabilizing(6; omega = 5); n = 50, record_every = 3, seed = 2)
    r = pop.records
    cv = canalizer_values(pop)
    @test r.mean_ve[end] ≈ 1.5^2 .* vec(mean(cv.scale .^ 2, dims = 2))
    @test r.mean_m[end] ≈ vec(mean(cv.m, dims = 2))
    @test r.var_m[end] ≈ vec(var(cv.m, dims = 2))
    ve = environmental_variances(pop)
    @test names(ve) == ["generation", "trait", "Ve", "P", "m_mean", "m_var"]
    @test size(ve, 1) == 2 * length(r.generation)
    @test ve.m_mean[(end - 1):end] ≈ r.mean_m[end]
    # without variance control: Ve = env_sd^2, and no m columns
    plain = evolve(evomod_model(additive(5, 2), mutation(0.01, 0.1); env_sd = 1.5), drift(2); n = 20, seed = 2)
    pv = environmental_variances(plain)
    @test names(pv) == ["generation", "trait", "Ve", "P"] && all(pv.Ve .≈ 2.25)
    @test_throws ArgumentError canalizer_values(plain)
    @test all(isnan, homozygosity(plain).variance_loci)

    # a population of one genotype has phenotypic variance env_sd^2 s^2
    loci = 2
    model = evomod_model(additive(3, 1), mutation(0.0, 0.1); env_sd = 0.8,
                         environment = variance_control(loci; rate = 0, sd = 0.1))
    n = 20000
    initial = zeros(1, 2 * (3 + loci), n)
    initial[1, 7:10, :] .= 0.3                     # m = 2 * loci * 0.3 = 1.2
    pop = evolve(model, drift(1); n = n, seed = 3, initial = initial)
    expected = 0.8^2 * exp(1.2)
    @test all(v -> v ≈ [expected], pop.records.mean_ve)
    @test all(P -> isapprox(P[1, 1], expected; rtol = 0.05), pop.records.P)
    @test all(G -> G[1, 1] == 0, pop.records.G)
    @test homozygosity(pop).trait_loci == [1.0, 1.0] && homozygosity(pop).variance_loci == [1.0, 1.0]
    @test_throws ArgumentError evolve(model, drift(1); n = n, initial = zeros(1, 6, n))

    # trait statistics use only the architecture's loci
    vc = variance_control(3; rate = 0.1, sd = 0.2, init_sd = 0.5)
    arch = additive(6, 2)
    model = evomod_model(arch, mutation(0.02, 0.1); env_sd = 1, init_sd = 0.2, environment = vc)
    pop = evolve(model, stabilizing(5; omega = 5); n = 40, seed = 4)
    g = genomes(pop)
    @test size(g) == (2, 2 * 9, 40)
    @test genotypic_values(pop) ≈ pop.x
    @test genotypic_values(arch, g[:, 1:12, :]) ≈ pop.x
    @test local_effects(pop) ≈ local_effects(arch, g[:, 1:12, 1])
    @test mutational_covariance(pop; n = 100).expected_mutations ≈ 0.02 * 12
    @test size(additive_covariance(pop).additive) == (2, 2)
    @test size(g_decomposition(pop).genic) == (2, 2)
    @test g_matrices(pop; component = :genic)[5] ≈ g_decomposition(pop).genic
    Random.seed!(40)
    @test size(g_decomposition(pop; method = :shuffle).genic) == (2, 2)
    # alleles with distinct values: no homozygotes at the start
    @test homozygosity(pop).trait_loci[1] == 0 && homozygosity(pop).variance_loci[1] == 0

    # variance-control loci recombine and can be placed on a map
    vc = variance_control(2; rate = 0.1, sd = 0.2, init_sd = 0.5)
    model = evomod_model(additive(4, 1), mutation(0.02, 0.1); env_sd = 1, init_sd = 0.2,
                         environment = vc, recombination = genetic_map(2, 0.5))
    @test length(model.recombination.rates) == 4 + 2 - 1
    @test_throws ArgumentError evomod_model(additive(4, 1), mutation(0.02, 0.1); environment = vc,
                                            recombination = linkage(fill(0.5, 3)))
    pop = evolve(model, drift(3); n = 20, seed = 5)
    @test size(genomes(pop)) == (1, 12, 20)
    # with complete linkage the trait and variance-control alleles travel together
    tight = evomod_model(additive(1, 1), mutation(0.0, 0.1); init_sd = 1, recombination = linkage([0.0]),
                         environment = variance_control(1; rate = 0, sd = 0.1, init_sd = 1))
    start = evolve(tight, drift(0); n = 30, seed = 50)
    pairs0 = Set((start.genomes[1, a, i], start.genomes[1, a + 2, i]) for a in 1:2, i in 1:30)
    after = evolve(tight, drift(5); n = 30, seed = 50)
    @test all(in(pairs0), ((after.genomes[1, a, i], after.genomes[1, a + 2, i]) for a in 1:2, i in 1:30))

    # selection on the phenotype lowers the environmental variance
    vc = variance_control(10; rate = 0.01, sd = 0.1, init_sd = 0.3)
    model = evomod_model(additive(10, 1), mutation(0.01, 0.05); env_sd = 1, environment = vc)
    for lc in (wright_fisher(), moran(), viability_selection())
        ml = evomod_model(additive(10, 1), mutation(0.01, 0.05); env_sd = 1, environment = vc, life_cycle = lc)
        sel = evolve(ml, stabilizing(40; omega = 1); n = 500, seed = 6)
        neutral = evolve(ml, drift(40); n = 500, seed = 6)
        m_sel = environmental_variances(sel).m_mean
        m_neu = environmental_variances(neutral).m_mean
        @test m_sel[1] ≈ m_neu[1]
        # neutral drift of the mean of m has sd of about 0.3 (0.6 for Moran) here
        @test m_sel[end] < m_sel[1] - 2.5
        @test abs(m_neu[end] - m_neu[1]) < 2
    end

    # environmental variance mutates as specified: with persistence 0 a mutated
    # allele is redrawn from Normal(0, sd^2); with rate 1 about 1 - 1/e of the
    # alleles mutate every generation, so after 10 generations nearly all are redrawn
    vc = variance_control(50; rate = 1, sd = 0.2, persistence = 0)
    model = evomod_model(additive(2, 1), mutation(0.0, 0.1); env_sd = 1, environment = vc)
    pop = evolve(model, drift(10); n = 200, seed = 8)
    @test std(genomes(pop)[1, 5:104, :]) ≈ 0.2 rtol = 0.05

    # with a developmental architecture
    model = evomod_model(developmental(u -> u[1] * u[2], [1.0, 2.0]), mutation(0.01, 0.05); env_sd = 0.5,
                         environment = variance_control(3; rate = 0.05, sd = 0.2, init_sd = 0.2))
    pop = evolve(model, landscape(20, z -> exp(-(z[1] - 2)^2 / 2)); n = 100, seed = 9)
    @test size(genomes(pop)) == (1, 2 * 5, 100)
    @test size(locus_values(pop)) == (2, 100)
    @test pop.x[1, :] ≈ locus_values(pop)[1, :] .* locus_values(pop)[2, :]
    @test size(canalizer_values(pop).m) == (1, 100)
end

# ported from evomod2's test-inbreeding.R
@testset "inbreeding" begin
    # Inbreeding coefficients for lines founded from unrelated individuals:
    # generation 0 is the founders.
    function F_sibs(t)
        f = [0.0, 0.0]
        for i in 2:t
            push!(f, (1 + 2 * f[i] + f[i - 1]) / 4)
        end
        f[1:(t + 1)]
    end
    F_selfing(t) = 1 .- 0.5 .^ (0:t)
    # A large base population whose alleles are all distinct (continuous
    # effects, no mutation), so homozygosity measures identity by descent.
    base_population(seed, env = nothing) =
        evolve(evomod_model(additive(20, 1), mutation(0.0, 0.1); env_sd = 1, init_sd = 1, environment = env),
               drift(1); n = 2000, seed = seed)
    first_trait(d) = d[d.trait .== "trait1", :]

    # arguments
    @test_throws ArgumentError sib_mating(0)
    @test_throws ArgumentError selfing(0)
    model = evomod_model(additive(2, 1), mutation(0.01, 0.1); life_cycle = sib_mating())
    @test_throws ArgumentError evolve(model, drift(2); n = 1)
    @test evolve(model, drift(2); n = 2) isa Sim.Population
    @test_throws ArgumentError evolve(evomod_model(additive(2, 1), mutation(0.01, 0.1);
                                                   life_cycle = wright_fisher(selfing = false)), drift(2); n = 1)

    # full-sib lines follow the full-sib inbreeding recursion
    base = base_population(1)
    lines = found_lines(base, 300, 2, drift(6); seed = 2)
    s = line_summary(lines)
    @test s.generation == base.generation .+ (0:6)
    @test s.homozygosity_trait ≈ F_sibs(6) atol = 0.03
    @test all(s.lines .== 300)

    # bigger full-sib families inbreed in the same way
    lines = found_lines(base_population(3), 100, 10, drift(5); seed = 4)
    @test line_summary(lines).homozygosity_trait ≈ F_sibs(5) atol = 0.03

    # selfed lines follow F_t = 1 - 2^-t
    lines = found_lines(base_population(5), 300, 3, drift(5); life_cycle = selfing(), seed = 6)
    @test line_summary(lines).homozygosity_trait ≈ F_selfing(5) atol = 0.03

    # wright_fisher(selfing = false) never selfs: with two individuals and no
    # selfing, every offspring is a full sib
    base = base_population(7)
    no_self = found_lines(base, 300, 2, drift(5); life_cycle = wright_fisher(selfing = false), seed = 8)
    @test line_summary(no_self).homozygosity_trait ≈ F_sibs(5) atol = 0.03
    with_self = found_lines(base, 300, 2, drift(5); life_cycle = wright_fisher(), seed = 8)
    @test line_summary(with_self).homozygosity_trait[end] > F_sibs(5)[6] + 0.05

    # several pairs or several selfing parents inbreed more slowly
    base = base_population(13)
    h(lc) = line_summary(found_lines(base, 100, 12, drift(5); life_cycle = lc, seed = 14)).homozygosity_trait[end]
    @test h(sib_mating(3)) < h(sib_mating()) - 0.1
    # with several selfing parents every individual is still selfed
    @test h(selfing(4)) ≈ F_selfing(5)[end] atol = 0.03

    # Inbreeding raises the mean environmental variance (convex scale): one
    # additive locus, alleles iid N(0, v), exponential scale. An outbred
    # individual has E[exp(a1 + a2)] = exp(v), an inbred one E[exp(2 a)] = exp(2 v),
    # so with inbreeding coefficient F the mean Ve is (1 - F) e^v + F e^(2 v).
    v = 0.25
    env = variance_control(1; rate = 0, sd = 0, init_sd = sqrt(v))
    lines = found_lines(base_population(9, env), 2000, 2, drift(4); life_cycle = selfing(), seed = 10)
    s = line_summary(lines)
    f = F_selfing(4)
    @test s.Ve_within ≈ (1 .- f) .* exp(v) .+ f .* exp(2v) rtol = 0.03
    @test s.homozygosity_variance ≈ f atol = 0.03

    # On the linear scale only dominance makes inbreeding change the mean Ve.
    # One locus, alleles iid N(0, v): m = (a1 + a2) + (2 h - 1) |a1 - a2|, and
    # E|a1 - a2| = 2 sqrt(v / pi) for two different alleles, 0 for two copies of one.
    v = 0.02
    function mean_ve(scale, hd, seed)
        env = variance_control(1; scale, dominance = hd, rate = 0, sd = 0, init_sd = sqrt(v))
        line_summary(found_lines(base_population(seed, env), 2000, 2, drift(4);
                                 life_cycle = selfing(), seed = seed + 1)).Ve_within
    end
    @test mean_ve(:linear, 0.5, 12) ≈ ones(5) rtol = 0.02
    @test mean_ve(:linear, 0.2, 14) ≈ 1 .+ (2 * 0.2 - 1) * 2 * sqrt(v / pi) .* (1 .- f) rtol = 0.02
    @test mean_ve(:quadratic, 0.5, 16) ≈ 1 .+ 2 * v .* (1 .+ f) rtol = 0.03

    # The same model through a developmental architecture with dominance:
    # development z = exp(u / 2) * e makes the environmental variance exp(u),
    # a convex map, and dominance acts on u. One locus, alleles iid N(0, sqrt(v)),
    # c = 2h - 1. Two different alleles give u = (a1 + a2) + c |a1 - a2|, a sum
    # and a difference that are independent N(0, sqrt(2v)), so the mean Ve is
    # e^v * 2 e^(c^2 v) Phi(c sqrt(2v)); two copies of one allele give e^(2v).
    v = 0.1
    for hd in (0.2, 0.5)
        c = 2hd - 1
        outbred = exp(v) * 2 * exp(c^2 * v) * cdf(Normal(), c * sqrt(2v))
        arch = developmental((u, e) -> exp(u[1] / 2) * e, [0.0]; dominance = hd,
                             environment = randn, reference = 0.0)
        base = evolve(evomod_model(arch, mutation(0.0, 0.1); env_sd = 0, init_sd = sqrt(v)),
                      drift(1); n = 4000, seed = 18)
        s = line_summary(found_lines(base, 1000, 10, drift(4); life_cycle = selfing(), seed = 19))
        @test s.G_within ≈ zeros(5) atol = 1e-12      # genotypic value develop(u, 0) = 0
        @test s.P_within ≈ (1 .- f) .* outbred .+ f .* exp(2v) rtol = 0.03
    end

    # Dominance changes only heterozygotes: once the lines are fully inbred,
    # their genotypic values do not depend on h
    dev(hd) = evomod_model(developmental(u -> [u[1] * u[2], u[1]^2], [1.0, 1.0]; dominance = hd),
                           mutation(0.0, 0.1); init_sd = 0.3)
    selfed(hd) = found_lines(evolve(dev(hd), drift(1); n = 200, seed = 20), 20, 2, drift(40);
                             life_cycle = selfing(), seed = 21)
    l5, l2 = selfed(0.5), selfed(0.2)
    @test all(line_summary(l5).homozygosity_trait[end] .== 1)
    @test all(genomes(a) == genomes(b) for (a, b) in zip(l5.lines, l2.lines))
    @test all(a.x ≈ b.x for (a, b) in zip(l5.lines, l2.lines))
    @test line_summary(l5).P_within[1] != line_summary(l2).P_within[1]

    # found_lines() keeps founders, generations and reproducibility
    base = base_population(11, variance_control(2; rate = 0.01, sd = 0.1, init_sd = 0.3))
    @test_throws ArgumentError found_lines(base, 2, 5000, drift(2))
    @test_throws ArgumentError found_lines(base, 2, 3, drift(2); life_cycle = viability_selection())
    lines = found_lines(base, 4, 6, drift(3); seed = 12)
    @test occursin("4 lines of 6 individuals", sprint(show, lines))
    first = lines.lines[1]
    @test first.n == 6
    @test first.generation == base.generation + 3
    @test first.records.generation == base.generation .+ (0:3)
    @test first.model.life_cycle == sib_mating()
    @test base.model.life_cycle == wright_fisher() && base.n == 2000     # the base is untouched
    # founders keep the genomes and phenotypes they had in the base
    f0 = found_lines(base, 2, 5, drift(0); seed = 17).lines[1]
    idx = [findfirst(j -> base.genomes[:, :, j] == f0.genomes[:, :, i], 1:base.n) for i in 1:5]
    @test all(!isnothing, idx) && allunique(idx)
    @test f0.z == base.z[:, idx] && f0.x == base.x[:, idx]
    @test f0.records.mean_z[1] ≈ vec(mean(base.z[:, idx], dims = 2))
    again = found_lines(base, 4, 6, drift(3); seed = 12)
    @test all(a.genomes == b.genomes for (a, b) in zip(lines.lines, again.lines))
    threaded = found_lines(base, 4, 6, drift(3); seed = 12, threads = true)
    @test all(a.genomes == b.genomes for (a, b) in zip(lines.lines, threaded.lines))
    lv = line_variances(lines)
    @test size(lv, 1) == 4 * 4
    @test all(in(names(lv)), ["line", "Ve", "m_mean", "homozygosity_variance"])
    # lines continue with selection too, and with two traits
    m2 = evomod_model(additive(10, 2), mutation(0.01, 0.1); env_sd = 0.5, init_sd = 0.3)
    b2 = evolve(m2, stabilizing(10; omega = 5); n = 100, seed = 15)
    l2 = found_lines(b2, 5, 8, [stabilizing(3; omega = 5), drift(2)]; life_cycle = sib_mating(2), record_every = 5, seed = 16)
    s2 = line_summary(l2)
    @test s2.generation == [10, 10, 15, 15] && s2.trait == ["trait1", "trait2", "trait1", "trait2"]
    @test all(isfinite, s2.among)
end

# ported from evomod2's test-pleiotropic-mutation.R
@testset "pleiotropic vector mutation" begin
    pv(; rs = 0.0, ss = 0.3, rd = 0.0, sd = 0.2) = pleiotropic_mutation(rs, ss, rd, sd)
    unit(m) = m ./ sqrt.(sum(abs2, m, dims = 1))
    mutated(a, spec) = (b = copy(a); mutate!(spec, b); b)
    hits(a, b) = vec(sum(abs, b .- a, dims = 1)) .> 0

    # size mutations keep the direction and direction mutations keep the size
    Random.seed!(1)
    a = randn(4, 200)
    s = mutated(a, pv(rs = 1))
    @test mean(hits(a, s)) > 0.5
    @test abs.(vec(sum(unit(s) .* unit(a), dims = 1))) ≈ ones(200)
    d = mutated(a, pv(rd = 1))
    @test mean(hits(a, d)) > 0.5
    @test sqrt.(sum(abs2, d, dims = 1)) ≈ sqrt.(sum(abs2, a, dims = 1))

    # small direction mutations turn the vector by a small angle (a low rate,
    # so almost no allele is hit twice): the angle is about sd * chi(traits - 1)
    Random.seed!(2)
    a = randn(4, 50000)
    d = mutated(a, pv(rd = 0.02, sd = 0.05))
    hit = hits(a, d)
    angle = acos.(min.(1, vec(sum(unit(d[:, hit]) .* unit(a[:, hit]), dims = 1))))
    @test mean(angle) ≈ 0.05 * sqrt(2) * 1 / (sqrt(pi) / 2) rtol = 0.03     # mean of chi(3)
    @test sqrt(mean(abs2, angle)) ≈ 0.05 * sqrt(3) rtol = 0.03

    # an allele with no effect gets a uniform direction from a size mutation
    Random.seed!(3)
    a = zeros(3, 100000)
    s = mutated(a, pv(rs = 0.02, ss = 0.5))
    hit = hits(a, s)
    @test sum(hit) > 1000
    @test mean(sum(abs2, s[:, hit], dims = 1)) ≈ 0.25 rtol = 0.05
    u = unit(s[:, hit])
    @test vec(mean(u, dims = 2)) ≈ zeros(3) atol = 0.05
    @test u * u' ./ size(u, 2) ≈ Matrix(I, 3, 3) ./ 3 atol = 0.05
    @test mutated(a, pv(rd = 1)) == a            # direction mutations leave it at zero

    # mutation counts follow the two rates: Binomial(alleles, rate) events at
    # alleles drawn with replacement, so P(an allele is hit) is about 1 - exp(-rate)
    Random.seed!(4)
    a = randn(2, 20000)
    @test mean(hits(a, mutated(a, pv(rs = 0.1)))) ≈ 1 - exp(-0.1) rtol = 0.05
    @test mean(hits(a, mutated(a, pv(rd = 0.05)))) ≈ 1 - exp(-0.05) rtol = 0.05
    @test S.expected_mutations(pv(rs = 0.1, rd = 0.05), a[:, 1:10]) ≈ 1.5

    # single mutations have the expected covariance: every allele is (1, 0), so
    # size mutations move along trait 1, small direction mutations along trait 2
    m = evomod_model(additive(5, 2), pv(rs = 1e-3, ss = 0.2, rd = 1e-3, sd = 0.02))
    init = repeat([1.0, 0.0], 1, 10, 30)
    pop = evolve(m, drift(1); n = 30, initial = init, seed = 5)
    Random.seed!(6)
    mc = mutational_covariance(pop; n = 40000)
    @test mc.expected_mutations ≈ 2e-3 * 10
    @test mc.per_mutation[1, 1] ≈ 0.5 * 0.04 rtol = 0.05
    @test mc.per_mutation[2, 2] ≈ 0.5 * 0.02^2 rtol = 0.05
    @test abs(mc.per_mutation[1, 2]) < 1e-4

    # without direction mutations every allele keeps an initial direction
    m = evomod_model(additive(6, 3), pv(rs = 0.01, ss = 0.2); env_sd = 1)
    Random.seed!(7)
    init = randn(3, 12, 60)
    pop = evolve(m, stabilizing(200; omega = 5); n = 60, initial = init, seed = 7)
    g = genomes(pop)
    for l in 1:6
        start = unit(reshape(init[:, (2l - 1):(2l), :], 3, :))
        now = unit(reshape(g[:, (2l - 1):(2l), :], 3, :))
        @test vec(maximum(abs.(now' * start), dims = 2)) ≈ ones(size(now, 2))
    end
    # and with direction mutations they drift away
    m2 = evomod_model(additive(6, 3), pv(rs = 0.01, ss = 0.2, rd = 0.01, sd = 0.3); env_sd = 1)
    g2 = genomes(evolve(m2, stabilizing(200; omega = 5); n = 60, initial = init, seed = 7))
    start, now = unit(reshape(init[:, 1:2, :], 3, :)), unit(reshape(g2[:, 1:2, :], 3, :))
    @test minimum(maximum(abs.(now' * start), dims = 2)) < 0.999

    # evolve runs and is reproducible, also with a multilinear architecture
    m = evomod_model(additive(10, 4), pv(rs = 1e-3, ss = 0.3, rd = 1e-4, sd = 0.3); init_sd = 0.1, env_sd = 1)
    @test occursin("pleiotropic vector", sprint(show, m))
    a = evolve(m, [drift(20), stabilizing(20; omega = 5)]; n = 50, seed = 8)
    b = evolve(m, [drift(20), stabilizing(20; omega = 5)]; n = 50, seed = 8)
    @test genomes(a) == genomes(b)
    G = g_matrices(a)[40]
    @test size(G) == (4, 4) && all(diag(G) .> 0)
    ml = evomod_model(multilinear(5, 2, random_epsilon(2; sd = 0.2)), pv(rs = 0.01, rd = 0.01); init_sd = 0.1)
    @test evolve(ml, stabilizing(5; omega = 5); n = 20, seed = 9) isa Sim.Population

    # inputs are checked
    @test_throws ArgumentError pleiotropic_mutation(-1, 0.1, 0, 0.1)
    @test_throws ArgumentError pleiotropic_mutation(0.1, -0.1, 0, 0.1)
    @test pleiotropic_mutation(rate_size = 0.1, sd_size = 0.2, rate_direction = 0.0, sd_direction = 0.1) ==
          pleiotropic_mutation(0.1, 0.2, 0.0, 0.1)
    @test_throws ArgumentError evomod_model(binary_b(5, 2), pv())
    @test_throws ArgumentError evomod_model(contribution_matrix(2), pv())
    @test_throws ArgumentError evomod_model(developmental(u -> u[1], [1.0]), pv())
    @test_throws ArgumentError evomod_model(additive(5, 2), binary_b_mutation(0.1, 0.1, 0.1))
end

@testset "age-structured life cycle" begin
    # inputs are checked
    @test_throws ArgumentError age_structured(maturity = -1)
    @test_throws ArgumentError age_structured(maturity = 3, max_age = 3)
    @test_throws ArgumentError age_structured(init_age = Int[])
    @test_throws ArgumentError age_structured(init_age = [-1, 2])
    @test_throws ArgumentError by_stage(adults = drift(5), juveniles = drift(6))
    @test_throws ArgumentError by_stage(adults = by_stage(adults = drift(5), juveniles = drift(5)), juveniles = drift(5))
    plain = evomod_model(additive(5, 2), mutation(0.01, 0.1))
    @test_throws ArgumentError evolve(plain, by_stage(adults = drift(5), juveniles = drift(5)); n = 20)
    @test logistic_survival(1) ≈ 1 / (1 + exp(-5)) && logistic_survival(0) ≈ 1 / (1 + exp(5))

    mk(lc; kw...) = evomod_model(additive(5, 2), mutation(0.01, 0.1); init_sd = 0.2, life_cycle = lc, kw...)

    # nobody dies when survival is 1: genomes stay and everybody ages
    pop = evolve(mk(age_structured(maturity = 3, survival = w -> 1.0)), drift(0); n = 50, seed = 1)
    g0, a0 = copy(genomes(pop)), copy(pop.life.age)
    @test all(1 .<= a0 .<= 6)
    evolve(pop, stabilizing(7; omega = 1))
    @test genomes(pop) == g0 && pop.life.age == a0 .+ 7
    s = age_structure(pop)
    @test names(s) == ["generation", "adults", "juveniles", "mean_age", "died_adults", "died_juveniles"]
    @test s.adults[end] == 1 && s.mean_age[end] ≈ mean(a0) + 7
    @test isnan(s.died_adults[1]) && s.died_adults[end] == 0
    @test s.adults .+ s.juveniles ≈ ones(size(s, 1))
    @test_throws ArgumentError age_structure(evolve(plain, drift(1); n = 10))

    # under drift, mortality is 1 - survival(1) in both stages
    pop = evolve(mk(age_structured(maturity = 2, survival = w -> 0.8)), drift(400); n = 500, seed = 2)
    s = age_structure(pop)
    @test mean(s.died_adults[2:end]) ≈ 0.2 atol = 0.01
    @test mean(s.died_juveniles[2:end]) ≈ 0.2 atol = 0.02
    # stable age distribution: P(age = a) = 0.2 * 0.8^(a - 1), so juveniles are 1 - 0.8^2
    @test mean(s.juveniles[100:end]) ≈ 1 - 0.8^2 atol = 0.02
    @test mean(s.mean_age[100:end]) ≈ 1 / 0.2 atol = 0.2
    @test minimum(pop.life.age) >= 1 && size(genomes(pop), 3) == 500

    # stages can have different survival, and max_age kills
    pop = evolve(mk(age_structured(maturity = 2, survival = w -> 1.0, juvenile_survival = w -> 0.5, max_age = 6)),
                 drift(300); n = 400, seed = 3)
    s = age_structure(pop)
    @test mean(s.died_juveniles[50:end]) ≈ 0.5 atol = 0.03
    @test maximum(pop.life.age) <= 7            # age 6 is the last step lived
    @test_throws ArgumentError evolve(mk(age_structured(survival = w -> 2.0)), drift(1); n = 10)

    # with no adults nobody dies, and development failures die
    pop = evolve(mk(age_structured(maturity = 10, init_age = 1:1, survival = w -> 0.0)), drift(5); n = 30, seed = 4)
    @test pop.life.age == fill(6, 30) && all(age_structure(pop).died_juveniles[2:end] .== 0)

    # selection on juveniles only moves the mean to the juvenile optimum; the two optima are kept apart
    lc = age_structured(maturity = 3)
    regime = by_stage(adults = drift(600), juveniles = stabilizing(600; omega = 1, theta = [2.0, -1.0]))
    pop = evolve(mk(lc; env_sd = 0.2), regime; n = 300, record_every = 100, seed = 5)
    @test pop.life.juvenile_theta == [2.0, -1.0] && pop.theta == [0.0, 0.0]
    @test pop.records.juvenile_theta[end] == [2.0, -1.0]
    @test vec(mean(pop.z, dims = 2)) ≈ [2.0, -1.0] atol = 0.3
    @test !isnan(Sim.mean_fitness(pop).mean_fitness[end])
    # a juvenile regime without theta continues from the juvenile optimum, and it can move
    evolve(pop, by_stage(adults = stabilizing(10; omega = 1), juveniles = directional(10; omega = 1, delta_theta = [0.1, 0])))
    @test pop.life.juvenile_theta ≈ [3.0, -1.0] && pop.theta == [0.0, 0.0]
    # a plain regime selects both stages alike
    evolve(pop, stabilizing(3; omega = 1, theta = [0.5, 0.5]))
    @test pop.life.juvenile_theta == [0.5, 0.5] == pop.theta

    # selection on adult survival alone (no fecundity selection) also moves the mean
    lc = age_structured(maturity = 1, fecundity_selection = false)
    pop = evolve(mk(lc), by_stage(adults = stabilizing(500; omega = 1, theta = [1.5, 0.0]), juveniles = drift(500));
                 n = 300, record_every = 500, seed = 6)
    @test mean(pop.z[1, :]) > 1.0

    # reproducible, and it works with the other components
    run(seed) = evolve(mk(age_structured(maturity = 2)), stabilizing(30; omega = 2); n = 60, seed = seed)
    @test genomes(run(7)) == genomes(run(7)) && run(7).life.age == run(7).life.age
    lc = age_structured(maturity = 2)
    bb = evomod_model(binary_b(10, 4; init_b = 0.5), binary_b_mutation(0.01, 0.1, 0.001); init_sd = 0.1, life_cycle = lc)
    @test evolve(bb, [drift(5), directional(20; omega = 5, delta_theta = fill(0.01, 4))]; n = 50, seed = 8).generation == 25
    vc = evomod_model(multilinear(5, 2, random_epsilon(2; sd = 0.1)), pleiotropic_mutation(0.01, 0.1, 0.01, 0.1);
                      init_sd = 0.1, env_sd = 0.5, life_cycle = lc, recombination = linkage(fill(0.1, 7)),
                      environment = variance_control(3; rate = 0.01, sd = 0.1, init_sd = 0.1))
    pop = evolve(vc, by_stage(adults = landscape(20, z -> exp(-sum(abs2, z))), juveniles = fluctuating(20; every = 5, step = 0.1, omega = 2));
                 n = 60, seed = 9)
    @test size(environmental_variances(pop), 1) == 2 * 21 && size(age_structure(pop), 1) == 21
    dev = evomod_model(developmental(u -> u[1] * u[2], [1.0, 1.0]), mutation(0.05, 0.1); life_cycle = lc)
    @test evolve(dev, landscape(20, z -> exp(-(z[1] - 2)^2)); n = 60, seed = 10) isa Sim.Population
    # mutational_covariance skips lethal mutants and reports lethal_fraction
    leth_dev = developmental(u -> u[1] > 0.0 ? [u[1], 2u[1]] : throw(DomainError(u[1])), [0.5];
                             lethal = DomainError)
    leth_pop = evolve(evomod_model(leth_dev, mutation(0.05, 0.5)), drift(0); n = 100, seed = 12)
    mc_leth = mutational_covariance(leth_pop; n = 2000, effects = true)
    @test all(isfinite, mc_leth.M) && 0 < mc_leth.lethal_fraction < 1
    @test size(mc_leth.effects) == (2, 2000) && count(c -> any(isnan, c), eachcol(mc_leth.effects)) > 0
    # lines can be founded with it, and from it
    base = evolve(mk(lc), stabilizing(10; omega = 2); n = 60, seed = 11)
    @test all(l -> l.life === nothing, found_lines(base, 3, 6, drift(3); seed = 1).lines)
    @test all(l -> length(l.life.age) == 6, found_lines(base, 3, 6, drift(3); life_cycle = lc, seed = 1).lines)
end


@testset "clonal life cycle" begin
    # offspring are whole copies of their parents: no new genomes without mutation
    m = evomod_model(additive(6, 2), mutation(0.0, 0.1); init_sd = 1, life_cycle = clonal())
    pop = evolve(m, drift(1); n = 300, seed = 11)
    before = Set(eachslice(copy(genomes(pop)), dims = 3))
    evolve(pop, drift(5))
    after = Set(eachslice(genomes(pop), dims = 3))
    @test issubset(after, before) && length(after) < length(before)
    @test genotypic_values(pop) ≈ pop.x
    evolve(pop, drift(3000))
    @test length(Set(eachslice(genomes(pop), dims = 3))) == 1      # one lineage fixes
    # parents are drawn in proportion to fitness
    g = zeros(1, 2, 20000); g[1, :, 1:10000] .= 0.5
    m = evomod_model(additive(1, 1), mutation(0.0, 0.1); life_cycle = clonal())
    pop = evolve(m, stabilizing(1; omega = 1, theta = [0.0]); n = 20000, initial = g, seed = 12)
    @test mean(pop.x .== 1) ≈ exp(-0.5) / (1 + exp(-0.5)) atol = 0.015
    # a clonal locus is a haploid locus with twice the mutation rate per allele
    arch = developmental(u -> u, [0.0])
    m = evomod_model(arch, mutation(0.05, 1.0); life_cycle = clonal())
    pop = evolve(m, drift(1); n = 50000, seed = 13)
    @test var(pop.x) ≈ 2 * 0.05 atol = 0.01
    @test mean(pop.x .!= 0) ≈ 2 * 0.05 atol = 0.01
    # development runs only for mutants
    calls = Ref(0)
    arch = developmental(u -> (calls[] += 1; [u[1] * u[2], u[1] + u[2]]), [1.0, 2.0]; traits = 2)
    m = evomod_model(arch, mutation(0.0, 0.1); life_cycle = clonal())
    pop = evolve(m, stabilizing(20; omega = 1, theta = [2.0, 3.0]); n = 100, seed = 14)
    @test calls[] == 100
    m = evomod_model(arch, mutation(0.01, 0.1); life_cycle = clonal())
    calls[] = 0
    pop = evolve(m, stabilizing(50; omega = 1, theta = [2.0, 3.0]); n = 200, seed = 15)
    @test 200 < calls[] < 200 + 3 * 50 * 200 * 4 * 0.01          # expected: 4 x 0.01 per individual
    u = locus_values(pop)
    @test pop.x ≈ vcat(u[1:1, :] .* u[2:2, :], u[1:1, :] .+ u[2:2, :])
    # with environmental noise, phenotypes are drawn again for every offspring
    m = evomod_model(additive(2, 1), mutation(0.0, 0.1); init_sd = 1, env_sd = 1, life_cycle = clonal())
    pop = evolve(m, drift(2); n = 500, seed = 16)
    @test var(pop.z .- pop.x) ≈ 1 atol = 0.2
    # variance-control and inbred-line machinery accept it
    m = evomod_model(additive(4, 1), mutation(0.01, 0.1); init_sd = 0.5, env_sd = 1, life_cycle = clonal(),
                     environment = variance_control(2; rate = 0.05, sd = 0.1, init_sd = 0.2))
    pop = evolve(m, stabilizing(10; omega = 2); n = 100, seed = 17)
    @test size(genomes(pop)) == (1, 12, 100) && all(isfinite, pop.z)
    @test occursin("Clonal", sprint(show, m))
end

@testset "third moments of the locus values" begin
    arch = developmental(u -> [u[1] * u[2], u[2] + u[3]^2], [1.0, 2.0, 0.5])
    m = evomod_model(arch, mutation(0.05, 0.1); init_sd = 0.1)
    pop = evolve(m, stabilizing(30; omega = 1, theta = [2.0, 2.2]); n = 400, record_every = 10,
                 seed = 21, third_moments = true)
    m3 = locus_third_moments(pop)
    @test sort(collect(keys(m3))) == [0, 10, 20, 30]
    U = locus_values(pop)
    D = U .- mean(U, dims = 2)
    manual = [mean(D[i, :] .* D[j, :] .* D[k, :]) for i in 1:3, j in 1:3, k in 1:3]
    @test m3[30] ≈ manual
    @test m3[30][1, 2, 3] == m3[30][3, 1, 2] == m3[30][2, 3, 1]
    tr = locus_trajectory(pop; loci = ["a", "b", "c"], traits = ["x", "y"])
    @test names(tr) == ["generation", "mean_x", "mean_y", "mean_fitness", "failed",
                        "u_a", "u_b", "u_c", "cov_a_a", "cov_a_b", "cov_a_c", "cov_b_b", "cov_b_c", "cov_c_c",
                        "m3_a_a_a", "m3_a_a_b", "m3_a_a_c", "m3_a_b_b", "m3_a_b_c", "m3_a_c_c",
                        "m3_b_b_b", "m3_b_b_c", "m3_b_c_c", "m3_c_c_c"]
    @test tr.generation == [0, 10, 20, 30]
    @test tr.u_b ≈ locus_means(pop)[2, :]
    @test tr.cov_a_c[end] ≈ locus_covariances(pop)[30][1, 3]
    @test tr.m3_a_b_c[end] ≈ manual[1, 2, 3]
    @test tr.mean_y[end] ≈ mean(pop.x[2, :])
    # continuing a population keeps recording them
    evolve(pop, drift(10))
    @test haskey(locus_third_moments(pop), 40)
    # without the option: no third moments, and a narrower table
    pop = evolve(m, drift(10); n = 50, record_every = 5, seed = 22)
    @test_throws ArgumentError locus_third_moments(pop)
    @test names(locus_trajectory(pop))[end] == "cov_u3_u3"
    @test_throws ArgumentError locus_trajectory(pop; loci = ["a"])
    madd = evomod_model(additive(3, 1), mutation(0.01, 0.1))
    @test_throws ArgumentError evolve(madd, drift(2); n = 10, third_moments = true)
    @test_throws ArgumentError locus_trajectory(evolve(madd, drift(2); n = 10))
end

end
